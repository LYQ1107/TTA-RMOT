"""Replay equally budgeted single-candidate reviews on the adopted causal lists."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from scripts import a800_face_count_full_clock as clock
from scripts import a800_face_visual_presence as presence
from scripts import a800_face_visual_vocabulary as bank

NAME = 'face_presence_review_20261202'
OUT = bank.OUT.parent/NAME
ARMS = ('UNIFORM','MARGIN','RELATIVE','SCENE','RGB','WRONG','RECURSIVE')
METRICS = ('frames','both_error_before','count_gain','member_gain','improved','worsened',
           'added_true','added_false','removed_true','removed_false','answers_switched',
           'better_count_oracle','opportunities','audit_count_gain','audit_member_gain',
           'asked_add','brier','on_empty_lists','on_nonempty_lists','audit_brier_static',
           'audit_brier_recursive','audit_GT_brier_static','audit_GT_brier_recursive')


def key(row, idx):
    return row['id'],int(row['ids'][idx])


def order_key(direction, row, j):
    q,t = key(row,j)
    return sha256(f'0/{direction}/{q}/{t}'.encode()).hexdigest()


def pins():
    source = clock.OUT/'before_GT.json'
    value = bank.read(source)
    assert value['calls']==14038 and not value['GT_open_attempts']
    rows = {}
    for p,digest in value['units'].items():
        path = Path(p)
        assert bank.file_sha(path)==digest
        r = bank.read(path)
        rows[r['direction'],r['video']] = r
    return rows,bank.file_sha(source)


def prepare_unit(args):
    direction,video,images,receipt,prior = args
    guard = bank.generation_guard()
    parent = receipt['parent']
    parent_file = Path(parent['folder'])/'predictions_seal.json'
    journal = Path(receipt['journal'])
    assert bank.file_sha(parent_file)==receipt['parent_sha'] and bank.file_sha(journal)==receipt['journal_sha']
    paid = defaultdict(list)
    for r in bank.read(journal):
        paid[r['query_id'],int(r['track_id'])].append(r['frame_id'])
    _,_,_,q_idx,obs,bits,_,_ = clock.load_unit(direction,video,parent)
    lookup = {(int(f),int(t)):j for j,(f,t) in enumerate(obs)}
    frozen_name = bank.PAIRS[direction][0]
    results = []
    for f,r in images:
        t = r['t']
        ids = r['ids']
        assert ids == f['track_ids'] and t==f['t']
        choices = [lookup[t,int(i)] for i in ids]
        rgb = np.asarray(r['methods']['rgb'])
        rgb = rgb/np.maximum(rgb.sum(-1,keepdims=True),1e-8)
        scene = np.asarray(r['methods']['scene'])[...,:len(bank.COLOR_NAMES)]
        lists = []
        total = 0
        for q in f['queries']:
            if not q['atoms']:
                continue
            raw = prior[q['id']]
            assert raw['track_ids']==ids and raw['frame']==f['frame'] and raw['query']==q['query']
            fixed = bits[q_idx[q['query']],choices]
            # A historical purchased view on this pair at or before t is already accounted for by the parent.
            allowed = [i for i,a in enumerate(ids) if not any(p<=t for p in paid[q['query'],int(a)])]
            lexical = np.exp(presence.score_atoms(scene,q['atoms']))
            results_r = dict(id=q['id'],query=q['query'],ids=ids,base=fixed.tolist(),allowed=allowed,
                src=expit(raw['margins'][frozen_name]).tolist(),
                scene=lexical.tolist(),relative=(rankdata(lexical)/len(ids)).tolist(),
                rgb=presence.score_atoms(rgb,q['atoms']).tolist(),
                wrong=np.exp(presence.score_atoms(scene,presence.wrong_atoms(q['atoms']))).tolist())
            lists.append(results_r)
            total += len(allowed)
        results.append(dict(t=t,frame=f['frame'],image=f['image_sha'],lists=lists,opportunities=total))
    assert not guard
    return dict(direction=direction,video=video,frames=sorted(results,key=lambda r:r['t']),
                read_GTs=0,parent=receipt['parent_sha'],journal=receipt['journal_sha'])


def prepare():
    guard = bank.generation_guard()
    start = perf_counter()
    visual_path = bank.OUT/'before_GT.json'
    pin = bank.read(visual_path)
    assert not pin['GT_open_attempts']
    for p,h in pin['files'].items():
        assert bank.file_sha(Path(p))==h
    f_input = bank.read(bank.OUT/'plan.json')['frames']
    shots = defaultdict(list)
    for path in pin['files']:
        if 'replies_' not in Path(path).name:
            continue
        for z in bank.read(Path(path))['rows']:
            f = f_input[z['key']]
            shots[f['target'],f['video']].append((f,z))
    assert sum(len(x) for x in shots.values())==198 and len(shots)==24
    r,clock_sha = pins()
    # Numeric margins are copied here without passing any historical answer to the selector.
    data = {r['list_id']:{k:r[k] for k in ('track_ids','frame','query','margins')} for r in bank.runtime()}
    jobs = [(d,v,items,r[d,v],{q['id']:data[q['id']] for f,obs in items for q in f['queries']})
            for (t,v),items in sorted(shots.items()) for d,(_,target) in bank.PAIRS.items() if t==target]
    with ProcessPoolExecutor(8) as pool:
        result = list(pool.map(prepare_unit,jobs))
    assert len(result)==48 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/'inputs.json'
    bank.atomic_json(path,result)
    bank.atomic_json(OUT/'input_seal.json',dict(visual=bank.file_sha(visual_path),clock=clock_sha,
        inputs=bank.file_sha(path),GT_open_attempts=0,video_directions=len(result),wall=perf_counter()-start))
    print('prepared', len(result),'direction/video units',flush=True)


def actions(frame,direction,arm,counts,success):
    offers = [(r,j) for r in frame['lists'] for j in r['allowed']]
    if len(offers)<2:
        return None,None
    # One fixed and common audit to calibrate acquisition without conditioning it on prior responses.
    audit = min(offers,key=lambda x:order_key(direction,x[0],x[1]))
    def priority(x):
        r,j = x
        selected = bool(r['base'][j])
        source = 1-r['src'][j] if selected else r['src'][j]
        lookup = {'SCENE':'scene','RELATIVE':'relative','RGB':'rgb','WRONG':'wrong','RECURSIVE':'scene'}
        if arm=='MARGIN':
            return source
        if arm=='UNIFORM':
            return 0.
        s = r[lookup[arm]][j]
        proposal = .5*source + .5*(1-s if selected else s)
        if arm=='RECURSIVE':
            index = score_bin(proposal)
            proposal = (4*proposal + success[int(selected),index])/(4+counts[int(selected),index])
        return proposal
    a_key = key(*audit)
    def offer_priority(x):
        r,j = x
        return -priority(x),order_key(direction,r,j)
    active = min((x for x in offers if key(*x)!=a_key),key=offer_priority)
    return audit,active


def score_bin(x):
    return min(3,int(x*4))


def build_event(r,j,answer):
    hit = bool(answer>=.5)
    base = bool(r['base'][j])
    x = .5*r['src'][j]+.5*r['scene'][j]
    return dict(id=r['id'],track=int(r['ids'][j]),base=base,answer=answer,choice=hit,q_index=j,
                pre_probability=1-x if base else x)


def replay(unit,arm,book):
    counts = np.zeros((2,4),float)
    success = np.zeros_like(counts)
    responses = []
    for frame in unit['frames']:
        audit,active = actions(frame,unit['direction'],arm,counts,success)
        if audit is None:
            continue
        # Acquire a complete slate before looking up either answer.
        bought = [build_event(r,j,book[key(r,j)]) for r,j in (audit,active)]
        a = bought[0]
        idx = int(a['base']),score_bin(a['pre_probability'])
        a['calibrated_probability'] = (4*a['pre_probability']+success[idx])/(4+counts[idx])
        counts[idx] += 1.
        success[idx] += int(a['choice']!=a['base'])
        responses.append(dict(t=frame['t'],audit=a,active=bought[1]))
    return responses


def contract():
    row = dict(id='q',ids=[5,7],base=[False,True],allowed=[0,1],scene=[.8,.5],rgb=[.5,.8],
               relative=[1,.5],wrong=[.4,.2],src=[.1,.6])
    unit = dict(direction='C1',frames=[dict(lists=[row],t=10)])
    one = replay(unit,'RECURSIVE',{('q',5):.99,('q',7):.01})
    assert len(one)==1 and one[0]['audit']['track']!=one[0]['active']['track']
    assert all(r['choice']!=r['base'] for r in (one[0]['audit'],one[0]['active']))
    assert score_bin(1.)==3
    assert edit(np.array([1,0]),np.array([0,0]),0,True)==(1,1,1)
    assert edit(np.array([1,0]),np.array([1,0]),0,False)==(-1,-1,-1)
    print('two independent addresses purchased only after choosing one slate per frame')


def execute():
    guard = bank.generation_guard()
    start = perf_counter()
    base = OUT/'inputs.json'
    assert bank.file_sha(base)==bank.read(OUT/'input_seal.json')['inputs']
    # This evaluation cache is never given to the scorer choosing the slate.
    answers = {r['list_id']:dict(zip(r['track_ids'],r['probabilities']['TEACHER_CROP'],strict=True))
               for r in bank.runtime()}
    all_rows = []
    for u in bank.read(base):
        available = {(r['id'],i):answers[r['id']][i] for frame in u['frames'] for r in frame['lists']
                     for i in r['ids']}
        results = {}
        for arm in ARMS:
            p = replay(u,arm,available)
            restricted = {(e['id'],e['track']):e['answer'] for frame in p for e in (frame['audit'],frame['active'])}
            assert replay(u,arm,restricted)==p
            cut = max(1,len(u['frames'])//2)
            end_frame = u['frames'][cut-1]['t']
            assert replay(dict(u,frames=u['frames'][:cut]),arm,restricted)==[e for e in p if e['t']<=end_frame]
            results[arm] = p
        ref = results['SCENE']
        assert all([z['audit'] for z in r]==[z['audit'] for z in ref] for r in results.values())
        assert all(len(r)==sum(f['opportunities']>=2 for f in u['frames']) for r in results.values())
        all_rows.append(dict(direction=u['direction'],video=u['video'],results=results))
    probe = OUT/'responses.json'
    bank.atomic_json(probe,all_rows)
    assert not guard
    exposures = sum(len(u['results']['SCENE']) for u in all_rows)
    bank.atomic_json(OUT/'before_GT.json',dict(data={str(base):bank.file_sha(base),str(probe):bank.file_sha(probe)},
        input_receipt=bank.file_sha(OUT/'input_seal.json'),GT_open_attempts=0,active_per_arm=exposures,
        audit_per_arm=exposures,replayed_per_arm=2*exposures,new_teacher=0,new_gpu=0,
        prefix_checks=len(all_rows)*len(ARMS),restricted_answers_checks=len(all_rows)*len(ARMS),
        wall=perf_counter()-start))
    print('sealed',exposures,'active answers and as many audit answers per arm',flush=True)


def edit(gold,base,j,decision):
    """Change one candidate membership and report count and identity error changes."""
    assert len(gold)==len(base)
    previous = bool(base[j])
    old_k = int(base.sum())
    goal_k = int(gold.sum())
    if previous==decision:
        return 0,0,0
    delta_count = abs(old_k-goal_k)-abs(old_k+int(decision)-int(previous)-goal_k)
    return delta_count,(1 if decision==gold[j] else -1),(1 if decision else -1)


def unit_stats(u,receipt,gold):
    frames = {f['t']:f for f in u['frames']}
    res = {}
    for arm,answers in receipt['results'].items():
        out = np.zeros(len(METRICS))
        n = len(answers)
        for row in answers:
            audit,active = row['audit'],row['active']
            frame = frames[row['t']]
            maps = {r['id']:r for r in frame['lists']}
            shared = maps[audit['id']]
            queried = maps[active['id']]
            before_audit = np.asarray(shared['base'],bool)
            aq = audit['q_index']
            idx = active['q_index']
            was = np.asarray(queried['base'],bool)
            gy = gold[queried['id']]
            sy = gold[shared['id']]
            audit_count,audit_member,_ = edit(sy,before_audit,aq,audit['choice'])
            after_audit = was.copy()
            if audit['id']==active['id']:
                after_audit[aq] = audit['choice']
            delta,mem,direction = edit(gy,after_audit,idx,active['choice'])
            # Upper bound for one action after the shared survey, evaluated alone with GT.
            def capacity():
                for r in frame['lists']:
                    y = gold[r['id']]
                    b = np.asarray(r['base'],bool)
                    if r['id']==audit['id']:
                        b[aq] = audit['choice']
                    count_error = int(b.sum())-int(y.sum())
                    if not count_error:
                        continue
                    for j in r['allowed']:
                        if key(r,j)!=(audit['id'],audit['track']) and (
                                b[j]!=y[j] and bool(b[j])==(count_error>0)):
                            return 1
                return 0
            oracle_gain = capacity()
            assert delta<=oracle_gain
            teacher_target = int(audit['base']!=audit['choice'])
            actual_target = int(audit['base']!=sy[aq])
            p,r = audit['pre_probability'],audit['calibrated_probability']
            v = [1,abs(int(after_audit.sum())-int(gy.sum())),delta,mem,int(delta>0),int(delta<0),
                 int(direction==1 and gy[idx]),int(direction==1 and not gy[idx]),
                 int(direction==-1 and gy[idx]),int(direction==-1 and not gy[idx]),int(direction!=0),
                 oracle_gain,frame['opportunities']-1,audit_count,audit_member,
                 int(not active['base']),float((active['pre_probability']-int(active['base']!=gy[idx]))**2),
                 int(not gy.any()),int(gy.any()),(p-teacher_target)**2,(r-teacher_target)**2,
                 (p-actual_target)**2,(r-actual_target)**2]
            out += v
        assert out[0]==n
        res[arm] = out
    return res


def summary(stats):
    dirs,boots = {},{}
    names = ('SCENE','RECURSIVE')
    comparisons = {'SCENE':('UNIFORM','MARGIN','RELATIVE','RGB','WRONG'),'RECURSIVE':('SCENE',)}
    for d,(_,t) in bank.PAIRS.items():
        vids = sorted(v for (r,v) in stats if r==d)
        arr = np.stack([[stats[d,v][a] for a in ARMS] for v in vids])
        result = arr.sum(0)
        if (result[:,0]!=result[0,0]).any():
            raise AssertionError('unequal intervention budget')
        form = lambda x:dict(zip(METRICS,[float(a) if 'brier' in k else int(a)
                                           for k,a in zip(METRICS,x,strict=True)],strict=True))
        payload = {a:form(result[j]) for j,a in enumerate(ARMS)}
        k = len(vids)
        draw = np.random.RandomState(0).randint(0,k,(2000,k))
        rep = arr[draw].sum(1)
        with np.errstate(divide='ignore',invalid='ignore'):
            gain = (rep[:,:,2]/rep[:,:,0])*100
        effect = {}
        for arm in names:
            for control in comparisons[arm]:
                i,j = ARMS.index(arm),ARMS.index(control)
                desc = f'{arm}-{control}'
                vals = gain[:,i]-gain[:,j]
                boots.setdefault(desc,[]).append(vals)
                valid = vals[np.isfinite(vals)]
                effect[desc] = dict(delta_per100=100*float(result[i,2]-result[j,2])/result[i,0],
                                    ci95=np.quantile(valid,[.025,.975]).tolist() if k>4 and len(valid) else None)
        dirs[d] = dict(results=payload, effects=effect,videos=k)
    macro = {}
    for compare, vals in boots.items():
        avg = np.mean(vals,axis=0)
        finite = avg[np.isfinite(avg)]
        macro[compare] = dict(delta_per100=float(np.mean([value['effects'][compare]['delta_per100']
            for value in dirs.values()])),ci95=np.quantile(finite,[.025,.975]).tolist())
    return dirs,macro


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    sealed = OUT/'before_GT.json'
    proof = bank.read(sealed)
    assert not proof['GT_open_attempts']
    for f,h in proof['data'].items():
        assert bank.file_sha(Path(f))==h
    base = {(u['direction'],u['video']):u for u in bank.read(OUT/'inputs.json')}
    cached = {r['list_id']:r for r in bank.runtime()}
    truth_files,positive,stats = {},{},{}
    t0 = perf_counter()
    for u in bank.read(OUT/'responses.json'):
        k = u['direction'],u['video']
        z = base[k]
        for f in z['frames']:
            for r in f['lists']:
                if r['id'] in positive:
                    continue
                info = cached[r['id']]
                target,video,query = (info[p] for p in ('target','video','query'))
                g = (target,video,query)
                if g not in truth_files:
                    truth_files[g] = load_eval_gt(gt_root(target),video,query)
                targets = truth_files[g].get(info['frame'],[])
                boxes = np.asarray(info['boxes'],float)
                boxes[:,2:] += boxes[:,:2]
                match = matched_pairs(overlaps(boxes,[b for _,b in targets]),list(range(len(boxes))))
                positive[r['id']] = np.isin(np.arange(len(boxes)),list(match))
        stats[k] = unit_stats(z,u,positive)
    dirs,macro = summary(stats)
    wins = sum(all(d['effects'][f'SCENE-{m}']['delta_per100']>0 for m in ('MARGIN','RELATIVE','RGB','WRONG'))
               for d in dirs.values())
    base_effect = macro['SCENE-MARGIN']
    adaptive_effect = macro['RECURSIVE-SCENE']
    gate = wins>=4 and base_effect['delta_per100']>=5 and all(
        macro[f'SCENE-{m}']['ci95'][0]>0 for m in ('MARGIN','RELATIVE','RGB','WRONG'))
    gained = adaptive_effect['delta_per100']>=2 and adaptive_effect['ci95'][0]>0
    output = dict(directions=dirs,macro=macro,gate=bool(gate),adaptive=bool(gained),wins=wins,
                  byte_seal=bank.file_sha(sealed),seal=proof,eval_seconds=perf_counter()-t0)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),output)
    print(json.dumps(dict(macro=macro,wins=wins,gate=bool(gate),adaptive=bool(gained)),indent=2))


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('command',choices=['contract','prepare','execute','evaluate'])
    args = cli.parse_args()
    globals()[args.command]()
