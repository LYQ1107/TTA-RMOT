"""Share the visual prefix at paid fixations and replay independently answered queries."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import expit
import torch

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_joint_answers as joint
from scripts import a800_face_kitti_object_evidence as parent
from scripts.a800_face_latest_count_identity import choose, visible_age
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_shared_fixation_20261204'
MODULE = 'scripts.a800_face_kitti_shared_fixation'
OUT = Path('/dev/shm') / NAME
PUBLIC = parent.PUBLIC
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
official, gaze, archive = parent.official, parent.gaze, parent.archive
read, sha, write = parent.read, parent.sha, parent.write
MODES = ('POINT', 'HOLD', 'CONFIRMED')
METHODS = (*MODES, 'HOLD_AT_BASE', 'BASE_AT_HOLD')
TTL = 10


def query_family(text, view):
    kind, _ = parent.motion.intent(text)
    route, attrs = classify_semantic_cortical_route(text, view)
    return kind, route, attrs['ent'] > 0


def shortlist(obs, raw, base, book, texts, detector_types, names):
    by_frame = gaze.by_frame(obs)
    age = visible_age(obs)
    route = {view: [query_family(q, view) for q in texts] for view in sorted({r[3] for r in book})}
    paid = defaultdict(set)
    for t,q,k,_,_ in book:
        paid[t].add((q,k))
    selected = []
    seen = {}
    for i,(t,q,k,view,_) in enumerate(book):
        if i%8:
            seen[q,k] = t
            continue
        cols = by_frame[t]
        j, = np.flatnonzero(obs[cols,1]==k)
        col = cols[j]
        key = route[view][q]
        subtype = detector_types[col]
        options = []
        if key[0] == subtype and subtype:
            competitors = cols[detector_types[cols] == subtype]
            rank = (raw[:,competitors] <= raw[:,col,None]).mean(axis=1)
            earliest = t-int(age[col])
            for other,family in enumerate(route[view]):
                if (family!=key or (other,k) in paid[t] or rank[other]<.5
                        or seen.get((other,k),-TTL-1)>=max(t-TTL+1,earliest)):
                    continue
                options.append(other)
            options.sort(key=lambda p:(bool(base[p,col]),-float(rank[p]),names[p]))
        for other in options[:3]:
            seen[other,k] = t
        seen[q,k] = t
        selected.append([i,options[:3]])
    return selected


def plan_one(item):
    guard = gaze.generation_guard()
    source,digest = item
    path = Path(source)
    assert sha(path)==digest
    desc = read(path)
    assert not desc['GT_open_attempts']
    d,v,_,_,meta,obs,base,raw = archive.bank(desc['unit'])
    episodes = meta['episodes']
    names = [q['expression_id'] for q in episodes]
    texts = [q['query_text'] for q in episodes]
    types,_ = parent.motion.typed_candidates(meta['videos'][v])
    book = desc['paid']
    chosen = shortlist(obs,raw,base,book,texts,types,names)
    mid = (int(obs[0,0])+int(obs[-1,0]))//2
    cols = obs[:,0]<=mid
    prefix = shortlist(obs[cols],raw[:,cols],base[:,cols],[r for r in book if r[0]<=mid],texts,types[cols],names)
    assert prefix==[r for r in chosen if book[r[0]][0]<=mid]
    assert not guard and len(chosen)==(len(book)+7)//8
    proof = OUT/'plans'/d/(v+'.json')
    write(proof,dict(key=f'{d}/{v}',source=[source,digest],selected=chosen,protocol=sha(PROTOCOL),
                     mid=mid,calls=len(book),budget=desc['unit']['tokens'],GT_open_attempts=0))
    return str(proof),sha(proof)


def plan():
    guard = gaze.generation_guard()
    contract()
    p = archive.OUT/'before_GT.json'
    origin = read(p)
    assert not origin['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in origin['margin_hashes'].items())
    inputs = [(f,h) for f,h in origin['plans'].items() if Path(f).parent.name in parent.DIRECTIONS]
    assert len(inputs)==8
    with ProcessPoolExecutor(8) as pool:
        items = dict(pool.map(plan_one,inputs))
    assert not guard and sum(read(Path(f))['calls'] for f in items)==10456
    write(OUT/'plan.json',dict(units=items,source=sha(p),protocol=sha(PROTOCOL),GT_open_attempts=0))
    sizes = Counter()
    for f in items:
        for _,q in read(Path(f))['selected']:
            sizes[len(q)] += 1
    print('PLAN SEALED',sorted(sizes.items()),flush=True)


@torch.inference_mode()
def shared(backend, images, prompts):
    visual, ids, bind = joint.encode_views(backend,images,prompts)
    prefix = joint.ref.common(ids)
    assert ids[0][:prefix].count(backend.model.config.image_token_id)==visual
    start = perf_counter()
    logits = joint.ref.binary(backend,bind(ids[0][:prefix]),[a[prefix:] for a in ids])
    torch.cuda.synchronize(backend.device)
    return expit(logits).tolist(),visual,prefix-visual,sum(len(a)-prefix for a in ids),perf_counter()-start


def acquire(proof):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    start = perf_counter()
    master = read(OUT/'plan.json')
    h = master['units'][str(proof)]
    assert sha(proof)==h and not master['GT_open_attempts']
    p = read(proof)
    d,v = p['key'].split('/')
    folder = OUT/'evidence'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    s = folder/'sealed.json'
    if s.exists():
        z = read(s)
        assert not z['GT_open_attempts'] and z['plan']==h and sha(folder/'scores.json')==z['scores']
        return
    f,digest = p['source']
    assert sha(Path(f))==digest
    desc = read(Path(f))
    _,_,_,target,md,obs,_,_ = archive.bank(desc['unit'])
    tab = md['videos'][v]
    queries = md['episodes']
    boxes = np.asarray([row.split(',')[2:6] for row in tab['lines']],float)
    history = []
    spec = dict(target=target,video_id=v,image_root=tab['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    teacher_type = parent.probe.full.run.raw.IncrementalTeacher
    db = folder/'answers.sqlite'
    if db.exists():
        db.rename(db.with_name(f'prior_{db.stat().st_mtime_ns}.sqlite'))
    t = teacher_type(parent.probe.full.run.cold.kd.ROOT,[],db,pf_mode='FACE_V6')
    t.set_videos([spec])
    backend = t.backend
    observed, audits, costs = [], [], Counter()
    old = 0
    for group,(i,options) in enumerate(p['selected']):
        time,q,k,view,original = desc['paid'][i]
        if not options:
            continue
        end = np.searchsorted(obs[:,0],time,side='right')
        history.extend(dict(frame_id=int(a),track_id=int(b),bbox_xywh=box.tolist())
                       for (a,b),box in zip(obs[old:end],boxes[old:end],strict=True))
        old = end
        t.set_videos([spec])

        def prepare(j):
            e = queries[j]
            return t.prepare(dict(target=target,video_id=v,frame_id=time,track_id=k,view=view,
                                  query_id=e['expression_id'],query_text=e['query_text']))

        before = perf_counter()
        key,images,prompt,info = prepare(q)
        compatible = [(q,key,prompt)]
        for child in options:
            kc,_,pc,ic = prepare(child)
            assert max(ic['clip']['causal_frames'])<=time
            if ic['input']['visual']==info['input']['visual']:
                compatible.append((child,kc,pc))
        assert max(info['clip']['causal_frames'])<=time
        if len(compatible)==1:
            costs['incompatible_groups']+=1
            continue
        prompts = [x[2] for x in compatible]
        ready = perf_counter()
        probabilities,visual,lang,suffixes,model_seconds = shared(backend,images,prompts)
        compute = perf_counter()-ready
        if group%16==0:
            mark = perf_counter()
            standalone = backend.forward([images],prompts[:1])
            anchor_seconds = perf_counter()-mark
            mark = perf_counter()
            full = backend.forward([images]*len(prompts),prompts)
            full_seconds = perf_counter()-mark
            assert all(x['visual_tokens']==visual for x in full)
            audits.append(dict(anchor_seconds=anchor_seconds,full_seconds=full_seconds,
                               shared_seconds=compute,prepare_seconds=ready-before,
                               original_error=abs(standalone[0]['yes_probability']-original),
                               differences=np.abs(np.asarray(probabilities)-[x['yes_probability'] for x in full]).tolist(),
                               full_visual=visual*len(prompts),shared_visual=visual))
            costs.update(audit_extra_answers=1+len(prompts),audit_extra_visual=(1+len(prompts))*visual)
        observed.append(dict(t=time,q=q,track=k,original=original,parity=abs(probabilities[0]-original),
                             visual=info['input']['visual'],observation_count=len(prompts),source=i,
                             probabilities=[[x,y,p] for (x,y,_),p in zip(compatible,probabilities,strict=True)]))
        costs.update(groups=1,answers=len(compatible),extra_queries=len(compatible)-1,visual=visual,
                     padded_free_text=lang+suffixes,shared_model_seconds=model_seconds,
                     shared_process_seconds=compute,preparation_seconds=ready-before)
        backend.check_versions()
    weight = t.close()
    assert not guard and weight['backend_unmodified'] and not weight['cache_hits'] and len(audits)>0
    data = folder/'scores.json'
    write(data,observed)
    write(s,dict(plan=h,scores=sha(data),GT_open_attempts=0,teacher=weight,measurement=audits,
                 costs=dict(costs),wall_seconds=perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated(),
                 device=os.environ['CUDA_VISIBLE_DEVICES']))
    print('SEALED',p['key'],dict(costs),flush=True)


def launch():
    guard = gaze.generation_guard()
    master = read(OUT/'plan.json')
    assert not master['GT_open_attempts'] and master['protocol']==sha(PROTOCOL)
    pending = [Path(f) for f in master['units'] if not (OUT/'evidence'/Path(f).parent.name/Path(f).stem/'sealed.json').exists()]
    snapshot = parent.probe.full.run.cold.snapshot()
    cards = [g for g,z in sorted(snapshot.items(),key=lambda x:len(x[1]['jobs']))
             if 'A800' in z['name'] and int(z['memory.free'])>=30*1024]
    assert cards
    pending.sort(key=lambda f:-len(read(f)['selected']))
    assigned = dict(zip(cards,[pending[i::len(cards)] for i in range(len(cards))],strict=True))
    write(OUT/'admission.json',dict(snapshot=snapshot,assignment={g:list(map(str,fs)) for g,fs in assigned.items()}))
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)

    def worker(item):
        gpu,paths = item
        for file in paths:
            assert int(parent.probe.full.run.cold.snapshot()[gpu]['memory.free'])>=30*1024
            with (logs/f'{file.parent.name}_{file.stem}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'acquire',str(file)],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(worker,assigned.items()))
    units = {}
    sample, anchor = [], []
    for f,h in master['units'].items():
        p = OUT/'evidence'/Path(f).parent.name/Path(f).stem/'sealed.json'
        z = read(p)
        assert z['plan']==h and not z['GT_open_attempts'] and sha(p.with_name('scores.json'))==z['scores']
        anchor.extend(row['parity'] for row in read(p.with_name('scores.json')))
        sample.extend(a for m in z['measurement'] for a in m['differences'])
        units[str(p)] = sha(p)
    assert not guard
    errors = {kind:dict(n=len(x),mean=mean(x),p99=float(np.quantile(x,.99)),max=max(x))
              for kind,x in [('anchor',anchor),('full',sample)]}
    passed = all(z['mean']<=.015 and z['p99']<=.075 for z in errors.values())
    write(OUT/'evidence_seal.json',dict(units=units,plan=sha(OUT/'plan.json'),errors=errors,
                  parity=passed,GT_open_attempts=0))
    print('PARITY',passed,errors,flush=True)


def replay(obs, raw, base, paid, answers, *, ttl=TTL, held_probabilities=None):
    if held_probabilities is not None:
        assert held_probabilities.shape==base.shape
        held_probabilities.fill(.5)
    columns = {tuple(row):i for i,row in enumerate(obs)}
    lock = np.zeros_like(base)
    for t,q,k,*_ in paid:
        lock[q,columns[t,k]] = True
    events = defaultdict(list)
    for r in answers:
        t,q,k = (r[x] for x in ('t','q','track'))
        for other,_,p in r['probabilities']:
            if other!=q:
                events[t].append((other,k,p))
    paid_frame = defaultdict(list)
    for t,q,k,*_ in paid:
        paid_frame[t].append((q,k))
    results = {m:base.copy() for m in METHODS}
    state = {}
    previous = None
    for t,ix in gaze.by_frame(obs).items():
        ix = ix[np.argsort(obs[ix,1])]
        pos = {int(obs[j,1]):i for i,j in enumerate(ix)}
        state = {key:value for key,value in state.items() if t==previous+1 and key[1] in pos and t<value[0]+ttl} if state else {}
        for q,k in paid_frame[t]:
            state.pop((q,k),None)
        for q,k,p in events[t]:
            j = pos[k]
            assert not lock[q,ix[j]]
            key = (q,k)
            old = state.pop(key,None)
            if .1<p<.9:
                continue
            label = p>=.9
            trusted = p>=.98 or p<=.02 or (old is not None and old[0]<t and old[1]==label)
            state[key] = (t,label,trusted,p)
            results['POINT'][q,ix[j]] = label
        for (q,k),(_,label,trusted,p) in state.items():
            col=ix[pos[k]]
            assert not lock[q,col]
            results['HOLD'][q,col] = label
            if held_probabilities is not None:
                held_probabilities[q,col] = p
            if trusted:
                results['CONFIRMED'][q,col] = label
        old, new = base[:,ix], results['HOLD'][:,ix]
        if not np.array_equal(old,new):
            free = ~lock[:,ix]
            tie = .1*np.tanh(raw[:,ix])
            results['HOLD_AT_BASE'][:,ix] = choose(new+tie,old,free,(old&free).sum(1))
            results['BASE_AT_HOLD'][:,ix] = choose(old+tie,old,free,(new&free).sum(1))
        assert np.array_equal(results['HOLD_AT_BASE'][:,ix].sum(1),old.sum(1))
        assert np.array_equal(results['BASE_AT_HOLD'][:,ix].sum(1),new.sum(1))
        previous=t
    assert all(np.array_equal(x[lock],base[lock]) for x in results.values())
    return results


def contract():
    obs = np.array([[0,1],[0,2],[1,1],[1,2],[3,1]])
    raw = np.zeros((2,len(obs)))
    y = raw.astype(bool)
    paid = [(0,0,1,'CROP',.5),(1,1,2,'CROP',.5)]
    a = [dict(t=0,q=0,track=1,probabilities=[[0,'a',.5],[1,'b',.95]])]
    x = replay(obs,raw,y,paid,a)
    np.testing.assert_array_equal(x['HOLD'][1],[1,0,1,0,0])
    np.testing.assert_array_equal(x['POINT'][1],[1,0,0,0,0])
    np.testing.assert_array_equal(replay(obs,raw,y,paid,a,ttl=1)['HOLD'][1],x['POINT'][1])
    np.testing.assert_array_equal(x['CONFIRMED'],y)
    np.testing.assert_array_equal(x['HOLD_AT_BASE'],y)
    prior = [(0,1,1,'CROP',.5)]
    later = [dict(t=1,q=0,track=1,probabilities=[[0,'a',.5],[1,'b',.95]])]
    np.testing.assert_array_equal(replay(obs,raw,y,prior,later)['HOLD'][1],[0,0,1,0,0])
    for k,val in replay(obs[:4],raw[:,:4],y[:,:4],paid,a).items():
        np.testing.assert_array_equal(val,x[k][:,:4])
    print('PASS paid locks, causal prefix, gap expiry, confirmation and matched counts',flush=True)


def generate_one(item):
    guard = gaze.generation_guard()
    f,pin = item
    witness = Path(f)
    evidence = read(witness)
    assert sha(witness)==pin and not evidence['GT_open_attempts']
    d,v = witness.parent.parent.name,witness.parent.name
    plan = OUT/'plans'/d/(v+'.json')
    p = read(plan)
    assert sha(plan)==evidence['plan']
    source,digest = p['source']
    assert sha(Path(source))==digest
    desc = read(Path(source))
    _,_,_,target,meta,obs,base,raw = archive.bank(desc['unit'])
    score = witness.with_name('scores.json')
    assert sha(score)==evidence['scores']
    answers = read(score)
    output = replay(obs,raw,base,desc['paid'],answers)
    cols = obs[:,0]<=p['mid']
    prefix = replay(obs[cols],raw[:,cols],base[:,cols],[a for a in desc['paid'] if a[0]<=p['mid']],
                    [a for a in answers if a['t']<=p['mid']])
    for a,mask in output.items():
        np.testing.assert_array_equal(mask[:,cols],prefix[a])
    root = OUT/'predictions'/d/v
    old = desc['unit']['task']
    tasks={'BASE':old}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=desc['unit']['seal_sha256'])
    for a,mask in output.items():
        tasks[a] = old if np.array_equal(mask,base) else official.compact.save_mask(
            root/a,meta,mask.ravel(),card,a,old)
    assert not guard
    return official.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source=pin,calls=p['calls'],tokens=p['budget'],
                         queries=len(meta['episodes']),audit=dict(cost=evidence['costs'])))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    p = OUT/'evidence_seal.json'
    z = read(p)
    assert not z['GT_open_attempts'] and z['parity'] and len(z['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_one,z['units'].items()))
    totals = {k:sum(read(Path(f))[k] for f in units) for k in ('calls','tokens','queries')}
    assert totals==dict(calls=10456,tokens=1927866,queries=1724) and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(PROTOCOL):sha(PROTOCOL)},
                  totals=totals,seconds=perf_counter()-start,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    result = official.evaluate(OUT,methods=METHODS,expected_units=8)
    z = read(OUT/'evidence_seal.json')
    costs, scores, matches = Counter(), defaultdict(list), defaultdict(list)
    audit = []
    for f,pin in z['units'].items():
        proof = Path(f)
        assert sha(proof)==pin
        d,v = proof.parent.parent.name,proof.parent.name
        e = read(proof)
        s = proof.with_name('scores.json')
        assert sha(s)==e['scores']
        costs.update(e['costs'])
        audit.extend(e['measurement'])
        meta = gaze.subset_metadata(parent.TARGET,v)
        y = truth(meta,parent.TARGET,v)
        ids = {tuple(x):i for i,x in enumerate(meta['videos'][v]['observations'])}
        for r in read(s):
            j=ids[r['t'],r['track']]
            for q,_,p in r['probabilities']:
                arm = 'Paid' if q==r['q'] else 'New'
                scores[d,arm].append((p,int(y[q,j])))
    for (d,a),values in scores.items():
        p,y = np.array(values).T
        matches[d].append(dict(group=a,n=len(y),positive=int(y.sum()),brier=float(np.mean((p-y)**2)),
                          high=int((p>=.9).sum()),true_high=int(((p>=.9)&(y==1)).sum()),
                          low=int((p<=.1).sum()),true_low=int(((p<=.1)&(y==0)).sum())))
    metrics = result['metrics']['native']
    passes = {d:r['HOLD']['HOTA']-r['BASE']['HOTA']>=.25 and r['HOLD_AT_BASE']['HOTA']>r['BASE']['HOTA']
              for d,r in metrics.items()}
    result.update(teacher_new_calls=costs['answers']+costs['audit_extra_answers'],
                  extra_distinct_queries=costs['extra_queries'],costs=dict(costs),
                  timing={k:mean(m[k] for m in audit) for k in audit[0] if k!='differences'},
                  parity=z['errors'],query_matches=matches,passes=passes,promote=all(passes.values()),
                  total_eval_seconds=perf_counter()-start)
    write(PUBLIC/(NAME+'.json'),result)
    rows = [[d,a,w['HOTA'],w['HOTA']-r['BASE']['HOTA'],w['DetRe'],w['AssA'],w['IDF1'],w['rows']]
            for d,r in metrics.items() for a,w in r.items()]
    edits = [[key,a,*v] for key,record in result['fixed_match_edits'].items() for a,v in record.items()]
    source = [f'四视频两方向覆盖 1,724 表达。原 10,456 个付费地址完整保留。'
              f'实际新增 {costs["extra_queries"]} 个独立的新问题。新增及复核共享了原地址的画面。'
              f'两向扩大运行的门槛为 {result["promote"]}。',
              table(['方向','方式','HOTA','较正式 F25','DetRe','AssA','IDF1','行数'],rows),
              table(['方向','问题','样本','GT 正','Brier','高分','高分真匹配','低分','低分真负'],
                    [[d,*x.values()] for d,rs in matches.items() for x in rs]),
              table(['单元','方案','新增真','删除真','新增误','删除误'],edits)]
    (PUBLIC/(NAME+'.md')).write_text('# KITTI 同一次注视的独立整句复核\n\n'+'\n\n'.join(source)+'\n')
    print('RESULTS',passes,{d:{a:round(w['HOTA'],5) for a,w in r.items()} for d,r in metrics.items()},flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','acquire','launch','generate','evaluate'))
    cli.add_argument('unit',type=Path,nargs='?')
    args = cli.parse_args()
    if args.stage=='acquire':
        acquire(args.unit)
    else:
        globals()[args.stage]()
