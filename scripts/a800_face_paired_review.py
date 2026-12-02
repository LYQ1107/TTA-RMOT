"""Joint and sequential two-answer allocation on the sealed real review bank."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_count_direction as counts
from scripts import a800_face_presence_review as review

bank = review.bank
NAME = 'face_paired_review_20261202'
OUT = review.OUT.parent/NAME
ARMS = ('AUDIT_SCENE','TWO_SCENE','JOINT','ATOMIC_SWAP','SEQUENTIAL')
METRICS = ('frames','count_gain','member_gain','added_true','added_false','removed_true',
           'removed_false','actual_edits','same_query','paired_accept','first_flipped',
           'potential_count','potential_member','wrong_answers')


def prior(row):
    return .5*np.asarray(row['src'])+.5*np.asarray(row['scene'])


def error(p,k):
    mass = counts.count_probs(p)
    return float(np.dot(np.abs(np.arange(len(mass))-k),mass))


def joint_value(p,base,edits,original=None):
    """Expected count and member changes if requested slots are corrected."""
    k = int(base.sum())
    remaining = np.delete(p,list(edits))
    baseline = error(p,k) if original is None else original
    count = baseline-error(remaining,k-int(base[list(edits)].sum()))
    member = float(np.where(base[list(edits)],1-p[list(edits)],p[list(edits)]).sum())
    return count,member


def order(offer,direction):
    return review.order_key(direction,offer[0],offer[1])


def rank_one(frame,direction,score):
    return sorted([(r,j) for r in frame['lists'] for j in r['allowed']],
                  key=lambda x:(-float(score(x)),order(x,direction)))


def source_scene_disagreement(x):
    r,i = x
    source = 1-r['src'][i] if r['base'][i] else r['src'][i]
    scene = 1-r['scene'][i] if r['base'][i] else r['scene'][i]
    return .5*source+.5*scene


def best_pair(frame,direction,swap=False):
    offers, singles = [],[]
    for r in frame['lists']:
        p = prior(r)
        base = np.array(r['base'],bool)
        allowed = r['allowed']
        if not allowed:
            continue
        original = error(p,int(base.sum()))
        if not swap:
            # Only the best single address in each query can be part of an optimum split pair.
            def value(i):
                return sum(joint_value(p,base,(i,),original))*.5
            j = min(allowed,key=lambda i:(-value(i),review.order_key(direction,r,i)))
            singles.append((value(j),r,j))
        for i,j in combinations(allowed,2):
            if swap:
                if base[i]==base[j]:
                    continue
                pos,neg = (i,j) if base[i] else (j,i)
                v = (1-p[pos])*p[neg]
            else:
                v = .5*sum(joint_value(p,base,(i,j),original))
            offers.append((v,(r,i),(r,j)))
    if not swap and len(singles)>=2:
        a,b = sorted(singles,key=lambda x:(-x[0],review.order_key(direction,x[1],x[2])))[:2]
        offers.append((a[0]+b[0],(a[1],a[2]),(b[1],b[2])))
    if not offers:
        return None
    _,a,b = min(offers,key=lambda x:(-x[0],tuple(sorted((order(x[1],direction),order(x[2],direction))))))
    return sorted((a,b),key=lambda x:order(x,direction))


def second_offer(frame,direction,first,answer):
    """Condition the same-query count distribution on the just-purchased evidence."""
    r0,i = first
    best = None
    for row in frame['lists']:
        base = np.asarray(row['base'],bool)
        p = prior(row)
        if row['id']==r0['id']:
            # Global age/order remains fixed. The response only changes this query and ID.
            p[i] = (p[i]+answer)*.5
            base[i] = answer>=.5
        original = error(p,int(base.sum()))
        for j in row['allowed']:
            if review.key(row,j)==review.key(r0,i):
                continue
            v = .5*sum(joint_value(p,base,(j,),original))
            candidate = (-v,review.order_key(direction,row,j),row,j)
            if best is None or candidate[:2]<best[:2]:
                best = candidate
    assert best is not None
    return best[2],best[3]


def build_event(row,j,p):
    return dict(id=row['id'],j=j,track=int(row['ids'][j]),base=bool(row['base'][j]),
                answer=float(p),predicted=bool(p>=.5))


def replay(unit,arm,book):
    direction = unit['direction']
    sequence = []
    for f in unit['frames']:
        if f['opportunities']<2:
            continue
        ranked = rank_one(f,direction,source_scene_disagreement)
        a,b = ranked[:2]
        mode = 'independent'
        first = None
        if arm=='AUDIT_SCENE':
            a,b = review.actions(f,direction,'SCENE',None,None)
        elif arm in ('JOINT','ATOMIC_SWAP'):
            pair = best_pair(f,direction,swap=arm=='ATOMIC_SWAP')
            if pair is not None:
                a,b = pair
                mode = 'atomic' if arm=='ATOMIC_SWAP' else 'joint'
        elif arm=='SEQUENTIAL':
            first = book[review.key(*a)]
            b = second_offer(f,direction,a,first)
            mode = 'sequential'
        if first is None:
            first = book[review.key(*a)]
        second = book[review.key(*b)]
        assert review.key(*a)!=review.key(*b)
        q,r = build_event(*a,first),build_event(*b,second)
        if mode=='atomic':
            assert q['base']!=r['base'] and q['id']==r['id']
        commit = mode!='atomic' or (q['base']!=q['predicted'] and r['base']!=r['predicted'])
        sequence.append(dict(t=f['t'],mode=mode,answers=[q,r],commit=commit))
    return sequence


def contract():
    p = np.array([.32,.73,.41])
    for base in product((False,True),repeat=3):
        for pair in combinations(range(3),2):
            expected = 0.
            for labels in product((False,True),repeat=3):
                old = abs(sum(base)-sum(labels))
                newer = sum(labels[j] if j in pair else base[j] for j in range(3))
                expected += np.prod(np.where(labels,p,1-p))*(old-abs(newer-sum(labels)))
            np.testing.assert_allclose(joint_value(p,np.asarray(base),pair)[0],expected,atol=1e-14,rtol=0)
    case = dict(id='q',base=[True,False,False],src=[.3,.9,.11],scene=[.1,.9,.23],ids=[7,6,4],allowed=[0,1,2])
    u = dict(direction='C1',frames=[dict(t=7,lists=[case],opportunities=3)])
    answers = {('q',7):.1,('q',6):.1,('q',4):.9}
    records = replay(u,'ATOMIC_SWAP',answers)
    assert records[0]['mode']=='atomic' and not records[0]['commit']
    assert replay(u,'ATOMIC_SWAP',answers|{('q',6):.9})[0]['commit']
    print('pair expected count agrees with enumeration, and atomic swaps require both answers')


def generate():
    guard = bank.generation_guard()
    start = perf_counter()
    parent_path = review.OUT/'before_GT.json'
    parent = bank.read(parent_path)
    assert not parent['GT_open_attempts'] and parent['replayed_per_arm']==792
    for path,digest in parent['data'].items():
        assert bank.file_sha(Path(path))==digest
    units = bank.read(review.OUT/'inputs.json')
    old = {(u['direction'],u['video']):u['results']['SCENE'] for u in bank.read(review.OUT/'responses.json')}
    refs = {x['list_id']:dict(zip(x['track_ids'],x['probabilities']['TEACHER_CROP'],strict=True))
            for x in bank.runtime()}
    all_results = []
    prefix = unbought = 0
    for u in units:
        book = {(r['id'],i):refs[r['id']][i] for f in u['frames'] for r in f['lists'] for i in r['ids']}
        results = {}
        for arm in ARMS:
            full = replay(u,arm,book)
            restricted = {(a['id'],a['track']):a['answer'] for z in full for a in z['answers']}
            assert replay(u,arm,restricted)==full
            unbought += 1
            cut = max(1,len(u['frames'])//2)
            time = u['frames'][cut-1]['t']
            assert replay(dict(u,frames=u['frames'][:cut]),arm,restricted)==[z for z in full if z['t']<=time]
            prefix += 1
            results[arm] = full
        ref = old[u['direction'],u['video']]
        def address(seq):
            return [(x['t'],[(y['id'],y['track'],y['answer']) for y in x['answers']]) for x in seq]
        assert address(results['AUDIT_SCENE'])==address([dict(x,answers=[x['audit'],x['active']]) for x in ref])
        assert all(len(a)==len(ref) for a in results.values())
        all_results.append(dict(direction=u['direction'],video=u['video'],results=results))
    assert not guard and sum(len(x['results']['AUDIT_SCENE']) for x in all_results)==396
    OUT.mkdir(exist_ok=True,parents=True)
    response = OUT/'responses.json'
    bank.atomic_json(response,all_results)
    bank.atomic_json(OUT/'before_GT.json',dict(responses=str(response),response_sha=bank.file_sha(response),
        parent=str(parent_path),parent_sha=bank.file_sha(parent_path),GT_open_attempts=0,
        prefix_checks=prefix,restricted_checks=unbought,new_GPU=0,new_teacher=0,replies_per_arm=792,
        wall=perf_counter()-start))
    print('sealed',len(all_results),'direction/video units',flush=True)


def measure(unit,res,gold):
    lookup = {f['t']:{r['id']:r for r in f['lists']} for f in unit['frames']}
    result = {}
    for arm,events in res['results'].items():
        stats = np.zeros(len(METRICS),int)
        for item in events:
            grouped = defaultdict(list)
            for r in item['answers']:
                grouped[r['id']].append(r)
            stats[0] += 1
            stats[8] += len(grouped)==1
            stats[9] += item['mode']=='atomic' and item['commit']
            stats[10] += item['answers'][0]['base']!=item['answers'][0]['predicted']
            for list_id,selected in grouped.items():
                mask = np.asarray(lookup[item['t']][list_id]['base'],bool)
                y = gold[list_id]
                assert all(mask[r['j']]==r['base'] for r in selected)
                after = mask.copy()
                perfect = mask.copy()
                oracle_commit = item['mode']!='atomic' or all(r['base']!=y[r['j']] for r in selected)
                for a in selected:
                    j = a['j']
                    stats[13] += int(a['predicted']!=y[j])
                    if item['commit']:
                        after[j] = a['predicted']
                    if oracle_commit:
                        perfect[j] = y[j]
                c = int(mask.sum())-int(y.sum())
                stats[1] += abs(c)-abs(int(after.sum())-int(y.sum()))
                stats[2] += int((mask!=y).sum())-int((after!=y).sum())
                edits = after!=mask
                stats[3] += (edits & after & y).sum()
                stats[4] += (edits & after & ~y).sum()
                stats[5] += (edits & ~after & y).sum()
                stats[6] += (edits & ~after & ~y).sum()
                stats[7] += edits.sum()
                stats[11] += abs(c)-abs(int(perfect.sum())-int(y.sum()))
                stats[12] += int((mask!=y).sum())-int((perfect!=y).sum())
                if item['mode']=='atomic':
                    assert mask.sum()==after.sum() and mask.sum()==perfect.sum()
        result[arm] = stats
    return result


def judge(results):
    comparisons = [('JOINT','TWO_SCENE'),('ATOMIC_SWAP','TWO_SCENE'),('SEQUENTIAL','TWO_SCENE'),
                   ('JOINT','AUDIT_SCENE'),('ATOMIC_SWAP','AUDIT_SCENE'),('SEQUENTIAL','AUDIT_SCENE'),
                   ('SEQUENTIAL','JOINT'),('TWO_SCENE','AUDIT_SCENE')]
    all_ci = defaultdict(list)
    summary = {}
    for direction in bank.PAIRS:
        videos = sorted(v for d,v in results if d==direction)
        n = len(videos)
        x = np.stack([[results[direction,v][a] for a in ARMS] for v in videos])
        ar = x.sum(0)
        assert (ar[:,0]==ar[0,0]).all()
        draws = np.random.RandomState(0).randint(0,n,(2000,n))
        rep = x[draws].sum(1)
        scores = 100.*rep[:,:,1:3]/rep[:,:,:1]
        metric = 100.*ar[:,1:3]/ar[:,:1]
        detailed = {}
        for a,b in comparisons:
            i,j = ARMS.index(a),ARMS.index(b)
            name = f'{a}-{b}'
            difference = scores[:,i]-scores[:,j]
            all_ci[name].append(difference)
            detailed[name] = dict(delta_per100=(metric[i]-metric[j]).tolist(),
                     ci95=np.quantile(difference,[.025,.975],axis=0).T.tolist() if n>4 else None)
        summary[direction] = dict(videos=n,effects=detailed,methods={
            a:dict(zip(METRICS,ar[j].tolist(),strict=True)) for j,a in enumerate(ARMS)})
    aggregate = {}
    for k,parts in all_ci.items():
        rep = np.mean(parts,axis=0)
        deltas = np.mean([v['effects'][k]['delta_per100'] for v in summary.values()],axis=0)
        aggregate[k] = dict(delta_per100=deltas.tolist(),ci95=np.quantile(rep,[.025,.975],axis=0).T.tolist())
    gate = {}
    for a in ('JOINT','SEQUENTIAL'):
        main = f'{a}-TWO_SCENE'
        control = f'{a}-AUDIT_SCENE'
        stats = aggregate[main]
        c4 = summary['C4']['effects'][main]['delta_per100']
        gate[a] = bool(all(x>=3 for x in stats['delta_per100']) and
                       all(k[0]>0 for k in stats['ci95']) and
                       all(k[0]>0 for k in aggregate[control]['ci95']) and
                       c4[0]>0 and c4[1]>=0)
    return summary,aggregate,gate


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    pin = OUT/'before_GT.json'
    s = bank.read(pin)
    assert not s['GT_open_attempts']
    paths = {s['responses']:s['response_sha'],s['parent']:s['parent_sha']}
    for p,h in paths.items():
        assert bank.file_sha(Path(p))==h
    for p,h in bank.read(Path(s['parent']))['data'].items():
        assert bank.file_sha(Path(p))==h
    cases = {(u['direction'],u['video']):u for u in bank.read(review.OUT/'inputs.json')}
    runtime = {r['list_id']:r for r in bank.runtime()}
    truth,gt_files,out = {},{},{}
    start = perf_counter()
    for u in bank.read(Path(s['responses'])):
        direction,video = key = u['direction'],u['video']
        meta = cases[key]
        for f in meta['frames']:
            for row in f['lists']:
                if row['id'] in truth:
                    continue
                r = runtime[row['id']]
                assert r['video']==video and r['track_ids']==row['ids'] and r['frame']==f['frame']
                ident = r['target'],r['video'],r['query']
                if ident not in gt_files:
                    gt_files[ident] = load_eval_gt(gt_root(ident[0]),ident[1],ident[2])
                truth_rows = gt_files[ident].get(r['frame'],[])
                boxes = np.asarray(r['boxes'],float)
                boxes[:,2:] += boxes[:,:2]
                hits = matched_pairs(overlaps(boxes,[b for _,b in truth_rows]),list(range(len(boxes))))
                truth[row['id']] = np.isin(np.arange(len(boxes)),list(hits))
        out[key] = measure(meta,u,truth)
    dirs,macro,gate = judge(out)
    payload = dict(directions=dirs,macro=macro,gate=gate,comparisons=('count','member'),
                   source=s,seal_sha=bank.file_sha(pin),eval_seconds=perf_counter()-start)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),payload)
    print(json.dumps(dict(macro=macro,gate=gate),indent=2))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('command',choices=['contract','generate','evaluate'])
    globals()[p.parse_args().command]()
