"""Attribute count risk with exact leave-one-out Bernoulli count distributions."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_presence_review as review

bank = review.bank
NAME = 'face_count_direction_20261202'
OUT = review.OUT.parent/NAME
ARMS = ('SCENE','COUNT','BALANCED','WRONG_SIGN','RECURSIVE_COUNT')


def count_probs(p):
    """Exact convolution of Bernoulli factors on their support."""
    distribution = np.ones(1)
    for value in p:
        distribution = np.convolve(distribution,[1-value,value])
    return distribution


def change_values(p, base):
    """Return marginal disagreement and conditional signed gain of an edit."""
    n = len(p)
    k = int(np.sum(base))
    tail = np.array([count_probs(np.delete(p,j))[k:].sum() for j in range(n)])
    contradiction = np.where(base,1-p,p)
    direction = np.where(base,1-2*tail,2*tail-1)
    return contradiction,direction


def forecast(p,base,history):
    contradiction = np.where(base,1-p,p)
    bins = np.minimum(3, np.floor(4*contradiction).astype(int))
    n = history[0][base.astype(int),bins]
    s = history[1][base.astype(int),bins]
    corrected = (4*contradiction+s)/(4+n)
    return np.where(base,1-corrected,corrected)


def actions(frame,direction,arm,history):
    audit,original = review.actions(frame,direction,'SCENE',*history)
    if audit is None:
        return None,None,None
    if arm=='SCENE':
        row,j = original
        p = .5*np.asarray(row['src'])+.5*np.asarray(row['scene'])
        need,sign = change_values(p,np.asarray(row['base'],bool))
        return audit,original,dict(predicted_conditional_sign=float(sign[j]),estimated_disagreement=float(need[j]))
    audit_key = review.key(*audit)
    offers = []
    for row in frame['lists']:
        if not row['allowed']:
            continue
        base = np.asarray(row['base'],bool)
        p = .5*np.asarray(row['src'])+.5*np.asarray(row['scene'])
        if arm=='RECURSIVE_COUNT':
            p = forecast(p,base,history)
        c,s = change_values(p,base)
        values = dict(SCENE=c,COUNT=c*s,BALANCED=.5*c+.5*c*s,WRONG_SIGN=-c*s,RECURSIVE_COUNT=c*s)
        for j in row['allowed']:
            if review.key(row,j)!=audit_key:
                offers.append((-values[arm][j],review.order_key(direction,row,j),row,j,float(s[j]),float(c[j])))
    _,_,r,j,sign,contradiction = min(offers,key=lambda x:x[:2])
    return audit,(r,j),dict(predicted_conditional_sign=sign,estimated_disagreement=contradiction)


def replay(unit,arm,book):
    history = np.zeros((2,2,4))
    out = []
    for frame in unit['frames']:
        audit,active,evidence = actions(frame,unit['direction'],arm,history)
        if audit is None:
            continue
        a,b = [review.build_event(row,j,book[review.key(row,j)]) for row,j in (audit,active)]
        index = int(a['base']),review.score_bin(a['pre_probability'])
        a['calibrated_probability'] = (4*a['pre_probability']+history[1][index])/(4+history[0][index])
        history[0][index] += 1
        history[1][index] += int(a['choice']!=a['base'])
        b.update(evidence)
        out.append(dict(t=frame['t'],audit=a,active=b))
    return out


def contract():
    p = np.array([.2,.63,.8,.1])
    for base in product([False,True],repeat=len(p)):
        k = sum(base)
        c,s = change_values(p,np.asarray(base,bool))
        for j in range(len(p)):
            total=0.
            for y in product([False,True],repeat=len(p)):
                if base[j]==y[j]:
                    continue
                weight = np.prod(np.where(y,p,1-p))
                delta = abs(k-sum(y))-abs(k+int(y[j])-int(base[j])-sum(y))
                total += delta*weight
            np.testing.assert_allclose(c[j]*s[j],total,rtol=0,atol=1e-14)
    assert count_probs([]).tolist()==[1.]
    np.testing.assert_allclose(count_probs([0.,1.,.5]),[0.,.5,.5,0.])
    print('exact leave-one-out count utility equals brute-force expectation for all 16 membership states')


def execute():
    guard = bank.generation_guard()
    start = perf_counter()
    parent_path = review.OUT/'before_GT.json'
    parent = bank.read(parent_path)
    assert not parent['GT_open_attempts'] and parent['active_per_arm']==396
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
            partial_book = {(r['id'],r['track']):r['answer'] for z in full for r in (z['active'],z['audit'])}
            assert replay(u,arm,partial_book)==full
            unbought += 1
            cut = max(1,len(u['frames'])//2)
            at = u['frames'][cut-1]['t']
            assert replay(dict(u,frames=u['frames'][:cut]),arm,partial_book)==[z for z in full if z['t']<=at]
            prefix += 1
            results[arm] = full
        ref = old[u['direction'],u['video']]
        # Check original identities, replies and membership predictions, in order.
        def legacy(seq):
            return [dict(x,active={k:v for k,v in x['active'].items()
                    if k not in ('predicted_conditional_sign','estimated_disagreement')}) for x in seq]
        assert legacy(results['SCENE'])==ref
        assert all([p['audit'] for p in x]==[p['audit'] for p in ref] for x in results.values())
        all_results.append(dict(direction=u['direction'],video=u['video'],results=results))
    assert not guard and sum(len(x['results']['SCENE']) for x in all_results)==396
    OUT.mkdir(exist_ok=True,parents=True)
    r = OUT/'responses.json'
    bank.atomic_json(r,all_results)
    bank.atomic_json(OUT/'before_GT.json',dict(new=str(r),new_sha=bank.file_sha(r),parent=str(parent_path),
        parent_sha=bank.file_sha(parent_path),GT_open_attempts=0,prefix_checks=prefix,unbought_checks=unbought,
        new_GPU=0,new_teacher=0,active_per_arm=396,audit_per_arm=396,wall=perf_counter()-start))
    print('sealed',len(all_results),'same-budget direction/video sequences',flush=True)


def address_attribution(unit,result,truth):
    """Separate the utility of the chosen address from the historical answer."""
    frames = {f['t']:{r['id']:r for r in f['lists']} for f in unit['frames']}
    scores = {}
    for arm,events in result['results'].items():
        stats = dict(potential_count_gain=0,actual_count_gain=0,wrong_teacher=0,
                     predicted_opportunity=0,real_opportunity=0)
        for event in events:
            a,b = event['audit'],event['active']
            row = frames[event['t']][b['id']]
            base = np.asarray(row['base'],bool)
            if a['id']==b['id']:
                base[a['q_index']] = a['choice']
            y = truth[b['id']]
            j = b['q_index']
            ideal,_,_ = review.edit(y,base,j,bool(y[j]))
            actual,_,_ = review.edit(y,base,j,b['choice'])
            stats['potential_count_gain'] += ideal
            stats['actual_count_gain'] += actual
            stats['wrong_teacher'] += int(b['choice']!=y[j])
            stats['predicted_opportunity'] += int(b['predicted_conditional_sign']>0)
            stats['real_opportunity'] += int(ideal>0)
        scores[arm] = stats
    return scores


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    sealed = OUT/'before_GT.json'
    pin = bank.read(sealed)
    assert not pin['GT_open_attempts']
    for label in ('new','parent'):
        assert bank.file_sha(Path(pin[label]))==pin[label+'_sha']
    parents = bank.read(Path(pin['parent']))
    for path,digest in parents['data'].items():
        assert bank.file_sha(Path(path))==digest
    raw = {x['list_id']:x for x in bank.runtime()}
    units = {(u['direction'],u['video']):u for u in bank.read(review.OUT/'inputs.json')}
    results,truth,query_gt,attribution = {},{},{},{}
    t0 = perf_counter()
    for receipt in bank.read(Path(pin['new'])):
        d,v = key = receipt['direction'],receipt['video']
        u = units[key]
        for f in u['frames']:
            for r in f['lists']:
                if r['id'] in truth:
                    continue
                row = raw[r['id']]
                t,q = row['target'],row['query']
                g = t,v,q
                if g not in query_gt:
                    query_gt[g] = load_eval_gt(gt_root(t),v,q)
                gt = query_gt[g].get(row['frame'],[])
                x = np.array(row['boxes'])
                x[:,2:] += x[:,:2]
                match = matched_pairs(overlaps(x,[b for _,b in gt]),list(range(len(x))))
                truth[r['id']] = np.isin(np.arange(len(x)),list(match))
        results[key] = review.unit_stats(u,receipt,truth)
        attribution[key] = address_attribution(u,receipt,truth)
    summary,boot = {},defaultdict(list)
    indexes = [review.METRICS.index(x) for x in ('frames','count_gain','member_gain')]
    for d in bank.PAIRS:
        videos = sorted(v for tag,v in results if tag==d)
        x = np.stack([[results[d,v][a][indexes] for a in ARMS] for v in videos])
        n = len(videos)
        draws = np.random.RandomState(0).randint(0,n,(2000,n))
        aggregate = x.sum(0)
        boot_sum = x[draws].sum(1)
        y = 100*boot_sum[:,:,1:]/boot_sum[:,:,0,None]
        per = 100*aggregate[:,1:]/aggregate[:,0,None]
        compare = {}
        for a,b in [('COUNT','SCENE'),('COUNT','WRONG_SIGN'),('BALANCED','SCENE'),
                    ('RECURSIVE_COUNT','COUNT'),('RECURSIVE_COUNT','SCENE')]:
            ai,bi = ARMS.index(a),ARMS.index(b)
            k = f'{a}-{b}'
            values = y[:,ai]-y[:,bi]
            boot[k].append(values)
            point = per[ai]-per[bi]
            compare[k] = dict(delta_per100=point.tolist(),
                              ci95=np.quantile(values,[.025,.975],axis=0).T.tolist() if n>4 else None)
        reasons = {a:{k:sum(attribution[d,v][a][k] for v in videos) for k in attribution[d,videos[0]][a]}
                   for a in ARMS}
        assert all(reasons[a]['actual_count_gain']==aggregate[j,1] for j,a in enumerate(ARMS))
        summary[d] = dict(comparisons=compare,address_attribution=reasons,raw={a:list(map(int,aggregate[j])) for j,a in enumerate(ARMS)},videos=n)
    macro = {}
    for k,rows in boot.items():
        point = np.mean([i['comparisons'][k]['delta_per100'] for i in summary.values()],axis=0)
        macro[k] = dict(delta_per100=point.tolist(),ci95=np.quantile(np.mean(rows,axis=0),[.025,.975],axis=0).T.tolist())
    k = 'COUNT-SCENE'
    a = macro[k]
    success = a['delta_per100'][0]>=4 and a['ci95'][0][0]>0 and a['delta_per100'][1]>=-2 and (
        macro['COUNT-WRONG_SIGN']['ci95'][0][0]>0 and summary['C4']['comparisons'][k]['delta_per100'][0]>0)
    output = dict(directions=summary,comparisons=('count','membership'),raw_order=('slots','count','membership'),
                  macro=macro,promotion=bool(success),seal=pin,seal_sha=bank.file_sha(sealed),
                  evaluate_seconds=perf_counter()-t0)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'),output)
    print(json.dumps(dict(macro=macro,promotion=bool(success)),indent=2))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('cmd',choices=['contract','execute','evaluate'])
    globals()[p.parse_args().cmd]()
