"""Measure the realized yield of opening a query and inspecting more identities in it."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import argparse
import json
from pathlib import Path
import numpy as np
from scripts.a800_face_conditional_transfer import PUBLIC,V6,all_units,read,file_sha,atomic_json,generation_guard,PAIRS,subset_metadata

ROOT=V6.parent/'face_stay_switch_evidence_20261201'


def record(src):
    guard=generation_guard()
    p,v=src.parent.name,src.name
    u=read(src/'sealed.json')
    assert u['answers_sha']==file_sha(src/'answers.jsonl') and u['GT_open_attempts']==0
    seen=defaultdict(set)
    soft_yes=defaultdict(set)
    forecasts=defaultdict(lambda:[1.,2.])
    result=[]
    for t,batch in groupby((json.loads(x) for x in (src/'answers.jsonl').read_text().splitlines()),key=lambda x:x['frame_id']):
        event=[]
        for a in batch:
            assert max(a['causal_frames'])<=t
            q,k=a['query_id'],a['track_id']
            tag='RELOOK' if k in seen[q] else 'OPEN' if not seen[q] else 'DEEP_AFTER_YES' if soft_yes[q] else 'DEEP_NO_YES'
            num,den=forecasts[tag]
            event.append(dict(q=q,k=k,frame=t,kind=tag,teacher=a['probability'],forecast=num/den))
        for a in event:
            q,k=a['q'],a['k']
            seen[q].add(k)
            if a['teacher']>=.5:soft_yes[q].add(k)
            forecasts[a['kind']][0]+=a['teacher']
            forecasts[a['kind']][1]+=1
        result.extend(event)
    assert len(result)==u['calls'] and not guard
    path=ROOT/p/v/'receipts.json'
    path.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(path,dict(rows=result,source_sha=u['answers_sha'],GT_open_attempts=0))
    return str(path),file_sha(path)


def audit(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    fname,sha=item
    path=Path(fname)
    assert sha==file_sha(path)
    p,v=path.parents[1].name,path.parent.name
    target=PAIRS[p][1]
    md=subset_metadata(target,v);bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([a.split(',')[2:6] for a in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    labels={};matched={};out=defaultdict(Counter)
    for r in read(path)['rows']:
        q,t,k=r['q'],r['frame'],r['k']
        if q not in labels:labels[q]=load_eval_gt(gt_root(target),v,q)
        if (q,t) not in matched:
            ix=np.flatnonzero(obs[:,0]==t)
            gt=labels[q].get(int(float(bank['lines'][ix[0]].split(',')[0])),[])
            pairs=matched_pairs(overlaps(boxes[ix],[b for _,b in gt]),list(range(len(ix))))
            matched[q,t]=set(obs[np.array([ix[j] for j in pairs],int),1])
        hit=k in matched[q,t];y=r['teacher']
        out[r['kind']].update(n=1,matched=int(hit),true_yes=int(hit and y>=.5),false_yes=int(not hit and y>=.5),
            forecast_sum=r['forecast'],soft_actual=y,brier=(r['forecast']-hit)**2)
    return p,v,dict(out)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=['gen','eval'])
    a=arg.parse_args()
    master=ROOT/'all_sealed_before_GT.json'
    if a.phase=='gen':
        with ProcessPoolExecutor(8) as workers:files=dict(workers.map(record,all_units('full')))
        assert len(files)==148
        atomic_json(master,dict(files=files,GT_open_attempts=0))
    else:
        sums=defaultdict(lambda:defaultdict(Counter));details={}
        with ProcessPoolExecutor(8) as workers:
            for p,v,r in workers.map(audit,read(master)['files'].items()):
                details[p+'/'+v]=r
                for k,z in r.items():sums[p][k].update(z)
        assert sum(z['n'] for r in sums.values() for z in r.values())==14038
        atomic_json(PUBLIC/'face_stay_switch_evidence_20261201.json',dict(sums=sums,units=details,seal_sha=file_sha(master),
            scope='observational yield under sealed prior policy; classifications use paid prefix before simultaneous batch; OPEN can apply to multiple distinct people in one first batch; no counterfactual action was evaluated'))
        print(json.dumps({k:{s:[z['matched'],z['n']] for s,z in d.items()} for k,d in sums.items()}))

