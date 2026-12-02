"""Attribute which stage found a matching candidate at the fixed paid frames."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_scene_route import (
    MODES, NAME, OUT, PAIRS, PUBLIC, bank, by_frame, live, parse_inputs, vision,
)
from scripts.a800_face_proxy_risk import truth


def unit(job):
    p,h,u=job
    path=Path(p)
    assert live.sha(path/'sealed.json')==h
    r=bank.read(path/'sealed.json')
    assert not r['GT_open_attempts'] and live.sha(path/'choices.json')==r['choices']
    old,meta,obs,base,txt,_,first=parse_inputs(u)
    d,v=old['direction'],old['video']
    t=PAIRS[d][1]
    y=truth(meta,t,v)
    frames=by_frame(obs)
    logs=bank.read(path/'choices.json')
    blocked=set()
    counts=defaultdict(Counter)
    paired=[]
    prior={}
    for q,row in enumerate(base):
        prior[q]=int(obs[row,0].min()) if row.any() else np.iinfo('int64').max
    for i,s in enumerate(u['questions']):
        f=s['frame']
        ix=frames[f]
        track=obs[ix,1]
        gold=y[:,ix]&~base[:,ix].any(1)[:,None]
        for qi,j in zip(*np.nonzero(gold),strict=True):
            tr=int(track[j])
            if (qi,tr) in blocked or f>=first.get((qi,tr),np.inf):
                gold[qi,j]=False
        row=[]
        for mode in MODES:
            a=logs[mode][i]
            assert f==a['frame']
            q,tr=a['action']['q'],a['action']['track']
            assert not base[q,ix].any()
            cc=int(np.flatnonzero(track==tr)[0])
            assert (q,tr) not in blocked and f<first.get((q,tr),np.inf)
            flags=dict(slots=1,any_query=int(gold.any()),chosen_query=int(gold[q].any()),
                       identity=int(gold[q,cc]),yes=int(a['edit']),
                       true_yes=int(gold[q,cc] and a['edit']),
                       false_yes=int(not gold[q,cc] and a['edit']))
            counts[mode,'all'].update(flags)
            if f<prior[q]:
                counts[mode,'first_episode_output'].update(flags)
            if vision.atoms(txt[q]):
                counts[mode,'color_query'].update(flags)
            row.extend((flags['chosen_query'],flags['identity']))
        paired.append(row)
        source=s['offers']['FIRST']
        blocked.add((source['q'],source['track']))
    return d,v,counts,np.asarray(paired,int).reshape(-1,len(MODES),2)


def main():
    p=OUT/'before_GT.json'
    s=bank.read(p)
    assert not s['GT_open_attempts'] and bank.read(OUT/'official.json')['seal']==live.sha(p)
    receipt=OUT/'replies_before_GT.json'
    plan=OUT/'plan.json'
    assert live.sha(receipt)==s['replies'] and live.sha(plan)==bank.read(receipt)['plan']
    jobs=[]
    for u in bank.read(plan)['units']:
        c=u['case']
        root=str(OUT/'units'/c['pair']/c['evaluated_video'])
        jobs.append((root,s['units'][root],u))
    scores=defaultdict(lambda:defaultdict(Counter))
    cluster=defaultdict(dict)
    comparisons=('QUERY','IDENTITY','FULL','GEOMETRY','SHAM','ONLINE')
    with ProcessPoolExecutor(12) as pool:
        for d,v,c,a in pool.map(unit,jobs):
            for (m,slice_),x in c.items():
                scores[d][m+'/'+slice_].update(x)
            k=live.recording(v) if PAIRS[d][1]=='SportsMOT' else v
            count=len(a)
            z=np.column_stack((a[:,0,0],a[:,0,1],*[a[:,MODES.index(n),ix]
                               for n in comparisons for ix in (0,1)])).sum(0)
            x=np.r_[count,z]
            cluster[d][k]=cluster[d].get(k,0)+x
    details,draws,points={},defaultdict(list),defaultdict(list)
    for d,g in sorted(cluster.items()):
        a=np.stack([x for k,x in sorted(g.items())])
        n=len(a)
        rates=a.sum(0)[1:]/a.sum(0)[0]
        boot=a[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1)
        estimates={}
        for i,m in enumerate(comparisons):
            for j,field in enumerate(('query','identity')):
                c=2+2*i+j
                key=m+'_vs_source_'+field
                delta=(boot[:,1+c]-boot[:,1+j])/np.maximum(1,boot[:,0])
                point=float(rates[c]-rates[j])
                estimates[key]=dict(point=point,interval=np.quantile(delta,[.025,.975]).tolist() if n>4 else None)
                draws[key].append(delta)
                points[key].append(point)
        details[d]=estimates
    macro={m:dict(point=float(np.mean(points[m])),interval=np.quantile(np.mean(z,axis=0),[.025,.975]).tolist())
           for m,z in draws.items()}
    old=bank.read(PUBLIC/'face_first_or_review_20261202_capacity.json')['scope']
    for d,z in old.items():
        for k,j in [('any_query','any_query_correctable'),('chosen_query','chosen_query_correctable'),
                    ('identity','chosen_track_correctable')]:
            assert scores[d]['SOURCE/all'][k]==z['FIRST'][j]
    bank.atomic_json(PUBLIC/(NAME+'_attribution.json'),dict(rows=scores,effects=details,macro=macro,oracle=True,
                                                                          output_sha=live.sha(p)))


if __name__=='__main__':
    main()
