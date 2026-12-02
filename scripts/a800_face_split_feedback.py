"""Recombine two rank posteriors using causal, cross-role paid validation."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from flex_uda.presence.predictions import seal_mask, verify_predictions
from scripts import a800_face_split_fixation as study

ref=study.ref
NAME='face_split_feedback_20261202'
OUT=study.OUT.parent/NAME
OLD=('ROUTED_ALL','SPLIT')
NEW=('HALF','FEEDBACK')


def ranks(obs, anchor, all_, answers):
    group=defaultdict(list)
    for i,(f,t) in enumerate(obs):
        group[int(f)].append(i)
    previous={}
    numerator=.5
    denominator=1.
    output=np.zeros_like(all_,dtype=np.float32)
    info=np.zeros(6)
    for f,ix in sorted(group.items()):
        before=numerator/denominator
        for q,track,p in answers.get(f,()):
            last=previous.get(track)
            if last is None or obs[last,0]!=f-1:
                continue
            a,b=anchor[q,last],all_[q,last]
            diff=float(a-b)
            w=float(np.clip(before,0,1))
            info += [(a-p)**2,(b-p)**2,((a+b)*.5-p)**2,(b+w*diff-p)**2,1,abs(diff)]
            numerator += diff*(float(p)-b)
            denominator += diff**2
        w=float(np.clip(numerator/denominator,0,1))
        output[:,ix]=all_[:,ix]+w*(anchor[:,ix]-all_[:,ix])
        previous={int(obs[j,1]):j for j in ix}
    return output, info, w


def contract():
    track=np.array([[1,1],[1,2],[2,1],[2,2],[4,1]])
    a=np.array([[.9,.1,.8,.2,.5]])
    b=1-a
    event={2:[(0,1,1.)],4:[(0,1,0.)]}
    x,stat,_=ranks(track,a,b,event)
    y,other,_=ranks(track[:4],a[:,:4],b[:,:4],event)
    np.testing.assert_allclose(x[:,:4],y)
    np.testing.assert_allclose(stat,other)
    assert stat[4]==1 and x[0,2]>.5 and np.isclose(x[0,0],.5)
    print('PASS separate validation, strictly earlier ranks, disjoint track gap and exact prefixes',flush=True)


def unit(job):
    guard=ref.generation_guard()
    name,h=job
    folder=Path(name)
    f=folder/'sealed.json'
    assert ref.file_sha(f)==h
    item=ref.read(f)
    assert not item['GT_open_attempts']
    for n,v in item['files'].items():
        assert ref.file_sha(folder/n)==v
    d,v=folder.parts[-2:]
    model,t=ref.PAIRS[d]
    md=ref.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    qs={p['expression_id']:i for i,p in enumerate(md['episodes'])}
    roles={x['frame']:x['role'] for x in ref.read(folder/'acquisition.json')}
    journal=defaultdict(list)
    for a in ref.read(folder/'actions.json'):
        f=a['frame_id']
        assert max(a['causal_frames'])<=f
        if roles[f]=='count':
            journal[f].append((qs[a['query_id']],a['track_id'],float(a['probability'])))
    with np.load(folder/'readouts.npz') as x:
        anchor=x['anchor']
        raw=x['all']
    b=expit(raw)
    order,cost,w=ranks(obs,anchor,b,journal)
    cutoff=(obs[:,0].min()+obs[:,0].max())//2
    keep=obs[:,0]<=cutoff
    short,_,_=ranks(obs[keep],anchor[:,keep],b[:,keep],journal)
    np.testing.assert_array_equal(short,order[:,keep])
    dest=OUT/'units'/d/v
    dest.mkdir(exist_ok=True,parents=True)
    tasks=[r for r in item['tasks'] if r['method'] in OLD]
    for m,score in [('HALF',(anchor+b)*.5),('FEEDBACK',order)]:
        mask=study.parent.project_framewise(score,raw>0,obs)
        loc=dest/m
        seal_mask(loc,md,mask.ravel(),target=t,model=model,method=m,GT_open_attempts=len(guard))
        verify_predictions(loc)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(loc)))
    assert not guard
    rec=dest/'sealed.json'
    ref.atomic_json(rec,dict(GT_open_attempts=0,tasks=tasks,examples=cost.tolist(),weight=w,parent=h))
    return str(dest),ref.file_sha(rec)


def generate():
    guard=ref.generation_guard()
    p=study.OUT/'pilot'/'before_GT.json'
    prior=ref.read(p)
    assert not prior['GT_open_attempts'] and len(prior['units'])==24
    with ProcessPoolExecutor(max_workers=8) as pool:
        d=dict(pool.map(unit,prior['units'].items()))
    tasks=[t for root in d for t in ref.read(Path(root)/'sealed.json')['tasks'] if t['method'] in NEW]
    assert not guard and len(d)==24 and len(tasks)==48
    ref.atomic_json(OUT/'before_GT.json',dict(units=d,tasks=tasks,GT_open_attempts=0,parent=ref.file_sha(p)))


def evaluate():
    f=OUT/'before_GT.json'
    seal=ref.read(f)
    assert not seal['GT_open_attempts']
    old=study.OUT/'pilot'/'before_GT.json'
    assert ref.file_sha(old)==seal['parent']
    study.parent.official_part(old,old.with_name('official.json'))
    study.parent.official_part(f,OUT/'official.json')
    rows=defaultdict(list)
    for path,h in seal['units'].items():
        file=Path(path)/'sealed.json'
        assert ref.file_sha(file)==h
        row=ref.read(file)
        rows[row['tasks'][0]['pair']].append(row)
    report,boot={},defaultdict(list)
    for d,units in sorted(rows.items()):
        metrics,groups={},{}
        for m in (*OLD,*NEW):
            tasks=[t for u in units for t in u['tasks'] if t['method']==m]
            r,v,err=study.parent.result(tasks)
            metrics[m]=dict(r,error=err)
            k=defaultdict(lambda:np.zeros((2,19)))
            for video,x in v.items():
                k[video.rsplit('_c',1)[0] if d in ('C3','C4') else video]+=x
            groups[m]=k
        absolute=sorted(groups['SPLIT'])
        draw=np.random.RandomState(0).randint(len(absolute),size=(2000,len(absolute)))
        score={}
        for m,k in groups.items():
            num,den=np.stack([k[v] for v in absolute])[draw].sum(1).transpose(1,0,2)
            score[m]=100*np.sqrt(num/np.maximum(den,1)).mean(1)
        effects={}
        for m,b in [('FEEDBACK','HALF'),('FEEDBACK','SPLIT'),('FEEDBACK','ROUTED_ALL')]:
            k=m+'-'+b
            x=score[m]-score[b]
            boot[k].append(x)
            effects[k]=dict(delta=metrics[m]['HOTA']-metrics[b]['HOTA'],
                            ci=None if d in ('C2','C5') else np.quantile(x,[.025,.975]).tolist())
        report[d]=dict(metrics=metrics,effects=effects,
            examples=np.stack([u['examples'] for u in units]).sum(0).tolist(),
            weights=[u['weight'] for u in units])
        print(d,{m:round(r['HOTA'],5) for m,r in metrics.items()},flush=True)
    macro={k:dict(delta=float(np.mean([r['effects'][k]['delta'] for r in report.values()])),
                   ci=np.quantile(np.mean(x,axis=0),[.025,.975]).tolist()) for k,x in boot.items()}
    ref.atomic_json(ref.PUBLIC/(NAME+'.json'),dict(results=report,macro=macro,seal=ref.file_sha(f)))
    print(macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','generate','evaluate'))
    n=p.parse_args()
    globals()[n.stage]()
