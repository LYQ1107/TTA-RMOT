"""Follow directly measured ordering of two physical identities while both remain in view."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from scripts.a800_face_natural_swap import OUT as EVIDENCE, FULL, PAIRS, PUBLIC, cases, read, file_sha, atomic_json, generation_guard, margin_bank,metadata
from scripts.a800_face_count_witness import subset_metadata,mask_from_seal,seal_mask,verify_predictions
from scripts.a800_face_shared_scene_report import metrics,task
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_report import official,hota

OUT=FULL.parent/'face_swap_memory_20261201'
MODES=('NATIVE','FRAME','PERSIST')


def unit(c):
    guard=generation_guard();p,v=c['pair'],c['evaluated_video'];d=OUT/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        s=read(d/'sealed.json')
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return
    model,target=PAIRS[p];md=subset_metadata(target,v);allmd=metadata(target)
    ep=[r for r in allmd['episodes'] if r['video_id']==v]
    obs=np.asarray(md['videos'][v]['observations'])
    starts=np.array([r['start'] for r in ep])
    source=margin_bank(target,model)[starts[:,None]+np.arange(len(obs))]
    native=source>0
    masks={m:native.copy() for m in MODES}
    ev=defaultdict(list)
    for r in read(EVIDENCE/p/(v+'.json'))['events']:ev[r['frame']].append(r)
    decisions=[];durations=[];active={}
    for frame in np.unique(obs[:,0]):
        ids=np.flatnonzero(obs[:,0]==frame);col={int(t):j for j,t in zip(ids,obs[ids,1])}
        for key,(when,more,less) in list(active.items()):
            if more not in col or less not in col:
                durations.append(dict(start=when,end=int(frame),reason='left',key=key))
                del active[key]
        for e in ev[int(frame)]:
            i,j=e['member'],e['challenger'];x,y=e['scores']
            if x==y:continue
            key=(e['q'],min(i,j),max(i,j))
            if key in active:
                durations.append(dict(start=active[key][0],end=int(frame),reason='remeasured',key=key))
            active[key]=(int(frame),j if y>x else i,i if y>x else j)
        ordered=sorted(active.items(),key=lambda item:(-item[1][0],item[0]))
        for m in ('FRAME','PERSIST'):
            used=set()
            for (q,_,_),(t,better,worse) in ordered:
                if m=='FRAME' and t!=frame:continue
                hi,lo=col[better],col[worse]
                if not native[q,hi] and native[q,lo] and (q,hi) not in used and (q,lo) not in used:
                    masks[m][q,hi]=True;masks[m][q,lo]=False
                    used.update([(q,hi),(q,lo)])
                    decisions.append(dict(method=m,frame=int(frame),q=q,first=t,better=better,worse=worse))
            assert np.array_equal(masks[m][:,ids].sum(1),native[:,ids].sum(1))
    for key,(when,_,_) in active.items():
        durations.append(dict(start=when,end=int(obs[:,0].max())+1,reason='video_end',key=key))
    tasks=[]
    for m in MODES:
        dest=d/m;dest.mkdir(exist_ok=True)
        seal_mask(dest,md,masks[m].ravel(),target=target,model=model,method=m,GT_open_attempts=len(guard))
        np.testing.assert_array_equal(masks[m],mask_from_seal(dest,md))
        tasks.append(dict(folder=str(dest),method=m,pair=p,video=v))
    atomic_json(d/'decisions.json',dict(rows=decisions,lifetimes=durations))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,decisions=file_sha(d/'decisions.json'),GT_open_attempts=len(guard)))


def generate():
    master=read(EVIDENCE/'before_eval.json')
    assert all(file_sha(Path(x))==h for x,h in master['units'].items())
    with ProcessPoolExecutor(10) as pool:list(pool.map(unit,cases()))
    units={};tasks=[]
    for c in cases():
        d=OUT/c['pair']/c['evaluated_video'];units[str(d)]=file_sha(d/'sealed.json');tasks.extend(read(d/'sealed.json')['tasks'])
    assert (len(tasks),len(units))==(444,148)
    atomic_json(OUT/'before_eval.json',dict(units=units,tasks=tasks,source=file_sha(EVIDENCE/'before_eval.json')))


def audit(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v=c['pair'],c['evaluated_video'];d=OUT/p/v
    assert file_sha(d/'decisions.json')==read(d/'sealed.json')['decisions']
    a=read(d/'decisions.json');truth=Truth(c['target'],v);ns=Counter();dur=[]
    cache={}
    for r in a['rows']:
        q,t=r['q'],r['frame']
        if (q,t) not in cache:cache[q,t]=truth.matches(q,t)
        g=cache[q,t]
        age='current' if t==r['first'] else 'later'
        prefix=r['method']+'_'+age
        delta=int(r['better'] in g)-int(r['worse'] in g)
        ns[prefix+'_swaps']+=1;ns[prefix+'_net']+=2*delta
    dur=[l['end']-l['start'] for l in a['lifetimes']]
    return p,v,ns,dur


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(OUT/'before_eval.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    output=evaluate_many(master['tasks'],max_workers=14);atomic_json(OUT/'official.json',output)
    by=defaultdict(Counter);spans=defaultdict(list);per={}
    with ProcessPoolExecutor(8) as pool:
        for p,v,ns,dur in pool.map(audit,cases()):by[p].update(ns);spans[p].extend(dur);per[p+'/'+v]=ns
    rows=[];results={}
    with Path('results/multidomain_generality/diagnostics.csv').open() as f:
        historical={r['combo']:float(r['HOTA_unrounded']) for r in csv.DictReader(f) if r['configuration']=='NATIVE'}
    for p in PAIRS:
        vids=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        tasks={m:[task(OUT/p/v,m) for v in vids] for m in MODES}
        met={m:metrics(ts) for m,ts in tasks.items()}
        n,f,h=[met[m]['HOTA'] for m in MODES];c=by[p];span=spans[p]
        ci=None
        if len(vids)>4:
            group,ix=np.unique([v.split('_c')[0] if p in ('C3','C4') else v for v in vids],return_inverse=True)
            count=np.eye(len(group))[np.random.RandomState(0).randint(len(group),size=(2000,len(group)))].sum(1)[:,ix]
            draws={m:hota(np.einsum('uv,vij->uij',count,np.stack([official([t]) for t in ts]))) for m,ts in tasks.items()}
            ci={m:np.quantile(draws['PERSIST']-draws[m],[.025,.975]).tolist() for m in ('NATIVE','FRAME')}
        results[p]=dict(metrics=met,reference=historical[p],evidence=c,duration_frames=span,interval=ci)
        rows.append([p,n,f,h,h-n,h-f,c['PERSIST_current_net'],c['PERSIST_later_net'],c['PERSIST_later_swaps'],len(span),float(np.median(span)) if span else 0])
    name='face_swap_memory_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,units=per,source=file_sha(OUT/'before_eval.json'),archive=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 实问的两人排序能否随身份延续',
        table(['方向','冻结原生','只改当帧','两人可见时延续','较原生','较只改当帧','当帧成员净正确','以后成员净正确','以后实际交换','测量关系数','中位存活帧数'],rows),
        '每帧每句人数精确相等，三份读出比较只可能来自排序。对照是冻结源模型原生输出；原问题沿用之前的真实问答流。这是针对直接测量身份的传播检验，原有强系统或同费蒸馏的差异不由这一比较估计。全部 148 个方向–视频先封存，然后在独立进程中执行官方 TrackEval。分方向的 DetA/AssA/IDF1、历史原生核对和可用的原视频聚类差值区间见机器表。',
        '[预注册](face_swap_memory_protocol_20261201.md) · [逐视频计数与配对区间](face_swap_memory_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',choices=['generate','evaluate'])
    if ap.parse_args().step=='generate':generate()
    else:evaluate()
