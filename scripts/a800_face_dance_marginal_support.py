"""Audit held foveal signals for decision-relevant membership outside the current roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_paid_witness as parent
from scripts.a800_face_measurement_tables import table

NAME='face_dance_marginal_support_20261203'
OUT=parent.OUT.with_name(NAME)
gaze,read,sha,write=parent.gaze,parent.read,parent.sha,parent.write
RULES=tuple((f'{a}_{cut}',k,a=='OUT') for k,cut in ((.70,'70'),(.50,'50')) for a in ('ALL','OUT'))


def routes(obs,base,queries,events):
    factored=np.array([parent.dual.parts.description(q) is not None for q in queries])
    state,direct,previous={}, {}, {}
    chosen={tag:set() for tag,_,_ in RULES}
    counts={tag:Counter() for tag,_,_ in RULES}
    trace={tag:[] for tag,_,_ in RULES}
    last=None
    for frame,ix in gaze.by_frame(obs).items():
        ids=obs[ix,1]
        resident=set(ids)&previous.keys() if last==frame-1 else set()
        state={k:x for k,x in state.items() if k in resident}
        direct={k:x for k,x in direct.items() if k[1] in resident}
        for tag in chosen:
            chosen[tag]={a for a in chosen[tag] if a[1] in resident}
        known=np.zeros((len(queries),len(ids)),dtype=bool)
        for i,tr in enumerate(ids):
            if tr in resident:
                known[:,i]=base[:,previous[tr]]
        asks=events.get(frame)
        if asks:
            local={k:j for j,k in enumerate(ids)}
            q=np.array([a for a,_,_,_ in asks])
            k=np.array([local[t] for _,t,_,_ in asks])
            for tag,threshold,missing in RULES:
                pool=parent.shortlist(q,k,ids,factored,direct,state,threshold)
                keep={(a,int(ids[j])):(slot,a,j) for slot,a,j in reversed(pool) if (a,ids[j]) not in chosen[tag]
                      and (not missing or not known[a,j])}
                counts[tag].update(candidate_slots=len(keep))
                if keep:
                    _,slot,a,tr,j=min((-state[tr][a],slot,a,int(tr),j) for (a,tr),(slot,_,j) in keep.items())
                    chosen[tag].add((a,tr))
                    trace[tag].append(dict(frame=frame,row=int(ix[j]),track=tr,query=a,slot=slot,
                                           previous_emitted=bool(known[a,j]),witness=float(state[tr][a])))
            for q,tr,p,side in asks:
                direct[q,tr]=(frame,p)
                if side is not None:
                    state[tr]=side
        previous=dict(zip(ids,ix,strict=True))
        last=frame
    return trace,{k:dict(v) for k,v in counts.items()}


def one(item):
    guard=gaze.generation_guard()
    d,v,ref,h=item
    p=Path(ref)
    assert sha(p)==h
    data=read(p)
    assert not data['GT_open_attempts']
    assert all(sha(p.parent/k)==fd for k,fd in data['files'].items())
    task=next(r for r in data['tasks'] if r['method']=='RSI_ANY')
    assert (task['pair'],task['video'])==(d,v)
    md=gaze.subset_metadata('Dance',v)
    x=gaze.mask_from_seal(Path(task['folder']),md)
    obs=np.asarray(md['videos'][v]['observations'])
    ids={a['expression_id']:j for j,a in enumerate(md['episodes'])}
    queries=[a['query_text'] for a in md['episodes']]
    book,tape=[read(p.parent/k) for k in ('dual_actions.json','dual_batches.json')]
    e=parent.dual.evidence(book,tape,ids)
    trace,counts=routes(obs,x,queries,e)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    first=obs[:,0]<=cut
    short,_=routes(obs[first],x[:,first],queries,{f:val for f,val in e.items() if f<=cut})
    for tag in trace:
        assert short[tag]==[r for r in trace[tag] if r['frame']<=cut]
    file=OUT/d/(v+'.json')
    assert not guard
    write(file,dict(trace=trace,counts=counts,input=ref,sha=h,GT_open_attempts=0))
    return str(file),sha(file)


def generate():
    guard=gaze.generation_guard()
    p=parent.curve.OUT/'before_GT.json'
    record=read(p)
    assert not record['GT_open_attempts']
    args=[]
    for f,h in record['units'].items():
        x=Path(f)
        if x.name=='dual_sealed.json' and x.relative_to(parent.curve.OUT).parts[0]=='F15':
            _,d,v,_=x.relative_to(parent.curve.OUT).parts
            args.append((d,v,f,h))
    assert len(args)==50
    began=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        cert=dict(pool.map(one,args))
    assert not guard
    write(OUT/'before_GT.json',dict(units=cert,input=sha(p),wall=perf_counter()-began,GT_open_attempts=0))
    print('SEALED',len(cert),flush=True)


def audit(item):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    file,seal=item
    p=Path(file)
    sample=read(p)
    assert sha(p)==seal and not sample['GT_open_attempts']
    assert sha(Path(sample['input']))==sample['sha']
    md=gaze.subset_metadata('Dance',p.stem)
    _,_,truth=label_presence(md,p.stem)
    r={}
    for tag,rows in sample['trace'].items():
        c=Counter(sample['counts'][tag])
        for x in rows:
            q,i=x['query'],x['row']
            c.update(selected=1,matched=int(truth[q,i]),new=1-int(x['previous_emitted']),
                     new_matched=int(truth[q,i] and not x['previous_emitted']))
        r[tag]=dict(c)
    return p.parent.name,p.stem,r


def evaluate():
    p=OUT/'before_GT.json'
    seal=read(p)
    assert not seal['GT_open_attempts'] and len(seal['units'])==50
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(audit,seal['units'].items()))
    directions={}
    for d in parent.dual.parent.DIRECTIONS:
        totals={tag:Counter() for tag,_,_ in RULES}
        videos=[r for dd,v,r in rows if dd==d]
        assert len(videos)==25
        for r in videos:
            for a,x in r.items():
                totals[a].update(x)
        directions[d]=totals
    f=parent.dual.parts.PUBLIC/NAME
    write(f.with_suffix('.json'),dict(summary=directions,by_video={f'{d}/{v}':r for d,v,r in rows},
                                    source=sha(p),generation_seconds=seal['wall'],GT_offline=True))
    fields=('candidate_slots','selected','matched','new','new_matched')
    f.with_suffix('.md').write_text('\n\n'.join([
        '# 历史同轨旁证能否覆盖未在名单的候选',
        '两向各 25 个完整 DEV 视频。仅扫描封存的 F15 真实付费时刻。'
        '资格考察连续可见的当前未问地址。名单外臂额外要求前帧未入选。',
        table(['方向','办法','候选槽位','选址','真匹配','前帧名单外','其中真匹配'],
              [[d,a,*[x.get(k,0) for k in fields]] for d,r in directions.items() for a,x in r.items()]),
        '地址及输入指纹先封存，之后独立匹配，未产生预测、GPU 或新教师调用。'
        '每个策略的名单覆盖数是关于候选来源的诊断。',
        '[原登记](face_dance_marginal_support_20261203_PROTOCOL.md)'
    ])+'\n')
    print(directions,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=('generate','evaluate'))
    globals()[ap.parse_args().phase]()
