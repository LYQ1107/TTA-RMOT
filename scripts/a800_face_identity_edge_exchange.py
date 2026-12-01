"""Factorial replay of two already paid teacher streams; no new teacher or GT during generation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import numpy as np
import torch

from scripts.a800_face_identity_edge import (OUT, INPUT, OrderedPair, Reader, PAIRS, sample, stream, subset_metadata,
    seal_mask, verify_predictions, read, atomic_json, file_sha, generation_guard)
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC,metrics,task
from scripts.a800_face_measurement_tables import table

DEST=OUT/'exchange'
MODES=('PARENT','IDENTITIES','QUERIES','ALL','ALL_STABLE')


def exchanged(old,new,query):
    key=lambda r:(query[r['query_id']],r['track_id'])
    original={key(r):r for r in old}
    replacement={key(r):r for r in new}
    common=original.keys()&replacement.keys()
    for k in common:
        assert original[k]['key']==replacement[k]['key'] and original[k]['probability']==replacement[k]['probability']
    old_only=sorted(original.keys()-common)
    new_only=sorted(replacement.keys()-common)
    pairs={}
    for q in sorted({k[0] for k in old_only+new_only}):
        a=[k for k in old_only if k[0]==q]
        b=[k for k in new_only if k[0]==q]
        pairs.update({x:(y,'IDENTITIES') for x,y in zip(a,b)})
    left=sorted(set(old_only)-pairs.keys())
    right=sorted(set(new_only)-{v for v,g in pairs.values()})
    assert len(left)==len(right)
    for x,y in zip(left,right):
        assert x[0]!=y[0]
        pairs[x]=(y,'QUERIES')
    result={'PARENT':old,'ALL':new}
    for mode in ('IDENTITIES','QUERIES','ALL_STABLE'):
        rows=[]
        for r in old:
            k=key(r)
            if k in pairs and (mode=='ALL_STABLE' or pairs[k][1]==mode):
                rows.append(replacement[pairs[k][0]])
            else:
                rows.append(r)
        assert len(set(map(key,rows)))==len(old)
        result[mode]=rows
    assert set(map(key,result['ALL_STABLE']))==set(map(key,new))
    return result


class GivenQuestions(OrderedPair):
    def __init__(self,*args,reader,schedule,query):
        super().__init__(*args,reader=reader,batches=None,paired=False)
        self.schedule=schedule
        self.query=query

    def choose(self,frame,tracks,*args):
        q,k=super().choose(frame,tracks,*args)
        rows=self.schedule[frame]
        lookup={tr:j for j,tr in enumerate(tracks)}
        qq=np.array([self.query[r['query_id']] for r in rows],int)
        kk=np.array([lookup[r['track_id']] for r in rows],int)
        assert len(q)==len(qq)
        changes=set(np.flatnonzero((q!=qq)|(k!=kk)))
        if changes:
            self.tested=[x for x in self.tested if not changes.intersection(x[1:3])]
            paid=set(zip(qq,kk))
            self.selected_pairs=[x for x in self.selected_pairs if (x[0],x[1]) in paid and (x[0],x[2]) in paid]
            self.pending=[]
            for i,j in zip(qq,kk):
                tr=int(tracks[j])
                prev=self.parents.prev.get(tr)
                self.pending.append(dict(frame=int(frame),q=int(i),track=tr,proposed=bool(prev[i]) if prev is not None else False,
                                         fresh=(i,tr) not in self.parents.checked,parent_mean=float(self.parents.num[i]/self.parents.den[i])))
        return qq,kk


def one(job):
    c,mode=job
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    md=subset_metadata(c['target'],v)
    query={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    original=OUT/'PARENT'/p/v
    ref=read(original/'sealed.json')
    src=Path(ref.get('reference',original))
    new=OUT/'RSI'/p/v
    streams=[]
    for path in (src,new):
        s=read(path/'sealed.json')
        assert s['files']['actions.json']==file_sha(path/'actions.json') and not s['GT_open_attempts']
        rows=read(path/'actions.json')
        assert all(max(r['causal_frames'])<=r['frame_id'] for r in rows)
        streams.append({f:list(group) for f,group in groupby(rows,key=lambda r:r['frame_id'])})
    old,active=streams
    assert list(old)==list(active)
    schedule={f:exchanged(rows,active[f],query)[mode] for f,rows in old.items()}
    archive=DEST/p/v/mode
    archive.mkdir(parents=True,exist_ok=True)
    reads={}
    build=lambda *args:GivenQuestions(*args,reader=Reader(c),schedule=schedule,query=query)
    _,paid,stats=stream(c,None,archive,journal=[r for rows in schedule.values() for r in rows],
                        ranker_class=build,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
    assert not paid and not guard and stats['actual_calls']==ref['calls']
    mask=reads['VISUAL']>0
    if mode in ('PARENT','ALL','ALL_STABLE'):
        d=Path(task(original,'BASE')['folder']) if mode=='PARENT' else new/'BASE'
        delta=int(np.sum(mask!=mask_from_seal(d,md)))
        if mode!='ALL_STABLE':
            assert delta==0,(p,v,mode,delta)
    else:
        delta=None
    folder=archive/'VISUAL'
    folder.mkdir(exist_ok=True)
    seal_mask(folder,md,mask.ravel(),target=c['target'],model=PAIRS[p][0],method=mode,GT_open_attempts=len(guard))
    verify_predictions(folder)
    t=dict(pair=p,video=v,method=mode,folder=str(folder))
    atomic_json(archive/'sealed.json',dict(tasks=[t],delta=delta,calls=ref['calls'],sources=[file_sha(a/'actions.json') for a in (src,new)],
                                         GT_open_attempts=len(guard)))
    return str(archive),file_sha(archive/'sealed.json'),t


def main(mode):
    if mode=='generate':
        jobs=[(c,m) for c in sample() for m in MODES]
        with ProcessPoolExecutor(16) as pool:
            rows=list(pool.map(one,jobs))
        atomic_json(DEST/'before_eval.json',dict(units={d:h for d,h,t in rows},tasks=[t for d,h,t in rows]))
        return
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(DEST/'before_eval.json')
    assert len(master['units'])==60 and all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    official=evaluate_many(master['tasks'],max_workers=12)
    rows=[]
    detail={}
    for p in PAIRS:
        tasks=[t for t in master['tasks'] if t['pair']==p]
        r={m:metrics([t for t in tasks if t['method']==m]) for m in MODES}
        a,i,q,b,stable=[r[m]['HOTA'] for m in MODES]
        id_effect=((i-a)+(stable-q))/2
        query_effect=((q-a)+(stable-i))/2
        assert abs(stable-a-id_effect-query_effect)<1e-10
        ordering=sum(read(d/'sealed.json')['delta'] for d in map(Path,master['units']) if d.parts[-3]==p and d.name=='ALL_STABLE')
        rows.append([p,a,i,q,b,stable,id_effect,query_effect,stable-i-q+a,b-stable,ordering])
        detail[p]=r
    avg=np.mean([r[1:-1] for r in rows],axis=0).tolist()
    name='face_identity_edge_exchange_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=detail,rows=rows,means=avg,official=official,archive=str(DEST),seal=file_sha(DEST/'before_eval.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同一份预算内，换人还是换句改变了跟踪',
        table(['方向','原流','仅同句换人','仅换句连同其人','新流原序','新流按原槽位','同句换人平均边际','换句连同其人平均边际','交互','批内顺序差','校验顺序改变行'],rows+[['六向均值',*avg,'—']]),
        '两因素效应在原槽位顺序下计算，恰好加总至新旧端点差。另以新流原始顺序核对端点 HOTA 和逐行输出。全部分支均按真实已购软答逐帧更新强学生。该条件回放需要两条封存的父策略日志；单条混合流独立部署时不能免费获得这些动作。',
        '[预注册](face_identity_edge_exchange_protocol_20261201.md) · [逐方向指标与 SHA](face_identity_edge_exchange_20261201.json)'])+'\n')
    print(avg,flush=True)


if __name__=='__main__':
    main(sys.argv[1])
