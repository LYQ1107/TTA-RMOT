"""Find the exact membership-error optimum for fixed paid frames, using sealed GT."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from scripts.a800_face_track_allocation import OUT as TRACK, PAIRS, STRICT, task, cohort, input_data, read, file_sha, atomic_json, seal_mask
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_delayed_oracle import oracle_evaluate
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_raw_comparisons import full_metrics

OUT=TRACK.parent/'face_fixed_clock_matching_20261201'
METHOD='FIXED_CLOCK_ORACLE'


def matching(edges,ncolumns):
    nrows=len(edges)
    offsets=[0]
    columns=[];weights=[]
    for j,(col,weight) in enumerate(edges):
        columns.extend([*col,ncolumns+j]);weights.extend([*(weight+1),1])
        offsets.append(len(columns))
    mat=csr_matrix((weights,columns,offsets),shape=(nrows,ncolumns+nrows),dtype=np.float64)
    i,j=min_weight_full_bipartite_matching(mat,maximize=True)
    assert len(i)==nrows
    return [(int(r),int(c)) for r,c in zip(i,j,strict=True) if c<ncolumns]


def contract():
    rng=np.random.RandomState(0)
    for _ in range(30):
        gains=rng.randint(0,5,(4,5));n,m=gains.shape
        edges=[(np.flatnonzero(g),g[g>0]) for g in gains]
        best=sum(gains[r,c] for r,c in matching(edges,m))
        brute=max(sum(gains[r,c] for r,c in enumerate(row) if c<m)
                 for row in product(range(m+1),repeat=n) if len({c for c in row if c<m})==sum(c<m for c in row))
        assert best==brute


def unit(c):
    start=time.perf_counter();d,t,v=c['pair'],c['target'],c['evaluated_video']
    md,obs,base,paid,cols=input_data(c);nq,nobs=base.shape
    o=TRACK/'oracle'/d/v;old=read(o/'sealed.json')
    assert read(TRACK/'oracle_seal.json')['units'][str(o)]==file_sha(o/'sealed.json')
    y=truth(md,t,v)
    gains=np.empty((nq,nobs),np.int32);bits=np.empty((nq,nobs),bool)
    track_idx=np.empty(nobs,int);tracks=sorted(cols);nt=len(tracks)
    for k,tr in enumerate(tracks):
        idx=cols[tr];track_idx[idx]=k
        error=(base[:,idx]!=y[:,idx]).astype(np.int32)
        benefit=np.stack((error-y[:,idx],error-(~y[:,idx])))
        count=np.cumsum(benefit[:,:,::-1],axis=2,dtype=np.int32)[:,:,::-1]
        gains[:,idx]=count.max(0);bits[:,idx]=count[1]>count[0]
    slots=sorted(f for p in paid.values() for f,_ in p)
    entries={}
    for f in set(slots):
        visible=np.flatnonzero(obs[:,0]==f)
        q,j=np.nonzero(gains[:,visible]>0)
        ix=visible[j]
        entries[f]=(q*nt+track_idx[ix],gains[q,ix])
    ans=matching([entries[f] for f in slots],nq*nt)
    output=base.copy();changes=[]
    for sl,key in ans:
        f=slots[sl];q,k=divmod(key,nt);tr=tracks[k];idx=cols[tr]
        pos=np.searchsorted(obs[idx,0],f);j=idx[pos]
        assert obs[j,0]==f
        output[q,idx[pos:]]=bits[q,j]
        changes.append(dict(frame=f,query=md['episodes'][q]['expression_id'],track=tr,bit=bool(bits[q,j]),gain=int(gains[q,j])))
    gain=sum(row['gain'] for row in changes)
    assert old['stats']['PAID']['reduction']<=gain<=old['stats']['ANY_TIME']['reduction']
    assert int((base!=y).sum()-(output!=y).sum())==gain
    path=OUT/d/v
    seal_mask(path,md,output.ravel(),target=t,model=PAIRS[d][0],method=METHOD,status='SEALED_ORACLE_AFTER_GT',
              GT_open_attempts=len(md['episodes']),extra=dict(offline_oracle_uses_GT=True,truth_source='sealed per-query candidate GT matches'))
    atomic_json(path/'assignment.json',changes)
    atomic_json(path/'sealed.json',dict(source=file_sha(o/'sealed.json'),paid=len(slots),matched=len(ans),gain=gain,
        edited=int((base!=output).sum()),rows=int(base.size),assignment=file_sha(path/'assignment.json'),seconds=time.perf_counter()-start,
        mask=file_sha(path/'predictions_seal.json')))
    return str(path),file_sha(path/'sealed.json'),dict(pair=d,video=v,method=METHOD,folder=str(path))


def generate():
    contract()
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(12) as pool:rows=list(pool.map(unit,cohort('full')))
    assert len(rows)==148
    atomic_json(OUT/'sealed.json',dict(units={d:h for d,h,_ in rows},tasks=[t for _,_,t in rows]))


def evaluate():
    manifest=read(OUT/'sealed.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in manifest['units'].items())
    with ProcessPoolExecutor(12) as pool:done=list(pool.map(oracle_evaluate,manifest['tasks']))
    atomic_json(OUT/'official.json',dict(verified={d:file_sha(Path(d)/'official_completion.json') for d in done},
             source=file_sha(OUT/'sealed.json')))


def report():
    receipt=read(OUT/'official.json');manifest=read(OUT/'sealed.json')
    assert receipt['source']==file_sha(OUT/'sealed.json')
    previous=read(PUBLIC/'face_track_allocation_20261201.json')['directions'];bydir={}
    rows=[];counters=[]
    for p in PAIRS:
        prior=previous[p];items=[t for t in manifest['tasks'] if t['pair']==p]
        cost=Counter()
        for t in items:
            d=Path(t['folder']);assert receipt['verified'][str(d)]==file_sha(d/'official_completion.json')
            assert file_sha(d/'sealed.json')==manifest['units'][str(d)]
            s=read(d/'sealed.json')
            assert s['mask']==file_sha(d/'predictions_seal.json') and s['assignment']==file_sha(d/'assignment.json')
            cost.update({k:s[k] for k in ('seconds','paid','matched','gain','edited','rows')})
        m=full_metrics(items)
        assert abs(m['HOTA']-aggregates(items))<1e-7
        paid,fixed,free=[prior['metrics']['PAID']['HOTA'],m['HOTA'],prior['metrics']['ANY_TIME']['HOTA']]
        rows.append([p,paid,fixed,free,fixed-paid,free-fixed,fixed-prior['full']])
        counters.append([p,cost['paid'],cost['matched'],prior['counts']['PAID_changes'],cost['gain'],
                         prior['counts']['ANY_TIME_changes'],cost['edited']/cost['rows'],cost['seconds']])
        bydir[p]=dict(metrics=m,cost=dict(cost),original=prior['metrics']['PAID'],free=prior['metrics']['ANY_TIME'])
    rows.append(['六向等权',*np.mean([x[1:] for x in rows],axis=0).tolist()])
    name='face_fixed_clock_matching_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=bydir,rows=rows,official=file_sha(OUT/'official.json'),uses_GT=True))
    last=rows[-1]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 原付费时刻约束下重新选择可核查身份',
        f'【GT，仅诊断】固定逐帧付费时钟的精确成员误差优化构造达到 {last[2]:.3f} HOTA，比实问位置的构造高 {last[4]:.3f}，与原自由重排构造相差 {last[5]:.3f}。全部 148 个方向–视频受同一限制，没有新增教师调用。',
        table(['方向','原实问位置','固定时钟重选','自由重排','固定钟减原','自由减固定钟','固定钟减满费单框'],rows),
        table(['方向','原付费槽','用于修改','原位置减错','固定时钟减错','自由重排减错','修改行占比','匹配及封存工作秒'],counters),
        '匹配的数学最优性针对固定候选的一对一成员错误。HOTA 与其它跟踪分数根据匹配所得名单调用官方 TrackEval 得出。任何按该真值选择的名单都属于诊断。所有预测、匹配地址、收据均封存并核对 SHA。各域数据均为开发集。[事前登记](face_fixed_clock_matching_protocol_20261201.md) · [机器表](face_fixed_clock_matching_20261201.json)'])+'\n')


if __name__=='__main__':
    globals()[sys.argv[1]]()
