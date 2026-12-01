"""Post-seal oracle tracking and a conservative HOTA certificate for each editable support."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scripts.a800_face_dispute_clock import ROOT,EDGE,MODES,PAIRS,read,file_sha,atomic_json,subset_metadata,mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_delayed_oracle import oracle_evaluate,seal_mask
from scripts.a800_face_identity_edge_bound import episode,bounds,contract
from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_measurement_tables import table,PUBLIC


def inputs(job):
    k,h=job
    p,v=k.split('/')
    target=PAIRS[p][1]
    md=subset_metadata(target,v)
    reach=ROOT/'reach'/p/v
    assert file_sha(reach/'sealed.json')==h
    rec=read(reach/'sealed.json')
    assert rec['gt']==0 and file_sha(reach/'masks.npz')==rec['mask']
    parent=EDGE/'RSI'/p/v/'LEARNED'
    assert file_sha(parent/'predictions_seal.json')==rec['parent']
    base=mask_from_seal(parent,md)
    loaded=np.load(reach/'masks.npz')
    assert tuple(loaded['shape'])==base.shape
    free=np.unpackbits(loaded['packed'],axis=1,count=base.size).reshape((3,*base.shape)).astype(bool)
    np.testing.assert_array_equal(free.sum((1,2)),rec['editable'])
    return k,p,v,target,md,rec,base,free


def make(job):
    k,p,v,t,md,rec,base,free=inputs(job)
    _,truth=labels(md,t,v)
    folder=ROOT/'oracle'/p/v
    tasks=[]
    stats={}
    for mode,can in zip(MODES,free):
        d=folder/mode
        mask=np.where(can,truth,base)
        tag='ORACLE_'+mode
        seal_mask(d,md,mask.ravel(),target=t,model=PAIRS[p][0],method=tag,GT_open_attempts=len(md['episodes']),
                  status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,source_generation_GT_open_attempts=0,
                  reach_sha=job[1]))
        tasks.append(dict(pair=p,video=v,folder=str(d),method=tag))
        stats[mode]=dict(recovered=int(np.sum(can&truth&~base)),removed=int(np.sum(can&~truth&base)),
                         original_FN=int(np.sum(~base&truth)),original_FP=int(np.sum(base&~truth)))
    atomic_json(folder/'sealed.json',dict(tasks=tasks,diagnostics=stats,reach_sha=job[1],offline_oracle_uses_GT=True))
    return k,file_sha(folder/'sealed.json'),tasks


def certificate(job):
    k,p,v,t,md,rec,base,free=inputs(job)
    raw=np.asarray([list(map(float,line.split(',')[:6])) for line in md['videos'][v]['lines']])
    frames=raw[:,0].astype(int)
    _,ids=np.unique(raw[:,1],return_inverse=True)
    box=np.vstack((raw[:,2:6],np.zeros(4)))
    nf=max(max(e['frame_count'] for e in md['episodes']),int(frames.max()))+1
    pad=np.full((nf,np.bincount(frames).max()),len(frames),int)
    for f in np.unique(frames):
        ix=np.flatnonzero(frames==f)
        pad[f,:len(ix)]=ix
    total=np.zeros((5,2,19))
    numgt=0
    for q,e in enumerate(md['episodes']):
        path=gt_root(t)/'gt_template'/v/e['expression_id']/'gt.txt'
        gt=np.array([list(map(float,l.split(',')[:8])) for l in path.read_text().splitlines() if l.strip()]).reshape(-1,8)
        previous=None
        for j,can in enumerate(free):
            if previous is None or not np.array_equal(can[q],previous):
                stats,g=episode(gt,frames,ids,box,pad,base[q],can[q])
            total[1+j]+=stats[1]
            if j==0:
                numgt+=g
                total[0]+=stats[0]
                total[-1]+=stats[-1]
            previous=can[q]
    original=read(EDGE/'RSI'/p/v/'LEARNED'/'official_completion.json')
    assert numgt==int(original['metrics']['GT_Dets'])
    limits=bounds(total)
    assert limits[0]>=original['HOTA_unrounded']-1e-7 and np.min(np.diff(limits))>=-1e-7
    return k,dict(stats=total.tolist(),upper=limits,gt=numgt)


def run(scope):
    source=ROOT/'full_reach.json'
    jobs=list(read(source)['units'].items())
    if scope=='make':
        with ProcessPoolExecutor(12) as pool:
            results=list(pool.map(make,jobs))
        atomic_json(ROOT/'oracle_seal.json',dict(units={k:h for k,h,_ in results},tasks=[t for _,_,ts in results for t in ts],
                                             source=file_sha(source),offline_oracle_uses_GT=True))
    elif scope=='bound':
        contract()
        with ProcessPoolExecutor(12) as pool:
            stats=dict(pool.map(certificate,jobs))
        atomic_json(ROOT/'certificates.json',dict(units=stats,source=file_sha(source),offline_oracle_uses_GT=True))
    elif scope=='official':
        src=read(ROOT/'oracle_seal.json')
        assert src['source']==file_sha(source)
        assert all(file_sha(ROOT/'oracle'/k/'sealed.json')==h for k,h in src['units'].items())
        with ProcessPoolExecutor(16) as pool:
            results=list(pool.map(oracle_evaluate,src['tasks'],chunksize=1))
        atomic_json(ROOT/'oracle_official.json',dict(seal=file_sha(ROOT/'oracle_seal.json'),completed=results))
    else:
        report()


def report():
    cert=read(ROOT/'certificates.json')
    master=read(ROOT/'oracle_seal.json')
    assert cert['source']==master['source']==file_sha(ROOT/'full_reach.json')
    assert read(ROOT/'oracle_official.json')['seal']==file_sha(ROOT/'oracle_seal.json')
    assert len(master['tasks'])==444
    ref=read(PUBLIC/'face_stream_rectangle_20261201.json')
    rows=[]
    costs=[]
    details={}
    for p in PAIRS:
        chosen={k:u for k,u in cert['units'].items() if k.startswith(p+'/')}
        lim=bounds(sum(np.array(u['stats']) for u in chosen.values()))
        parent=ref['directions'][p]['metrics']['PARENT']['HOTA']
        single=ref['directions'][p]['metrics']['100_SINGLE']['HOTA']
        dual=ref['directions'][p]['metrics']['100_FACE']['HOTA']
        receipts=[read(ROOT/'reach'/k/'sealed.json') for k in chosen]
        c=sum((Counter(r['cost']) for r in receipts),Counter())
        costs.append([p,c['calls'],c['frames_with_slots'],c['two_slot_frames'],c['opportunity_frames'],c['two_opportunity_frames'],
                      c['pairs'],c['two_pairs'],*[int(sum(r['editable'][j] for r in receipts)) for j in range(3)],
                      *[int(sum(r['unique'][j] for r in receipts)) for j in range(3)],sum(r['rows'] for r in receipts)])
        z={}
        for j,m in enumerate(MODES):
            tasks=[t for t in master['tasks'] if t['pair']==p and t['method']=='ORACLE_'+m]
            for t in tasks:
                rc=read(Path(t['folder'])/'official_completion.json')
                assert rc['offline_oracle_uses_GT'] and rc['HOTA_unrounded']<=chosen[p+'/'+t['video']]['upper'][1+j]+1e-7
                assert rc['detailed_sha256']==file_sha(Path(t['folder'])/'results/pedestrian_detailed.csv')
            z[m]=full_metrics(tasks)
            assert z[m]['HOTA']<=lim[1+j]+1e-7
        details[p]=dict(oracle=z,limits=lim,single=single,dual=dual,parent=parent)
        rows.append([p,parent,*[z[m]['HOTA'] for m in MODES],*lim,single,dual,lim[1]-single,lim[3]-single])
    rows.append(['六方向等权',*np.mean([r[1:] for r in rows],axis=0)])
    name='face_dispute_clock_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,coverage=costs,detail=details,oracle=file_sha(ROOT/'oracle_official.json'),
             certificates=file_sha(ROOT/'certificates.json'),reach=file_sha(ROOT/'full_reach.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 双人复核在真实额度下能覆盖多少跟踪误差',
        '【ORACLE，仅诊断】148 个方向–视频，3,506 条视频–表达。以此前真实学生为底，在开放行按官方 0.5 IoU 一对一真假替换，可实现修正和松弛上界分别列出。原时钟、其它行、MOT 身份与轨迹框全部固定。',
        table(['方向','原强学生','两问首对实测','两问所有实测','一问所有实测','全固定上界','两问首对上界','两问所有上界','一问所有上界','任意成员上界','满费单框','满费双视野','两问首对上界减满费单框','一问所有上界减满费单框'],rows),
        table(['方向','原有名额','有名额帧','至少两问帧','有提名帧','两问且有提名','分歧对数','两问帧的分歧对','首对可改行','两问全部可改行','一问全部可改行','首对句–人','两问全部句–人','一问全部句–人','总候选格'],costs),
        '三个范围均允许两人各自的影响延续到首次消失，可以任意改人数。仅用一问的最大范围还允许一口气改完该帧所有分歧对。原强学生全部问答继续提供。三层权限属于对该接口有利的诊断条件。全部 444 个 Oracle 官方文件按真实 GT 模式标记。生成提名进程 GT 打开 0 次，真实新增 VLM 调用 0。不同的选题流、提名及传播机制具有不同的界。所有视频处于开发域。',
        '[预登记范围](face_dispute_clock_protocol_20261201.md) · [机器表与 SHA](face_dispute_clock_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    run(sys.argv[1])
