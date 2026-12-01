"""Test a GT-free, multiscale road-plane signal on the fixed KITTI roster."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import re
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_epipolar import extract, flow, hits
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard,
    input_data, read, seal_mask, verify_predictions,
)
from scripts.a800_face_roster_choice import mask_from_seal, margin_bank, metadata, subset_metadata
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_measurement_tables import PUBLIC, table

OUT = PRIOR.parent/'face_road_residual_20261201'
LAGS = (2,5,10)
MODES = ('BASE','RAW','GMC_SHORT','GMC_MULTI')
TARGET = 'KITTI-V2'


def match_class(text):
    tokens=set(re.findall(r'[a-z]+',text.lower()))
    vehicle=bool(tokens & {'vehicle','vehicles','car','cars','truck','trucks','automobile','automobiles','van','vans'})
    if not vehicle or tokens & {'not','no','never','turn','turning','reversing'}:
        return 0
    static=bool(tokens & {'parked','parking','stationary','stopped','motionless'})
    moving=bool(tokens & {'moving','driving','traveling','travelling'})
    return int(moving)-int(static)


def project(h,points):
    x = np.column_stack((points,np.ones(len(points))))@h.T
    return x[:,:2]/x[:,2:]


def road(prev, cur, boxes_prev, boxes_cur):
    points=extract(prev)
    road_source=points[:,1]>=.5*prev.shape[0]
    points=points[road_source & ~hits(points,boxes_prev).any(1)]
    end, good=flow(prev,cur,points)
    good &= (end[:,1]>=.5*cur.shape[0]) & ~hits(end,boxes_cur).any(1)
    p,q=points[good],end[good]
    hold=np.arange(len(p))%4==0
    if hold.sum()<8 or (~hold).sum()<20:
        return None,'insufficient_road'
    cv2.setRNGSeed(0)
    h, inliers=cv2.findHomography(p[~hold],q[~hold],cv2.RANSAC,1.5)
    if h is None or not np.isfinite(h).all() or inliers.mean()<.55:
        return None,'fit_failure'
    err=np.linalg.norm(project(h,p[hold])-q[hold],axis=1)
    if not np.isfinite(err).all() or np.median(err)>2.5:
        return None,'held_out_error'
    return h,'valid'


def scores(old,now,h,lag):
    a=old[:,:2]+old[:,2:]/2
    b=now[:,:2]+now[:,2:]/2
    factor=np.maximum(np.linalg.norm(now[:,2:],axis=1),1.)*lag
    return np.linalg.norm(b-a,axis=1)/factor,np.linalg.norm(b-project(h,a),axis=1)/factor


def geometry(md,video,limit=None):
    bank=md['videos'][video]
    obs=np.array(bank['observations'])
    boxes=np.array([line.split(',')[2:6] for line in bank['lines']],float)*.5
    if limit is not None:
        chosen=obs[:,0]<=limit
        obs,boxes=obs[chosen],boxes[chosen]
    assert np.all(boxes[:,2:]>0)
    xy=by_frame(obs)
    H = {}
    ready = {}
    locations = {}
    records = {}
    support = Counter()
    peak = np.full((len(obs),len(LAGS),2),np.nan)
    last = -2
    prev = None
    start = perf_counter()
    for frame,i in xy.items():
        path=Path(bank['image_root'])/f'{frame:06d}.png'
        roi=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        assert roi is not None
        cur=cv2.resize(roi,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        records[str(frame)]=file_sha(path)
        if frame==last+1:
            H[frame], status=road(prev,cur,boxes[xy[last]],boxes[i])
            support[status]+=1
        else:
            H[frame]=None
        prev,last=cur,frame
        mapping={int(tr):j for j,tr in enumerate(obs[i,1])}
        locations[frame]=mapping
        age={tr:ready.get(tr,0)+1 for tr in mapping}
        if H[frame] is None:
            age={tr:1 for tr in mapping}
        ready=age
        for k,lag in enumerate(LAGS):
            if not all(H.get(f) is not None for f in range(frame-lag+1,frame+1)):
                continue
            old=xy[frame-lag]
            joined=[tr for tr in mapping if ready[tr]>lag]
            if not joined:
                continue
            base=locations[frame-lag]
            old_idx=[old[base[tr]] for tr in joined]
            cur_idx=[i[mapping[tr]] for tr in joined]
            h=np.eye(3)
            for f in range(frame-lag+1,frame+1):
                h=H[f]@h
            raw,gmc=scores(boxes[old_idx],boxes[cur_idx],h,lag)
            values=np.column_stack((raw,gmc))
            valid=np.isfinite(values).all(1)
            peak[np.array(cur_idx)[valid],k]=values[valid]
    return obs,peak,support,records,perf_counter()-start


def evidence(video):
    guard=generation_guard()
    cv2.setNumThreads(1)
    c=next(c for c in cohort('full') if c['pair']=='C2' and c['evaluated_video']==video)
    md,_,_,_,_=input_data(c)
    obs,triplet,quality,frames,sec=geometry(md,video)
    end=sorted(frames,key=int)[min(20,len(frames)-1)]
    ob2,tri2,_,_,_=geometry(md,video,limit=int(end))
    mask=obs[:,0]<=int(end)
    np.testing.assert_array_equal(obs[mask],ob2)
    np.testing.assert_allclose(triplet[mask],tri2,atol=0,rtol=0,equal_nan=True)
    width=np.isfinite(triplet).all((1,2))
    folder=OUT/'geometry'/video
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/'scores.npz'
    np.savez_compressed(f,obs=obs,trial=triplet,eligible=width)
    assert not guard
    atomic_json(folder/'sealed.json',dict(source=file_sha(f),quality=quality,frames=frames,seconds=sec,
                eligible=int(width.sum()),observations=len(obs),prefix_frame=int(end),gt=len(guard)))
    return str(folder),file_sha(folder/'sealed.json')


def predict(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    md,obs,_,_,_=input_data(c)
    source=PRIOR/'live'/d/v/'LAST'
    prior=mask_from_seal(source,md)
    donor=OUT/'geometry'/v
    assert file_sha(donor/'sealed.json')==read(OUT/'geometry_seal.json')['units'][str(donor)]
    h=read(donor/'sealed.json')
    assert not h['gt'] and file_sha(donor/'scores.npz')==h['source']
    with np.load(donor/'scores.npz') as f:
        np.testing.assert_array_equal(obs,f['obs'])
        eligible=f['eligible']
        z=f['trial']
    ids=[e['expression_id'] for e in md['episodes']]
    source_queries=Path(c['temporal_queries'])
    assert file_sha(source_queries)==c['temporal_queries_sha256']
    q=read(source_queries)['queries']
    assert [r['query_id'] for r in q]==ids
    polarity=[match_class(r['query_text']) for r in q]
    matching=np.flatnonzero(polarity)
    starts=[e['start'] for e in metadata(TARGET)['episodes'] if e['video_id']==v]
    margins=margin_bank(TARGET,PAIRS[d][0])
    cols=np.arange(len(obs))
    raw=np.array([margins[start+cols] for start in starts])
    changes=Counter()
    masks={m:prior.copy() for m in MODES[1:]}
    for ix0 in by_frame(obs).values():
        ix=ix0[eligible[ix0]]
        if len(ix)<2:
            continue
        raw_motion=np.median(z[ix,:,0],axis=1)
        gmc_short=z[ix,0,1]
        gmc_multi=np.median(z[ix,:,1],axis=1)
        number=len(ix)
        physical=np.stack([raw_motion,gmc_short,gmc_multi])
        stationary=rankdata(-physical,axis=1)
        moving=rankdata(physical,axis=1)
        tracks=obs[ix,1]
        for j in matching:
            k=int(prior[j,ix].sum())
            if not 0<k<number:
                continue
            order=np.lexsort((tracks,raw[j,ix],prior[j,ix]))
            rank=np.empty(number)
            rank[order]=np.arange(1,number+1)
            fused=rank+(stationary if polarity[j]<0 else moving)
            changes['lists']+=1
            for name,arr in zip(MODES[1:],fused,strict=True):
                inds=np.lexsort((tracks,-arr))[:k]
                proposed=np.zeros(number,bool)
                proposed[inds]=True
                changes[name]+=int((masks[name][j,ix]!=proposed).sum())
                masks[name][j,ix]=proposed
    folder=OUT/'decode'/d/v
    folder.mkdir(parents=True,exist_ok=True)
    jobs=[dict(pair=d,video=v,method='BASE',folder=str(source))]
    for name,mask in masks.items():
        assert np.array_equal(mask[:,~eligible],prior[:,~eligible])
        assert not np.any((mask!=prior)[np.asarray(polarity)==0])
        for i in by_frame(obs).values():
            np.testing.assert_array_equal(mask[:,i].sum(1),prior[:,i].sum(1))
        dest=folder/name
        seal_mask(dest,md,mask.ravel(),target=TARGET,model=PAIRS[d][0],method=name,GT_open_attempts=len(guard))
        verify_predictions(dest)
        jobs.append(dict(pair=d,video=v,method=name,folder=str(dest)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(tasks=jobs,groups=dict(zip(ids,polarity,strict=True)),
                changes=changes,gt=len(guard),source=file_sha(source/'predictions_seal.json'),
                geometry=file_sha(donor/'sealed.json'),
                predictions={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in jobs}))
    return str(folder),file_sha(folder/'sealed.json'),jobs


def contract():
    t=np.array([[1.,0.,5.],[0.,1.,0.],[0.,0.,1.]])
    prev=np.array([[10.,10.,4.,3.]])
    this=prev+[5,0,0,0]
    raw,comp=scores(prev,this,t,5)
    np.testing.assert_allclose(raw,[.2])
    np.testing.assert_allclose(comp,[0.])
    assert match_class('dark parked cars')==-1 and match_class('a moving vehicle')==1
    assert not match_class('a nonmoving car') and not match_class('a car not parked')


def run():
    contract()
    jobs=[c for c in cohort('full') if c['pair'] in ('C2','C5')]
    vids=sorted({c['evaluated_video'] for c in jobs})
    assert len(vids)==4 and len(jobs)==8
    OUT.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        geo=dict(pool.map(evidence,vids))
    atomic_json(OUT/'geometry_seal.json',dict(units=geo,gt=0))
    with ProcessPoolExecutor(8) as pool:
        out=list(pool.map(predict,jobs))
    atomic_json(OUT/'before_GT.json',dict(units={x[0]:x[1] for x in out},tasks=[r for _,_,tasks in out for r in tasks],gt=0))


def report():
    from scripts.a800_face_proxy_risk import truth

    before=OUT/'before_GT.json'
    ledger=read(before)
    after=read(OUT/'official.json')
    assert not ledger['gt'] and after['seal']==file_sha(before)
    data={}
    results=[]
    fixed_count=[]
    coverage=[]
    grouped=defaultdict(list)
    # These labels come from pre-registered words, never from GT labels.
    groups={}
    for s,sha in ledger['units'].items():
        p=Path(s)
        assert sha==file_sha(p/'sealed.json')
        rc=read(p/'sealed.json')
        for f in rc['tasks']:
            assert rc['predictions'][f['method']]==file_sha(Path(f['folder'])/'predictions_seal.json')
        grouped[p.parent.name].append(rc)
        groups[p.name]=rc['groups']
    for name,h in read(OUT/'geometry_seal.json')['units'].items():
        p=Path(name)
        assert h==file_sha(p/'sealed.json')
        rc=read(p/'sealed.json')
        coverage.append([p.name,rc['observations'],rc['eligible'],rc['quality'].get('valid',0),rc['seconds']])
    for direction,rs in sorted(grouped.items()):
        info={}
        members=defaultdict(Counter)
        for receipt in rs:
            paths={t['method']:Path(t['folder']) for t in receipt['tasks']}
            video=receipt['tasks'][0]['video']
            md=subset_metadata(TARGET,video)
            matched=truth(md,TARGET,video)
            base=mask_from_seal(paths['BASE'],md)
            polarity=np.array([groups[video][e['expression_id']] for e in md['episodes']])
            for m in MODES:
                mask=base if m=='BASE' else mask_from_seal(paths[m],md)
                for k in (-1,1):
                    correct=matched[polarity==k]
                    selected=mask[polarity==k]
                    previous=base[polarity==k]
                    members[m][k,'matched']+=int(np.count_nonzero(correct & selected))
                    members[m][k,'recovered']+=int(np.count_nonzero(correct & selected & ~previous))
                    members[m][k,'lost']+=int(np.count_nonzero(correct & previous & ~selected))
        for m in MODES:
            these=[t for r in rs for t in r['tasks'] if t['method']==m]
            overall=full_metrics(these)
            assert abs(overall['HOTA']-aggregates(these))<1e-10
            vals=defaultdict(lambda:np.zeros((2,19)))
            for t in these:
                root=Path(t['folder'])
                d=root/'results/pedestrian_detailed.csv'
                assert file_sha(d)==read(root/'official_completion.json')['detailed_sha256']
                with d.open() as handle:
                    for row in csv.DictReader(handle):
                        if row['seq']=='COMBINED':
                            continue
                        v,q=row['seq'].split('+',1)
                        group=groups[v][q]
                        metrics=np.array([[float(row[f'{s}___{a}']) for a in range(5,100,5)]
                            for s in ('AssA','HOTA_TP','HOTA_FP','HOTA_FN')])
                        a,tp,fp,fn=metrics
                        vals[group]+=np.stack([a*tp,tp+fp+fn])
            motion={str(k):float(100*np.sqrt(v[0]/np.maximum(v[1],1)).mean()) for k,v in vals.items()}
            count=sum(r['changes'].get(m,0) for r in rs)
            matched={str(k):{s:members[m][k,s] for s in ('matched','recovered','lost')} for k in (1,-1)}
            info[m]=dict(overall=overall,classes=motion,edit=count,fixed_count=matched)
            results.append([direction,m,overall['HOTA'],overall['DetA'],overall['AssA'],
                            motion.get('1','—'),motion.get('-1','—'),count])
            for k,name in (('1','运动'),('-1','静止')):
                fixed_count.append([direction,m,name,*matched[k].values()])
        data[direction]=info
    (PUBLIC/'face_road_residual_20261201.md').write_text('\n\n'.join((
        '# 近期 GMC 论文启发的四视频无标签复核',
        '在相同 KITTI 候选、原父名单及逐帧人数上，对明确车辆动静的表达比较原始速度、短距补偿与三尺度补偿。'
        '只在有完整 2/5/10 帧候选连续历史并通过背景验证的位置重排。新增教师调用与 GT 生成访问均为 0。',
        table(['方向','读出','全量 HOTA','DetA','AssA','明确运动 HOTA','明确静止 HOTA','改动候选行'],results),
        '下表沿用已封存的一对一 IoU≥0.5 匹配，以相同人数计算成员恢复和丢失。',
        table(['方向','读出','表达','真匹配','较原名单恢复','较原名单丢失'],fixed_count),
        table(['视频','候选记录','三尺度有效','有效相邻相机估计','几何提取墙秒'],coverage),
        '四个视频各自用实际画面序列验证前缀复现。完整官方 TrackEval 预测先封存。此实验保留数量，测几何信号给原名单带来的身份重排增益。'
        '没有训练小头，也未使用论文在有标注序列上搜索的融合权重。四视频结果为开发域点估计。',
        '与相同时间跨度的像面速度相比，三尺度补偿提高 C2/C5 的总体 HOTA 0.092/0.053。'
        '相对原名单则下降 0.193/0.082。C5 运动表达净增 25 行固定匹配，子集 HOTA 仍下降 1.135，'
        '全量 AssA 也下降。多换对几行不足以表明跨帧身份关联改善。'
        '这个结果不支持把等权几何重排接入主方法。论文的监督融合未在此复现。',
        '[论文复盘与事前口径](face_literature_decision_20261201.md) · [机器数据](face_road_residual_20261201.json)',
    ))+'\n')
    atomic_json(PUBLIC/'face_road_residual_20261201.json',dict(results=data,coverage=coverage,gt_generation=0,
                 teacher_new_calls=0,seal=file_sha(before),official=file_sha(OUT/'official.json')))
    print(results,flush=True)


if __name__=='__main__':
    command=sys.argv[1]
    if command=='seal':
        run()
    elif command=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    elif command=='report':
        report()
    else:
        contract()
