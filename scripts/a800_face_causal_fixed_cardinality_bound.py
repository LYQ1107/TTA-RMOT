"""Compute a post-seal HOTA upper bound under the deployed cardinality vectors."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_causal_pareto_counts as counts
from scripts import a800_face_causal_pareto_kd as kd
from scripts.a800_face_causal_association_bound import ALPHA
from scripts.a800_face_measurement_tables import table

gaze, read, write, sha = counts.gaze, counts.read, counts.write, counts.sha
NAME = 'face_causal_fixed_cardinality_bound_20261202'
REFINED = 'face_causal_fixed_cardinality_nonempty_20261202'
OUT = kd.OUT.with_name(NAME)
METHODS = ('P', *counts.OPPONENTS)


def frame_mass(frames, row_weights, counts_by_frame, ignored):
    order = np.lexsort((-row_weights, frames))
    frame = frames[order]
    rank = np.arange(len(order)) - np.searchsorted(frame, frame)
    eligible = rank[None, :] < counts_by_frame[:, frame]
    numerator = eligible @ row_weights[order]
    reachable = np.bincount(frames[row_weights > 0], minlength=counts_by_frame.shape[1])
    fp_lower = np.maximum(0, counts_by_frame - reachable - ignored).sum(axis=1)
    return numerator, fp_lower


def episode(gt, ignored, boxes, tracks, pad, k, restrict=False):
    frames = gt[:, 0].astype(int)
    candidates = pad[frames]
    xy = gt[:, None, 2:4]
    extent = gt[:, None, 4:6]
    proposals = boxes[candidates]
    lo = np.maximum(xy, proposals[..., :2])
    hi = np.minimum(xy + extent, proposals[..., :2] + proposals[..., 2:])
    overlap = np.maximum(0, hi - lo).prod(axis=2)
    union = extent.prod(axis=2) + proposals[..., 2:].prod(axis=2) - overlap
    iou = overlap / np.maximum(union, np.finfo(float).tiny)
    r, c = np.nonzero(iou >= ALPHA[0] - 1e-9)
    _, gt_id = np.unique(gt[:, 1], return_inverse=True)
    counts_gt = np.bincount(gt_id)
    pair = gt_id[r] * (tracks.max()+1) + tracks[candidates[r,c]]
    ov = iou[r,c]
    result = np.zeros((2, len(k), len(ALPHA)))
    for j,alpha in enumerate(ALPHA):
        eligible = ov >= alpha - 1e-9
        row = r[eligible]
        _, labels, sizes = np.unique(pair[eligible], return_inverse=True, return_counts=True)
        if restrict:
            for m, budget in enumerate(k):
                exposed = budget[frames[row]] > 0
                capacity = np.bincount(labels[exposed],minlength=len(sizes))
                best = np.zeros(len(frames),dtype=float)
                np.maximum.at(best,row,capacity[labels]/counts_gt[gt_id[row]])
                numerator,fp = frame_mass(frames,best,budget[None,:],ignored)
                result[:,m,j] = numerator[0],fp[0]
        else:
            best = np.zeros(len(frames), dtype=float)
            np.maximum.at(best,row,sizes[labels]/counts_gt[gt_id[row]])
            result[:,:,j] = frame_mass(frames,best,k,ignored)
    return result


def contract():
    rng = np.random.RandomState(0)
    frames = np.repeat(np.arange(2), 2)
    gt_ids = np.tile(np.arange(2), 2)
    for _ in range(35):
        feasible = rng.rand(4,3) > .55
        k = rng.randint(0,4,size=2)
        freq = np.zeros((2,3),int)
        np.add.at(freq,gt_ids,feasible.astype(int))
        weights = (freq[gt_ids] * feasible).max(axis=1) / 2
        mass,fp = frame_mass(frames,weights,k[None,:],np.zeros(2,int))
        np.add.at(freq,gt_ids,-(feasible & (k[frames,None]==0)).astype(int))
        visible_weights = (freq[gt_ids]*feasible).max(axis=1)/2
        visible_mass,visible_fp = frame_mass(frames,visible_weights,k[None,:],np.zeros(2,int))
        assert visible_mass[0] <= mass[0] and visible_fp[0] <= fp[0]
        for s0,s1 in product(*(tuple(combinations(range(3),n)) for n in k)):
            options = [(-1,*[v for v in (s0,s1)[f] if feasible[r,v]]) for r,f in enumerate(frames)]
            for assignment in product(*options):
                v = np.array(assignment)
                used = v>=0
                if len(np.unique(frames[used]*3+v[used])) != used.sum():
                    continue
                t = np.bincount(gt_ids[used]*3+v[used],minlength=6).reshape(2,3)
                p = np.bincount([*s0,*s1],minlength=3)
                assoc = np.sum(t*t/(2+p-t))
                score_sq = assoc/(4+k.sum()-used.sum())
                assert score_sq <= mass[0]/(4+fp[0])+1e-12
                assert score_sq <= visible_mass[0]/(4+visible_fp[0])+1e-12
    np.testing.assert_array_equal(frame_mass(np.array([],int),np.array([]),np.array([[1,2]]),
                                             np.array([0,1]))[1], [2])
    print('PASS 35 exhaustively matched fixed-count graphs and an empty-expression FP case',flush=True)


def capture(job):
    direction, video, parent, parent_pin, opponent, opponent_pin = job
    guard = gaze.generation_guard()
    assert sha(parent)==parent_pin and sha(opponent)==opponent_pin
    a,b=read(parent),read(opponent)
    assert a['calls']==b['calls'] and not a['GT_open_attempts'] and not b['GT_open_attempts']
    target = gaze.PAIRS[direction][1]
    meta = gaze.subset_metadata(target,video)
    order = dict(P=a['task'],**{t['method'].removeprefix('F25_'):t for t in b['tasks']})
    frames = np.array([int(float(row.split(',',1)[0])) for row in meta['videos'][video]['lines']])
    size = max(int(frames.max()),max(q['frame_count'] for q in meta['episodes']))+1
    path=OUT/'units'/direction/video
    path.mkdir(parents=True,exist_ok=True)
    receipt=path/'sealed.json'
    candidate=path/'cardinality.npy'
    if receipt.is_file():
        r=read(receipt)
        assert r['parents']==[parent_pin,opponent_pin] and r['cardinality_sha256']==sha(candidate)
    else:
        masks, input_seals = [], {}
        for method in METHODS:
            folder=Path(order[method]['folder'])
            gaze.verify_predictions(folder)
            masks.append(gaze.mask_from_seal(folder,meta))
            input_seals[method]=sha(folder/'predictions_seal.json')
        masks=np.stack(masks)
        k=np.zeros((len(METHODS),len(meta['episodes']),size),np.int32)
        for f,ids in gaze.by_frame(np.column_stack((frames,np.zeros(len(frames),int)))).items():
            k[:,:,f]=masks[:,:,ids].sum(axis=-1)
        np.testing.assert_array_equal(k.sum(axis=(1,2)),masks.sum(axis=(1,2)))
        np.save(candidate,k)
        assert not guard
        write(receipt,dict(direction=direction,video=video,cardinality_sha256=sha(candidate),
                         parents=[parent_pin,opponent_pin],reference=order['P'],input_seals=input_seals,
                         queries=len(meta['episodes']),GT_open_attempts=0))
    assert not guard
    return str(path),sha(receipt)


def seal():
    guard=gaze.generation_guard()
    parent=independent.OUT/'before_GT.json'
    opponent=kd.OUT/'before_GT.json'
    a,b=read(parent),read(opponent)
    jobs=[]
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    for d_path,pin in a['units'].items():
        p=Path(d_path)
        direction,video=p.parts[-2:]
        q=kd.OUT/'units'/'F25'/direction/video
        jobs.append((direction,video,p/'sealed.json',pin,q/'sealed.json',b['units'][str(q)]))
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(capture,jobs))
    assert len(units)==148 and not guard
    write(OUT/'before_GT.json',dict(primary=sha(parent),opponent=sha(opponent),units=units,GT_open_attempts=0))
    print('SEALED',len(units),'fixed-count banks',flush=True)


def process(item):
    from scripts.a100_mechanism_offline import gt_root

    path,pin,restrict=item
    path=Path(path)
    receipt=path/'sealed.json'
    r=read(receipt)
    assert sha(receipt)==pin and not r['GT_open_attempts']
    k=path/'cardinality.npy'
    assert sha(k)==r['cardinality_sha256']
    k=np.load(k)
    d,v=r['direction'],r['video']
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    obs=np.array([[float(x) for x in row.split(',')[:6]] for row in md['videos'][v]['lines']])
    frame=obs[:,0].astype(int)
    _,ids=np.unique(obs[:,1],return_inverse=True)
    pad=np.full((k.shape[-1],np.bincount(frame).max()),len(frame),int)
    for f,index in gaze.by_frame(obs[:,:2]).items():
        pad[f,:len(index)]=index
    box=np.vstack((obs[:,2:6],np.zeros(4)))
    tracks=np.r_[ids, ids.max()+1]
    folder=gt_root(target)/'gt_template'/v
    official=Path(r['reference']['folder'])/'official_completion.json'
    done=read(official)
    assert done['status']=='PASS' and done['prediction_seal_sha256']==r['input_seals']['P']
    stats=0
    count=0
    for qi,q in enumerate(md['episodes']):
        file=folder/q['expression_id']/'gt.txt'
        text=file.read_text().strip()
        if text:
            raw=np.array([[float(x) for x in line.split(',')[:8]] for line in text.splitlines()])
            keep=(raw[:,6].astype(int)!=0)&(raw[:,7].astype(int)==1)
            ignored=np.bincount(raw[~keep,0].astype(int),minlength=pad.shape[0])
            gt=raw[keep]
        else:
            gt=np.empty((0,8))
            ignored=np.zeros(pad.shape[0],int)
        stats=stats+episode(gt,ignored,box,tracks,pad,k[:,qi],restrict=restrict)
        count+=len(gt)
    assert count==int(done['metrics']['GT_Dets']) and r['queries']==len(md['episodes'])
    return d,count,r['queries'],stats


def evaluate(restrict=False):
    output=REFINED if restrict else NAME
    previous=read(counts.main.PUBLIC/(NAME+'.json')) if restrict else None
    master=OUT/'before_GT.json'
    r=read(master)
    assert not r['GT_open_attempts'] and len(r['units'])==148
    assert r['primary']==sha(independent.OUT/'before_GT.json') and r['opponent']==sha(kd.OUT/'before_GT.json')
    total=defaultdict(lambda:dict(gt=0,queries=0,stats=0))
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        for d,n,queries,stats in pool.map(process,((p,h,restrict) for p,h in r['units'].items())):
            total[d]['gt']+=n
            total[d]['queries']+=queries
            total[d]['stats']+=stats
    assert sum(x['queries'] for x in total.values())==3506
    upper=read(counts.main.PUBLIC/'face_causal_association_bound_20261202.json')['directions']
    actual=read(counts.main.PUBLIC/(independent.NAME+'.json'))['results']
    rows,by_direction=[],{}
    for d,x in sorted(total.items()):
        mass,fp=x['stats']
        ratio=np.minimum(np.array(upper[d]['free_ratio']),mass/(x['gt']+fp)+1e-10)
        if restrict:
            assert (ratio<=np.asarray(previous['directions'][d]['ratio'])+1e-10).all()
        ceiling=100*np.sqrt(ratio).mean(axis=1)
        current=actual[d]['independent']['HOTA']
        assert ceiling[0]+1e-7>=current
        rows.append([d,current,upper[d]['fixed_mot_upper'],*ceiling.tolist()])
        by_direction[d]=dict(HOTA=current,any_count=upper[d]['fixed_mot_upper'],
            fixed_count=dict(zip(METHODS,ceiling.tolist())),ratio=ratio.tolist(),fp_lower=fp.tolist(),
            GT_Dets=x['gt'],queries=x['queries'])
    rows.append(['宏平均',*np.mean([r[1:] for r in rows],axis=0).tolist()])
    write(counts.main.PUBLIC/(output+'.json'),dict(seal=sha(master),directions=by_direction,table=rows,
          association_capacity_counts_only_nonempty_frames=restrict,
          offline_reads_GT=True,new_GPU_calls=0,new_teacher_calls=0,seconds=perf_counter()-start))
    doc='# 只换成员且保留人数时的官方 HOTA 上界\n\n'
    doc+='【ORACLE，仅诊断】五套人数来自封存预测。目标框和 ID 固定，允许理想替换名单成员。\n\n'
    doc+=table(['方向','独立 F25 实测','任意人数固定 MOT','固定 FACE 人数',*counts.OPPONENTS],
                [[r[0],*(f'{x:.3f}' for x in r[1:])] for r in rows])
    doc+='\n\n3,506 表达，19 个 IoU 阈值，全部六方向。分子放松跨候选冲突，分母保留不可避免的 FP 下界。'
    doc+=' [离线定义与证明](face_causal_fixed_cardinality_bound_20261202_PROTOCOL.md)\n'
    if restrict:
        doc+='收紧版只把可输出的帧计入各轨迹配对的容量。全部 19 阈值均已核对各臂低于或等于初版。'
        doc+=' [初版实报](face_causal_fixed_cardinality_bound_20261202.md)\n'
    (counts.main.PUBLIC/(output+'.md')).write_text(doc,encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','seal','evaluate'))
    parser.add_argument('--nonempty',action='store_true')
    args=parser.parse_args()
    if args.phase=='evaluate':
        evaluate(args.nonempty)
    else:
        globals()[args.phase]()
