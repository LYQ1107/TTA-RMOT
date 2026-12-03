"""Independently evaluate causal negative evidence for stationary expressions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.special import betainc

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_motion_witness as witness
from scripts import a800_face_kitti_stationary_foot as foot
from scripts.a800_face_kitti_local_parallax import query_routes
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_stationary_veto_20261203'
OUT = foot.OUT.with_name(NAME)
TARGET = 'KITTI-V2'
DIRECTIONS = ('C2', 'C5')
ARMS = ('ROAD', 'FUNDAMENTAL', 'CONSENSUS', 'PREQUENTIAL', 'CONSENSUS_AT_BASE')
gaze, archive, read, write, sha = common.gaze, common.archive, common.read, common.write, common.sha
road = foot.road


def confirmed(deltas, thresholds):
    strength = np.linalg.norm(deltas,axis=-1)
    direction = np.sum(deltas[0] * deltas[1],axis=-1)
    return (strength > thresholds).all(axis=0) & (direction >= np.sqrt(.5) * strength.prod(axis=0))


def measure(obs, boxes, images, cutoff):
    @lru_cache(maxsize=12)
    def gray(frame):
        with Image.open(images / f'{frame:06d}.png') as im:
            return cv2.resize(np.asarray(im.convert('L')), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)

    boxes = boxes * .5
    feet = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
    recent = {}
    frames = {}
    supported = np.zeros(len(obs),bool)
    moving = supported.copy()
    stats = Counter()
    for frame, cols in gaze.by_frame(obs).items():
        if frame > cutoff:
            break
        current = dict(zip(obs[cols,1],cols,strict=True))
        for track in current:
            last,start = recent.get(track, (-2,frame))
            recent[track] = (frame, start if last==frame-1 else frame)
        frames[frame] = current
        frames.pop(frame-8,None)
        old = [frames.get(frame-lag, {}) for lag in (3,7)]
        common_tracks = sorted(tr for tr in current if recent[tr][1] <= frame-7
                               and all(tr in frame_map for frame_map in old))
        if not common_tracks:
            continue
        stats['continuity_frames'] += 1
        current_img = gray(frame)
        camera = [road.reference(gray(frame-lag), current_img, boxes[list(prior.values())],
                                 boxes[cols], True)
                  for lag,prior in zip((3,7),old,strict=True)]
        if any(h is None for h,_ in camera):
            continue
        index = np.array([current[track] for track in common_tracks])
        residuals = []
        threshold = []
        for (h,err), prior in zip(camera,old,strict=True):
            point = feet[[prior[tr] for tr in common_tracks]]
            null = cv2.perspectiveTransform(point[:,None,:],h)[:,0]
            residuals.append(feet[index]-null)
            threshold.append(np.maximum(max(2.,4*err), .1*(boxes[index,3]-boxes[index,1])))
        residuals = np.asarray(residuals)
        moving[index] = confirmed(residuals,np.asarray(threshold))
        supported[index] = np.isfinite(residuals).all(axis=(0,2))
        assert not (moving[index] & ~supported[index]).any()
        stats['qualified_frames'] += 1
    return supported,moving,stats


def sensor(item):
    video,evidence = item
    guard = gaze.generation_guard()
    begin = perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    path,digest = evidence
    pin = Path(path)
    assert sha(pin)==digest and not read(pin)['GT_open_attempts']
    old = pin.with_name('evidence.npz')
    assert sha(old)==read(pin)['sha256']
    md = gaze.subset_metadata(TARGET,video)['videos'][video]
    obs = np.asarray(md['observations'])
    boxes = np.array([row.split(',')[2:6] for row in md['lines']],float)
    boxes[:,2:] += boxes[:,:2]
    f = int(obs[-1,0])
    cut = (int(obs[0,0])+f)//2
    images = Path(md['image_root'])
    supported,geom,stats = measure(obs,boxes,images,f)
    cv2.setRNGSeed(0)
    early = measure(obs,boxes,images,cut)
    prefix = obs[:,0] <= cut
    np.testing.assert_array_equal(supported[prefix],early[0][prefix])
    np.testing.assert_array_equal(geom[prefix],early[1][prefix])
    with np.load(old) as record:
        np.testing.assert_array_equal(obs,record['obs'])
        epipolar = record['confirmed'][1]
        assert read(pin)['prefix_end']==cut
    root = OUT/'sensor'/video
    root.mkdir(parents=True,exist_ok=True)
    payload = root/'evidence.npz'
    np.savez_compressed(payload, obs=obs, road=geom, epipolar=epipolar, supported=supported,
                        types=road.typed_candidates(md)[0])
    assert not guard
    receipt = root/'sealed.json'
    data = dict(road_supported=int(supported.sum()), road_veto=int(geom.sum()),
                epipolar_veto=int(epipolar.sum()), consensus=int((geom&epipolar).sum()),
                **stats, seal=sha(payload), source={str(pin):digest},
                half_prefix=cut, seconds=perf_counter()-begin, GT_open_attempts=0)
    write(receipt,data)
    print(video,data,flush=True)
    return video,(str(receipt),sha(receipt))


def approve(n, support):
    return (n >= 4) & (betainc(1 + support, 1 + np.maximum(0.,n-support), .5) <= .1)


def decode(obs, base, margins, road_support, epipolar, types, queries, pure, book):
    chosen = {k:base.copy() for k in ARMS}
    combined = road_support & epipolar
    counts = Counter()
    by_frame = defaultdict(list)
    for f,q,k,_,p in book:
        by_frame[f].append((q,k,p))
    running = {1:(0,0.),2:(0,0.)}
    history = {}
    for frame, cols in gaze.by_frame(obs).items():
        here = {tr:col for tr,col in zip(obs[cols,1],cols,strict=True)}
        protected = defaultdict(set)
        for q,tr,_ in by_frame[frame]:
            protected[q].add(tr)
        confirmed_tracks = []
        for col in cols[combined[cols]]:
            c,tr = types[col],obs[col,1]
            n,s = running[c]
            if (c,tr) in history:
                n,s = n-1,s-history[c,tr]
            if approve(n,s):
                confirmed_tracks.append(tr)
        trusted = np.isin(obs[cols,1], confirmed_tracks)
        masks = (road_support[cols],epipolar[cols],combined[cols],trusted)
        for q,c in queries.items():
            eligible = (types[cols]==c) & ~np.isin(obs[cols,1],list(protected[q]))
            roster = base[q,cols]
            for key,flag in zip(ARMS[:4],masks,strict=True):
                remove = cols[eligible & roster & flag]
                chosen[key][q,remove] = False
                counts[key] += len(remove)
            transfer = cols[eligible & ~roster & ~combined[cols]]
            deleted = cols[eligible & roster & combined[cols]]
            k = min(len(transfer),len(deleted))
            if k:
                add = transfer[np.lexsort((obs[transfer,1],-margins[q,transfer]))[:k]]
                rem = deleted[np.lexsort((obs[deleted,1],margins[q,deleted]))[:k]]
                chosen['CONSENSUS_AT_BASE'][q,rem] = False
                chosen['CONSENSUS_AT_BASE'][q,add] = True
                counts['CONSENSUS_AT_BASE'] += k
        for q,tr,p in by_frame[frame]:
            col = here[tr]
            if q not in pure or not combined[col]:
                continue
            is_moving,c = pure[q]
            key = c,tr
            if types[col]!=c or key in history:
                continue
            answer = p if is_moving else 1-p
            history[key]=answer
            n,s = running[c]
            running[c]=(n+1,s+answer)
    return chosen, dict(counts, independent_replies=running, pure_queries=len(pure), stationary_queries=len(queries))


def contract():
    d = np.array([[[6.,0.],[2.,0.],[5.,0.]],[[5.,1.],[5.,0.],[-5.,0.]]])
    np.testing.assert_array_equal(confirmed(d,np.full((2,3),3.)),[True,False,False])
    obs = np.array([(f,tr) for f in (0,1,2) for tr in range(1,7)])
    base = np.tile([True,False,False,False,False,False],3)[None,:]
    margin = base.astype(float)
    movement = np.tile([True,False,True,True,True,True],3)
    types = np.ones(len(obs),int)
    book = [[0,0,k,'CLIP',0.] for k in (1,3,4,5,6)]
    mask,audit = decode(obs,base,margin,movement,movement,types,{0:1},{0:(False,1)},book)
    np.testing.assert_array_equal(mask['PREQUENTIAL'][0,::6],[True,False,False])
    assert audit['independent_replies'][1]==(5,5.)
    args = [m[:12] if m is not base and m is not margin else m[:,:12]
            for m in (base,margin,movement,movement,types)]
    early,_ = decode(obs[:12],*args,{0:1},{0:(False,1)},book)
    for key in ARMS:
        np.testing.assert_array_equal(mask[key][:,:12],early[key])
    np.testing.assert_array_equal(mask['CONSENSUS_AT_BASE'].reshape(3,6).sum(1),[1,1,1])
    print('PASS dual-time direction, real-reply delay, leave-ID-out, paid-frame lock and exact count projection',flush=True)


def unit(item):
    f,pin,source = item
    guard = gaze.generation_guard()
    assert sha(Path(f))==pin
    plan = read(Path(f))
    d,v,_,_,md,obs,base,margin = archive.bank(plan['unit'])
    assert not plan['GT_open_attempts'] and len(plan['paid'])==plan['unit']['calls']
    path,digest = source
    receipt = read(Path(path))
    assert sha(Path(path))==digest and not receipt['GT_open_attempts']
    data = Path(path).with_name('evidence.npz')
    assert sha(data)==receipt['seal']
    with np.load(data) as z:
        np.testing.assert_array_equal(obs,z['obs'])
        sensors = [z[k] for k in ('road','epipolar','types')]
    texts = [row['query_text'] for row in md['episodes']]
    query_stats = [road.query_group(text) for text in texts]
    stationary = {i:c for i,(label,c) in enumerate(query_stats) if label=='still' and c in (1,2)}
    route,_ = query_routes(texts)
    pure = {q:(state=='moving',c) for q,(state,c,_,generic) in route.items() if generic}
    output,audit = decode(obs,base,margin,*sensors,stationary,pure,plan['paid'])
    cut = obs[:,0] <= receipt['half_prefix']
    early,_ = decode(obs[cut],base[:,cut],margin[:,cut],*(z[cut] for z in sensors),stationary,pure,plan['paid'])
    frozen = sorted(set(range(len(base)))-set(stationary))
    tasks = {'BASE':plan['unit']['task']}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=plan['unit']['seal_sha256'])
    root = OUT/'native'/d/v
    for arm,mask in output.items():
        np.testing.assert_array_equal(mask[:,cut],early[arm])
        np.testing.assert_array_equal(mask[frozen],base[frozen])
        if arm=='CONSENSUS_AT_BASE':
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(mask[:,cols].sum(1),base[:,cols].sum(1))
        else:
            assert not (mask & ~base).any()
        tasks[arm] = tasks['BASE'] if np.array_equal(mask,base) else common.compact.save_mask(
            root/arm,md,mask.ravel(),card,arm,tasks['BASE'])
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}', tasks=tasks,audit=audit,source={f:pin,path:digest},
                                calls=plan['unit']['calls'],tokens=plan['unit']['tokens'],queries=len(texts)))


def generate():
    guard = gaze.generation_guard()
    clock = perf_counter()
    contract()
    prior = witness.OUT/'before_GT.json'
    base_path = archive.OUT/'before_GT.json'
    base,previous = read(base_path),read(prior)
    assert not (base['GT_open_attempts'] or previous['GT_open_attempts'])
    assert all(sha(Path(f))==h for f,h in base['margin_hashes'].items())
    with ProcessPoolExecutor(4) as pool:
        sensors = dict(pool.map(sensor,previous['motion'].items()))
    scope = [(f,p,sensors[Path(f).stem]) for f,p in base['plans'].items() if Path(f).parent.name in DIRECTIONS]
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,scope))
    totals = Counter()
    for f in units:
        z=read(Path(f))
        totals.update({key:z[key] for key in ('calls','tokens','queries')})
    assert not guard and len(units)==8 and dict(totals)==dict(calls=10456,tokens=1927866,queries=1724)
    write(OUT/'before_GT.json',dict(units=units,sensors=sensors,sources={str(p):sha(p) for p in (base_path,prior)},
                                  totals=dict(totals),seconds=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED',len(units),dict(totals),flush=True)


def slices_with_tp(tasks, scopes):
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    metric=HOTA({'PRINT_CONFIG':False})
    all_slices=defaultdict(dict)
    for task in tasks:
        v=task['video']
        metadata=gaze.subset_metadata(TARGET,v)
        raw={e['expression_id']:road.query_group(e['query_text'])[0] for e in metadata['episodes']}
        with (Path(task['folder'])/'results/pedestrian_detailed.csv').open() as f:
            for row in csv.DictReader(f):
                seq=row['seq']
                if seq=='COMBINED':
                    continue
                q=seq.split('+',1)[1]
                tags=scopes[v][q]+[raw[q]]
                for tag in set(tags):
                    all_slices[tag][seq]=unpack(row,metric)
    results={}
    for k,rows in all_slices.items():
        scores=metric.combine_sequences(rows)
        results[k]=dict(HOTA=float(scores['HOTA'].mean()*100),TP50=int(scores['HOTA_TP'][9]),
                        FP50=int(scores['HOTA_FP'][9]),seqs=len(rows))
    return results


def evaluate():
    master = read(OUT/'before_GT.json')
    for path,digest in master['sensors'].values():
        p=Path(path)
        z=read(p)
        assert sha(p)==digest and sha(p.with_name('evidence.npz'))==z['seal']
        assert not z['GT_open_attempts']
    metrics = common.evaluate(out=OUT,methods=ARMS,expected_units=8,slice_report=slices_with_tp)
    details = metrics['metrics']['native']
    gates = {}
    for d,z in details.items():
        base, update = (z[a] for a in ('BASE','PREQUENTIAL'))
        old, new = base['slices']['still'], update['slices']['still']
        gates[d] = dict(HOTA=update['HOTA']-base['HOTA']>=.1, stationary=new['HOTA']>old['HOTA'],
                        recall=new['TP50']>=.995*old['TP50'])
    pass_gate = all(all(d.values()) for d in gates.values())
    coverage = {v:read(Path(p)) for v,(p,_) in master['sensors'].items()}
    main = [[d,a,*[r[k] for k in ('HOTA','DetA','AssA','IDF1','rows','TP50','FP50')]]
            for d,z in details.items() for a,r in z.items()]
    still = [[d,a,*[r['slices']['still'][k] for k in ('HOTA','TP50','FP50')]]
            for d,z in details.items() for a,r in z.items()]
    probes = [[v,*[s[k] for k in ('road_supported','road_veto','epipolar_veto','consensus','seconds')]]
              for v,s in coverage.items()]
    metrics.update(gates=gates,pass_gate=pass_gate,coverage=coverage)
    write(common.PUBLIC/(NAME+'.json'),metrics)
    doc = ['# KITTI 静止名单的因果反证',
           f'晋级结果 {pass_gate}。C2/C5 覆盖 8 个方向–视频、1,724 表达。生成 GT 打开为 0，新增教师调用为零。',
           table(['方向','方法','HOTA','DetA','AssA','IDF1','行数','TP50','FP50'],main),
           table(['方向','方法','静止 HOTA','静止 TP50','静止 FP50'],still),
           table(['视频','双时距道路支持','道路运动','极线运动','双证据运动','原图测量与前缀复核秒'],probes),
           f"生成 {metrics['generated_seconds']:.2f} 秒，官方评测与归因 {metrics['eval_seconds']:.2f} 秒，HOTA 复算误差 0.0。",
           f'[事前规程]({NAME}_PROTOCOL.md) · [全部切面、封存及逐录像编辑]({NAME}.json)']
    (common.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('RESULT',gates,main,still,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
