"""Compare camera-aligned and raw causal contours at matched frozen-teacher addresses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_camera_relay as relay
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_kitti_stationary_foot as previous
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_contour_history_20261203'
MODULE = 'scripts.a800_face_kitti_contour_history'
OUT = common.OUT.with_name(NAME)
REPORT = common.PUBLIC/NAME
gaze, archive, read, write, sha = common.gaze, common.archive, common.read, common.write, common.sha
TARGET = 'KITTI-V2'
DIRECTIONS = ('C2','C5')
ARMS = ('ORIGINAL','RAW','REGISTERED')
LAG = 3
NOTE = ('In Image 1, the yellow edges are from now and the cyan edges are from 0.3 seconds earlier. '
        'White marks aligned edges. They appear only near the outlined candidate. '
        'Use these edges together with the original views as evidence, including possible alignment errors.')


@lru_cache(maxsize=12)
def contours(root, frame, size, image_sha):
    path = Path(root)/f'{frame:06d}.png'
    assert sha(path) == image_sha
    with Image.open(path) as image:
        gray = np.asarray(image.convert('L').resize(size,Image.Resampling.BICUBIC))
    return cv2.Canny(gray,60,120)>0


def scaled_warp(matrix, scale):
    a = np.diag([*scale,1.])
    return a @ matrix @ np.linalg.inv(a)


def region(box, factor, size):
    x,y,r,b = np.asarray(box)*np.tile(factor,2)
    width,height = r-x,b-y
    x0,y0 = np.maximum(np.floor([x-.2*width,y-.2*height]).astype(int),0)
    x1,y1 = np.minimum(np.ceil([r+.2*width,b+.2*height]).astype(int),size)
    return slice(y0,y1),slice(x0,x1)


def temporal_edges(current, earlier, matrix):
    if matrix is not None:
        earlier = cv2.warpPerspective(earlier.astype(np.uint8),matrix,current.shape[::-1],
                                      flags=cv2.INTER_NEAREST)>0
    kernel = np.ones((3,3),np.uint8)
    near_now = cv2.dilate(current.astype(np.uint8),kernel)>0
    near_old = cv2.dilate(earlier.astype(np.uint8),kernel)>0
    return current & ~near_old, earlier & ~near_now, (current & near_old) | (earlier & near_now)


def paint(image, edges, sl):
    result = np.asarray(image).copy()
    patch = result[sl]
    red_outline = np.all(patch == (255,40,40),axis=2)
    for mask, rgb in zip(edges,((255,220,45),(25,225,255),(255,255,255)),strict=True):
        selected = mask[sl] & ~red_outline
        patch[selected] = np.rint(.45*patch[selected] + .55*np.asarray(rgb)).astype(np.uint8)
    return Image.fromarray(result)


def contract():
    cv2.setNumThreads(1)
    past = np.zeros((32,64),bool)
    past[10:19,11] = True
    now = np.roll(past,7,axis=1)
    matrix = np.eye(3)
    matrix[0,2] = 14.
    aligned = temporal_edges(now,past,scaled_warp(matrix,(.5,.5)))
    assert not aligned[0].any() and not aligned[1].any()
    np.testing.assert_array_equal(aligned[2],now)
    raw = temporal_edges(now,past,None)
    np.testing.assert_array_equal(raw[1],past)
    np.testing.assert_array_equal(raw[0],now)
    image = Image.new('RGB',(64,32))
    roi = region([16.,8.,22.,20.],(1.,1.),image.size)
    changed = np.asarray(paint(image,raw,roi))
    assert changed.sum()>0 and not changed[:,11].any() and not np.asarray(image).any()
    image.putpixel((18,12),(255,40,40))
    assert paint(image,raw,roi).getpixel((18,12)) == (255,40,40)
    print('PASS projected translation, raw displacement and limited overlay',flush=True)


def lists_for(meta, queries, paid, cutoff):
    pins = {}
    root = Path(meta['image_root'])

    @lru_cache(maxsize=8)
    def image(t):
        assert t<=cutoff
        p = root/f'{t:06d}.png'
        pins[t] = sha(p)
        with Image.open(p) as image:
            gray = np.asarray(image.convert('L'))
        return cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA), tuple(gray.shape[::-1])

    obs = np.asarray(meta['observations'])
    boxes = np.array([row.split(',')[2:6] for row in meta['lines']],float)
    boxes[:,2:] += boxes[:,:2]
    kinds,_ = typed_candidates(meta)
    frames = {f:dict(zip(obs[ix,1],ix,strict=True)) for f,ix in gaze.by_frame(obs).items() if f<=cutoff}
    lookup = {q:group for group, ids in previous.queries_by_motion(queries).items()
              for q,_ in ids if group[1] in (1,2)}
    requests = defaultdict(lambda:defaultdict(set))
    for frame,q,track,*_ in paid:
        if frame<=cutoff and q in lookup:
            requests[frame][q].add(track)
    edges, stats, rows, last = {}, Counter(), [], {}
    for f, at_frame in sorted(requests.items()):
        stats['paid_times'] += 1
        times = list(range(f-LAG,f+1))
        if not all(t in frames for t in times):
            continue
        same_track = set.intersection(*(set(frames[t]) for t in times))
        if len(same_track)<2:
            continue
        current = frames[f]
        groups = defaultdict(list)
        for q in sorted(at_frame,key=lambda i:queries[i]['query_id']):
            g = lookup[q]
            if stats['/'.join(map(str,g))] == 4 or f-last.get(g,-100)<12:
                continue
            tracks = sorted(t for t in same_track if kinds[current[t]]==g[1])
            if len(tracks)>=2 and at_frame[q].intersection(tracks):
                groups[g].append((q,tracks))
        if not groups:
            continue
        stats['attempted_times'] += 1
        for t in range(f-LAG+1,f+1):
            if t not in edges:
                a,b = frames[t-1],frames[t]
                road,_,_ = relay.image_matches(image(t-1)[0],image(t)[0],
                                               boxes[list(a.values())]*.5,boxes[list(b.values())]*.5)
                edges[t] = road
        if any(edges[t][0] is None for t in range(f-LAG+1,f+1)):
            continue
        half = edges[f][0] @ edges[f-1][0] @ edges[f-2][0]
        matrix = scaled_warp(half,(2.,2.))
        stats['registered_times'] += 1
        size = image(f)[1]
        factor = min(1.,704/max(size))
        periphery = tuple(max(32,round(s*factor)) for s in size)
        scale = np.asarray(periphery)/size
        current_edges = contours(str(root),f,periphery,pins[f])
        past_edges = contours(str(root),f-LAG,periphery,pins[f-LAG])
        colors = temporal_edges(current_edges,past_edges,scaled_warp(matrix,scale))
        for (mode,kind), possible in sorted(groups.items()):
            q, tracks = possible[0]
            regions = [region(boxes[current[t]],scale,periphery) for t in tracks]
            counts = np.array([[int(mask[roi].sum()) for mask in colors] for roi in regions])
            row = dict(frame=int(f),tracks=list(map(int,tracks)),query=queries[q],side=mode,kind=kind,
                       shape=list(size),matrix=matrix.tolist(),image_root=str(root),
                       causal_geometry_frames=times,image_shas={str(t):pins[t] for t in times},
                       numeric=(counts[:,:2].sum(1)/counts.sum(1).clip(1)).tolist(),
                       original_paid_tracks=sorted(map(int,at_frame[q].intersection(tracks))))
            rows.append(row)
            key = f'{mode}/{kind}'
            stats[key] += 1
            last[mode,kind] = f
    return rows,dict(stats),pins


def plan_unit(item):
    guard = gaze.generation_guard()
    video, refs = item
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    paid, meta, queries = [],None,None
    for path, digest in refs:
        assert sha(Path(path)) == digest
        parent = read(Path(path))
        assert not parent['GT_open_attempts']
        direction,v,_,target,md,_,_,_ = archive.bank(parent['unit'])
        assert v == video and target == TARGET
        if meta is None:
            meta = md['videos'][video]
            case = archive.full.independent.primary.case_table()[direction,video]
            query_path = Path(case['temporal_queries'])
            assert sha(query_path) == case['temporal_queries_sha256']
            queries = read(query_path)['queries']
            assert [q['query_id'] for q in queries] == [e['expression_id'] for e in md['episodes']]
        paid.extend(parent['paid'])
    end = max(f for f,_ in meta['observations'])
    mid = (end+min(f for f,_ in meta['observations']))//2
    start = perf_counter()
    rows,stats,pins = lists_for(meta,queries,paid,end)
    cv2.setRNGSeed(0)
    prefix,_,short_pins = lists_for(meta,queries,paid,mid)
    assert prefix == [row for row in rows if row['frame']<=mid]
    assert all(pins[t]==h for t,h in short_pins.items()) and not guard
    return video, dict(lists=rows,stats=stats,refs=refs,source_images=pins,queries_sha=sha(query_path),
                       seconds=perf_counter()-start)


def plan():
    contract()
    guard = gaze.generation_guard()
    source = common.oracle_archive.OUT/'before_GT.json'
    data = read(source)
    assert not data['GT_open_attempts']
    refs = defaultdict(list)
    for path, digest in sorted(data['plans'].items()):
        p = Path(path)
        if p.parent.name in DIRECTIONS:
            refs[p.stem].append((path,digest))
    assert len(refs) == 4 and all(len(z)==2 for z in refs.values())
    with ProcessPoolExecutor(4) as pool:
        cases = dict(pool.map(plan_unit,sorted(refs.items())))
    assert any(c['lists'] for c in cases.values()) and not guard
    p = OUT/'plan.json'
    write(p,dict(cases=cases,parent=str(source),parent_sha=sha(source),GT_open_attempts=0))
    for part in (0,1):
        group = {v:dict(lists=c['lists'][part::2]) for v,c in cases.items()}
        write(OUT/f'part{part}'/'plan.json',dict(cases=group,plan=sha(p),GT_open_attempts=0))
    print('SEALED PLAN', {v:(len(c['lists']),sum(len(r['tracks']) for r in c['lists']), c['stats'])
                          for v,c in cases.items()},flush=True)


def render(arm,row,images,prompt,info,_teacher):
    if arm == 'ORIGINAL':
        return images,prompt
    f = info['frame_id']
    assert row['frame'] == f and max(row['causal_geometry_frames'])==f
    scene = images[0]
    scale = np.asarray(scene.size)/row['shape']
    earlier,current = [contours(row['image_root'],t,scene.size,row['image_shas'][str(t)]) for t in (f-LAG,f)]
    warp = scaled_warp(np.asarray(row['matrix']),scale) if arm=='REGISTERED' else None
    colors = temporal_edges(current,earlier,warp)
    roi = region(info['input']['bbox'],scale,scene.size)
    return [paint(scene,colors,roi),images[1]],prompt+' '+NOTE


def worker(video,part):
    cv2.setNumThreads(1)
    probe.worker(video,output=OUT/f'part{part}',arms=ARMS,render=render)


def launch():
    guard = gaze.generation_guard()
    plan_path = OUT/'plan.json'
    master = read(plan_path)
    job = {}
    for part in (0,1):
        p = OUT/f'part{part}'/'plan.json'
        z = read(p)
        assert z['plan']==sha(plan_path) and not z['GT_open_attempts']
        for video,row in z['cases'].items():
            assert row['lists'] == master['cases'][video]['lists'][part::2]
            if row['lists']:
                job[video,part] = p.parent/video/'sealed.json'
    missing = [k for k,p in job.items() if not p.exists()]
    missing.sort(key=lambda x:-sum(len(r['tracks']) for r in master['cases'][x[0]]['lists'][x[1]::2]))
    start = perf_counter()
    if missing:
        live = probe.full.run.cold.snapshot()
        # Each existing trial uses one process and one fixed batch-4 teacher per card.
        eligible = [gpu for gpu,r in live.items() if probe.full.run.cold.admitted(r) and not r['jobs']]
        eligible.sort(key=lambda k:(-int(live[k]['memory.free']),int(k)))
        assert eligible
        assigned = {k:missing[i::len(eligible)] for i,k in enumerate(eligible[:len(missing)])}
        write(OUT/'admission.json',dict(gpus={k:[[v,p] for v,p in z] for k,z in assigned.items()},
                                       snapshot=live,plan=sha(plan_path)))

        def run(item):
            gpu, trials = item
            for video,part in trials:
                free = probe.full.run.cold.snapshot()[gpu]
                assert probe.full.run.cold.admitted(free) and not free['jobs']
                with (OUT/f'worker_{video}_{part}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u','-m',MODULE,'worker',video,str(part)],check=True,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(len(assigned)) as pool:
            list(pool.map(run,assigned.items()))
    pins = {}
    for p in job.values():
        r = read(p)
        assert r['plan']==sha(p.parents[1]/'plan.json') and not r['GT_open_attempts']
        assert r['scores_sha']==sha(p.with_name('scores.json')) and not r['teacher']['cache_hits']
        pins[str(p)] = sha(p)
    assert not guard
    write(OUT/'before_GT.json',dict(pins=pins,plan=sha(plan_path),seconds=perf_counter()-start,GT_open_attempts=0))


def report():
    from scripts.a800_face_proxy_risk import truth

    source = OUT/'before_GT.json'
    before = read(source)
    p = OUT/'plan.json'
    master = read(p)
    assert sha(p)==before['plan'] and not (before['GT_open_attempts'] or master['GT_open_attempts'])
    assert sha(Path(master['parent']))==master['parent_sha']
    by_video, costs = defaultdict(dict), []
    for file,pin in before['pins'].items():
        mark = Path(file)
        assert sha(mark)==pin
        rec = read(mark)
        s = mark.with_name('scores.json')
        assert sha(s)==rec['scores_sha'] and not rec['GT_open_attempts']
        assert rec['teacher']['backend_unmodified'] and not rec['teacher']['cache_hits']
        v = mark.parent.name
        for row in read(s):
            address = row['frame_id'],row['query_id'],row['track_id']
            assert address not in by_video[v] and max(row['causal_frames'])<=row['frame_id']
            by_video[v][address] = row
        for a,cost in rec['costs'].items():
            costs.append([v,mark.parent.parent.name,rec['physical_gpu'],a,cost['samples'],cost['tokens'],
                          cost['forward'],rec['wall_seconds']])
    records = []
    for v,c in master['cases'].items():
        masks = {}
        for path,digest in c['refs']:
            assert sha(Path(path))==digest
            d,_,_,_,md,obs,base,_ = archive.bank(read(Path(path))['unit'])
            masks[d] = base
        y = truth(md,TARGET,v)
        keys = {(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
        qs = {row['expression_id']:i for i,row in enumerate(md['episodes'])}
        for item in c['lists']:
            f,q,tracks = item['frame'],item['query']['query_id'],item['tracks']
            rows = [by_video[v].pop((f,q,t)) for t in tracks]
            ix = [keys[f,t] for t in tracks]
            label = np.asarray(y[qs[q],ix],bool)
            probs = {a:np.array([row['arms'][a]['prob'] for row in rows]) for a in ARMS}
            numeric = np.asarray(item['numeric'])
            probs['EDGES'] = numeric if item['side']=='moving' else 1.-numeric
            counts = {d:int(masks[d][qs[q],ix].sum()) for d in DIRECTIONS}
            records.append(dict(video=v,scope=item['side'],kind=item['kind'],track_ids=tracks,truth=label,
                                counts=counts,prob=probs,
                                base={d:int((masks[d][qs[q],ix]&label).sum()) for d in DIRECTIONS}))
        assert not by_video[v]
    groups = {'全部':records}
    groups.update({v:[r for r in records if r['video']==v] for v in master['cases']})
    groups.update({a:[r for r in records if r['scope']==a] for a in ('moving','still')})
    groups.update({s:[r for r in records if r['kind']==k] for s,k in (('car',1),('pedestrian',2))})
    values,rows = {},[]
    for name,g in groups.items():
        if not g:
            continue
        result = probe.metrics(g,(*ARMS,'EDGES'))
        rows.extend([name,a,len(g),x['Brier'],x['macro_AUC'],x['TP'],x['FP'],x['FN'],*x['matches'].values()]
                    for a,x in result.items())
        caps = {d:dict(count=sum(r['counts'][d] for r in g),base=sum(r['base'][d] for r in g),
                       oracle=sum(min(r['counts'][d],int(r['truth'].sum())) for r in g)) for d in DIRECTIONS}
        values[name] = dict(metrics=result,caps=caps,lists=len(g),positions=sum(len(r['truth']) for r in g))
    total = values['全部']['metrics']
    passed = all(total['REGISTERED']['Brier']<total[c]['Brier'] and
                 all(total['REGISTERED']['matches'][d]>total[c]['matches'][d] for d in DIRECTIONS)
                 for c in ('ORIGINAL','RAW'))
    write(REPORT.with_suffix('.json'),dict(gate=passed,values=values,costs=costs,before_GT=sha(source),
          wall_seconds=before['seconds'],input_generation_GT_open_attempts=0,
          coverage={v:c['stats'] for v,c in master['cases'].items()}))
    coverage = [[v,len(c['lists']),c['stats'].get('paid_times',0),c['stats'].get('attempted_times',0),
                 c['stats'].get('registered_times',0)] for v,c in master['cases'].items()]
    doc = [
        '# KITTI 的因果像素轮廓提示',
        f"晋级 {passed}。四个 KITTI-V2 DEV 视频按既有付费时钟取 {len(records)} 个共同名单。"
        f"每臂 {values['全部']['positions']} 个候选地址。生成和冻结教师的 GT 打开及回答缓存命中均为 0。",
        table(['视频','支持名单','付费帧','尝试配准','配准支持'],coverage),
        table(['范围','臂','名单','Brier','名单 AUROC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],rows),
        table(['视频','分段','物理 GPU','方法','调用','视觉 token','批前向秒','分段墙钟秒'],costs),
        f"教师并发阶段冷载入及总墙钟 {before['seconds']:.2f} 秒。"
        '纯边缘 EDGES 是同地址的诊断分数。它的阈值并非概率校准。'
        '未生成整视频新的 RMOT 名单，此处是固定人数下的局部候选诊断。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(passed,total,flush=True)


if __name__ == '__main__':
    args = ArgumentParser()
    args.add_argument('phase',choices=('contract','plan','worker','launch','report'))
    args.add_argument('video',nargs='?')
    args.add_argument('part',type=int,nargs='?')
    opts = args.parse_args()
    worker(opts.video,opts.part) if opts.phase=='worker' else globals()[opts.phase]()
