"""Compare adjacent-object and same-sized background blur in a frozen fovea."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os

import numpy as np
from PIL import Image, ImageFilter
import yaml

from flex_uda.a100.runtime import relocate
from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, _draw_foveal_crop, _draw_peripheral_frame,
)
from flex_uda.teacher.yestrack_backend import upstream_functions
from scripts import a800_face_foil_foveation as foil
from scripts import a800_face_sports_clear_fovea as pilot

NAME = 'face_foveal_intrusion_20261203'
OUT = pilot.OUT.with_name(NAME)
ARMS = ('FULL', 'CLEAN', 'PLACEBO')
read, sha, write = pilot.read, pilot.sha, pilot.write
gaze = pilot.gaze


def masks(bounds, focal, peers):
    left, top, right, bottom = bounds
    yy, xx = np.ogrid[top+.5:bottom+.5, left+.5:right+.5]

    def inside(rect):
        x1, y1, x2, y2 = rect
        return (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)

    target = inside(focal)
    neighbors = np.zeros_like(target)
    for box in peers:
        neighbors |= inside(box)
    clean = neighbors & ~target
    ordinary = ~(target | neighbors)
    sham = np.zeros_like(target)
    n = int(clean.sum())
    if n*20 < target.size or ordinary.sum() < n:
        return np.zeros_like(target), sham
    distance = np.square(xx-(focal[0]+focal[2])/2) + np.square(yy-(focal[1]+focal[3])/2)
    indices = np.flatnonzero(ordinary)
    selected = np.argsort(distance.flat[indices], kind='stable')[:n]
    sham.flat[indices[selected]] = True
    return clean, sham


def boxes_for(video):
    obs = np.asarray(video['observations'])
    boxes = np.array([tuple(map(float, r.split(',')[2:6])) for r in video['lines']])
    xyxy = boxes.copy()
    xyxy[:, 2:] += xyxy[:, :2]
    return obs, boxes, xyxy, gaze.by_frame(obs)


def compute_masks(j, bounds_fun, frame_size, boxes, xyxy, indices):
    bounds = bounds_fun(boxes[j], frame_size, .20, None, 8)
    return bounds, masks(bounds, xyxy[j], xyxy[indices[indices != j]])


def contracts():
    focal = (12, 10, 28, 33)
    neighbor = (26, 10, 34, 33)
    a, b = masks((6, 5, 35, 39), focal, [neighbor])
    assert a.sum() == b.sum() == 138 and not (a & b).any()
    assert not (a | b)[5:28, 6:22].any()
    assert not any(m.any() for m in masks((6, 5, 35, 39), focal, [focal]))
    small, _ = masks((6, 5, 35, 39), focal, [(27, 10, 29, 13)])
    assert not small.any()
    print('PASS equal mask area, untouched focal pixels and geometry threshold', flush=True)


def prepare_unit(unit, bounds_fun):
    case = unit['case']
    d, v, target = case['pair'], case['evaluated_video'], case['target']
    video = gaze.subset_metadata(target, v)['videos'][v]
    obs, boxes, xyxy, frames = boxes_for(video)
    load = pilot.paths(video['image_root'], target)
    usable = []
    for row in unit['rows']:
        if not row['contrast']:
            continue
        t = row['frame']
        size = load(t).size
        pos = row['columns']
        assert obs[pos].tolist() == [[t, tr] for tr in row['tracks']]
        changed = []
        for j in pos:
            _, (clean, _) = compute_masks(j, bounds_fun, size, boxes, xyxy, frames[t])
            changed.append(int(clean.sum()))
        if any(changed):
            usable.append(dict(row, target=target, masked_pixels=changed))
    return f'{d}/{v}', usable


def prepare():
    guard = gaze.generation_guard()
    upstream = yaml.safe_load((pilot.ROOT/'configs/teacher/base_qwen2b.yaml').read_text())
    functions = upstream_functions(relocate(upstream['yestrack_source']))
    source = foil.OUT/'plan.json'
    frozen = read(foil.OUT/'before_GT.json')
    assert frozen['plan'] == sha(source) and not frozen['GT_open_attempts']
    rows = read(source)['units']
    assert sum(len(u['rows']) for u in rows) == 288
    units = dict(prepare_unit(u,functions['xywh_to_xyxy_with_margin']) for u in rows)
    counts = {d:sum(len(x) for k,x in units.items() if k.startswith(d+'/')) for d in gaze.PAIRS}
    write(OUT/'plan.json',dict(units={k:r for k,r in units.items() if r},
                              all_counts=counts, parent=sha(source),GT_open_attempts=len(guard)))
    assert not guard
    print('SEALED plan',counts,flush=True)


def collect(key, rows, pin, model):
    guard = gaze.generation_guard()
    direction, video = key.split('/')
    path = OUT/'answers'/direction/video
    scores = path/'scores.json'
    seal = path/'sealed.json'
    if seal.is_file():
        info = read(seal)
        assert info['plan'] == pin and info['scores'] == sha(scores)
        return str(seal), sha(seal)
    target = rows[0]['target']
    data = gaze.subset_metadata(target,video)
    bank = data['videos'][video]
    obs, boxes, xyxy, frames = boxes_for(bank)
    addresses = {tuple(a):j for j,a in enumerate(obs)}
    load = pilot.paths(bank['image_root'],target)
    out = []
    stats = {a:Counter() for a in ARMS}
    bounds_fun = model.upstream['xywh_to_xyxy_with_margin']
    for n, row in enumerate(rows):
        started = perf_counter()
        f = row['frame']
        rgb = load(f)
        images = defaultdict(list)
        prompts = []
        trails = []
        for j, tr, count in zip(row['columns'],row['tracks'],row['masked_pixels'],strict=True):
            history = [SimpleNamespace(frame_id=t, bbox_xyxy=xyxy[addresses[t,tr]])
                       for t in range(f-6,f+1) if (t,tr) in addresses][-5:]
            assert history[-1].frame_id == f
            trails.append([x.frame_id for x in history])
            peripheral, trail = _draw_peripheral_frame(rgb,history[-1],history,
                                                       max_side=448,draw_trail=True)
            bounds, edits = compute_masks(j,bounds_fun,rgb.size,boxes,xyxy,frames[f])
            crop = rgb.crop(bounds)
            full = _draw_foveal_crop(rgb,history[-1],model.upstream)
            assert images_sha([full]) == images_sha([crop.resize((320,320),Image.Resampling.BICUBIC)])
            smooth = crop.filter(ImageFilter.GaussianBlur(max(2., .12*min(boxes[j,2:]))))
            images['FULL'].append([peripheral,full])
            prompts.append(foil.prompts(row,trail,False,True))
            for arm, mask in zip(ARMS[1:],edits,strict=True):
                assert mask.sum()==count
                second = Image.composite(smooth,crop,Image.fromarray(mask)).resize((320,320),Image.Resampling.BICUBIC)
                images[arm].append([peripheral,second])
        source = dict(row,causal_frames=trails,render_seconds=perf_counter()-started,
                      image_sha=images_sha([rgb]),arms={})
        tokens = None
        for arm in (*ARMS[n % 3:], *ARMS[:n % 3]):
            before = perf_counter()
            answers = model.forward(images[arm],prompts)
            cost = stats[arm]
            t = [x['visual_tokens'] for x in answers]
            assert tokens is None or t==tokens
            tokens = t
            assert len(answers)==2 and all(x['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for x in answers)
            cost.update(calls=2,tokens=sum(t),wall=perf_counter()-before,forward=answers[0]['batch_forward_seconds'])
            cost['peak'] = max(cost['peak'],int(answers[0]['allocated_peak_bytes']))
            source['arms'][arm] = [dict(x,visual_sha=images_sha(y)) for x,y in zip(answers,images[arm],strict=True)]
        out.append(source)
    assert not guard
    write(scores,out)
    write(seal,dict(scores=sha(scores),plan=pin,cost=stats,records=len(out),GT_open_attempts=0,
                    cache_hits=0,device=os.environ['CUDA_VISIBLE_DEVICES']))
    return str(seal), sha(seal)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    plan = OUT/'plan.json'
    admission = read(OUT/'admission.json')
    units = read(plan)['units']
    pin = sha(plan)
    assert admission['plan']==pin
    path = OUT/f'worker_{index}'
    path.mkdir(parents=True,exist_ok=True)
    runner = pilot.PeripheralFovealTeacher(pilot.ROOT,[],path/'unused.sqlite',pf_mode='FACE_V6')
    receipts = dict(collect(k,units[k],pin,runner.backend) for k in admission['groups'][index])
    weight = runner.backend.seal_frozen()
    runner.close()
    assert weight['frozen_parameters_unchanged'] and not guard
    write(path/'receipt.json',dict(weights=weight,units=receipts,GT_open_attempts=0))


def evaluate(item):
    from scripts.a800_face_proxy_risk import truth

    p, h, pin = item
    path = Path(p)
    assert sha(path)==h
    info = read(path)
    assert not info['GT_open_attempts'] and not info['cache_hits'] and info['plan']==pin
    scores = path.with_name('scores.json')
    assert info['scores']==sha(scores)
    source = read(scores)
    d, v = path.parts[-3:-1]
    target = source[0]['target']
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    query = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    rows = []
    for row in source:
        gt = y[query[row['query_id']],row['columns']].tolist()
        p = {a:[r['yes_probability'] for r in row['arms'][a]] for a in ARMS}
        mixed = sum(gt)==1
        if mixed:
            positive = gt.index(True)
            rank = {a:.5 if z[0]==z[1] else float(z[positive]>z[1-positive]) for a,z in p.items()}
            rank['CURRENT'] = rank['FULL']
        else:
            rank = {}
        one = {a:gt[min(range(2),key=lambda i:(-z[i],row['tracks'][i]))] for a,z in p.items()}
        rows.append(dict(video=v,frame=row['frame'],tracks=row['tracks'],query=row['query_id'],
                         mixed=mixed,rank=rank,prob=p,truth=gt,one=one,masked_pixels=row['masked_pixels']))
    return d, rows, info['cost']


def assess(rows):
    result = {}
    for a in ARMS:
        y = np.asarray([r['truth'] for r in rows],bool)
        prob = np.asarray([r['prob'][a] for r in rows],float)
        tp = int((y & (prob>.5)).sum())
        result[a] = dict(mixed=sum(r['mixed'] for r in rows), hits=sum(r['rank'].get(a,0) for r in rows),
                         fixed=sum(r['one'][a] for r in rows),tp=tp,fp=int((~y & (prob>.5)).sum()),
                         recall=tp/max(1,int(y.sum())),brier=float(np.square(prob-y).mean()) if len(y) else None)
    return result


def report():
    source = OUT/'plan.json'
    seal = OUT/'before_GT.json'
    z = read(seal)
    assert not z['GT_open_attempts'] and sha(source)==z['plan'] and sha(OUT/'admission.json')==z['admission']
    assert all(sha(Path(p))==h for p,h in z['workers'].items())
    with ProcessPoolExecutor(6) as pool:
        records = list(pool.map(evaluate,[(p,h,z['plan']) for p,h in z['units'].items()]))
    by_dir = defaultdict(list)
    for d, rs, _ in records:
        by_dir[d].extend(rs)
    rows, cost_rows, grouped = [], [], {}
    for d in gaze.PAIRS:
        data = by_dir[d]
        assert len(data)==read(source)['all_counts'][d]
        for a, values in assess(data).items():
            rows.append([d,a,len(data),*values.values()])
            costs = Counter()
            gpu_peak = 0
            for dd,_,stats in records:
                if dd==d:
                    costs.update({k:stats[a][k] for k in ('calls','tokens','wall','forward')})
                    gpu_peak = max(gpu_peak,stats[a]['peak'])
            assert costs['calls']==2*len(data)
            cost_rows.append([d,a,*[costs[k] for k in ('calls','tokens','forward','wall')],gpu_peak/2**30])
    for target in ('Dance','SportsMOT','KITTI-V2'):
        data = [q for d in gaze.PAIRS if gaze.PAIRS[d][1]==target for q in by_dir[d]]
        score = assess(data)
        c, f, p = (score[a] for a in ('CLEAN','FULL','PLACEBO'))
        ci = pilot.paired_ci(data,'CLEAN') if target!='KITTI-V2' else {'bounds':None}
        delta = (c['hits']-f['hits'])/max(1,c['mixed'])
        passed = bool(ci['bounds'] and ci['bounds'][0]>0 and delta>.05 and c['hits']>p['hits']
                      and c['recall']>=f['recall']-.02)
        grouped[target] = dict(delta=delta,interval=ci,passed=passed,metrics=score)
    passed = all(grouped[t]['passed'] for t in ('Dance','SportsMOT'))
    cards = read(OUT/'admission.json')['devices']
    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(groups=grouped,directions=by_dir,promoted=passed,costs=cost_rows,
                         source=sha(source),seal=sha(seal),GPUs=cards,wall=z['wall']))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 中央凹邻物侵入的等费冻结教师实测',
        f'{len(cards)} 张 A800 并行，墙钟 {z["wall"]:.3f} 秒。逐候选视觉 token 配平。'
        '问答先封存，生成 GT 打开、权重更新和缓存命中均为 0。本轮没有改变 Tracking 的全量预测。',
        pilot.table(['方向','组','候选对','混合对','排序正确','固定1人命中','TP','FP','召回','Brier'],rows),
        pilot.table(['方向','组','真实调用','视觉 token','前向秒','前向墙钟秒','峰值 GiB'],cost_rows),
        pilot.table(['目标','排序正确率差','95% 区间','晋级'],
            [[t,m['delta'],str(m['interval']['bounds']),m['passed']] for t,m in grouped.items()]),
        f'晋级通过为 {passed}。',f'[预登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print({t:(m['delta'],m['passed']) for t,m in grouped.items()},flush=True)


if __name__ == '__main__':
    argp = ArgumentParser(description=__doc__)
    argp.add_argument('phase',choices=('contracts','prepare','launch','worker','report'))
    argp.add_argument('--index',type=int)
    args = argp.parse_args()
    if args.phase == 'worker':
        worker(args.index)
    elif args.phase == 'launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    else:
        globals()[args.phase]()
