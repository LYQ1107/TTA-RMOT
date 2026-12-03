"""Test a causal peripheral intervention on previously selected KITTI identities."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_kitti_contour_history as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_accounted_surround_20261203'
MODULE = 'scripts.a800_face_kitti_accounted_surround'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
ARMS = ('BASE', 'COVERED', 'SHAM')
read, write, sha, gaze = prior.read, prior.write, prior.sha, prior.gaze
TARGET, DIRECTIONS = prior.TARGET, prior.DIRECTIONS


def plan_lists(video, obs, boxes, types, queries, masks, shape, cutoff):
    groups = prior.previous.queries_by_motion(queries)
    frames = {int(f): dict(zip(map(int, obs[ix,1]), ix, strict=True))
              for f,ix in gaze.by_frame(obs).items() if f <= cutoff}
    rows, used = [], Counter()
    queries_by_group = {k: sorted(v, key=lambda x: x[1]['query_id']) for k,v in groups.items()}
    for f, current in frames.items():
        if f % 17 or f-1 not in frames or f-2 not in frames or len(current)<3:
            continue
        for group, ids in sorted(queries_by_group.items()):
            if used[group] >= 6:
                continue
            pool = [t for t in sorted(current) if types[current[t]]==group[1]
                    and t in frames[f-1] and t in frames[f-2]]
            if len(pool)<3:
                continue
            votes = sum(m[:,[frames[f-lag][t] for t in pool]].astype(np.uint8)
                        for m in masks.values() for lag in (1,2))
            ordered = sorted(ids,key=lambda item:prior.probe.digest(video,f,item[1]['query_id']))
            for q,query in ordered:
                known = [t for t,n in zip(pool,votes[q],strict=True) if n==4]
                residual = [t for t,n in zip(pool,votes[q],strict=True) if n==0]
                if not known or len(residual)<2:
                    continue
                rows.append(dict(frame=f, query=query, tracks=residual, side=group[0], kind=group[1],
                                 shape=shape, history=[f-2,f-1],
                                 known=[boxes[current[t]].tolist() for t in known],
                                 residual=[boxes[current[t]].tolist() for t in residual],
                                 counts={d:int(m[q,[current[t] for t in residual]].sum())
                                         for d,m in masks.items()}))
                used[group] += 1
                break
    assert len({(r['frame'],r['query']['query_id']) for r in rows}) == len(rows)
    return rows


def equal_masks(size, shape, target, known, residual, red):
    factor = np.asarray(size)/shape
    protect = np.zeros(size[::-1],bool)
    protect[prior.region(target,factor,size)] = True
    protect |= red

    def indices(boxes):
        for b in boxes:
            if np.array_equal(b,target):
                continue
            mask = np.zeros_like(protect)
            sl = prior.region(b,factor,size)
            mask[sl] = True
            ij = np.flatnonzero(mask & ~protect)
            if len(ij):
                y,x = np.unravel_index(ij,mask.shape)
                cx = (sl[1].start+sl[1].stop-1)/2
                cy = (sl[0].start+sl[0].stop-1)/2
                return ij[np.argsort((x-cx)**2+(y-cy)**2,kind='stable')]
        return np.empty(0,int)

    a,b = indices(known), indices(residual)
    n = min(len(a),len(b))
    return a[:n],b[:n]


def render(arm,row,images,prompt,info,_teacher):
    if arm=='BASE':
        return images,prompt
    scene = np.asarray(images[0])
    red = np.all(scene==(255,40,40),axis=2)
    assert max(row['history'])<info['frame_id']==row['frame']
    masks = equal_masks(images[0].size,row['shape'],info['input']['bbox'],row['known'],row['residual'],red)
    picked = masks[arm=='SHAM']
    if not len(picked):
        return images,prompt
    output = scene.copy()
    gray = cv2.cvtColor(scene,cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray,(5,5),0).ravel()[picked]
    flat = output.reshape(-1,3)
    flat[picked] = np.rint(.45*flat[picked] + .55*gray[:,None]).astype(np.uint8)
    return [Image.fromarray(output), images[1]],prompt


def contract():
    red = np.zeros((100,100),bool)
    red[30,70] = True
    a,b = equal_masks((100,100),[100,100],[0,0,14,40],[[70,20,83,38]],
                      [[0,0,14,40],[33,18,45,37]],red)
    assert len(a)==len(b)>0 and 3070 not in a and 3070 not in b
    assert min(a%100)>18 and min(b%100)>18 and not np.intersect1d(a,b).size
    x = equal_masks((100,100),[100,100],[0,0,14,40],[[70,20,83,38]],[[0,0,14,40]],red)
    assert all(len(p)==0 for p in x)
    print('PASS equal intervention area, candidate protection and symmetric fallback',flush=True)


def plan():
    contract()
    guard = gaze.generation_guard()
    source = prior.common.oracle_archive.OUT/'before_GT.json'
    data = read(source)
    assert not data['GT_open_attempts']
    cases = {}
    for file,digest in sorted(data['plans'].items()):
        pin = Path(file)
        if pin.parent.name not in DIRECTIONS:
            continue
        assert sha(pin)==digest
        r = read(pin)
        d,v,_,target,md,obs,base,_ = prior.archive.bank(r['unit'])
        assert target==TARGET and not r['GT_open_attempts']
        case = cases.setdefault(v,dict(md=md,obs=obs,masks={},refs=[]))
        case['masks'][d] = base
        case['refs'].append((file,digest))
    out = {}
    for v,c in cases.items():
        obs,md = c['obs'],c['md']
        bank = md['videos'][v]
        case = prior.archive.full.independent.primary.case_table()['C2',v]
        qf = Path(case['temporal_queries'])
        assert sha(qf)==case['temporal_queries_sha256']
        queries = read(qf)['queries']
        assert [q['query_id'] for q in queries]==[q['expression_id'] for q in md['episodes']]
        types,_ = prior.typed_candidates(bank)
        boxes = np.array([r.split(',')[2:6] for r in bank['lines']],float)
        boxes[:,2:] += boxes[:,:2]
        first = Path(bank['image_root'])/f'{obs[0,0]:06d}.png'
        with Image.open(first) as image:
            shape = list(image.size)
        end = int(obs[-1,0])
        mid = end//2
        args = v,obs,boxes,types,queries,c['masks'],shape
        rows = plan_lists(*args,end)
        assert [r for r in rows if r['frame']<=mid]==plan_lists(*args,mid)
        out[v] = dict(lists=rows,refs=c['refs'],queries_sha=sha(qf),size_image_sha=sha(first))
    assert len(out)==4 and all(c['lists'] for c in out.values()) and not guard
    p = OUT/'plan.json'
    write(p,dict(cases=out,source_sha=sha(source),GT_open_attempts=0))
    for part in (0,1):
        subset = {v:dict(lists=c['lists'][part::2]) for v,c in out.items()}
        write(OUT/f'part{part}'/'plan.json',dict(cases=subset,plan=sha(p),GT_open_attempts=0))
    print('SEALED', {v:[len(c['lists']),sum(len(r['tracks']) for r in c['lists'])] for v,c in out.items()},flush=True)


def worker(video,part):
    cv2.setNumThreads(1)
    prior.probe.worker(video,output=OUT/f'part{part}',arms=ARMS,render=render)


def launch():
    guard = gaze.generation_guard()
    clock = perf_counter()
    src = OUT/'plan.json'
    master = read(src)
    jobs = []
    for part in (0,1):
        part_file = OUT/f'part{part}'/'plan.json'
        part_data = read(part_file)
        assert part_data['plan']==sha(src) and part_data['GT_open_attempts']==0
        for v,row in part_data['cases'].items():
            assert row['lists']==master['cases'][v]['lists'][part::2]
            if row['lists']:
                jobs.append((v,part,part_file.parent/v/'sealed.json'))
    pending = [j for j in jobs if not j[2].exists()]
    if pending:
        snap = prior.probe.full.run.cold.snapshot
        live = snap()
        cards = sorted((k for k,r in live.items() if admitted(r)),
                       key=lambda k:(len(live[k]['jobs']),-int(live[k]['memory.free']),int(k)))
        assert cards, 'No A800 meets the 30 GiB admission floor'
        assignment = {k:pending[i::len(cards)] for i,k in enumerate(cards) if i<len(pending)}
        write(OUT/'admission.json',dict(plan=sha(src),snapshot=live,
              jobs={gpu:[[v,part] for v,part,_ in jobs] for gpu,jobs in assignment.items()}))

        def run(item):
            gpu,shards = item
            for v,part,_ in shards:
                assert admitted(snap()[gpu])
                with (OUT/f'worker_{v}_{part}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u','-m',MODULE,'worker',v,str(part)],check=True,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(len(assignment)) as pool:
            list(pool.map(run,assignment.items()))
    pins = {}
    for v,_,p in jobs:
        r = read(p)
        assert r['plan']==sha(p.parents[1]/'plan.json') and r['scores_sha']==sha(p.with_name('scores.json'))
        assert not r['GT_open_attempts'] and not r['teacher']['cache_hits'] and r['teacher']['backend_unmodified']
        pins[str(p)] = sha(p)
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(src),pins=pins,seconds=perf_counter()-clock,GT_open_attempts=0))


def admitted(row):
    return 'A800' in row['name'] and int(row['memory.free'])>=30*1024


def report():
    from scripts.a800_face_proxy_risk import truth

    src = OUT/'before_GT.json'
    seal = read(src)
    p = OUT/'plan.json'
    assert seal['plan']==sha(p) and not seal['GT_open_attempts']
    cases, costs, active = [], [], 0
    worker_seconds = 0.
    for path,h in seal['pins'].items():
        pin = Path(path)
        assert sha(pin)==h
        receipt = read(pin)
        worker_seconds += receipt['wall_seconds']
        score = pin.with_name('scores.json')
        assert sha(score)==receipt['scores_sha']
        v = pin.parent.name
        lists = read(pin.parents[1]/'plan.json')['cases'][v]['lists']
        data = {(a['frame_id'],a['query_id'],a['track_id']):a for a in read(score)}
        md = gaze.subset_metadata(TARGET,v)
        labels = truth(md,TARGET,v)
        ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
        obs = {tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
        for row in lists:
            f,q = row['frame'],row['query']['query_id']
            keys = [(f,q,t) for t in row['tracks']]
            groups = [data.pop(k) for k in keys]
            for a in groups:
                assert max(a['causal_frames'])<=f
                assert len({a['arms'][n]['prompt_sha256'] for n in ARMS})==1
                assert len({a['arms'][n]['tokens'] for n in ARMS})==1
                active += int(a['arms']['COVERED']['visual']!=a['arms']['BASE']['visual'])
            prob = {n:np.asarray([a['arms'][n]['prob'] for a in groups]) for n in ARMS}
            y = labels[ids[q],[obs[f,t] for t in row['tracks']]]
            cases.append(dict(video=v,side=row['side'],kind=row['kind'],track_ids=row['tracks'],
                              truth=y,counts=row['counts'],prob=prob))
        assert not data
        for n,c in receipt['costs'].items():
            costs.append([v,pin.parent.parent.name,receipt['physical_gpu'],n,c['samples'],c['tokens'],
                          c['forward'],c['wall'],receipt['teacher']['peak_allocated_bytes']/1024**3])
    groups = {'全部':cases}
    for tag in sorted({r['video'] for r in cases} | {f'{r["side"]}/{r["kind"]}' for r in cases}):
        groups[tag] = [r for r in cases if r['video']==tag or f'{r["side"]}/{r["kind"]}'==tag]
    results = {k:prior.probe.metrics(a,ARMS) for k,a in groups.items()}
    base,cover,sham = (results['全部'][n] for n in ARMS)
    passed = (cover['Brier'] <= min(base['Brier'],sham['Brier'])-.005
              and all(cover['matches'][d]>=max(sham['matches'][d],base['matches'][d]+1) for d in DIRECTIONS))
    rows = [[g,n,x['Brier'],x['macro_AUC'],x['TP'],x['FP'],x['FN'],*x['matches'].values()]
            for g,items in results.items() for n,x in items.items()]
    total = sum(len(r['track_ids']) for r in cases)
    matched = sum(int(r['truth'].sum()) for r in cases)
    ceiling = {d:sum(min(r['counts'][d],int(r['truth'].sum())) for r in cases) for d in DIRECTIONS}
    diagnostic = {}
    for d in DIRECTIONS:
        fixed = [min(len(r['truth']),r['counts'][d]+1) for r in cases]
        augmented = [dict(r,counts=dict(r['counts'],**{d:k})) for r,k in zip(cases,fixed,strict=True)]
        m = prior.probe.metrics(augmented,ARMS)
        diagnostic[d] = dict(
            new_rows=sum(k-r['counts'][d] for r,k in zip(cases,fixed,strict=True)),
            ceiling=sum(min(k,int(r['truth'].sum())) for r,k in zip(cases,fixed,strict=True)),
            matches={n:m[n]['matches'][d] for n in ARMS},
        )
    write(REPORT.with_suffix('.json'),dict(gate=passed,metrics=results,cost=costs,lists=len(cases),
          candidates=total,active=active,before_GT=sha(src),GT_open_attempts=0,matched=matched,
          ceiling=ceiling,teacher_calls=total*len(ARMS),seconds=seal['seconds'],worker_seconds=worker_seconds,
          post_hoc_one_additional_seat=diagnostic))
    text = [
        '# KITTI 周边抑制已覆盖身份',
        f'联合门槛通过情况为 {passed}。覆盖官方四段开发视频、{len(cases)} 个列表、{total} 个未覆盖候选。'
        f'{active} 个候选的已覆盖周边视野发生像素改变。两向固定人数均来自现有封存名单。',
        table(['范围','臂','Brier','列表 AUROC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],rows),
        table(['视频','分片','GPU','臂','调用','视觉位置','前向秒','臂墙钟秒','峰值分配 GiB'],costs),
        f'候选可匹配真值 {matched} 个，固定人数命中上界 C2 为 {ceiling["C2"]}，C5 为 {ceiling["C5"]}。'
        f'COVERED 相对 BASE 的 Brier 变化为 {cover["Brier"]-base["Brier"]:+.5f}，'
        '两向固定人数命中均未改变。原版已达此抽样名单的固定人数上界，'
        '因此这个名单无法检验更好的排序能否在原配额下增加命中。',
        '事后令每个名单的残余人数统一增加一个，仅用于检验有额外名额时的排序潜力。'
        '该结果不参与原门槛。',
        table(['方向','额外行数','BASE 命中','COVERED 命中','SHAM 命中','命中上界'],
              [[d,r['new_rows'],*(r['matches'][n] for n in ARMS),r['ceiling']]
               for d,r in diagnostic.items()]),
        f'真实调用 {total*len(ARMS)} 次，启动至封存墙钟 {seal["seconds"]:.2f} 秒。'
        f'八个 GPU 分片合计占用 {worker_seconds:.2f} 秒，含模型加载。'
        '冻结教师、零缓存、逐地址等视觉位置、生成 GT 打开零次、无未来帧。'
        '所有 GT 匹配在封存后独立执行。该试验报告四视频点估计，全量 HOTA 未测试。',
        'GPU 结果完整封存。首次报告因候选字段名称错误退出，修复后仅重新运行 CPU 评估。',
        f'[预登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(passed,results['全部'],flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('plan','worker','launch','report'))
    parser.add_argument('video',nargs='?')
    parser.add_argument('part',nargs='?',type=int)
    args = parser.parse_args()
    worker(args.video,args.part) if args.phase=='worker' else globals()[args.phase]()
