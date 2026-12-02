"""Run the sparse student schedule with the canonical FACE PCD, from pixels to seal."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from scripts import a800_face_raw_reuse as raw
from scripts.a800_face_student_refresh_joined import fill_indices
from scripts.a800_face_measurement_tables import table

NAME = 'face_causal_pcd_refresh_20261202'
MODULE = 'scripts.a800_face_causal_pcd_refresh'
OUT = raw.OUT.with_name(NAME)
PUBLIC = raw.cold.primary.PUBLIC
VARIANTS = ('DENSE','REFRESH')
DIR = 'C2'
GPU = '0'
ROUTES = {DIR:GPU}
joined,cold,gaze = raw.joined,raw.cold,raw.gaze
read,write,sha = raw.read,raw.write,raw.sha
FORMAL_NAME = 'face_causal_pcd_refresh_kitti_cold_20261202'
FORMAL_CARDS = {'C1':('dance','3'),'C2':('kitti','0'),'C3':('sports','5')}


def refresh_features(direction, mode):
    guard = gaze.generation_guard()
    begin = perf_counter()
    root = joined.dest_for(direction,mode)
    source_path = root/'source/sealed.json'
    source = read(source_path)
    assert source['student4'] and not source['GT_open_attempts']
    plan = root/'refresh_plan.json'
    assert sha(plan)==source['refresh_plan_sha256']
    folder = Path(source['asset'])
    for name in ('observations.npy','pcd.npy','margin.npy','metadata.json','index.npy'):
        assert sha(folder/name)==source['hashes'][name]
    video = dict(cold.WATCH)[direction]
    target = gaze.PAIRS[direction][1]
    meta = gaze.subset_metadata(target,video)
    obs = np.asarray(meta['videos'][video]['observations'],dtype=np.int32)
    chosen = np.load(folder/'observations.npy')
    np.testing.assert_array_equal(chosen,obs[np.isin(obs[:,0],read(plan)['frames'])])
    queries = [q['expression_id'] for q in read(folder/'metadata.json')['queries']]
    assert queries==[e['expression_id'] for e in meta['episodes']]
    parents = fill_indices(obs,chosen)
    halfway = obs[:,0]<=(obs[:,0].max()+obs[:,0].min())//2
    early = chosen[chosen[:,0]<=obs[halfway][-1,0]]
    np.testing.assert_array_equal(parents[halfway],fill_indices(obs[halfway],early))
    np.testing.assert_array_equal(chosen[parents,1],obs[:,1])
    assert (chosen[parents,0]<=obs[:,0]).all()
    pcd = np.load(folder/'pcd.npy',mmap_mode='r').reshape(len(queries),len(chosen),768)
    mean = np.empty((len(chosen),768),dtype=np.float32)
    for start in range(0,len(chosen),32):
        chunk = slice(start,start+32)
        mean[chunk] = pcd[:,chunk].mean(axis=0,dtype=np.float64)
    aligned = mean[parents]
    dest = root/'appearance'
    dest.mkdir()
    np.save(dest/'features.npy',aligned)
    np.save(dest/'observations.npy',obs)
    np.save(dest/'valid.npy',np.any(aligned!=0,axis=1))
    scores = np.load(folder/'margin.npy',mmap_mode='r').reshape(len(queries),len(chosen))
    np.save(root/'held_margin.npy',scores[:,parents].ravel())
    sparse = joined.raw.export_face_rgb(direction,video,root/'sparse')
    expected = read(joined.raw.OUT/'units'/direction/'FACE_RGB'/'sealed.json')
    assert sparse['hashes']==expected['hashes'] and not guard
    if direction=='C3':
        from scripts import a800_face_team_side_diagnostic as side

        side_root = root/'side'
        with patch.object(side,'OUT',side_root):
            pin, digest = side.evidence(cold.benchmark_input(direction)['case'])
        assert sha(Path(pin))==digest
        write(side_root/'before_GT.json',dict(outputs={pin:digest},gt=0))
    write(root/'appearance.json',dict(asset=str(dest),feature_kind='CAUSAL_HELD_PCD_QUERY_MEAN',frames=source['frames'],
          observations=len(obs),anchors=len(chosen),GT_open_attempts=0,held_margin=sha(root/'held_margin.npy'),
          hashes={key:sha(dest/key) for key in ('features.npy','observations.npy','valid.npy')},
          sparse_colour=sparse,seconds=perf_counter()-begin,source_sha256=sha(source_path)))


def run_pair(item):
    direction,gpu = item
    paths = {}
    for mode in VARIANTS:
        joined.OUT = cold.OUT = OUT/mode
        options = source_options(mode)
        paths.update(joined.run_video((0,(direction,gpu)),modes=('F25',),module=MODULE,source_args=options,
                                     overlap_model_load=True,process_env={'FACE_PCD_REFRESH_VARIANT':mode,
                                       'FACE_PCD_REFRESH_CROSS':str(int(len(ROUTES)>1))}))
    return paths


def source_options(variant):
    flags = ('--reuse-language','--graph-decode','--graph-visual')
    return flags+('--student4',) if variant=='REFRESH' else flags


def launch():
    guard = gaze.generation_guard()
    for mode in VARIANTS:
        path = OUT/mode/'admission.json'
        if not path.exists():
            s = cold.snapshot()
            for gpu in ROUTES.values():
                assert cold.admitted(s[gpu]) and not s[gpu]['jobs'] and int(s[gpu]['memory.free'])>=45*1024
            write(path,dict(cards=ROUTES,snapshot=s,plan=sha(cold.primary.OUT/'plan.json')))
        else:
            assert read(path)['cards']==ROUTES
    with ProcessPoolExecutor(max_workers=len(ROUTES)) as pool:
        paths = {key:digest for bundle in pool.map(run_pair,ROUTES.items()) for key,digest in bundle.items()}
    assert not guard and len(paths)==2*len(ROUTES)
    tasks = [read(Path(p)/'sealed.json')['task'] for p in paths]
    write(OUT/'before_GT.json',dict(units=paths,tasks=tasks,GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    path = OUT/'before_GT.json'
    frozen = read(path)
    assert not frozen['GT_open_attempts'] and len(frozen['tasks'])==2
    values = {}
    prior = read(PUBLIC/'face_causal_raw_model_overlap_20261202.json')['by'][DIR]
    for mode in VARIANTS:
        base = OUT/mode/'units'/DIR/'F25'
        pin = base/'sealed.json'
        clock,record = read(base/'wall.json'),read(pin)
        assert clock['unit']==sha(pin)==frozen['units'][str(base)]
        assert clock['before']['index']==clock['after']['index']==GPU
        assert clock['fresh_source']==sha(base/'source/sealed.json')
        assert clock['fresh_appearance']==sha(base/'appearance.json')
        assert not record['GT_open_attempts'] and not record['teacher']['cache_hits'] and record['cost']['max_batch']<=4
        assert record['teacher']['teacher_weight_sha256']==prior['F25']['receipt']['teacher']['teacher_weight_sha256']
        values[mode] = dict(wall=clock,receipt=record,source=read(base/'source/sealed.json'))
        if mode=='REFRESH':
            a = read(base/'appearance.json')
            assert sha(base/'held_margin.npy')==a['held_margin'] and a['source_sha256']==clock['fresh_source']
    official = evaluate_many(frozen['tasks'],max_workers=8,use_cache=False)
    assert official['evaluated_tasks']==2 and not official['cache_hits']
    rows = []
    for mode,r in values.items():
        record,frames = r['receipt'],r['source']['frames']
        metrics,_,error = cold.result([record['task']])
        assert error==0
        r['metrics'] = metrics
        rows.append([mode,frames,record['calls'],record['cost']['tokens'],r['wall']['stages']['source'],
                     record['observed']['adapt_and_emit_sec'],r['wall']['wall_seconds'],metrics['HOTA']])
    a,b = rows
    saved,dh = a[-2]-b[-2],b[-1]-a[-1]
    passed = bool(dh>=-.25 and b[2]<=a[2] and b[3]<=a[3] and b[5]<4 and saved>=8)
    context = [prior[m]['wall']['wall_seconds']/b[-2] for m in ('FULL_SINGLE','FULL_FACE')]
    write(PUBLIC/(NAME+'.json'),dict(before_GT=sha(path),values=values,official=official,
          saved_seconds=saved,delta_hota=dh,passed=passed,historical_wall_ratios=context))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 原图的因果 PCD 有限刷新',
        'C2/0005 的 F25，两臂同 A800 0。唯一方法改变为按已到达 MOT 帧刷新原学生，并只向前继承 PCD 与分数。'
        '两臂实际购买问答，缓存命中与生成 GT 打开均为零。官方 HOTA 聚合复算为 0.0。',
        table(['模式','真实刷新帧','教师调用','视觉 token','源秒','适配和输出秒','端到端秒','HOTA'],rows),
        f'节省 {saved:.3f} 秒，HOTA 差 {dh:+.3f}，组件晋级 {passed}。'
        f'此前同卡满额单框、双视野墙钟除以本次新臂时间分别为 {context[0]:.3f}×、{context[1]:.3f}×。'
        '该历史比值用于量级参考，新一轮满额配对尚未运行。',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print('stage gate',passed,rows,flush=True)


def report_cross():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    path = OUT/'before_GT.json'
    frozen = read(path)
    assert not frozen['GT_open_attempts'] and len(frozen['tasks'])==4
    recorded = {}
    for mode in VARIANTS:
        for direction,gpu in ROUTES.items():
            root = OUT/mode/'units'/direction/'F25'
            pin = root/'sealed.json'
            w,r = read(root/'wall.json'),read(pin)
            assert w['unit']==sha(pin)==frozen['units'][str(root)]
            assert w['before']['index']==w['after']['index']==gpu
            assert w['fresh_source']==sha(root/'source/sealed.json') and w['fresh_appearance']==sha(root/'appearance.json')
            assert not r['GT_open_attempts'] and not r['teacher']['cache_hits'] and r['cost']['max_batch']<=4
            if mode=='REFRESH':
                assert sha(root/'held_margin.npy')==read(root/'appearance.json')['held_margin']
            recorded[direction,mode] = dict(wall=w,receipt=r,source=read(root/'source/sealed.json'))
    official = evaluate_many(frozen['tasks'],max_workers=10,use_cache=False)
    assert official['evaluated_tasks']==4 and not official['cache_hits']
    scores,passed,results = [],{},{}
    for d in ROUTES:
        cells = []
        for mode in VARIANTS:
            row = recorded[d,mode]
            w,r,source = row['wall'],row['receipt'],row['source']
            metrics,_,error = cold.result([r['task']])
            assert error==0
            row['metrics'] = metrics
            adapted = r['observed']['adapt_and_emit_sec']+r.get('readout',{}).get('seconds',0)
            cells.append([r['calls'],r['cost']['tokens'],adapted,w['wall_seconds'],metrics['HOTA']])
            scores.append([d,mode,source['frames'],source['graph_visual']['replays'],*cells[-1]])
            results[f'{d}/{mode}'] = row
        a,b = cells
        assert recorded[d,'DENSE']['receipt']['teacher']['teacher_weight_sha256']==recorded[d,'REFRESH']['receipt']['teacher']['teacher_weight_sha256']
        passed[d] = bool(b[-1]>=a[-1]-.25 and b[0]<=a[0] and b[1]<=a[1] and b[2]<4 and a[-2]-b[-2]>=8)
    name = OUT.name
    write(PUBLIC/(name+'.json'),dict(before_GT=sha(path),results=results,passed=passed,official=official))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join((
        '# Dance 与 SportsMOT 的原图 PCD 刷新复核',
        '各视频同物理 A800、独立空答案缓存、原 F25。Sports 两臂都包含相同队服读出，其耗时计入适配。'
        '单元预测先封存，再做无缓存官评，HOTA 复算误差为 0.0。',
        table(['方向','方式','解码刷新帧','骨干重放','教师调用','视觉 token','适配输出秒','墙钟秒','HOTA'],scores),
        f'各方向组件门槛 {passed}。时间包括原图源、外观、方法和进程开销。'
        '这里只比较全量和刷新 F25，正式对两类满额基线的配对仍需补齐。',
        f'[事前登记]({name}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(passed,scores,flush=True)


def launch_formal():
    guard = gaze.generation_guard()
    if DIR=='C2':
        assert read(PUBLIC/(NAME+'.json'))['passed']
    else:
        assert read(PUBLIC/'face_causal_pcd_refresh_cross_20261202.json')['passed'][DIR]
    joined.OUT = cold.OUT = OUT
    admission = OUT/'admission.json'
    if not admission.exists():
        s = cold.snapshot()
        assert cold.admitted(s[GPU]) and not s[GPU]['jobs'] and int(s[GPU]['memory.free'])>=45*1024
        write(admission,dict(cards=ROUTES,snapshot=s,plan=sha(cold.primary.OUT/'plan.json')))
    assert read(admission)['cards']==ROUTES
    paths = {}
    for mode in ('F15','FULL_SINGLE','F25','FULL_FACE','EARLY'):
        variant = 'REFRESH' if mode in cold.primary.TAGS else 'DENSE'
        gpu_state = cold.snapshot()[GPU]
        assert not gpu_state['jobs'], gpu_state
        paths.update(joined.run_video((0,(DIR,GPU)),modes=(mode,),module=MODULE,
                                     source_args=source_options(variant),overlap_model_load=True,
                                     process_env={'FACE_PCD_REFRESH_VARIANT':variant,'FACE_PCD_REFRESH_FORMAL':DIR}))
    assert not guard and len(paths)==len(cold.ARMS)
    write(OUT/'before_GT.json',dict(units=paths,tasks=[read(Path(p)/'sealed.json')['task'] for p in paths],
                                   GT_open_attempts=0))


def report_formal():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    path = OUT/'before_GT.json'
    frozen = read(path)
    assert not frozen['GT_open_attempts'] and len(frozen['tasks'])==len(cold.ARMS)
    results, requests = {}, {}
    for mode in cold.ARMS:
        root = OUT/'units'/DIR/mode
        clock, r = (read(root/n) for n in ('wall.json','sealed.json'))
        assert clock['unit']==sha(root/'sealed.json')==frozen['units'][str(root)]
        assert clock['before']['index']==clock['after']['index']==GPU
        assert not clock['before']['jobs'] and not clock['after']['jobs']
        assert clock['fresh_source']==sha(root/'source/sealed.json')
        assert clock['fresh_appearance']==sha(root/'appearance.json')
        assert not r['GT_open_attempts'] and not r['teacher']['cache_hits'] and r['cost']['max_batch']<=4
        assert r['answers_sha']==sha(root/'answers.json')
        if mode in cold.primary.TAGS:
            a = read(root/'appearance.json')
            assert sha(root/'held_margin.npy')==a['held_margin'] and a['source_sha256']==clock['fresh_source']
            adapt = r['observed']['adapt_and_emit_sec']+r.get('readout',{}).get('seconds',0)
        else:
            assert r['optimizer']['steps']==4800 and r['optimizer']['width']==9352
            requests[mode] = [a['request'] for a in read(root/'answers.json')]
            adapt = None
        results[mode] = dict(wall=clock,receipt=r,adapt_seconds=adapt)
    assert requests['FULL_SINGLE']==requests['FULL_FACE']
    assert len({r['receipt']['teacher']['teacher_weight_sha256'] for r in results.values()})==1
    official = evaluate_many(frozen['tasks'],max_workers=8,use_cache=False)
    assert official['evaluated_tasks']==len(cold.ARMS) and not official['cache_hits']
    rows, speed = [], {}
    for mode, item in results.items():
        metrics, _, error = cold.result([item['receipt']['task']])
        assert error==0
        item['metrics'] = metrics
        clock, r = item['wall'], item['receipt']
        seconds = clock['wall_seconds']
        adapt = item['adapt_seconds']
        ratios = [results[b]['wall']['wall_seconds']/seconds for b in ('FULL_SINGLE','FULL_FACE')] if adapt is not None else None
        if ratios is not None:
            speed[mode] = dict(vs_single=ratios[0],vs_dual=ratios[1],passed=min(ratios)>=2 and adapt<4)
        rows.append([mode,r['calls'],r['cost'].get('tokens',r['cost'].get('visual_tokens')),
                     clock['stages']['source'],adapt if adapt is not None else '—',seconds,metrics['HOTA'],
                     *([f'{v:.3f}×' for v in ratios] if ratios is not None else ['—','—'])])
    write(PUBLIC/(FORMAL_NAME+'.json'),dict(before_GT=sha(path),results=results,speed=speed,official=official))
    (PUBLIC/(FORMAL_NAME+'.md')).write_text('\n\n'.join((
        f'# {DIR} 三档预算与双满额基线的原图冷启动',
        f'{DIR}/{dict(cold.WATCH)[DIR]} 的五臂在同一张 A800 {GPU} 依次从原图运行，各用一份空教师答案缓存，批量上限 4。'
        '满额单框、满额双视野对相同地址提问，各用完整 9352 维和 4,800 步。低预算三臂使用同轨迹因果 PCD 刷新。'
        '全部预测先封存，再做无缓存官评，HOTA 复算误差为 0.0。端到端墙钟从启动子进程计到预测封存，未清除 OS 页缓存。',
        table(['臂','教师调用','视觉 token','源秒','适配和输出秒','端到端秒','HOTA','相对满额单框','相对满额双视野'],rows),
        f'两个比较都至少 2 倍且适配小于 4 秒的预算数 {sum(r["passed"] for r in speed.values())}/3。',
        f'[事前登记]({FORMAL_NAME if DIR=="C2" else "face_causal_pcd_refresh_sports_dance_cold_20261202"}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(speed,rows,flush=True)


def main():
    global OUT, ROUTES, DIR, GPU, FORMAL_NAME
    p = ArgumentParser()
    p.add_argument('job',choices=('launch','appearance','arm','report'))
    p.add_argument('direction',nargs='?',choices=('C1','C2','C3'))
    p.add_argument('mode',nargs='?',choices=cold.ARMS)
    p.add_argument('--preload',action='store_true')
    p.add_argument('--cross',action='store_true')
    p.add_argument('--formal-kitti',action='store_true')
    p.add_argument('--formal-direction',choices=tuple(FORMAL_CARDS))
    opts = p.parse_args()
    cross = opts.cross or os.environ.get('FACE_PCD_REFRESH_CROSS')=='1'
    formal = opts.formal_direction or ('C2' if opts.formal_kitti else os.environ.get('FACE_PCD_REFRESH_FORMAL'))
    assert not (cross and formal)
    if formal:
        DIR = 'C2' if formal=='1' else formal
        target, GPU = FORMAL_CARDS[DIR]
        ROUTES = {DIR:GPU}
        FORMAL_NAME = f'face_causal_pcd_refresh_{target}_cold_20261202'
        OUT = OUT.with_name(FORMAL_NAME)
        if opts.job in ('launch','report'):
            (launch_formal if opts.job=='launch' else report_formal)()
            return
    if cross:
        OUT = OUT.with_name('face_causal_pcd_refresh_cross_20261202')
        ROUTES = {'C1':'3','C3':'5'}
    if opts.job in ('launch','report'):
        report_cross() if opts.job=='report' and cross else globals()[opts.job]()
        return
    assert opts.direction in ROUTES
    direction, mode = opts.direction, opts.mode
    variant = os.environ['FACE_PCD_REFRESH_VARIANT']
    assert variant in VARIANTS
    joined.OUT = cold.OUT = OUT if formal else OUT/variant
    if opts.job=='appearance':
        if variant=='DENSE':
            if formal and direction=='C3':
                from scripts.a800_face_sports_uniform_cold import appearance

                appearance(mode)
            else:
                raw.canonical.appearance(direction,mode)
        else:
            refresh_features(direction,mode)
    else:
        held = joined.dest_for(direction,mode)/'held_margin.npy' if variant=='REFRESH' else None
        readout = None
        if direction=='C3':
            from scripts.a800_face_sports_uniform_cold import scene_readout

            readout = scene_readout
        raw.arm(direction,mode,opts.preload,held_margin=held,readout=readout)


if __name__=='__main__':
    main()
