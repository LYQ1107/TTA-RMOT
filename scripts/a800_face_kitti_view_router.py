"""Choose one whole-batch sensor causally, then score the sealed teacher replies."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_scene_roi_stream as views

NAME = 'face_kitti_view_router_20261202'
OUT = views.OUT.with_name(NAME)
ROUTES = ('GEOMETRY', 'SIZE', 'CONTEXT')
ARMS = (*views.MODES[1:], *ROUTES)
IDEAL = ('ORACLE_ROUTE','ORACLE_WITH_ORIGINAL')


def options(area, indexes, spatial, tracks):
    """Return the geometry-only choices for one batch before any answers arrive."""
    area = np.asarray(area)
    small = area[indexes] < np.median(area)
    available = len(set(tracks)) >= 2
    majority = lambda bits: int(np.count_nonzero(bits))*2 > len(indexes)
    return dict(GEOMETRY=available and majority(small & spatial),
                SIZE=available and majority(small), CONTEXT=available and majority(spatial))


def contract():
    area = [1, 2, 3, 4, 9]
    assert options(area, [0, 1, 4], [True, True, False], [10, 11, 12]) == dict.fromkeys(ROUTES, True)
    assert options(area, [0, 1, 4], [True, False, True], [10, 11, 12]) == {
        'GEOMETRY': False, 'SIZE': True, 'CONTEXT': True}
    assert options(area, [0, 0], [True, True], [10, 10]) == dict.fromkeys(ROUTES, False)
    assert options(area, [0, 2], [True, True], [10, 11]) == {
        'GEOMETRY': False, 'SIZE': False, 'CONTEXT': True}
    assert summary(np.array([True, False]),np.array([False, True]))['squared']==2
    print('PASS whole batch, strict majority, original IDs and per-frame area', flush=True)


def choices(bank, actions, semantics, stop=None):
    areas = defaultdict(dict)
    for (frame, track), line in zip(bank['observations'], bank['lines'], strict=True):
        if stop is None or frame <= stop:
            w, h = map(float, line.split(',')[4:6])
            areas[frame][track] = w*h
    selected = {}
    for frame, batch in actions.items():
        if stop is not None and frame > stop:
            continue
        tracks = [a['track_id'] for a in batch]
        keys = {track: i for i, track in enumerate(areas[frame])}
        selected[frame] = options(list(areas[frame].values()), [keys[track] for track in tracks],
                                  [semantics[a['query_id']] for a in batch], tracks)
    return selected


def seal_one(item):
    guard = views.generation_guard()
    c = item['case']
    d, video = c['pair'], c['evaluated_video']
    home = views.OUT/d/video
    root = OUT/d/video
    receipt = home/'sensor.json'
    sensor = views.read(views.OUT/'sensor_seal.json')
    assert not sensor['GT_open_attempts'] and sensor['units'][str(home)] == views.file_sha(receipt)
    collected = views.read(receipt)
    assert not collected['GT_open_attempts']
    paths = dict(ORIGINAL=Path(item['journal']), **{mode: home/(mode+'.json') for mode in views.SENSORS})
    hashes = dict(ORIGINAL=item['sha'], **collected['journals'])
    assert all(views.file_sha(path)==hashes[arm] for arm,path in paths.items())
    original = views.read(paths['ORIGINAL'])
    batches = views.frames(original)
    queries_path = Path(c['temporal_queries'])
    assert views.file_sha(queries_path) == c['temporal_queries_sha256']
    queries = views.read(queries_path)['queries']
    parsed = views.parse_v4_query_semantics([q['query_text'] for q in queries])
    semantic = {q['query_id']: bool(p['side'] or p['hdir']) for q,p in zip(queries,parsed,strict=True)}
    md = views.v.subset_metadata(views.TARGET, video)
    bank = md['videos'][video]
    picked = choices(bank,batches,semantic)
    cut = (min(batches)+max(batches))//2
    assert choices(bank,batches,semantic,cut)=={f: r for f,r in picked.items() if f<=cut}
    assert len(original) == item['calls']
    keys = [views.address(x) for x in original]
    scores = {}
    for arm, path in paths.items():
        ans = views.read(path)
        assert list(map(views.address,ans))==keys
        assert all(max(x['causal_frames'])<=x['frame_id'] for x in ans)
        scores[arm] = np.array([p['probability'] for p in ans])
    for arm in ROUTES:
        scores[arm] = np.where([picked[a['frame_id']][arm] for a in original], scores['ROI'], scores['PIXEL'])
    assert all(np.logical_and(x>=0,x<=1).all() for x in scores.values())
    costs = {arm: Counter() for arm in (*views.SENSORS,*ROUTES)}
    for frame, batch in batches.items():
        f = home/'answers'/f'{frame:06}.json'
        assert collected['files'][str(f)]==views.file_sha(f)
        r = views.read(f)
        assert not r['GT_open_attempts'] and r['visual_frames']==[frame]
        assert r['address']==[list(views.address(a)) for a in batch]
        for arm in costs:
            sensor_name = arm if arm in views.SENSORS else ('ROI' if picked[frame][arm] else 'PIXEL')
            costs[arm].update(r['modes'][sensor_name]['cost'])
            if sensor_name=='ROI':
                costs[arm].update(roi_frames=1, roi_calls=len(batch))
    assert not guard and all(x['queries']==len(keys) for x in costs.values())
    root.mkdir(parents=True,exist_ok=True)
    f = root/'fixed_address.json'
    views.atomic_json(f,dict(scores={k:v.tolist() for k,v in scores.items()},frames=picked,
                             addresses=keys,costs=costs,hashes=hashes,GT_open_attempts=0))
    return str(f),views.file_sha(f)


def generate():
    start = perf_counter()
    guard = views.generation_guard()
    source = views.OUT/'plan.json'
    src = views.read(source)
    assert not src['GT_open_attempts'] and len(src['cases'])==8
    with ProcessPoolExecutor(8) as pool:
        sealed = dict(pool.map(seal_one,src['cases']))
    assert not guard and len(sealed)==8
    views.atomic_json(OUT/'before_GT.json',dict(units=sealed,source=views.file_sha(source),
                                               GT_open_attempts=0,seconds=perf_counter()-start))
    print('sealed all eight whole-batch replay units',flush=True)


def summary(y, p):
    pick=p>.5
    return Counter(n=len(y),tp=int((y&pick).sum()),fp=int((~y&pick).sum()),fn=int((y&~pick).sum()),
                   squared=float(np.square(np.subtract(p,y,dtype=float)).sum()))


def score_one(item):
    from scripts.a800_face_proxy_risk import truth

    path, sha = item
    f = Path(path)
    assert views.file_sha(f)==sha
    record = views.read(f)
    assert not record['GT_open_attempts']
    d, video = f.parts[-3:-1]
    md = views.v.subset_metadata(views.TARGET,video)
    bank = md['videos'][video]
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    index = {tuple(o):i for i,o in enumerate(bank['observations'])}
    matched = truth(md,views.TARGET,video)
    positions = [(ids[q],index[frame,track]) for _,v,q,_,frame,track,_ in record['addresses'] if v==video]
    assert len(positions)==len(record['addresses'])
    y = matched[tuple(np.asarray(positions).T)]
    nums = np.asarray([r[4] for r in record['addresses']])
    p = {k:np.asarray(v) for k,v in record['scores'].items()}
    whole = {arm:summary(y,p[arm]) for arm in ARMS}
    local = {}
    for arm in ROUTES:
        chosen = np.array([record['frames'][str(n)][arm] for n in nums])
        local[arm] = {b:summary(y[chosen],p[b][chosen]) for b in ('ORIGINAL','PIXEL','ROI')}
    opt = {name:np.empty(len(y)) for name in IDEAL}
    equal = {name:np.zeros(len(y),bool) for name in views.SENSORS}
    for frame in sorted(set(nums)):
        ix = nums==frame
        actual = np.flatnonzero(ix)
        k = int((p['ORIGINAL'][ix]>.5).sum())
        for sensor in views.SENSORS:
            ordered = actual[np.argsort(-p[sensor][actual],kind='stable')]
            equal[sensor][ordered[:k]] = True
        for mode, arms in zip(IDEAL,(views.SENSORS, ('ORIGINAL',*views.SENSORS)),strict=True):
            best = min(arms,key=lambda arm:np.square(p[arm][ix]-y[ix]).sum())
            opt[mode][ix] = p[best][ix]
    whole.update({mode:summary(y,bits) for mode,bits in opt.items()})
    fixed = {sensor:summary(y,bits) for sensor,bits in equal.items()}
    assert all(m['tp']+m['fp']==whole['ORIGINAL']['tp']+whole['ORIGINAL']['fp'] for m in fixed.values())
    return dict(pair=d,video=video,costs=record['costs'],same_frames=local,metrics=whole,fixed_count=fixed)


def evaluate():
    start = perf_counter()
    receipt = OUT/'before_GT.json'
    pin = views.read(receipt)
    assert not pin['GT_open_attempts'] and len(pin['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(score_one,pin['units'].items()))
    by_pair = {}
    table = []
    paired = []
    counts = []
    for d in views.DIRECTIONS:
        chosen = [x for x in units if x['pair']==d]
        metrics = defaultdict(Counter)
        cost = defaultdict(Counter)
        local = defaultdict(lambda:defaultdict(Counter))
        fixed = defaultdict(Counter)
        for x in chosen:
            for k,v in x['metrics'].items():
                metrics[k].update(v)
            for k,v in x['costs'].items():
                cost[k].update(v)
            for k,arms in x['same_frames'].items():
                for b,v in arms.items():
                    local[k][b].update(v)
            for k,v in x['fixed_count'].items():
                fixed[k].update(v)
        assert {v['n'] for v in metrics.values()}=={5228}
        for arm in (*ARMS,*IDEAL):
            m = metrics[arm]
            c = cost.get(arm,{})
            table.append([d,arm,m['n'],m['tp'],m['fp'],m['fn'],m['squared']/m['n'],
                          c.get('roi_calls'),c.get('encoder_tokens'),c.get('visual_tokens'),c.get('seconds')])
        for arm,records in local.items():
            for mode,m in records.items():
                paired.append([d,arm,mode,m['n'],m['tp'],m['fp'],m['squared']/m['n'] if m['n'] else None])
        active, pixel = metrics['GEOMETRY'],metrics['PIXEL']
        passed = bool(active['squared']<pixel['squared'] and active['tp']>=pixel['tp'])
        for arm,m in [('ORIGINAL',metrics['ORIGINAL']),*fixed.items()]:
            counts.append([d,arm,m['tp']+m['fp'],m['tp'],m['fp'],m['fn']])
        by_pair[d] = dict(metrics=metrics,cost=cost,same_frames=local,pass_gate=passed,fixed_count=fixed)
    passed = all(x['pass_gate'] for x in by_pair.values())
    report = views.PUBLIC/NAME
    views.atomic_json(report.with_suffix('.json'), dict(seal=str(receipt),sha256=views.file_sha(receipt),
                       passed=passed, units=units, pairs=by_pair,GT_open_attempts=0,new_calls=0,
                       seconds=perf_counter()-start))
    report.with_suffix('.md').write_text(
        '# KITTI 同地址的整批视野选择\n\n'+
        f"两方向固定地址的晋级门槛{'通过' if passed else '未通过'}。所有分数来自已封存的冻结教师回答。"
        '合计 10,456 条地址，新增调用和 GPU 为零。任何 HOTA 改善需要单独用完整跟踪验证。\n\n'+
        views.table(['方向','方式','问答','TP','FP','FN','Brier','ROI 问答','图像塔 token','语言视觉 token',
                     '组件秒估计'], table)+
        '\n\n下表仅在各路由实际选择 ROI 的相同地址上比较三种观察。\n\n'+
        views.table(['方向','选择规则','视野','问答','TP','FP','Brier'], paired)+
        '\n\n补充拆分保持每帧原答复肯定数，按其余传感器的软分选相同数量。'
        '这一诊断按整批问题读取信号。跟踪名单仍按每句单独决策。\n\n'+
        views.table(['方向','排序来源','原肯定数','TP','FP','FN'], counts)+
        '\n\nORACLE_ROUTE 使用独立评测真值选择每帧较低 Brier，仅报告理想选择空间。'
        'ORACLE_WITH_ORIGINAL 把正式原答也放入候选。三条流均保持相同地址。'
        '组件估算复用同一 A800 上已记录的整批物理时间，不代表端到端重新实测。'
        'KITTI 四段 DEV 只报告点估计。每个视频的前半段选择独立复现，生成 GT 打开为 0。 '
        '[事前口径](face_kitti_view_router_20261202_PROTOCOL.md)\n',encoding='utf-8')
    print('pass_gate',passed,'table',table,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
