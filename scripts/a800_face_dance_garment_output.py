"""Test whether matched teacher evidence improves complete Dance output masks."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_garment_parts as parts
from scripts import a800_face_dance_wardrobe_count as parent
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_garment_output_20261203'
OUT = parent.OUT.with_name(NAME)
PUBLIC = parent.PUBLIC
gaze, read, sha, write = parent.gaze, parent.read, parent.sha, parent.write
ARMS = ('TEXT', 'FOVEA', 'RAW90')
BASELINE = ('BASE', *ARMS)


def apply(obs, base, paid, alternate):
    tracks, cols = np.unique(obs[:,1],return_inverse=True)
    locations = {track: i for i,track in enumerate(tracks)}
    latest = np.zeros((4,len(base),len(tracks)))
    by_frame = defaultdict(list)
    for f,q,track,_,p in paid:
        by_frame[f].append((q,track,p))
    outputs = {m:np.empty_like(base) for m in ('ORIG',*ARMS)}
    cover = 0
    thresholds = np.array([.5,.5,.5,.9])[:,None,None]
    for frame, ix in gaze.by_frame(obs).items():
        for q,track,p in by_frame[frame]:
            key = frame,q,track
            evidence = alternate.get(key,(p,p))
            cover += key in alternate
            latest[:,q,locations[track]] = p,*evidence,p
        gate = (latest > thresholds).any(2)
        for name, enabled in zip(outputs,gate,strict=True):
            outputs[name][:,ix] = base[:,ix] & enabled[:,None]
    return outputs,cover


def contract():
    obs = np.array([[1,1],[1,2],[2,1],[2,2],[4,1]])
    base = np.array([[True,False,True,True,True]])
    evidence = [(1,0,1,'CROP',.7),(2,0,1,'CROP',.1),(2,0,2,'CROP',.98)]
    alternate = {(1,0,1):(.2,.9),(2,0,2):(.9,.2)}
    outputs, seen = apply(obs,base,evidence,alternate)
    assert np.array_equal(outputs['ORIG'],base) and seen == 2
    np.testing.assert_array_equal(outputs['TEXT'],[[False,False,True,True,True]])
    np.testing.assert_array_equal(outputs['FOVEA'],[[True,False,False,False,False]])
    np.testing.assert_array_equal(outputs['RAW90'],outputs['TEXT'])
    prefix = apply(obs[:4],base[:,:4],evidence,alternate)[0]
    assert all(np.array_equal(z,outputs[m][:,:4]) for m,z in prefix.items())
    print('PASS teacher replacement, untouched cue, literal threshold and prefix',flush=True)


def probes():
    manifests, evidence = {}, defaultdict(dict)
    for suffix, total in (('',246),('_CONFIRM',674)):
        root = parts.OUT.with_name(parts.NAME+suffix)
        master = root/'before_GT.json'
        seal = read(master)
        assert not seal['GT_open_attempts'] and len(seal['outputs']) == 25
        assert seal['plan'] == sha(root/'plan.json')
        if suffix:
            assert read(root/'plan.json')['excluded_plan_sha'] == sha(parts.OUT/'plan.json')
        manifests[str(master)] = sha(master)
        n = 0
        for path, pin in seal['outputs'].items():
            source = Path(path)
            assert sha(source) == pin
            answer = read(source)
            assert not answer['GT_open_attempts'] and answer['plan'] == seal['plan']
            known = evidence[source.stem]
            for row in answer['answers']:
                k = row['t'],row['q'],row['track']
                assert k not in known
                scores = row['scores']
                assert all(scores[a]['visual_tokens'] == 100 and answer['weight'] == scores[a]['frozen_weight_sha256']
                           for a in parts.ARMS)
                known[k] = tuple(scores[a]['p_both'] for a in parts.ARMS[1:])
                n += 1
        assert n == total
    assert len(evidence) == 25
    return manifests,evidence


def generate_unit(job):
    path,digest,evidence = job
    guard = gaze.generation_guard()
    assert sha(Path(path)) == digest
    unit = read(Path(path))
    d,v,model,target,md,obs,base,_ = parent.archive.bank(unit['prior'])
    source,pin = next(iter(unit['inputs'].items()))
    assert sha(Path(source)) == pin and not unit['GT_open_attempts']
    paid = read(Path(source))['paid']
    assert len(paid) == unit['prior']['calls']
    out, cover = apply(obs,base,paid,evidence[v])
    assert np.array_equal(out['ORIG'],base)
    cutoff = unit['cut']
    first = obs[:,0] <= cutoff
    prefix_paid = [r for r in paid if r[0] <= cutoff]
    truncated,_ = apply(obs[first],base[:,first],prefix_paid,evidence[v])
    folder = OUT/d/v
    pins, tasks = {}, {}
    for arm in ARMS:
        np.testing.assert_array_equal(truncated[arm],out[arm][:,first])
        assert not (out[arm] & ~base).any()
        dest = folder/arm
        gaze.seal_mask(dest,md,out[arm].ravel(),method=arm,model=model,target=target,
                       GT_open_attempts=0,extra=dict(input_unit_sha=digest,causal_prefix=True))
        pins[arm] = sha(dest/'predictions_seal.json')
        tasks[arm] = dict(pair=d,video=v,method=arm,folder=str(dest))
    assert not guard
    result = folder/'sealed.json'
    write(result,dict(d=d,v=v,prior=unit['prior'],sources={path:digest},cover=cover,
                      total=len(paid),pins=pins,tasks=tasks,GT_open_attempts=0))
    return str(result),sha(result)


def generate():
    guard = gaze.generation_guard()
    contract()
    source = parent.OUT/'before_GT.json'
    prior = read(source)
    assert not prior['GT_open_attempts'] and len(prior['units']) == 50
    manifests, evidence = probes()
    start = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        pins = dict(pool.map(generate_unit,[(p,h,evidence) for p,h in prior['units'].items()]))
    assert len(pins) == 50 and not guard
    write(OUT/'before_GT.json',dict(units=pins,source=sha(source),probes=manifests,
                                  generation_seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(pins)*len(ARMS),'complete original-clock predictions',flush=True)


def matching(unit):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    _,_,_,_,md,_,base,_ = parent.archive.bank(unit['prior'])
    present,_,truth = label_presence(md,unit['v'])
    def inventory(mask):
        return dict(empty_rows=int(mask[~present].sum()),
                    no_output_present=int((present & ~mask.any(1)).sum()),
                    kept_truth=int((mask & truth).sum()),
                    dropped_truth=int((base & truth & ~mask).sum()))
    counts = dict(BASE=inventory(base))
    for arm,task in unit['tasks'].items():
        counts[arm] = inventory(gaze.mask_from_seal(Path(task['folder']),md))
    return counts


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    tic = perf_counter()
    master = OUT/'before_GT.json'
    manifest = read(master)
    assert not manifest['GT_open_attempts'] and manifest['source'] == sha(parent.OUT/'before_GT.json')
    assert all(sha(Path(path)) == pin for path,pin in manifest['probes'].items())
    instructions, tasks = [], []
    for path,digest in manifest['units'].items():
        assert sha(Path(path)) == digest
        unit = read(Path(path))
        assert not unit['GT_open_attempts']
        for arm,task in unit['tasks'].items():
            folder=Path(task['folder'])
            assert unit['pins'][arm] == sha(folder/'predictions_seal.json')
            gaze.verify_predictions(folder)
            tasks.append(task)
        instructions.append(unit)
    assert len(tasks) == 150 and len(instructions) == 50
    receipts = evaluate_many(tasks,max_workers=16,use_cache=False)
    with ProcessPoolExecutor(10) as pool:
        membership = {(u['d'],u['v']):z for u,z in zip(instructions,pool.map(matching,instructions),strict=True)}

    official = {}
    for task in tasks:
        folder = Path(task['folder'])
        receipt = folder/'official_completion.json'
        completed = read(receipt)
        assert completed['status'] == 'PASS' and completed['prediction_seal_sha256'] == sha(folder/'predictions_seal.json')
        assert completed['detailed_sha256'] == sha(folder/'results/pedestrian_detailed.csv')
        official[str(receipt)] = sha(receipt)
    write(OUT/'official_receipts.json',dict(master=sha(master),receipts=official))

    reference = read(PUBLIC/(parent.NAME+'.json'))
    tables, paired, budgets, gates, counts = {},{},{},{},{}
    for d in parent.DIRECTIONS:
        cases = [u for u in instructions if u['d'] == d]
        assert len(cases) == 25
        budgets[d] = dict(paid=sum(u['total'] for u in cases),changed=sum(u['cover'] for u in cases))
        assert budgets[d]['paid'] == 883
        tables[d], counts[d], clusters = {}, {}, defaultdict(dict)
        for arm in BASELINE:
            work = [dict(u['prior']['task'],method='BASE') if arm=='BASE' else u['tasks'][arm] for u in cases]
            tables[d][arm],per_video,error = result(work)
            assert error == 0.
            for v,z in per_video.items():
                clusters[v][arm] = z
            entries = [membership[d,u['v']][arm] for u in cases]
            counts[d][arm]={key:sum(z[key] for z in entries) for key in entries[0]}
        assert tables[d]['BASE'] == reference['metrics'][d]['BASE']
        comparisons = [(m,'BASE') for m in ARMS] + [('TEXT','RAW90'),('TEXT','FOVEA')]
        paired[d] = {f'{a}-{b}':parent.archive.intervals(clusters,a,b,False) for a,b in comparisons}
        gates[d] = dict(positive_ci=paired[d]['TEXT-BASE']['ci95'][0] > 0,
                        above_raw90=paired[d]['TEXT-RAW90']['delta'] > 0,
                        preserves_recall=tables[d]['TEXT']['DetRe'] >= tables[d]['BASE']['DetRe']-1.)
    data = dict(scores=tables, comparisons=paired, membership=counts, budgets=budgets, gates=gates,
                pass_gate=all(all(z.values()) for z in gates.values()), generation=manifest['generation_seconds'],
                evaluation=perf_counter()-tic, official=receipts, prediction_sha=sha(master),
                official_sha=sha(OUT/'official_receipts.json'),new_calls=0,gpu_hours=0,
                GT_open_attempts=0,max_recompute_error=0.)
    write(PUBLIC/(NAME+'.json'),data)
    report(data)
    print('RESULT', {d:{a:z['HOTA'] for a,z in r.items()} for d,r in tables.items()},gates,flush=True)


def report(data):
    keys = ('HOTA','DetA','AssA','IDF1','DetRe','TP50','FP50','rows')
    lines = [
        '# Dance 分部件观察的完整输出验证',
        '正式候选与已选名单上的许可干预，两向各 25 视频和 425 个查询。' +
        ('通过两向归因门槛，进入实时等量验证。' if data['pass_gate'] else
         '未通过两向归因门槛，保留原正式结果。'),
        table(['方向','方法',*keys,'空表达行','未输出的有目标表达','移除的真匹配'],
              [[d,m,*[z[k] for k in keys],*[data['membership'][d][m][k] for k in
                 ('empty_rows','no_output_present','dropped_truth')]]
               for d,rows in data['scores'].items() for m,z in rows.items()]),
        table(['方向','比较','HOTA 差','视频聚类 95% 区间'],
              [[d,a,z['delta'],ci(z['ci95'])] for d,rows in data['comparisons'].items() for a,z in rows.items()]),
        table(['方向','总付费地址','可替代地址','TEXT 比 BASE 下界为正','TEXT 高于 RAW90','DetRe 损失至多 1'],
              [[d,*[data['budgets'][d][k] for k in ('paid','changed')],
                *['通过' if a else '未过' for a in g.values()]] for d,g in data['gates'].items()]),
        '物理录像成对重采样 2,000 次，seed 0。GT 仅用于独立离线归因。固定原时钟与正式 BASE 已选框，'
        '验证这些观测能否抑制错误许可。未被 BASE 选中的候选没有输出入口。本次预算对比为原观测的等视觉费替换，'
        '没有记录完整在线主动选址的新增时间。',
        f'150 套结果先封存后独立官评，复算误差 0。新增 GPU 和教师调用为 0。'
        f'CPU 生成 {data["generation"]:.2f} 秒，官评与离线诊断 {data["evaluation"]:.2f} 秒。',
        f'全部预测与收据保存在 `{OUT}`。',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().stage]()
