"""Causal SportsMOT detector confidence with fixed membership counts and paired controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_sports_generic_selection as generic
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_detector_history_20261203'
OUT = common.OUT.with_name(NAME)
REPORT = generic.REPORT.with_name(NAME)
gaze, read, write, sha, compact = common.gaze, common.read, common.write, common.sha, common.compact
fair = generic.fair
PAIRS = ('P', 'P_AT_FACE_POOLED', 'FACE_POOLED', 'FACE_POOLED_AT_P')
MODES = ('CURRENT', 'RECURSIVE', 'SHUFFLED')


def detector_quality(obs, confidence):
    """Score from live observations and completed one-frame forecasts of other tracks."""
    quality = {mode: np.empty(len(obs)) for mode in MODES}
    state, previous_frame = {}, None
    pooled = np.zeros(2)
    by_track = defaultdict(lambda: np.zeros(2))
    audit = Counter()
    for frame, cols in gaze.by_frame(obs).items():
        cols = cols[np.argsort(obs[cols, 1], kind='stable')]
        tracks = obs[cols, 1]
        current = (rankdata(confidence[cols]) - .5) / len(cols)
        if previous_frame != frame - 1:
            state.clear()
        history = np.array([state.get(track, (c, c))[1] for track, c in zip(tracks, current, strict=True)])
        for track, actual in zip(tracks, current, strict=True):
            if track in state:
                point, smoothed = state[track]
                d = smoothed - point
                update = np.array([d * (actual - point), d*d])
                pooled += update
                by_track[track] += update
                audit['completed'] += 1
        weights = []
        for track in tracks:
            cross = pooled - by_track[track]
            weights.append(np.clip((cross[0] + .5) / (cross[1] + 1.), 0., 1.))
        weights = np.asarray(weights)
        fused = current + weights * (history - current)
        quality['CURRENT'][cols] = current
        quality['RECURSIVE'][cols] = fused
        quality['SHUFFLED'][cols] = np.roll(fused, 1)
        audit['obs'] += len(cols)
        audit['history_weight'] += float(weights.sum())
        audit['live_score_ties'] += len(np.unique(current)) == 1
        state = dict(zip(tracks, zip(current, .75*history + .25*current, strict=True), strict=True))
        previous_frame = frame
    return quality, audit


def contract():
    generic.contract()
    obs = np.array([[1, 1], [1, 2], [2, 1], [2, 2], [3, 1], [3, 2], [5, 1], [5, 2]])
    confidence = np.array([.9, .2, .6, .7, .8, .4, .3, .9])
    quality, audit = detector_quality(obs, confidence)
    prefix, _ = detector_quality(obs[:6], confidence[:6])
    for mode in MODES:
        np.testing.assert_array_equal(quality[mode][:6], prefix[mode])
    np.testing.assert_array_equal(quality['CURRENT'][[0, 1, 6, 7]], quality['RECURSIVE'][[0, 1, 6, 7]])
    assert audit['completed'] == 4
    np.testing.assert_array_equal(quality['SHUFFLED'][2:4], quality['RECURSIVE'][2:4][::-1])
    identical, _ = detector_quality(obs, np.ones(len(obs)))
    assert all(np.array_equal(x, np.full(len(obs), .5)) for x in identical.values())
    print('PASS detector tie, prefix, gap, matured forecast and track-permutation contracts', flush=True)


def generate_unit(item):
    guard = gaze.generation_guard()
    t0 = perf_counter()
    source, digest, generic_digest = item
    original = Path(source)
    d, v = original.parts[-2:]
    seal = original/'sealed.json'
    max_seal = generic.OUT/'units'/d/v/'sealed.json'
    assert sha(seal) == digest and sha(max_seal) == generic_digest
    row, maximum = read(seal), read(max_seal)
    assert maximum['parent_sha'] == digest and not (row['GT_open_attempts'] or maximum['GT_open_attempts'])
    task = {x['method']:x for x in row['reference'] + row['tasks']}
    max_tasks = {x['method']:x for x in maximum['new'] + maximum['reused']}
    md = gaze.subset_metadata('SportsMOT', v)
    obs = np.asarray(md['videos'][v]['observations'])
    ids = np.asarray(generic.generic.expressions([x['query_text'] for x in md['episodes']])[0], dtype=int)
    scope = [v+'+'+md['episodes'][i]['expression_id'] for i in ids]
    assert scope == maximum['generic']
    qids = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    confidence = np.array([float(x.split(',')[6]) for x in md['videos'][v]['lines']])
    quality, audit = detector_quality(obs, confidence)
    early = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max())//2
    short, _ = detector_quality(obs[early], confidence[early])
    for mode in MODES:
        np.testing.assert_array_equal(quality[mode][early], short[mode])
    result, activity = {}, {}
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    nam, neutral = 'FACE_POOLED', np.zeros((len(ids),len(obs)), dtype=np.int8)
    raw_pool = Path(task[nam+'_RAW']['folder'])/'causal_scores.npy'
    assert sha(raw_pool) == row['score_pins'][str(raw_pool)]
    control = fair.budget.kd.OUT/'units'/row['costs']['FACE']['tag']/d/v
    assert sha(control/'sealed.json') == row['controls']['FACE']
    book = control/'FACE/answers.json'
    assert sha(book) == read(control/'sealed.json')['outputs']['FACE']['answers_sha']
    history, _ = fair.history(read(book), qids, control=True)
    pool_lock = generic.sports.direct_cells(obs, len(qids), history)[ids]
    masks = {m:gaze.mask_from_seal(Path(task[m]['folder']),md) for m in PAIRS}
    priors = {
        'P':fair.score_order(generic.sports.native_scores(d,v,md)[ids],masks['P'][ids],neutral,obs),
        nam:fair.score_order(np.load(raw_pool,mmap_mode='r')[ids],masks[nam][ids],neutral,obs),
    }
    card = {'unit':{'case':{'pair':d,'evaluated_video':v}}, 'baseline_sha':digest}
    for pairing in PAIRS:
        kind = pairing.split('_AT_')[0]
        prior = priors[kind]
        locked = pool_lock if kind == nam else np.zeros_like(neutral,dtype=bool)
        base = masks[pairing]
        donor = pairing.split('_AT_')[-1]
        np.testing.assert_array_equal(fair.project_framewise(prior,masks[donor][ids],obs),base[ids])
        tag = 'MAX__'+pairing
        result[tag] = max_tasks[tag]
        reference = gaze.mask_from_seal(Path(max_tasks[tag]['folder']),md)
        fixed, _ = generic.replay(obs,prior,base[ids],locked,strength=1.)
        np.testing.assert_array_equal(reference[ids],fixed)
        for mode in MODES:
            tag = mode+'__'+pairing
            changed, _ = generic.replay(obs,prior,base[ids],locked,strength=1.,quality=quality[mode])
            truncated, _ = generic.replay(obs[early],prior[:,early],base[ids][:,early],locked[:,early],
                                          strength=1.,quality=short[mode])
            np.testing.assert_array_equal(changed[:,early],truncated)
            activity[tag] = int(np.count_nonzero(changed!=fixed)//2)
            if np.array_equal(changed,fixed):
                result[tag] = max_tasks['MAX__'+pairing]
            else:
                full = base.copy()
                full[ids] = changed
                result[tag] = compact.save_mask(root/tag, md, full.ravel(), card, tag, task[pairing])
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=result,scope=scope,audit=dict(audit),
                                 activity=activity,seconds=perf_counter()-t0))


def generate():
    guard = gaze.generation_guard()
    t0 = perf_counter()
    parent, maximum = fair.OUT/'before_GT.json', generic.OUT/'before_GT.json'
    sources = {str(p):sha(p) for p in (parent,maximum)}
    fixed, continuity = read(parent), read(maximum)
    assert not (fixed['GT_open_attempts'] or continuity['GT_open_attempts'])
    assert continuity['parent_sha'] == sources[str(parent)]
    records = [(p,h,continuity['units'][str(generic.OUT/'units'/Path(p).parent.name/Path(p).name)])
               for p,h in sorted(fixed['units'].items())]
    assert len(records) == 90
    with ProcessPoolExecutor(12) as ex:
        units = dict(ex.map(generate_unit, records))
    assert len(units) == 90 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources=sources,seconds=perf_counter()-t0,GT_open_attempts=0))
    print('90 direction-videos sealed',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    start = perf_counter()
    index = OUT/'before_GT.json'
    master = read(index)
    assert not master['GT_open_attempts'] and all(sha(Path(p)) == h for p,h in master['sources'].items())
    units, metrics, comparisons = {}, {}, []
    by_group, audits, activity = defaultdict(list), defaultdict(Counter), defaultdict(Counter)
    receipts = {}
    with TemporaryDirectory(prefix='tta-sports-detector-history-',dir='/dev/shm') as scratch:
        tasks, pending = {},{}
        for file, digest in master['units'].items():
            assert sha(Path(file)) == digest
            unit = read(Path(file))
            d, v = unit['key'].split('/')
            units[d,v] = unit
            audits[d].update(unit['audit'])
            activity[d].update(unit['activity'])
            assert not unit['GT_open_attempts']
            for name, task in unit['tasks'].items():
                folder = Path(task['folder'])
                stamp = common.stamp_for(task)
                assert sha(stamp) == unit['pins'][name]
                if folder not in tasks:
                    entry = compact.rehydrate(task,Path(scratch)/sha(stamp)[:16])
                    tasks[folder] = entry
                    if stamp.name == 'packed.json':
                        if not common.context.balance.restore_official(task,entry):
                            pending[folder] = entry
                by_group[d,name].append(tasks[folder])
        official = evaluate_many(list(pending.values()),max_workers=24,use_cache=False) if pending else {}
        for folder,task in pending.items():
            compact.compact_official(task,dict(folder=str(folder)))
        for folder in tasks:
            f = folder/'official_metrics.json'
            if folder.is_relative_to(OUT):
                receipts[str(f)] = sha(f)
        cluster = {}
        for (d,name), group in sorted(by_group.items()):
            assert len(group) == 45 and sum(len(units[d,t['video']]['scope']) for t in group) == 105
            values, by_video, error = generic.sports.result(group)
            assert error == 0.
            cluster[d,name] = generic.budgets.clustered(by_video)
            tp,fp,fn,ass_sum = sum(generic.subset(t,set(units[d,t['video']]['scope'])) for t in group)
            det, ass = tp/np.maximum(tp+fp+fn,1), ass_sum/np.maximum(tp,1)
            metrics[d,name] = dict(values,generic_HOTA=100*np.sqrt(det*ass).mean(),
                                   generic_DetA=100*det.mean(),generic_AssA=100*ass.mean(),
                                   generic_TP50=int(tp[9]),generic_FP50=int(fp[9]))
        gates = {}
        for d in fair.SPORTS:
            draw = np.random.RandomState(0).randint(13,size=(2000,13))

            def compare(a,b):
                diff = metrics[d,a]['HOTA']-metrics[d,b]['HOTA']
                ha,hb = (generic.sports.hota(cluster[d,k][draw].sum(1)) for k in (a,b))
                comparisons.append([d,a,b,diff,*np.quantile(ha-hb,[.025,.975])])
                return diff

            for mode in ('MAX',*MODES):
                compare(mode+'__P_AT_FACE_POOLED',mode+'__FACE_POOLED')
                compare(mode+'__P',mode+'__FACE_POOLED_AT_P')
            focus = 'RECURSIVE__P_AT_FACE_POOLED'
            rank_gap = metrics[d,focus]['HOTA'] - metrics[d,'RECURSIVE__FACE_POOLED']['HOTA']
            reverse = metrics[d,'RECURSIVE__P']['HOTA'] - metrics[d,'RECURSIVE__FACE_POOLED_AT_P']['HOTA']
            gains = [compare(focus,m+'__P_AT_FACE_POOLED') for m in ('MAX','CURRENT','SHUFFLED')]
            gates[d] = min(gains)>0 and rank_gap>0 and reverse>=0
    receipt = OUT/'official_receipts.json'
    write(receipt,dict(predictions=sha(index),files=receipts,exact_recompute_error=0.))
    fields = ('HOTA','DetA','AssA','IDF1','generic_HOTA','generic_DetA','generic_AssA','generic_TP50','generic_FP50')
    rows = [[d,a,*[r[k] for k in fields],activity[d][a]] for (d,a),r in sorted(metrics.items())]
    timing = [master['seconds'],perf_counter()-start]
    write(REPORT.with_suffix('.json'),dict(values=rows,fields=fields,comparisons=comparisons,gates=gates,official=official,
          seal=sha(index),receipt=sha(receipt),audit=audits,seconds=timing,GT_open_attempts=0,new_gpu=0,new_teacher=0))
    doc = ['# SportsMOT 官方检测置信与因果轨迹历史',
           f'晋级 {all(gates.values())}。C3/C4 各 45 视频、466 表达，其中各 105 条泛称进入诊断。'
           '所有预测的逐帧选中人数、付费锁定成员和非泛称输出保持不变，半视频前缀重放一致。'
           '预测生成打开 GT 为 0，独立官方 TrackEval 复算误差为 0.0。',
           table(['方向','方法',*fields,'相对 MAX 换入行'],rows),
           table(['方向','方法','参照','HOTA 差','95%下界','95%上界'],comparisons),
           table(['方向','有效递推反馈','观测','历史权重均值','全帧置信同分的帧数'],
                 [[d,x['completed'],x['obs'],x['history_weight']/x['obs'],x['live_score_ties']] for d,x in sorted(audits.items())]),
           f'生成和封存 {timing[0]:.1f} 秒，独立官评及聚合 {timing[1]:.1f} 秒。新增教师、训练和 GPU 时间均为 0。'
           '结果适用于已使用的 DEV 视频。置信分数描述轨迹观测质量。',
           f'[事前登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gates,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
