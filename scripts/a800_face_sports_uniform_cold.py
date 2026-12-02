"""Time the identical causal jersey readout on all five fresh A800 arms."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from scripts import a800_face_raw_reuse as raw
from scripts import a800_face_sports_uniform_fair as fair
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_uniform_cold_20261202'
MODULE = 'scripts.a800_face_sports_uniform_cold'
DIRECTION = 'C3'
TARGET = 'SportsMOT'
VIDEO = dict(raw.cold.WATCH)[DIRECTION]
OUT = raw.OUT.with_name(NAME)
PUBLIC = raw.cold.primary.PUBLIC
REFERENCE = PUBLIC / 'face_causal_raw_model_overlap_20261202.json'
joined, cold, gaze = raw.joined, raw.cold, raw.gaze
read, write, sha = raw.read, raw.write, raw.sha
partition = fair.partition


def mask_hash(mask):
    return sha256(np.packbits(mask.ravel())).hexdigest()


def inputs(meta, video, mode, answers, colour_root):
    episodes = meta['episodes']
    rules = partition.parsed([episode['query_text'] for episode in episodes])
    ids = {episode['expression_id']: i for i, episode in enumerate(episodes)}
    obs = np.asarray(meta['videos'][video]['observations'])
    with patch.object(partition.chroma, 'OUT', colour_root):
        colour = partition.chroma.Reader(dict(target=TARGET, evaluated_video=video))
    np.testing.assert_array_equal(colour.obs, obs)
    times = colour.times[colour.index]
    assert (times <= obs[:, 0]).all()
    history, events = fair.history(answers, ids, control=mode not in cold.primary.TAGS)
    fixed = fair.scene.sports.direct_cells(obs, len(ids), history)
    return obs, colour, times, fixed, events, rules


def scene_readout(meta, video, mode, dest, predicted, answers):
    start = perf_counter()
    obs, colour, times, fixed, _, rules = inputs(meta, video, mode, answers, dest / 'sparse')
    before = np.asarray(predicted, dtype=bool).reshape(len(meta['episodes']), len(obs))
    after, usage = partition.replay(obs, before, fixed, None, colour.hist, colour.index,
                                    times, None, rules, scene_only=True)
    np.testing.assert_array_equal(after[fixed], before[fixed])
    measurement = dict(scope=len(rules), colour_sha256=colour.sha, usage=dict(usage),
                       baseline_mask_sha256=mask_hash(before),
                       added=int((after & ~before).sum()), dropped=int((before & ~after).sum()))
    measurement['seconds'] = perf_counter() - start
    return after, measurement


def contract():
    guard = gaze.generation_guard()
    partition.contract()
    meta = gaze.subset_metadata(TARGET, VIDEO)
    refs = read(REFERENCE)['by'][DIRECTION]
    colour_root = Path(refs['F25']['receipt']['task']['folder']).parent / 'sparse'
    rows = {}
    for mode in cold.ARMS:
        old = refs[mode]['receipt']
        folder = Path(old['task']['folder'])
        answers = read(folder.parent / 'answers.json')
        base = gaze.mask_from_seal(folder, meta)
        obs, colour, times, fixed, events, rules = inputs(meta, VIDEO, mode, answers, colour_root)
        full = partition.replay(obs, base, fixed, base, colour.hist, colour.index, times, events, rules)[0]
        scene, _ = partition.replay(obs, base, fixed, None, colour.hist, colour.index,
                                    times, None, rules, scene_only=True)
        np.testing.assert_array_equal(scene, full['SCENE_SET'])
        early = obs[:, 0] <= np.median(obs[:, 0])
        prefix, _ = partition.replay(obs[early], base[:, early], fixed[:, early], None,
                                     colour.hist, colour.index[early], times[early], None, rules,
                                     scene_only=True)
        np.testing.assert_array_equal(scene[:, early], prefix)
        np.testing.assert_array_equal(scene[fixed], base[fixed])
        rows[mode] = dict(base=mask_hash(base), enhanced=mask_hash(scene), scope=len(rules),
                          colour_sha256=colour.sha)
    assert not guard
    write(OUT / 'contract.json', dict(GT_open_attempts=0, previous=sha(REFERENCE), arms=rows))
    print('Five-arm exact parity, causal prefix and paid-cell checks passed', flush=True)


def appearance(mode):
    raw.canonical.appearance(DIRECTION, mode)
    if mode in cold.primary.TAGS:
        return
    guard = gaze.generation_guard()
    base = joined.dest_for(DIRECTION, mode)
    path = base / 'appearance.json'
    features = read(path)
    sparse = joined.raw.export_face_rgb(DIRECTION, VIDEO, base / 'sparse')
    reference = read(joined.raw.OUT / 'units' / DIRECTION / 'FACE_RGB/sealed.json')
    assert sparse['hashes'] == reference['hashes'] and not guard
    write(path, dict(features, sparse_colour=sparse))


def launch():
    guard = gaze.generation_guard()
    prior = read(REFERENCE)['by'][DIRECTION]
    gpu = prior['F25']['wall']['before']['index']
    admission = OUT / 'admission.json'
    assert read(OUT / 'contract.json')['previous'] == sha(REFERENCE)
    if not admission.exists():
        snapshot = cold.snapshot()
        assert cold.admitted(snapshot[gpu])
        write(admission, dict(cards={DIRECTION: gpu}, snapshot=snapshot,
                              plan=sha(cold.primary.OUT / 'plan.json')))
    units = joined.run_video((2, (DIRECTION, gpu)), module=MODULE, overlap_model_load=True,
                             source_args=('--reuse-language', '--graph-decode', '--graph-visual'))
    assert not guard and len(units) == len(cold.ARMS)
    write(OUT / 'before_GT.json', dict(units=units, GT_open_attempts=0,
          tasks=[read(Path(path) / 'sealed.json')['task'] for path in units]))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    manifest = OUT / 'before_GT.json'
    seal = read(manifest)
    contract = read(OUT / 'contract.json')['arms']
    prev = read(REFERENCE)['by'][DIRECTION]
    assert not seal['GT_open_attempts'] and len(seal['tasks']) == len(cold.ARMS)
    records = {}
    requests = {}
    for task in seal['tasks']:
        mode = task['method']
        base = Path(task['folder']).parent
        pin = base / 'sealed.json'
        wall, receipt = read(base / 'wall.json'), read(pin)
        assert seal['units'][str(base)] == wall['unit'] == sha(pin)
        assert wall['fresh_appearance'] == sha(base / 'appearance.json')
        assert wall['fresh_source'] == sha(base / 'source/sealed.json')
        assert wall['before']['index'] == wall['after']['index'] == prev[mode]['wall']['before']['index']
        assert raw.signature(receipt, mode) == raw.signature(prev[mode]['receipt'], mode)
        token_key = 'tokens' if mode in cold.primary.TAGS else 'visual_tokens'
        assert receipt['cost'][token_key] == prev[mode]['receipt']['cost'][token_key]
        assert receipt['readout']['baseline_mask_sha256'] == contract[mode]['base']
        assert receipt['readout']['colour_sha256'] == contract[mode]['colour_sha256']
        enhanced = gaze.mask_from_seal(Path(task['folder']), gaze.subset_metadata(TARGET, VIDEO))
        assert mask_hash(enhanced) == contract[mode]['enhanced']
        assert receipt['GT_open_attempts'] == receipt['teacher']['cache_hits'] == 0
        assert receipt['cost']['max_batch'] <= 4
        if mode not in cold.primary.TAGS:
            assert receipt['optimizer']['steps'] == 4800 and receipt['optimizer']['width'] == 9352
            requests[mode] = [row['request'] for row in read(base / 'answers.json')]
        records[mode] = dict(wall=wall, receipt=receipt)
    assert requests['FULL_SINGLE'] == requests['FULL_FACE']
    official = evaluate_many(seal['tasks'], max_workers=10, use_cache=False)
    assert official['evaluated_tasks'] == 5 and not official['cache_hits']
    rows, ratios = [], []
    for mode in cold.ARMS:
        record = records[mode]
        receipt, wall = record['receipt'], record['wall']
        metrics, _, error = cold.result([receipt['task']])
        assert error == 0
        record.update(metrics=metrics, aggregation_error=error)
        readout = receipt['readout']['seconds']
        adapted = receipt['observed']['adapt_and_emit_sec'] + readout if receipt['observed'] else None
        record['adaptation_with_readout_seconds'] = adapted
        rows.append([mode, f"{wall['wall_seconds']:.3f}", receipt['calls'], f'{readout:.3f}',
                     f'{adapted:.3f}' if adapted is not None else '—', metrics['HOTA'],
                     metrics['HOTA'] - prev[mode]['metrics']['HOTA']])
    for mode in cold.ARMS[:3]:
        w = records[mode]['wall']['wall_seconds']
        ratios.append([mode, *(records[m]['wall']['wall_seconds'] / w for m in cold.ARMS[-2:])])
    write(PUBLIC / (NAME + '.json'), dict(prediction_manifest_sha256=sha(manifest), official=official,
          by=records, ratios=ratios, reference_sha256=sha(REFERENCE), contract=contract))
    (PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# SportsMOT 因果队服读出的同卡冷启动',
        f'C3 / {VIDEO} 固定 DEV 视频。五臂从原图启动，运行同一因果队服读出并保留各自已付费问答约束。'
        '教师缓存命中与生成 GT 打开均为 0。逐臂问答和视觉 token 数与无队服读出的基准精确一致。'
        '两个满额对照仍为 9,352D、4,800 步，并使用相同提问地址。',
        table(['配置','原图至封存秒','调用','队服读出秒','适配含读出秒','HOTA','较该臂原版 HOTA'], rows),
        table(['配置','相对满额单框','相对满额双视野'], ratios),
        '五臂先封存，再以无评测缓存的官方 TrackEval 评测。全部 HOTA 聚合复算误差为 0.0。'
        '本次测量覆盖一段 SportsMOT 视频，六方向总体结果沿用对应的独立全量报告。',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    )) + '\n', encoding='utf-8')


def main():
    parser = ArgumentParser()
    parser.add_argument('job', choices=('contract','launch','appearance','arm','report'))
    parser.add_argument('direction', nargs='?', choices=(DIRECTION,))
    parser.add_argument('mode', nargs='?', choices=cold.ARMS)
    parser.add_argument('--preload', action='store_true')
    args = parser.parse_args()
    joined.OUT = cold.OUT = OUT
    if args.job == 'appearance':
        appearance(args.mode)
    elif args.job == 'arm':
        raw.arm(args.direction, args.mode, args.preload, readout=scene_readout)
    else:
        globals()[args.job]()


if __name__ == '__main__':
    main()
