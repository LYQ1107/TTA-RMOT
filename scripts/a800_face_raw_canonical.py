"""Measure the published causal FACE policy with fresh canonical FlexHook PCD."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from scripts import a800_face_raw_joined as joined
from scripts.a800_face_measurement_tables import table

BASE_NAME = 'face_causal_raw_canonical_20261202'
LANGUAGE_REUSE = os.environ.get('FACE_CANONICAL_LANGUAGE_REUSE') == '1'
NAME = BASE_NAME.replace('_20261202', '_language_20261202') if LANGUAGE_REUSE else BASE_NAME
OUT = joined.OUT.parent / NAME
MODULE = 'scripts.a800_face_raw_canonical'
cold, gaze, read, sha, write = joined.cold, joined.gaze, joined.read, joined.sha, joined.write


def pcd_mean(direction, video, source, destination):
    start = perf_counter()
    d = cold.benchmark_input(direction)['case']
    target = d['target']
    meta = gaze.subset_metadata(target, video)
    obs = np.load(source / 'observations.npy')
    np.testing.assert_array_equal(obs, meta['videos'][video]['observations'])
    queries = [x['expression_id'] for x in read(source / 'metadata.json')['queries']]
    assert set(queries) == {ep['expression_id'] for ep in meta['episodes']}
    features = np.load(source / 'pcd.npy', mmap_mode='r').reshape(len(queries), len(obs), 768)
    value = np.empty((len(obs), 768), np.float32)
    for first in range(0, len(obs), 32):
        section = slice(first, first + 32)
        value[section] = features[:, section].mean(axis=0, dtype=np.float64)
    arrays = {'features.npy': value, 'observations.npy': obs, 'valid.npy': np.any(value != 0, axis=1)}
    ref = gaze.INPUT / 'student' / direction / target / video
    pins = read(ref / 'sealed.json')
    destination.mkdir(parents=True, exist_ok=True)
    for key, array in arrays.items():
        assert sha(ref / key) == pins[key]
        np.testing.assert_array_equal(np.load(ref / key), array)
        np.save(destination / key, array)
    return dict(asset=str(destination), feature_kind='FLEXHOOK_PCD_QUERY_MEAN',
                rows=len(obs), queries=len(queries), exact_canonical_features=True,
                archive_manifest_sha256=sha(ref / 'sealed.json'),
                hashes={k:sha(destination / k) for k in arrays},
                pcd_mean_seconds=perf_counter() - start)


def appearance(direction, mode):
    if mode not in cold.primary.TAGS:
        joined.appearance(direction, mode)
        return
    guard = gaze.generation_guard()
    base = joined.dest_for(direction, mode)
    video = dict(cold.WATCH)[direction]
    s = read(base / 'source/sealed.json')
    assert not s['GT_open_attempts']
    feature = pcd_mean(direction, video, Path(s['asset']), base / 'appearance')
    feature['sparse_colour'] = joined.raw.export_face_rgb(direction, video, base / 'sparse')
    colour = read(joined.raw.OUT / 'units' / direction / 'FACE_RGB' / 'sealed.json')
    assert feature['sparse_colour']['hashes'] == colour['hashes']
    if direction == 'C3':
        from scripts import a800_face_team_side_diagnostic as side

        folder = base / 'side'
        with patch.object(side, 'OUT', folder):
            filename, digest = side.evidence(cold.benchmark_input(direction)['case'])
        assert sha(Path(filename)) == digest
        write(folder / 'before_GT.json', dict(outputs={filename: digest}, gt=0))
    assert not guard
    write(base / 'appearance.json', dict(GT_open_attempts=0, **feature))


def contract():
    guard = gaze.generation_guard()
    results = []
    for direction, video in cold.WATCH:
        parent = joined.raw.OUT / 'units' / direction / 'SOURCE' / 'sealed.json'
        source = read(parent)
        assert not source['GT_open_attempts']
        results.append(pcd_mean(direction, video, Path(source['asset']), OUT / 'contract' / direction))
    assert not guard
    write(OUT / 'contract.json', dict(units=results, GT_open_attempts=0, GPU_calls=0))
    print('PASS fresh PCD mean equals canonical streams on every row in the three raw videos', flush=True)


def launch():
    guard = gaze.generation_guard()
    base = OUT.with_name(BASE_NAME)
    assert len(read(base / 'contract.json')['units']) == 3
    selected = ['C1','C3'] if LANGUAGE_REUSE else [d for d,_ in cold.WATCH]
    modes = ('F25','FULL_SINGLE') if LANGUAGE_REUSE else cold.ARMS
    source_args = ('--reuse-language',) if LANGUAGE_REUSE else ()
    path = OUT / 'admission.json'
    if not path.exists():
        snapshot = cold.snapshot()
        if LANGUAGE_REUSE:
            previous = read(base / 'admission.json')['cards']
            cards = {d:previous[d] for d in selected}
            assert all(cold.admitted(snapshot[gpu]) for gpu in cards.values())
        else:
            candidates = sorted((row for row in snapshot.values() if cold.admitted(row)),
                                key=lambda r: (len(r['jobs']), int(r['utilization.gpu']), -int(r['memory.free'])))
            assert len(candidates) >= len(selected)
            cards = {d:r['index'] for d,r in zip(selected,candidates[:len(selected)],strict=True)}
        write(path, dict(cards=cards,snapshot=snapshot,plan=sha(cold.primary.OUT / 'plan.json')))
    cards = read(path)['cards']
    jobs = list(enumerate((d,cards[d]) for d in selected))
    with ThreadPoolExecutor(len(jobs)) as pool:
        units = {k:v for result in pool.map(
            lambda x: joined.run_video(x,modes=modes,module=MODULE,source_args=source_args),jobs)
                 for k,v in result.items()}
    assert len(units) == len(jobs)*len(modes) and not guard
    for name in units:
        p = Path(name)
        if p.name in cold.primary.TAGS:
            assert read(p / 'appearance.json')['exact_canonical_features']
    write(OUT / 'before_GT.json', dict(units=units, GT_open_attempts=0,
          tasks=[read(Path(p) / 'sealed.json')['task'] for p in units]))


def report_language():
    path = OUT / 'before_GT.json'
    seal = read(path)
    assert not seal['GT_open_attempts'] and len(seal['tasks']) == 4
    full = read(cold.primary.PUBLIC / (BASE_NAME+'.json'))
    official = gaze.official_part(path, OUT / 'official.json')['official']
    data, outcomes = {}, []
    for d in ('C1', 'C3'):
        values = {}
        for name in ('F25', 'FULL_SINGLE'):
            p = joined.dest_for(d, name)
            r = read(p / 'sealed.json')
            clock, source = read(p / 'wall.json'), read(p / 'source/sealed.json')
            before = full['by'][d][name]
            assert seal['units'][str(p)] == clock['unit'] == sha(p / 'sealed.json')
            assert clock['before']['index'] == before['wall']['before']['index']
            assert source['language_cache']['hits'] > 0 and not source['GT_open_attempts']
            assert not r['GT_open_attempts'] and not r['teacher']['cache_hits']
            h, _, error = cold.result([r['task']])
            assert error <= 1e-9
            values[name] = dict(prior_wall=before['wall']['wall_seconds'],wall=clock['wall_seconds'],
                                prior_HOTA=before['metrics']['HOTA'],HOTA=h['HOTA'],calls=r['calls'],
                                source_seconds=clock['stages']['source'],source=source,seal=clock['unit'])
            if name == 'FULL_SINGLE':
                assert r['optimizer']['steps']==4800 and r['optimizer']['width']==9352
            assert r['calls']==before['receipt']['calls']
        a,b=(values[n] for n in ('F25','FULL_SINGLE'))
        outcomes.append([d,a['prior_wall'],b['prior_wall'],a['wall'],b['wall'],
                         b['wall']/a['wall'],a['HOTA'],b['HOTA'],a['HOTA']-b['HOTA']])
        data[d]=values
    dest = cold.primary.PUBLIC / (NAME+'.md')
    dest.write_text('# 精确语言复用在正式原图配对中的实测\n\n'+table(
        ['方向','原 F25 秒','原单框秒','复用 F25 秒','复用单框秒','复用后倍率','F25 HOTA','单框 HOTA','差'],
        outcomes)+'\n\n这次同卡对照覆盖两段 DEV 和 4 臂。双方均启用精确复用。'
        '已核对对照步数、使用原特征宽度、冻结模型、教师缓存为零和封存后官评。'
        ' [范围](face_causal_raw_canonical_language_20261202_PROTOCOL.md)\n',encoding='utf-8')
    write(dest.with_suffix('.json'),dict(numerical_seal=sha(path),official=official,directions=data,rows=outcomes))



def report():
    if LANGUAGE_REUSE:
        report_language()
        return
    joined.CARDS = read(OUT / 'admission.json')['cards']
    joined.report()
    path = cold.primary.PUBLIC / (NAME + '.md')
    heading = path.read_text(encoding='utf-8').split('\n', 1)
    explanation = ('\n\nFACE 由本次原图 SOURCE 实际产生的逐句 FlexHook PCD 按候选均值重建自身外观。'
                   '三个视频每行均与全量正式输入完全一致。两个满额蒸馏对照继续使用原 9,352 维拼接与 4,800 步。'
                   '旧原图计时给 FACE 接入冻结 DINO，保留为输入替换实验。\n')
    machine = path.with_suffix('.json')
    record = read(machine)
    rows, receipts = [], {}
    for direction, arms in record['by'].items():
        for mode, unit in arms.items():
            base = joined.dest_for(direction, mode)
            p = base / 'appearance.json'
            assert sha(p) == unit['wall']['fresh_appearance']
            measured = read(p)
            face = mode in cold.primary.TAGS
            if face:
                assert measured['exact_canonical_features'] and measured['feature_kind']=='FLEXHOOK_PCD_QUERY_MEAN'
            receipts[f'{direction}/{mode}'] = dict(kind='FLEXHOOK_PCD_QUERY_MEAN' if face else 'DINO_RGB',
                                                  path=str(p), sha256=sha(p), input=measured['hashes'])
            if face:
                check = unit['receipt']
                rows.append([direction,mode,measured['pcd_mean_seconds'],check['observed']['adapt_and_emit_sec'],
                             check['schur']['append_host_seconds'],check['calls'],check['cost']['tokens']])
    stats = [x for d,m,*pair in record['ratios'] for x in pair]
    report = '\n\n' + table(['方向','档位','PCD 均值秒','逐帧更新和输出秒','Schur 更新秒','问答','视觉 token'],rows)
    report += f'\n\n三个 DEV 视频的 18 个原图墙钟倍率为 {min(stats):.3f}×–{max(stats):.3f}×。'
    report += '达到 2 倍的项数以同卡所有实际配对计。原始 MOT 固定，后续端到端范围从给定每帧图像和 MOT 候选开始。\n'
    path.write_text(heading[0] + explanation + heading[1] + report, encoding='utf-8')
    write(machine, dict(record, appearance_inputs=receipts))
    from scripts import a800_face_route1_fair_report as fair

    fair.prepare(fair.primary_metrics(), fair.costs_and_inputs())


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('contract','launch','appearance','arm','report'))
    p.add_argument('direction', nargs='?')
    p.add_argument('mode', nargs='?')
    a = p.parse_args()
    with patch.object(joined,'OUT',OUT), patch.object(joined,'NAME',NAME):
        if a.action == 'arm':
            joined.arm(a.direction,a.mode)
        elif a.action == 'appearance':
            appearance(a.direction,a.mode)
        else:
            globals()[a.action]()


if __name__ == '__main__':
    main()
