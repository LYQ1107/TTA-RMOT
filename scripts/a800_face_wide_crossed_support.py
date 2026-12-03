"""Audit what the four same-cost query streams actually verified after prediction sealing."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts import a800_face_wide_crossed_live as crossed
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

run = crossed.run
NAME = 'face_wide_crossed_20261204_SUPPORT'
PREDICTIONS = crossed.OUT / 'before_GT.json'
HISTORY = ('first', 'within_second', 'later')


def audit_stream(slots, probabilities, index, labels, reference, fps):
    counters = defaultdict(Counter)
    history = {}
    address = {}
    count = 0
    for frame, query, track, view, peers in slots:
        col = index[frame, track]
        for j, q in enumerate((query, *peers)):
            key = q, track
            last = history.get(key)
            bucket = 'first' if last is None else 'within_second' if frame-last < fps else 'later'
            history[key] = frame
            p = float(probabilities[count])
            y = bool(labels[q, col])
            missed = y and not reference[q, col]
            group = ('root' if j == 0 else 'extra', bucket)
            high = p >= .9
            counters[group].update(answers=1, true=int(y), brier=(p-y)**2,
                                   high=int(high), high_false=int(high and not y), missed=int(missed),
                                   high_missed=int(high and missed))
            address.setdefault((frame, q, track, view), p)
            count += 1
    assert count == len(probabilities)
    return {f'{role}/{bucket}': row for (role, bucket), row in counters.items()}, address


def audit_video(item):
    key, unit = item
    _, video = key.split('/')
    _, source, slots = crossed.addresses(unit)
    _, _, _, target, metadata, observations, reference, _ = run.archive.bank(source['unit'])
    labels = truth(metadata, target, video)
    assert labels.shape == reference.shape
    index = {tuple(obs): i for i, obs in enumerate(observations.tolist())}
    results = {}
    addresses = {}
    for directory, policies in ((crossed.OUT, slots), (crossed.PREVIOUS, run.addresses(unit)[2])):
        root = directory / 'evidence' / key
        receipt, filename = root / 'sealed.json', root / 'scores.npz'
        seal = run.read(receipt)
        assert not seal['GT_open_attempts'] and seal['scores'] == run.sha(filename)
        with np.load(filename, allow_pickle=False) as data:
            for policy, slot in policies.items():
                results[policy], addresses[policy] = audit_stream(
                    slot, data[policy], index, labels, reference, run.archive.FPS[target])
    matched = {}
    for policy in crossed.POLICIES:
        if policy == 'ACTIVE':
            continue
        active, other = addresses['ACTIVE'], addresses[policy]
        shared = active.keys() & other.keys()
        delta = np.asarray([abs(active[x]-other[x]) for x in shared])
        matched[policy] = dict(active_unique=len(active), other_unique=len(other), shared=len(shared),
                               absolute_difference=float(delta.sum()), disagreements_above_0_1=int((delta>.1).sum()))
    return key, dict(policy=results, matched=matched)


def main():
    seal = run.read(PREDICTIONS)
    assert len(seal['units']) == 148 and not seal['GT_open_attempts']
    for path, digest in seal['units'].items():
        run.verified((path, digest))
    registration = crossed.OUT / 'registration.json'
    with ProcessPoolExecutor(8) as pool:
        rows = dict(pool.map(audit_video, run.read(registration)['units'].items()))
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    matches = defaultdict(lambda: defaultdict(Counter))
    for key, row in rows.items():
        direction = key.split('/')[0]
        for policy, groups in row['policy'].items():
            for group, counter in groups.items():
                counts[direction][policy][group].update(counter)
        for policy, stats in row['matched'].items():
            matches[direction][policy].update(stats)
    output = dict(predictions=run.sha(PREDICTIONS), registration=run.sha(registration),
                  videos=rows, counts=counts, exact_address_matches=matches)
    run.write(run.PUBLIC / (NAME + '.json'), output)
    summary = []
    pairs = []
    whole = defaultdict(lambda: defaultdict(Counter))
    for direction, methods in counts.items():
        for arm in crossed.POLICIES:
            for group, row in sorted(methods[arm].items()):
                whole[arm][group.split('/')[1]].update(row)
                summary.append([direction, arm, group, row['answers'], row['true'], row['brier']/row['answers'],
                                row['high'], row['high_false'], row['missed'], row['high_missed']])
        for arm, row in matches[direction].items():
            common = row['shared']
            pairs.append([direction, arm, row['active_unique'], row['other_unique'], common,
                          row['absolute_difference']/common if common else None, row['disagreements_above_0_1']])
    totals = []
    for arm in crossed.POLICIES:
        for kind in HISTORY:
            row = whole[arm][kind]
            totals.append([arm, kind, row['answers'], row['true'], row['brier']/row['answers'],
                           row['high_false'], row['high_missed']])
    doc = ['# 已付费答复的覆盖与复核',
           '在 148 个交叉预测全部封存之后，独立匹配固定候选与 GT。按根问题和同视野额外问题分别统计。'
           '首次指本臂从未问过该轨迹–表达对。同秒含同帧复问与一秒内的复问。原漏选指正式名单没有输出的真匹配候选。'
           '同一观测上的重复答复会分别计数，跨臂样本难度与正例比例有差异。',
           table(['地址','时序','答复','GT 真','Brier','高置信假肯定','高置信原漏选'], totals),
           table(['方向','地址','类型','答复','GT 真','Brier','置信≥.9','高置信假肯定','原漏选的答复','高置信原漏选'], summary),
           '交集按帧、表达、轨迹以及实际付费视路一致计算，再对重复地址保留第一次答复。'
           '这项检查量化同址答复的一致性。视觉源图像和渲染时钟均由原账本的签名固定。',
           table(['方向','对比主动的地址','主动唯一址','对照唯一址','完全同址','平均绝对概率差','差大于 .1'], pairs),
           f'[逐单元机器表]({NAME}.json)']
    (run.PUBLIC / (NAME + '.md')).write_text('\n\n'.join(doc) + '\n')


if __name__ == '__main__':
    main()
