"""Measure prospective cross-identity transfer after the no-GT predictions are sealed."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_foveal_embedding import METHODS, OUT, PAIRS, atomic_json, file_sha, read
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_foveal_embedding_20261201'


@lru_cache(maxsize=26)
def truth_info(target, video):
    truth = Truth(target, video)
    return truth, {q['expression_id']: i for i, q in enumerate(truth.md['episodes'])}


def recall(count):
    return count['tp']/max(1, count['positive'])


def interval(pair, clusters):
    ids = sorted({k[1] for k in clusters if k[0] == pair})
    if PAIRS[pair][1] == 'KITTI-V2':
        return None
    a = np.array([[clusters[pair, identity, m]['tp'] for m in ('RECURSIVE','SAME_ID')]
                  + [clusters[pair, identity, 'SAME_ID']['positive']] for identity in ids])
    rng = np.random.RandomState(0)
    draw = a[rng.randint(0, len(a), (2000, len(a)))].sum(axis=1)
    delta = (draw[:,0]-draw[:,1])/np.maximum(1, draw[:,2])
    return np.quantile(delta, [.025, .975]).tolist()


def evaluate():
    seal = read(OUT/'before_GT.json')
    assert seal['gt'] == 0 and seal['feature_seal'] == file_sha(OUT/'feature_seal.json')
    stats, clusters, usage = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for name, sha in sorted(seal['files'].items()):
        path = Path(name)
        assert file_sha(path) == sha
        pair, video = path.parent.name, path.stem
        target = PAIRS[pair][1]
        identity = video.rsplit('_c',1)[0] if target == 'SportsMOT' else video
        truth, indices = truth_info(target, video)
        for row in read(path):
            tracks = np.array(row['track'])
            assert row['frame'] == row['t'] + truth.offset
            y = np.isin(tracks, list(truth.matches(indices[row['q']], row['t'])))
            parent = np.array(row['parent'], bool)
            unseen = np.array(row['unseen'], bool)
            count = int(parent.sum())
            usage[pair].update(questions=1, candidates=len(tracks), unseen=int(unseen.sum()),
                               strength=row['strength'], cross_support=int(np.any(np.array(row['method'][1])!=row['method'][3])))
            for m, p in zip(METHODS, np.array(row['method']), strict=True):
                mask = np.zeros(len(tracks), bool)
                mask[np.lexsort((tracks,-p))[:count]] = True
                if m == 'STUDENT':
                    mask = parent
                for split, good in (('ALL', np.ones(len(tracks), bool)), ('UNSEEN', unseen)):
                    entry = dict(tp=int((y & mask & good).sum()), positive=int((y & good).sum()),
                                 selected=int((mask & good).sum()), subjects=int(good.sum()),
                                 brier=float(((p[good]-y[good])**2).sum()))
                    stats[pair,split,m].update(entry)
                    if split == 'UNSEEN':
                        clusters[pair,identity,m].update(entry)
    costs = defaultdict(Counter)
    for name, sha in read(OUT/'feature_seal.json')['files'].items():
        path = Path(name)
        assert file_sha(path) == sha
        target = path.parent.parent.name
        with np.load(path) as r:
            cost = costs[target]
            cost.update(crops=len(r['ids']), frames=1, tokens=int(r['tokens']), wall=float(r['wall']), vision=float(r['vision']))
            cost['peak'] = max(cost['peak'], int(r['peak']))
    gates, delta, tables = {}, {}, []
    for pair in PAIRS:
        delta[pair] = interval(pair, clusters)
        selected = stats[pair,'UNSEEN','RECURSIVE']
        all_rows = stats[pair,'ALL','RECURSIVE']
        gates[pair] = (all(recall(selected) > recall(stats[pair,'UNSEEN',a]) for a in ('SAME_ID','SHUFFLED','RGB'))
                       and recall(all_rows) >= recall(stats[pair,'ALL','SAME_ID'])
                       and (delta[pair] is None or delta[pair][0] > 0))
        for split in ('ALL','UNSEEN'):
            for m in METHODS:
                s = stats[pair,split,m]
                tables.append([pair,split,m,s['tp'],s['selected'],s['positive'],recall(s),
                               s['brier']/max(1,s['subjects'])])
    target_gates = {t: all(gates[p] for p, (_, dataset) in PAIRS.items() if t == dataset)
                    for t in ('KITTI-V2','SportsMOT')}
    result = dict(gates=gates, target_gates=target_gates, passed=any(target_gates.values()), delta_ci=delta,
                  costs=dict(costs), usage=dict(usage), raw={'/'.join(k):dict(v) for k,v in stats.items()},
                  new_teacher_yes_no=0, gt_open_attempts=0, before_gt_sha256=file_sha(OUT/'before_GT.json'))
    n = sum(c['crops'] for c in costs.values())
    labels = sum(s['questions'] for s in usage.values())
    lines = [
        '# 冻结中央凹特征的跨身份序贯检验',
        f'实际编码 {n:,} 个当前裁剪。六方向回放 {labels:,} 个已付费的整句答案，新整句调用为 0。'
        '同一帧所有预测均在揭示答案前计算，跨身份核完全使用此前帧。生成 GT 打开 0。',
        table(['方向','未问身份 GT 命中率差','95% CI','跨身份扩展条件','有非零视觉项的名单'],
              [[p,recall(stats[p,'UNSEEN','RECURSIVE'])-recall(stats[p,'UNSEEN','SAME_ID']),
                '点估计' if delta[p] is None else '[%+.4f,%+.4f]' % tuple(delta[p]),
                gates[p],usage[p]['cross_support']] for p in PAIRS]),
        table(['方向','范围','方法','命中','选中','候选 GT 正例','命中率','Brier'],tables),
        table(['目标','固定帧','编码裁剪','视觉 token','特征路径秒','视觉调用秒','峰值 GiB'],
              [[t,c['frames'],c['crops'],c['tokens'],c['wall'],c['vision'],c['peak']/2**30] for t,c in costs.items()]),
        '方法对比包括固定名单、同身份历史、同图像 RGB 低分辨率、Qwen 视觉特征、同帧错配和递归权重。'
        '命中率分母为该统计范围内的 GT 一对一可匹配候选。先对完整名单固定人数取排序结果，再对曾经未被问过的身份做拆分。'
        'Sports 按原视频重采样，KITTI 只有四个视频。全为开发集诊断，特征实测时间与已封存教师回答分开核算。',
        '[预注册](face_foveal_embedding_protocol_20261201.md) · [机器结果](face_foveal_embedding_20261201.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    atomic_json(PUBLIC/(NAME+'.json'),result)
    print(target_gates, flush=True)


if __name__ == '__main__':
    evaluate()
