"""Compare equal-budget object/query attention from a bank of real sealed answers."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import expit

from flex_uda.active.object_query_design import POLICIES, READOUTS, choose, contracts, posterior_weight, predict
from scripts.a800_face_attribute_probe import OUT as PREVIOUS, PUBLIC, PAIRS, inputs, generation_guard, atomic_json, read, file_sha

OUT = PREVIOUS.parent / 'face_object_query_20261201'


def seed(*parts):
    return int.from_bytes(sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'big')


def layout(frame, bank):
    queries = sorted(frame['queries'], key=lambda q: q['query'])
    tracks = np.argsort(frame['track_ids'], kind='stable')
    rows = [bank[q['id']] for q in queries]
    assert all(r['track_ids'] == frame['track_ids'] for r in rows)
    return rows, tracks


def observe(rows, tracks, indices):
    # Only the reveal step indexes the sealed table of real teacher judgments.
    return np.array([rows[q]['probabilities']['TEACHER_CROP'][tracks[t]]
                     for q, t in zip(*np.divmod(indices, len(tracks)))])


def generate():
    start = time.monotonic()
    guard = generation_guard()
    contracts()
    frames, bank = inputs()
    OUT.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(frames)), key=lambda i: tuple(frames[i][k] for k in ('target', 'video', 'frame')))
    losses = defaultdict(lambda: np.zeros(2))
    files = {}
    cost = defaultdict(int)
    receipts = []
    ledger_path = OUT / 'audit_predictions_before_reveal.jsonl'
    with ledger_path.open('w') as ledger:
        for i in order:
            frame = frames[i]
            rows, tracks = layout(frame, bank)
            target, video, timestamp = (frame[k] for k in ('target', 'video', 'frame'))
            n = len(rows) * len(tracks)
            budget = max(1, n // 4)
            permutation = np.random.RandomState(seed(0, target, video, timestamp)).permutation(n)
            audit = permutation[:max(1, budget // 5)]
            for pair, (model, domain) in PAIRS.items():
                if domain != target:
                    continue
                src = expit(np.asarray([r['margins'][model] for r in rows], float)[:, tracks])
                for policy in POLICIES:
                    loss = losses[pair, video, policy]
                    prior = posterior_weight(loss)
                    design = choose(src.shape, budget, audit, permutation, policy, prior)
                    observed = observe(rows, tracks, design)
                    pre = predict(src, design, observed, prior).reshape(len(READOUTS), -1)
                    audit_pred = pre[[1, 2]][:, audit]
                    meta = dict(frame=i, pair=pair, policy=policy, video=video, time=timestamp,
                                weight_before=prior, audit=audit.tolist(), predictions=audit_pred.tolist())
                    ledger.write(json.dumps(meta) + '\n')
                    ledger.flush()
                    actual = observe(rows, tracks, audit)
                    loss += ((audit_pred - actual) ** 2).sum(axis=1)
                    weight = posterior_weight(loss)
                    paid = np.concatenate([design, audit])
                    answer = np.concatenate([observed, actual])
                    assert len(paid) == budget and len(set(paid)) == budget
                    pred = predict(src, paid, answer, weight)
                    name = OUT / f'{i:03}_{pair}_{policy}.npz'
                    np.savez_compressed(name, pred=pred, paid=paid, audit=audit, audit_pred=audit_pred)
                    files[str(name)] = file_sha(name)
                    cost[pair + '/' + policy] += budget
                    receipts.append(dict(frame=i, pair=pair, policy=policy, n=n, budget=budget,
                                         weight_before=prior, weight_after=weight))
    files[str(ledger_path)] = file_sha(ledger_path)
    rec = OUT / 'frames.json'
    atomic_json(rec, receipts)
    files[str(rec)] = file_sha(rec)
    assert not guard and len(receipts) == 198 * 2 * 3
    atomic_json(OUT / 'before_GT.json', dict(files=files, GT_open_attempts=len(guard), n_frames=len(frames),
                cost=dict(cost), wall_seconds=time.monotonic()-start, incremental_GPU_calls=0))
    print('sealed', len(receipts), dict(cost), flush=True)


def official(rows, tracks, cache):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    labels, counts = [], []
    for r in rows:
        key = r['target'], r['video'], r['query']
        if key not in cache:
            cache[key] = load_eval_gt(gt_root(key[0]), *key[1:])
        boxes = np.asarray(r['boxes'], float)
        boxes[:, 2:] += boxes[:, :2]
        gt = [b for _, b in cache[key].get(r['frame'], [])]
        matches = matched_pairs(overlaps(boxes, gt), list(range(len(boxes))))
        labels.append(np.isin(tracks, list(matches)))
        counts.append(len(gt))
    return np.asarray(labels), np.asarray(counts)


def interval(groups, numerator, denominator, cluster):
    # Pool raw lists or cells with their correct denominators on every draw.
    by = defaultdict(lambda: np.zeros(2))
    for v, a in groups.items():
        by[cluster(v)] += np.array([a[numerator], a[denominator]])
    z = np.stack([by[k] for k in sorted(by)])
    draws = np.random.RandomState(0).randint(len(z), size=(2000, len(z)))
    d = z[draws].sum(axis=1)
    return np.percentile(d[:, 0] / d[:, 1], [2.5, 97.5]).tolist()


def evaluate():
    from collections import Counter
    from scripts.a800_face_measurement_tables import table
    seal = read(OUT / 'before_GT.json')
    assert seal['GT_open_attempts'] == 0
    for name, digest in seal['files'].items():
        assert file_sha(Path(name)) == digest
    frames, bank = inputs()
    cache, frame_gt = {}, {}
    acc = defaultdict(lambda: defaultdict(Counter))
    budget = defaultdict(Counter)
    by_frame = defaultdict(dict)
    for rec in read(OUT / 'frames.json'):
        i, pair, policy = (rec[k] for k in ('frame', 'pair', 'policy'))
        frame = frames[i]
        rows, tracks = layout(frame, bank)
        if i not in frame_gt:
            frame_gt[i] = official(rows, tracks, cache)
        y, ngt = frame_gt[i]
        teacher = observe(rows, tracks, np.arange(y.size)).reshape(y.shape)
        with np.load(OUT / f'{i:03}_{pair}_{policy}.npz') as f:
            pred, paid, audit, pre = (f[k] for k in ('pred', 'paid', 'audit', 'audit_pred'))
        by_frame[pair, i][policy] = set(paid.tolist())
        held = np.ones(y.shape, bool)
        held.flat[paid] = False
        selected = pred > .5
        denom = selected.sum(axis=2) + ngt
        tp = (selected & y).sum(axis=2)
        f1 = np.divide(2*tp, denom, out=np.ones_like(tp, dtype=float), where=denom > 0)
        for j, method in enumerate(READOUTS):
            a = acc[pair, policy, method][frame['video']]
            a.update(cells=int(held.sum()), lists=len(rows), f1=float(f1[j].sum()),
                     f1_diff=float((f1[j]-f1[1]).sum()),
                     brier=float(((pred[j, held]-y[held])**2).sum()),
                     gt_diff=float((((pred[j, held]-y[held])**2)-((pred[1, held]-y[held])**2)).sum()),
                     teacher=float(((pred[j, held]-teacher[held])**2).sum()),
                     fixed=int(np.sum(held & (selected[1]!=y) & (selected[j]==y))),
                     harmed=int(np.sum(held & (selected[1]==y) & (selected[j]!=y))))
        c = budget[pair, policy]
        c.update(calls=len(paid), held=int(held.sum()), audit=len(audit), frames=1,
                 end_weight=rec['weight_after'], changed_weight=int(abs(rec['weight_after']-.5)>1e-8))
        for j, tag in enumerate(('q','both')):
            c['audit_teacher_'+tag] += float(((pre[j]-teacher.ravel()[audit])**2).sum())
            c['audit_gt_'+tag] += float(((pre[j]-y.ravel()[audit])**2).sum())
    results = {}
    for (pair, policy, method), groups in sorted(acc.items()):
        a = Counter()
        for g in groups.values():
            a.update(g)
        result = dict(lists=a['lists'], held=a['cells'], f1=a['f1']/a['lists'], delta_f1=a['f1_diff']/a['lists'],
                      gt_brier=a['brier']/a['cells'], delta_gt_brier=a['gt_diff']/a['cells'],
                      teacher_brier=a['teacher']/a['cells'], fixed=a['fixed'], harmed=a['harmed'])
        if pair not in ('C2','C5'):
            for k, n, d in [('ci_f1','f1_diff','lists'),('ci_gt_brier','gt_diff','cells')]:
                result[k] = interval(groups, n, d, lambda v:v)
                if pair in ('C3','C4'):
                    result[k+'_competition'] = interval(groups, n, d, lambda v:v.split('_c')[0])
        results['/'.join((pair,policy,method))] = result
    changes = defaultdict(Counter)
    for (pair, _), schedule in by_frame.items():
        swapped = len(schedule['ADAPT'] - schedule['D_OPT'])
        changes[pair].update(frames=1, changed_frames=int(swapped>0), changed_questions=swapped)
    audit = {}
    for (p,g), c in budget.items():
        row=dict(c)
        for key in c:
            if key.startswith('audit_'):
                row[key] /= c['audit']
        row['mean_end_weight']=row.pop('end_weight')/c['frames']
        audit[p+'/'+g]=row
    dest = PUBLIC/'face_object_query_20261201.json'
    atomic_json(dest,dict(results=results, audit=audit, changes=dict(changes), root=str(OUT),
                          seal=file_sha(OUT/'before_GT.json'), GT_open_attempts=0, new_GPU_calls=0,
                          generator_seconds=seal['wall_seconds']))
    for pair in sorted(changes):
        print(pair, {m:results[pair+'/ADAPT/'+m] for m in ('QUERY','BOTH','RSI')}, changes[pair])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage', choices=['contracts','generate','evaluate'])
    {'contracts':contracts,'generate':generate,'evaluate':evaluate}[parser.parse_args().stage]()

