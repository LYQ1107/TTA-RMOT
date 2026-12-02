"""Causal, render-matched probes of the first independent retention reviews."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.active_run import video_spec
from scripts import a800_face_bidirectional_hold as history

live, bank = history.live, history.bank
NAME = 'face_retention_review_20261202'
OUT = history.OUT.parent / NAME
LIMIT = 12
ARMS = ('donor', 'review')


def select(obs, parent, retained, ids, texts, journal):
    """Independent branches share the actual original past up to each swap."""
    frames = history.original.reference.frame_index(obs)
    known, sampled = set(), set()
    previous, chosen, stats = {}, [], Counter()
    for frame, cols in frames.items():
        frame = int(frame)
        current = {int(obs[j, 1]): int(j) for j in cols}
        today = {(ids[a['query_id']], a['track_id']) for a in journal.get(frame, [])}
        eligible = [(q, t, since) for (q, t), since in previous.items()
                    if t in current and (q, t) not in known and (q, t) not in today]
        if eligible:
            stats['frames_with_unreviewed_retention'] += 1
        if eligible and today:
            stats['clock_overlap_frames'] += 1
        if eligible and len(chosen) < LIMIT:
            possibilities = []
            for step, donor in enumerate(journal.get(frame, [])):
                dq = ids[donor['query_id']]
                route = classify_semantic_cortical_route(donor['query_text'], donor['view'])[0]
                for q, tr, since in eligible:
                    if (q, tr) in sampled:
                        continue
                    if classify_semantic_cortical_route(texts[q]['query_text'], donor['view'])[0] != route:
                        continue
                    possibilities.append((q != dq, since, q, tr, -step, route))
            if possibilities:
                _, since, q, tr, step, route = min(possibilities)
                donor = journal[frame][-step]
                review = dict(target=donor['target'], video_id=donor['video_id'],
                              frame_id=frame, track_id=tr, view=donor['view'], **texts[q])
                chosen.append(dict(frame=frame, donor=donor, review=review,
                                   prior_frame=frame-1, retained_since=since, route=route))
                sampled.add((q, tr))
        known.update(today)
        prior = previous
        previous = {}
        if frame + 1 in frames:
            for q, pos in zip(*np.nonzero(retained[:, cols] & ~parent[:, cols]), strict=True):
                key = (int(q), int(obs[cols[pos], 1]))
                previous[key] = prior.get(key, frame)
    return chosen, stats


def contract():
    obs = np.array([(f, t) for f in (1, 2, 3, 5, 6) for t in (1, 2, 3)])
    parent, retain = np.zeros((2, len(obs)), bool), np.zeros((2, len(obs)), bool)
    retain[0, 0::3] = True
    retain[0, 1::3] = True
    texts = [dict(query_id='red', query_text='person in red'),
             dict(query_id='blue', query_text='person in blue')]
    a = dict(texts[0], track_id=2, target='Dance', video_id='unit', view='CROP')
    j = {f: [dict(a, frame_id=f)] for f in (2, 3, 5, 6)}
    chosen, _ = select(obs, parent, retain, {'red': 0, 'blue': 1}, texts, j)
    assert len(chosen) == 1 and chosen[0]['review']['track_id'] == 1
    assert chosen[0]['frame'] == 2
    retain[0, 0] = False
    shifted, _ = select(obs, parent, retain, {'red': 0, 'blue': 1}, texts, j)
    assert shifted[0]['frame'] == 3
    j[1] = [dict(a, track_id=1, frame_id=1)]
    assert not select(obs, parent, retain, {'red': 0, 'blue': 1}, texts, j)[0]
    print('PASS old answers, same-frame donor exclusion, past retention, and unique review', flush=True)


def unit(args):
    case, pin, folder, digest = args
    guard = bank.generation_guard()
    target, video, direction = (case[k] for k in ('target', 'evaluated_video', 'pair'))
    meta = live.subset_metadata(target, video)
    obs = np.asarray(meta['videos'][video]['observations'])
    f = folder / 'sealed.json'
    assert live.sha(f) == digest
    sealed = bank.read(f)
    paths = {r['method']: Path(r['folder']) for r in sealed['reuse'] + sealed['tasks']}
    assert live.sha(paths['PARENT']/'predictions_seal.json') == pin['parent_sha']
    parent, retained = (history.original.reference.mask_from_seal(paths[k], meta)
                         for k in ('PARENT', 'RETAIN_ONLY'))
    assert not (parent & ~retained).any()
    qfile = Path(case['temporal_queries'])
    assert live.sha(qfile) == case['temporal_queries_sha256']
    texts = [{k: x[k] for k in ('query_text', 'query_id')} for x in bank.read(qfile)['queries']]
    ids = {q['query_id']: i for i, q in enumerate(texts)}
    assert list(ids) == [r['expression_id'] for r in meta['episodes']]
    path = Path(pin['journal'])
    assert live.sha(path) == pin['journal_sha']
    entries = bank.read(path)
    assert len(entries) == pin['calls']
    journal = defaultdict(list)
    for a in entries:
        assert max(a['causal_frames']) <= a['frame_id']
        journal[a['frame_id']].append(a)
    selected, clock = select(obs, parent, retained, ids, texts, journal)
    end = (int(obs[:, 0].min()) + int(obs[:, 0].max())) // 2
    prefix = obs[:, 0] <= end
    old, _ = select(obs[prefix], parent[:, prefix], retained[:, prefix], ids, texts,
                    {f: a for f, a in journal.items() if f <= end})
    assert old == [r for r in selected if r['frame'] <= end]
    assert not guard
    return dict(pair=direction, target=target, video=video, rows=selected, paid=len(entries),
                clock=clock, episodes=len(texts), prior_retention_rows=int((retained & ~parent).sum()))


def plan():
    opened = bank.generation_guard()
    ms = history.OUT/'before_GT.json'
    sealed = bank.read(ms)
    assert not sealed['gt'] and len(sealed['units']) == 148
    prior = history.original.OUT/'before_GT.json'
    pins, clock = history.original.reference.pins()
    assert live.sha(prior) == sealed['original'] and bank.read(prior)['clock'] == clock
    cases = {(c['pair'], c['evaluated_video']): c for c in live.cohort('full')}
    jobs = []
    for name, digest in sealed['units'].items():
        folder = Path(name)
        key = tuple(folder.parts[-2:])
        jobs.append((cases[key], pins[key], folder, digest))
    with ProcessPoolExecutor(12) as pool:
        rows = sorted(pool.map(unit, jobs), key=lambda r: (r['pair'], r['video']))
    assert len(rows) == 148 and sum(r['episodes'] for r in rows) == 3506 and not opened
    assert sum(r['prior_retention_rows'] for r in rows) == 97096
    OUT.mkdir(exist_ok=True, parents=True)
    bank.atomic_json(OUT/'plan.json', dict(units=rows, GT_open_attempts=0,
                                      frozen_clock=clock, retention=live.sha(ms)))
    for d in sorted(bank.PAIRS):
        stats = sum((Counter(branches=len(r['rows']), videos=bool(r['rows']), paid=r['paid'],
                             retained_rows=r['prior_retention_rows'], **r['clock'])
                     for r in rows if r['pair'] == d), Counter())
        print(d, dict(stats), flush=True)


def worker(slot):
    import torch

    bank.configure_worker()
    opened = bank.generation_guard()
    start = perf_counter()
    alloc = bank.read(OUT/'allocation.json')
    source = OUT/'plan.json'
    assert live.sha(source) == alloc['plan']
    plan = bank.read(source)
    teacher = bank.PeripheralFovealTeacher(bank.ROOT, [], OUT/f'teacher_{slot}.sqlite', pf_mode='FACE_V6')
    backend = teacher.backend
    assert backend.weight_sha == bank.EXPECTED_WEIGHT_SHA
    output, batch, measured = [], [], Counter()

    def forward():
        conditions = [a for _, row in batch for a in row]
        begin = perf_counter()
        raw = backend.forward([a[1] for a in conditions], [a[2] for a in conditions])
        measured.update(batches=1, requests=len(raw), forward_seconds=perf_counter()-begin)
        for (r, rendered), i in zip(batch, range(0, len(raw), 2), strict=True):
            measurements = {arm: dict(s, key=a[0], render=a[3])
                            for arm, s, a in zip(ARMS, raw[i:i+2], rendered, strict=True)}
            assert measurements['donor']['visual_tokens'] == measurements['review']['visual_tokens']
            output.append(dict(r, answers=measurements))
        batch.clear()

    for j in alloc['shards'][slot]:
        u = plan['units'][j]
        t, v = u['target'], u['video']
        md = live.subset_metadata(t, v)
        teacher.set_videos([video_spec(t, v, md['videos'][v])])
        for r in u['rows']:
            prepared = [teacher.prepare(r[arm]) for arm in ARMS]
            for _, _, _, rec in prepared:
                assert rec['clip']['route'] == r['route']
                assert max(rec['clip']['causal_frames']) <= r['frame']
            assert [x.size for x in prepared[0][1]] == [x.size for x in prepared[1][1]]
            if batch and batch[0][0]['route'] != r['route']:
                forward()
            batch.append((dict(r, pair=u['pair'], video=v), prepared))
            if len(batch) == 2:
                forward()
    if batch:
        forward()
    frozen = backend.seal_frozen()
    teacher.close()
    assert not opened and frozen['forward_batches'] == measured['batches']
    bank.atomic_json(OUT/f'worker_{slot}.json', dict(rows=output, plan=alloc['plan'], frozen=frozen,
        GT_open_attempts=0, peak_bytes=torch.cuda.max_memory_allocated(), cache_hits=0,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'], seconds=perf_counter()-start, work=measured))
    print(slot, len(output), flush=True)


def launch():
    start = perf_counter()
    opened = bank.generation_guard()
    source = OUT/'plan.json'
    plan = bank.read(source)
    ap = OUT/'allocation.json'
    cards, snapshot = bank.admit()
    if not ap.exists():
        jobs = [(i, len(r['rows'])) for i, r in enumerate(plan['units']) if r['rows']]
        assert jobs and cards
        shards = [[] for _ in range(min(len(jobs), len(cards)))]
        loads = [0] * len(shards)
        for i, n in sorted(jobs, key=lambda r: -r[1]):
            s = min(range(len(shards)), key=lambda j: loads[j])
            shards[s].append(i)
            loads[s] += n
        bank.atomic_json(ap, dict(shards=shards, cards=cards[:len(shards)], plan=live.sha(source),
                                  snapshot=snapshot, rows_per_shard=loads))
    a = bank.read(ap)
    assert live.sha(source) == a['plan']
    files = [OUT/f'worker_{s}.json' for s in range(len(a['shards']))]
    todo = [s for s, f in enumerate(files) if not f.exists()]
    assert len(cards) >= len(todo)

    def go(job):
        s, gpu = job
        with (OUT/f'worker_{s}.log').open('a') as handle:
            subprocess.run([sys.executable, '-m', 'scripts.a800_face_retention_review', 'worker', str(s)],
                check=True, stdout=handle, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu))

    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(go, zip(todo, cards)))
    expected = {(u['pair'], u['video'], r['frame']) for u in plan['units'] for r in u['rows']}
    found = set()
    facts = Counter()
    for f in files:
        unit = bank.read(f)
        assert not unit['cache_hits'] and not unit['GT_open_attempts'] and unit['plan'] == a['plan']
        weight = unit['frozen']
        assert weight['frozen_parameters_unchanged'] and weight['final_parameter_sha256'] == bank.EXPECTED_WEIGHT_SHA
        facts.update(unit['work'])
        for r in unit['rows']:
            k = r['pair'], r['video'], r['frame']
            assert k not in found
            found.add(k)
    assert found == expected and not opened
    bank.atomic_json(OUT/'before_GT.json', dict(plan=a['plan'], pairs=len(found), GT_open_attempts=0,
                      requested=facts, files={str(f): live.sha(f) for f in files}, wall=perf_counter()-start))
    print(dict(facts), len(found), 'pairs sealed', flush=True)


def summarize(samples, observed):
    from scipy.stats import rankdata

    p, y = samples[:, 0], samples[:, 1].astype(bool)
    positive = p >= .5
    n_pos = int(y.sum())
    n_neg = len(y)-n_pos
    auc = (rankdata(p)[y].sum()-n_pos*(n_pos+1)/2)/(n_pos*n_neg) if n_pos and n_neg else None
    return dict(queries=len(y), actual_matches=n_pos, accepted=int(positive.sum()),
                true_accept=int((positive & y).sum()), false_accept=int((positive & ~y).sum()),
                false_reject=int((~positive & y).sum()), true_reject=int((~positive & ~y).sum()),
                exact_photo_key=sum(bool(x) for x in observed),
                auroc=auc)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    src = OUT/'before_GT.json'
    sealed = bank.read(src)
    assert not sealed['GT_open_attempts'] and live.sha(OUT/'plan.json') == sealed['plan']
    plan = bank.read(OUT/'plan.json')
    photos = defaultdict(list)
    costs = []
    for name, digest in sealed['files'].items():
        f = Path(name)
        assert live.sha(f) == digest
        data = bank.read(f)
        costs.append({k: data[k] for k in ('gpu', 'peak_bytes', 'seconds', 'work', 'cache_hits')})
        for r in data['rows']:
            photos[r['pair'], r['video']].append(r)
    rows, groups = [], defaultdict(list)
    for u in plan['units']:
        d, t, v = (u[k] for k in ('pair', 'target', 'video'))
        found = photos[d, v]
        assert len(found) == len(u['rows'])
        m = live.subset_metadata(t, v)
        if not found:
            continue
        truths = truth(m, t, v)
        ids = {q['expression_id']: i for i, q in enumerate(m['episodes'])}
        addr = {tuple(k): i for i, k in enumerate(m['videos'][v]['observations'])}
        for r in found:
            report = dict(pair=d, video=v, route=r['route'], frame=r['frame'],
                          same_query=r['donor']['query_id'] == r['review']['query_id'])
            for arm in ARMS:
                a, b = r[arm], r['answers'][arm]
                label = truths[ids[a['query_id']], addr[a['frame_id'], a['track_id']]]
                report[arm] = dict(matched=bool(label), p=b['yes_probability_fp32'],
                                   visual_tokens=b['visual_tokens'], key=b['key'], query=a['query_id'],
                                   track=a['track_id'])
            report['donor_key_matches'] = r['donor']['key'] == report['donor']['key']
            report['donor_p_original'] = r['donor']['probability']
            report['same_language_tokens'] = r['answers']['donor']['language_tokens'] == r['answers']['review']['language_tokens']
            rows.append(report)
            groups[d].append(report)
            groups['all'].append(report)
    summary = {}
    for d, rr in sorted(groups.items()):
        true_records = {(r['video'], bank.PAIRS[r['pair']][1]) for r in rr}
        result = dict(videos=len(true_records), same_query=sum(r['same_query'] for r in rr),
            same_language_tokens=sum(r['same_language_tokens'] for r in rr),
            original_answer_changed=sum((r['donor']['p'] >= .5) != (r['donor_p_original'] >= .5) for r in rr),
            per_arm_visual_tokens=sum(r['review']['visual_tokens'] for r in rr),
            routes=Counter(r['route'] for r in rr))
        eligible = [u for u in plan['units'] if d in ('all', u['pair'])]
        result['scope'] = sum((Counter(u['clock'], paid=u['paid'], retained_rows=u['prior_retention_rows'])
                               for u in eligible), Counter())
        for arm in ARMS:
            x = np.array([(r[arm]['p'], r[arm]['matched']) for r in rr])
            result[arm] = summarize(x, [r['donor_key_matches'] for r in rr] if arm == 'donor' else [])
        clusters = defaultdict(Counter)
        for r in rr:
            m = clusters[bank.PAIRS[r['pair']][1], live.recording(r['video'])]
            a = r['review']
            m.update(n=1, tp=int(a['matched']), tn=int(not a['matched']),
                     preserve=int(a['matched'] and a['p'] >= .5),
                     reject=int(not a['matched'] and a['p'] < .5))
        if len(clusters) > 4:
            array = np.array([[m[k] for k in ('n', 'tp', 'tn', 'preserve', 'reject')] for m in clusters.values()])
            g = len(array)
            idx = np.random.RandomState(0).randint(g, size=(2000, g))
            draw = array[idx].sum(1)
            result['review_true_retention_ci'] = np.quantile(draw[:, 3]/draw[:, 1], [.025, .975]).tolist()
            result['review_false_rejection_ci'] = np.quantile(draw[:, 4]/draw[:, 2], [.025, .975]).tolist()
        summary[d] = result
        print(d, result, flush=True)
    bank.atomic_json(OUT/'matched_labels.json', rows)
    bank.atomic_json(bank.PUBLIC/(NAME+'.json'), dict(summary=summary, seal=live.sha(src),
                          measurement=sealed, costs=costs, labels_sha=live.sha(OUT/'matched_labels.json'),
                          counterfactual_rollout=False))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('step', choices=('contract', 'plan', 'launch', 'worker', 'evaluate'))
    cli.add_argument('slot', nargs='?', type=int)
    args = cli.parse_args()
    if args.step == 'worker':
        worker(args.slot)
    else:
        globals()[args.step]()
