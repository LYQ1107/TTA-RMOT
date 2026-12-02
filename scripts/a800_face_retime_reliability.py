"""Separate promotion and downstream calibration under one sealed active teacher ledger."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_active_witness_full as full
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import approved

NAME = 'face_retime_reliability_20261203'
OUT = full.OUT.with_name(NAME)
PUBLIC = full.pilot.PUBLIC
clock, prior = full.pilot, full.pilot.prior
gaze, read, sha, write = full.gaze, full.read, full.sha, full.write
METHODS = ('HOLD', 'ADD_ONLY', 'DROP_ONLY', 'POOLED', 'SIGNED')


class RecordedClock(clock.ActiveClock):
    def __init__(self, *args, paid, transfer, **kwargs):
        super().__init__(*args, **kwargs)
        self.paid = prior.measured.batches(paid)
        self.allow_promotions = transfer
        self.probabilities = {}
        self.suppressed = 0

    def record_before_questions(self, frame, tracks, margin, prediction):
        super().record_before_questions(frame, tracks, margin, prediction)
        original = self.paid.get(frame, ())
        if original:
            where = {int(track): j for j, track in enumerate(tracks)}
            for row in original:
                key = prior.key(row)
                assert key not in self.probabilities
                self.probabilities[key] = float(prediction[self.ids[row['query_id']], where[row['track_id']]])

    def modify_clock(self, frame, tracks, logits, prediction, crosses, mix, batch, descriptors):
        if self.allow_promotions:
            super().modify_clock(frame, tracks, logits, prediction, crosses, mix, batch, descriptors)
        else:
            self.clock[frame] = self.paid.get(frame, ())

    def local_evidence(self, frame, tracks, q, k, y):
        ordinary = super().local_evidence(frame, tracks, q, k, y)
        if not self.allow_promotions:
            self.suppressed += len(self.promote)
            self.promote.clear()
        return ordinary


def discrepancies(paid, reference, treatment):
    reports = []
    for row in paid:
        key = prior.key(row)
        base, alternative = reference[key], treatment[key]
        if (base >= .5) != (alternative >= .5):
            reports.append((*key, int(alternative >= .5), row['probability'], base, alternative))
    return reports


def gating(obs, hold, active, feedback):
    additions, deletions = active & ~hold, hold & ~active
    masks = dict(ADD_ONLY=hold | additions, DROP_ONLY=hold & ~deletions,
                 SIGNED=hold.copy(), POOLED=hold.copy())
    have = np.zeros((2, 2), dtype=float)
    by_track = defaultdict(lambda: np.zeros((2, 2), dtype=float))
    events = defaultdict(list)
    counted = set()
    for f, query, tr, side, teacher, _, _ in feedback:
        if (tr, side) not in counted:
            events[f].append((tr, side, teacher if side else 1-teacher))
            counted.add((tr, side))
    edits = np.stack((deletions, additions))
    count = Counter()
    for frame, ix in gaze.by_frame(obs).items():
        wished = edits[:, :, ix]
        if wished.any():
            state = np.stack([have-by_track.get(int(tr), 0) for tr in obs[ix, 1]])
            state[..., 1] = np.clip(state[..., 1], 0, state[..., 0])
            for arm, apply in (
                ('SIGNED', approved(state).T[:, None, :] & wished),
                ('POOLED', approved(state.sum(1))[None, None, :] & wished),
            ):
                masks[arm][:, ix] = (hold[:, ix] & ~apply[0]) | apply[1]
                n_drop, n_add = apply.sum((1, 2))
                count.update({arm+'_add': int(n_add), arm+'_drop': int(n_drop)})
        for tr, side, success in events.get(frame, ()):
            update = (1., success)
            have[side] += update
            by_track[tr][side] += update
    return masks, dict(counts=count, witness=have.tolist())


def contract():
    obs = np.array([(f, tr) for f in range(5) for tr in range(1, 6)])
    hold = np.array([[True]*len(obs), [False]*len(obs)])
    active = ~hold
    events = [(i-1, 'q', i, 0, 0., .8, .1) for i in range(1, 5)]
    events += [(3, 'q2', 4, 1, 0., .1, .8)]
    full_read, receipt = gating(obs, hold, active, events)
    # The fourth yes-to-drop witness is learned after frame three, then removed for its own identity.
    expect = hold.copy()
    expect[0, -1] = False
    np.testing.assert_array_equal(full_read['SIGNED'], expect)
    # A disagreeing add witness affects pooled support only.
    np.testing.assert_array_equal(full_read['POOLED'], hold)
    assert receipt['witness'] == [[4., 4.], [1., 0.]]
    short = obs[:, 0] <= 3
    prefix, _ = gating(obs[short], hold[:, short], active[:, short], events)
    assert all(np.array_equal(prefix[m], full_read[m][:, short]) for m in full_read)
    print('PASS causal prequential signed gate, exact physical-ID subtraction and abstention', flush=True)


def prepare():
    guard = gaze.generation_guard()
    stamp = full.OUT/'comparison_master.json'
    bank = read(stamp)
    source_plan = full.OUT/'comparison_plan.json'
    previous = read(PUBLIC/(full.NAME+'_COMPARISON.json'))
    assert not bank['GT_open_attempts'] and bank['plan'] == sha(source_plan) and previous['seal'] == sha(stamp)
    refs = {}
    for f, h in bank['units'].items():
        p = Path(f)
        r = read(p)
        assert sha(p) == h and not r['GT_open_attempts']
        t = r['task']
        if t['method'] == 'RETIME':
            refs[t['pair'], t['video']] = [f, h]
    units = []
    for row in read(source_plan)['rows']:
        c = row['case']
        key = c['pair'], c['evaluated_video']
        units.append(dict(row, retime=refs[key]))
    assert len(units) == 148 and sum(u['episodes'] for u in units) == 3506 and not guard
    plan = dict(source=sha(stamp), protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')), rows=units, GT_open_attempts=0)
    path = OUT/'plan.json'
    if path.exists():
        assert read(path) == plan
    else:
        write(path, plan)
    return plan


def two_replays(unit, device, root, *, paid, old, new, cutoff=None):
    c = unit['case']
    queries = read(Path(c['temporal_queries']))['queries']
    result = {}
    for transfer in (True, False):
        packets = clock.LivePackets(old, new, None, archived_reference=True)

        def model(*args, **kwargs):
            return RecordedClock(*args, queries=queries, paid=paid, transfer=transfer, **kwargs)

        m = 'RETIME' if transfer else 'HOLD'
        meta, mask, _, state, agent = prior.stream(
            unit, 'ROUTE_ID', device, root/m, packets, journal=paid, cutoff=cutoff, ranker=model)
        assert not packets.fresh
        window = [a for a in paid if cutoff is None or a['frame_id'] <= cutoff]
        assert state['actual_calls'] == len(window) and agent.probabilities.keys() == {prior.key(a) for a in window}
        result[m] = (mask, agent)
    return meta, result


def run_unit(unit, device):
    guard = gaze.generation_guard()
    c = unit['case']
    d, target, video = (c[k] for k in ('pair', 'target', 'evaluated_video'))
    model = gaze.PAIRS[d][0]
    root = OUT/'videos'/d/video
    pin = root/'sealed.json'
    manifest = sha(OUT/'plan.json')
    if pin.exists():
        previous = read(pin)
        assert manifest == previous['manifest'] and not previous['GT_open_attempts']
        assert all(sha(root/f) == h for f, h in previous['files'].items())
        return str(pin), sha(pin)
    start = perf_counter()
    p, h = unit['retime']
    p = Path(p)
    assert sha(p) == h
    record = read(p)
    assert not record['GT_open_attempts']
    for f, expected in record['files'].items():
        assert sha(p.parent/f) == expected
    paid = read(p.parent/'actions.json')
    assert all(max(a['causal_frames']) <= a['frame_id'] for a in paid)
    assert len(paid) == record['spent']
    _, old = prior.validated(unit, 'DONOR')
    _, new = prior.validated(unit, 'JOINT')
    md, duo = two_replays(unit, device, root/'raw', paid=paid, old=old, new=new)
    observed, active = duo['RETIME']
    held, local = duo['HOLD']
    np.testing.assert_array_equal(observed, gaze.mask_from_seal(Path(record['task']['folder']), md))
    assert active.readable() == read(p.parent/'witnesses.json')
    assert json.loads(json.dumps(active.history_clock)) == read(p.parent/'tickets.json')
    obs = np.asarray(md['videos'][video]['observations'])
    split = int((obs[0, 0]+obs[-1, 0])//2)
    feedback = discrepancies(paid, local.probabilities, active.probabilities)
    gates, counts = gating(obs, held, observed, feedback)
    ok = obs[:, 0] <= split
    _, prefix = two_replays(unit, device, root/'prefix', paid=paid, old=old, new=new, cutoff=split)
    for m, (arr, authority) in prefix.items():
        base, agent = duo[m]
        np.testing.assert_array_equal(arr, base[:, ok])
        assert all(p == agent.probabilities[h] for h, p in authority.probabilities.items())
    check, _ = gating(obs[ok], prefix['HOLD'][0], prefix['RETIME'][0], [a for a in feedback if a[0] <= split])
    for m in check:
        np.testing.assert_array_equal(check[m], gates[m][:, ok])
    masks = dict(HOLD=held, **gates)
    tasks, files = {}, {}
    write(root/'feedback.json', feedback)
    files['feedback.json'] = sha(root/'feedback.json')
    assert not guard
    for arm in METHODS:
        mask = masks[arm]
        dest = root/arm
        gaze.seal_mask(dest, md, mask.ravel(), target=target, model=model, method=arm, GT_open_attempts=0)
        gaze.verify_predictions(dest)
        f = dest/'predictions_seal.json'
        files[str(f.relative_to(root))] = sha(f)
        tasks[arm] = dict(pair=d, video=video, method=arm, folder=str(dest))
    assert not guard
    write(pin, dict(manifest=manifest, tasks=tasks, source=record['task'], files=files, episodes=unit['episodes'],
                  input_rows=len(paid), suppressed=local.suppressed, release=sum(x['status']=='released' for x in active.readable()),
                  feedback=len(feedback), counts=counts, GT_open_attempts=0, device=device, seconds=perf_counter()-start))
    print('SEALED', d, video, len(paid), len(feedback), counts['counts'], round(perf_counter()-start, 2), flush=True)
    return str(pin), sha(pin)


def smoke():
    plan = prepare()
    expected = set(full.SMOKE_CASES)
    for job in plan['rows']:
        if (job['case']['pair'], job['case']['evaluated_video']) in expected:
            run_unit(job, 'cpu')


def shard(index):
    from scripts.a800_face_causal_pareto_kd import configure

    configure()
    scan = read(OUT/'admission.json')
    plan = OUT/'plan.json'
    assert scan['plan'] == sha(plan)
    jobs = read(plan)['rows']
    signed = dict(run_unit(jobs[i], 'cuda' if jobs[i]['logical'] >= 2000 else 'cpu') for i in scan['shards'][index])
    write(OUT/f'shard{index}.json', signed)


def launch():
    plan = prepare()
    cards, state = gaze.admit()
    path = OUT/'admission.json'
    if not path.exists():
        shards = [[] for _ in cards]
        loads = np.zeros(len(cards))
        for i in sorted(range(len(plan['rows'])), key=lambda x: -plan['rows'][x]['logical']):
            k = int(loads.argmin())
            shards[k].append(i)
            loads[k] += plan['rows'][i]['logical']*.028 + 5
        write(path, dict(plan=sha(OUT/'plan.json'), cards=cards, snapshot=state, shards=shards))
    scan = read(path)
    work = [(i, gpu) for i, gpu in enumerate(scan['cards']) if not (OUT/f'shard{i}.json').exists()]
    assert all(gpu in cards for _, gpu in work)

    def run(item):
        i, gpu = item
        with (OUT/f'shard{i}.log').open('a') as log:
            subprocess.run([sys.executable, '-m', 'scripts.a800_face_retime_reliability', 'shard', '--slot', str(i)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu), stdout=log, stderr=subprocess.STDOUT,
                           check=True)

    start = perf_counter()
    if work:
        with ThreadPoolExecutor(len(work)) as pool:
            list(pool.map(run, work))
    combined = {}
    for i in range(len(scan['cards'])):
        combined.update(read(OUT/f'shard{i}.json'))
    assert len(combined) == 148
    write(OUT/'before_GT.json', dict(units=combined, plan=sha(OUT/'plan.json'), schedule=sha(path), GT_open_attempts=0,
                                     wall=perf_counter()-start))
    print('SEALED 148 same-ledger units', flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording
    from scripts.a800_face_proxy_risk import truth

    master = OUT/'before_GT.json'
    saved = read(master)
    assert not saved['GT_open_attempts'] and saved['plan'] == sha(OUT/'plan.json') and len(saved['units']) == 148
    jobs = {(u['case']['pair'], u['case']['evaluated_video']): u for u in read(OUT/'plan.json')['rows']}
    receipts, tasks = {}, []
    for f, h in saved['units'].items():
        path = Path(f)
        rec = read(path)
        assert sha(path) == h and not rec['GT_open_attempts']
        assert all(sha(path.parent/key) == digest for key, digest in rec['files'].items())
        t = rec['source']
        receipts[t['pair'], t['video']] = (path.parent, rec)
        tasks.extend(rec['tasks'].values())
    path = OUT/'official.json'
    if not path.exists():
        outcome = evaluate_many(tasks, max_workers=22, use_cache=False)
        assert outcome['evaluated_tasks'] == 740 and not outcome['cache_hits']
        write(path, dict(seal=sha(master), outcome=outcome))
    official = read(path)
    assert official['seal'] == sha(master)
    by, diffs, attribution, counts, membership = {}, {}, {}, {}, {}
    labels = (*METHODS, 'RETIME', 'FORMAL')
    for d, (_, target) in gaze.PAIRS.items():
        t = defaultdict(list)
        counter = Counter()
        assess = [Counter(), Counter()]
        edits = defaultdict(Counter)
        for (other, video), (folder, rec) in receipts.items():
            if d != other:
                continue
            for arm, task in rec['tasks'].items():
                t[arm].append(task)
            t['RETIME'].append(rec['source'])
            t['FORMAL'].append(jobs[d, video]['formal'])
            counter.update(episodes=rec['episodes'], paid=rec['input_rows'], original_promotions=rec['release'],
                           held_promotions=rec['suppressed'], feedback_positions=rec['feedback'])
            counter.update(rec['counts']['counts'])
            log = read(folder/'feedback.json')
            md = gaze.subset_metadata(target, video)
            obs = {tuple(x): i for i, x in enumerate(md['videos'][video]['observations'])}
            qid = {q['expression_id']: i for i, q in enumerate(md['episodes'])}
            y = truth(md, target, video)
            base = gaze.mask_from_seal(Path(rec['source']['folder']), md)
            for arm, task in rec['tasks'].items():
                adapted = gaze.mask_from_seal(Path(task['folder']), md)
                add, drop = adapted & ~base, base & ~adapted
                edits[arm].update(true_add=int((add & y).sum()), false_add=int((add & ~y).sum()),
                                  true_drop=int((drop & y).sum()), false_drop=int((drop & ~y).sum()))
            for f, q, tr, side, reply, prev, alt in log:
                valid = bool(y[qid[q], obs[f, tr]])
                assess[side].update(n=1, gt_agree=int(valid==bool(side)),
                                    teacher_agree=reply if side else 1-reply,
                                    brier_hold=(prev-valid)**2, brier_active=(alt-valid)**2)
        scores = {}
        groups = defaultdict(dict)
        for arm in labels:
            scores[arm], videos, error = result(t[arm])
            assert error == 0
            for v, value in videos.items():
                key = recording(v) if target == 'SportsMOT' else v
                groups[key][arm] = groups[key].get(arm, 0) + value
        by[d] = scores
        diffs[d] = {k: intervals(groups, k, 'RETIME', target == 'KITTI-V2') for k in METHODS}
        attribution[d] = assess
        counts[d] = counter
        membership[d] = edits
    assert sum(x['episodes'] for x in counts.values()) == 3506
    assert sum(x['paid'] for x in counts.values()) == 13937
    macro = {k: float(np.mean([z[k]['HOTA'] for z in by.values()])) for k in labels}
    reference = read(PUBLIC/(full.NAME+'_COMPARISON.json'))['macro']
    assert all(abs(macro[k]-reference[k]) < 1e-9 for k in ('RETIME', 'FORMAL'))
    gate = bool(macro['SIGNED'] - macro['RETIME'] >= .15
                and all(macro['SIGNED'] > macro[k] for k in METHODS if k != 'SIGNED')
                and all(diffs[d]['SIGNED']['delta'] > 0 for d in ('C3', 'C4')))
    report = PUBLIC/NAME
    write(report.with_suffix('.json'), dict(seal=sha(master), official=official['outcome'], metrics=by, macro=macro,
         effects=diffs, forecast_GT_audit=attribution, membership_vs_RETIME=membership, counts=counts, gate=gate, wall=saved['wall'], GT_open_attempts=0))
    report.with_suffix('.md').write_text(
        '# 同一主动账本上的跨轨写入和递归可靠性\n\n'
        f'6 个方向、148 个单元、3,506 条表达、13,937 个原付费答复。RETIME 原名单、见证和时钟逐项相等。'
        f'740 套新增名单先封存后独立官评，HOTA 复算误差 0.0。生成 GT 打开和本轮新增教师前向均为 0。'
        f'并行重放 {saved["wall"]:.2f} 秒。晋级条件为 {gate}。结果为官方 Val 上的 DEV。\n\n'
        +table(['方法','六方向宏 HOTA'], list(macro.items()))+'\n\n'
        +table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50','相对主动时钟','95% 区间'],
               [[d, k, *[z[m] for m in ('HOTA','DetA','AssA','IDF1','TP50','FP50')],
                 diffs[d].get(k, {}).get('delta'), diffs[d].get(k, {}).get('ci95')]
                for d, x in by.items() for k, z in x.items()])+'\n\n'
        +table(['方向','原槽','原放行','HOLD 中取消','改判预报','SIGNED 新增','SIGNED 删除'],
               [[d, *[z[k] for k in ('paid','original_promotions','held_promotions','feedback_positions',
                                    'SIGNED_add','SIGNED_drop')]] for d, z in counts.items()])+'\n\n'
        +table(['方向','预报变化','地址数','GT 同意','教师软同意','HOLD GT Brier 合计','RETIME GT Brier 合计'],
               [[d, label, *[c[k] for k in ('n','gt_agree','teacher_agree','brier_hold','brier_active')]]
                for d, result_by_sign in attribution.items()
                for label, c in zip(('删除','新增'),result_by_sign,strict=True)])+'\n\n'
        +table(['方向','相对 RETIME','真新增','误新增','删除真目标','删除误检'],
               [[d, arm, *[c[k] for k in ('true_add','false_add','true_drop','false_drop')]]
                for d, cells in membership.items() for arm, c in cells.items()])+'\n\n'
        +f'[预登记]({NAME}_PROTOCOL.md) · [原实测账本]({full.NAME}_COMPARISON.md)\n', encoding='utf-8')
    print(macro, gate, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase', choices=('contract','prepare','smoke','launch','shard','evaluate'))
    ap.add_argument('--slot', type=int)
    args = ap.parse_args()
    if args.phase == 'shard':
        shard(args.slot)
    else:
        globals()[args.phase]()
