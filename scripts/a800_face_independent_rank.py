"""Compare F25's continuous dual-stream readout and the same-budget dual-view scores."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_causal_occlusion_repair as evaluation
from scripts import a800_face_causal_pareto_counts as past

OUT = Path('/dev/shm/face_independent_rank_20261204')
OPPONENTS = ('FACE_SOFT_KD', 'FACE_POOLED')
METHODS = ('P_NATIVE', 'P_AT_P', *[cell for arm in OPPONENTS for cell in
                                  (arm,'P_AT_'+arm, arm+'_AT_P')])
main, kd, gaze = past.main, past.kd, past.gaze
official = evaluation.official
_original_edits = official.row_edits
read, write, pin, verify, sha = evaluation.read, evaluation.write, evaluation.pin, evaluation.verify, evaluation.sha


class BeforeCount(main.BudgetGaze):
    def emit(self, margin, prediction):
        continuous = prediction.astype(np.float32)
        output = super().emit(margin, prediction)
        self.readouts['BEFORE_COUNT'] = continuous
        return output


def replay(case, md, journal, folder, cutoff=None):
    learner = []

    def make(*args):
        a = BeforeCount(*args, reader=gaze.Reader(case), dest=folder, tag='F25',
                        mode='FEEDBACK' if case['target']=='SportsMOT' else 'KEEP',
                        video=case['evaluated_video'], record_order=False)
        learner.append(a)
        return a

    folder.mkdir(parents=True, exist_ok=True)
    states = {}
    _, fresh, stats = gaze.stream(case, None, folder, journal=journal, cutoff=cutoff, ranker_class=make,
                                  feature_root=gaze.INPUT/'student'/case['pair'], extra_readouts=states,
                                  external_budget=False)
    assert not fresh and stats['actual_calls']==sum(cutoff is None or r['frame_id']<=cutoff for r in journal)
    continuous = states['BEFORE_COUNT']
    roster = main.masks(case, md, journal, states, learner[0], cutoff=cutoff)
    return continuous, roster


def project_framewise(score, donor, obs):
    selected = np.zeros(donor.shape, dtype=bool)
    for cols in gaze.by_frame(obs).values():
        k = donor[:, cols].sum(axis=1)
        tracks = np.broadcast_to(obs[cols, 1], (len(score), len(cols)))
        order = np.lexsort((tracks, -score[:, cols]), axis=1)
        local = np.empty(order.shape, dtype=bool)
        np.put_along_axis(local, order, np.arange(len(cols))[None, :] < k[:, None], axis=1)
        selected[:, cols] = local
    return selected


def contract():
    obs = np.array([[0, 70], [0, 30], [1, 70], [1, 30]])
    saved = np.array([[False, True, False, False]])
    score = np.array([[.6, .6, .9, .3]], np.float32)
    tie = project_framewise(score, saved, obs)
    np.testing.assert_array_equal(tie, saved)
    score[0, 0] = .7
    expected = np.array([[True, False, False, False]])
    np.testing.assert_array_equal(project_framewise(score, saved, obs), expected)
    assert saved.sum() == expected.sum()
    print('PASS independent projection, exact counts and track ID ties', flush=True)


def unit(job):
    guard = gaze.generation_guard()
    u, src, ctrl, prefix = job
    c = u['case']
    d, v = c['pair'], c['evaluated_video']
    origin, controls = verify(src), verify(ctrl)
    assert origin['old'] == u['parent'] and origin['calls'] == controls['calls'] == origin['old_calls']
    assert not origin['GT_open_attempts'] and not controls['GT_open_attempts']
    actions = verify((origin['book'], origin['answers_sha']))
    assert all(max(row['causal_frames'])<=row['frame_id'] for row in actions)
    md = gaze.subset_metadata(c['target'], v)
    obs = np.asarray(md['videos'][v]['observations'])
    folder = OUT/'tracking'/'masks'/d/v
    existing = folder/'sealed.json'
    if existing.exists():
        r = verify(pin(existing))
        assert r['audit']['source'] == src and r['audit']['control'] == ctrl
        return pin(existing)
    p_score, roster = replay(c, md, actions, folder/'replay')
    assert np.isfinite(p_score).all() and p_score.shape == roster.shape
    primary = origin['task']
    np.testing.assert_array_equal(roster, gaze.mask_from_seal(Path(primary['folder']), md))
    if prefix:
        cutoff = int((obs[:, 0].min()+obs[:, 0].max())//2)
        keep = obs[:, 0] <= cutoff
        earlier, earlier_mask = replay(c, md, actions, folder/'prefix', cutoff)
        assert np.isnan(earlier[:, ~keep]).all()
        np.testing.assert_array_equal(p_score[:, keep], earlier[:, keep])
        np.testing.assert_array_equal(roster[:, keep], earlier_mask)
    context = dict(unit=dict(case=dict(pair=d,evaluated_video=v)), baseline_sha=src[1])
    tasks = {'P_NATIVE': primary}
    scores = {}
    counts = {}
    fixed = project_framewise(p_score, roster, obs)
    counts['P_AT_P_edits'] = int(np.count_nonzero(fixed != roster))
    tasks['P_AT_P'] = (primary if np.array_equal(roster, fixed) else official.compact.save_mask(
            folder/'P_AT_P', md, fixed.ravel(), context, 'P_AT_P', primary))

    for task in controls['tasks']:
        name = task['method'].removeprefix('F25_')
        if name not in OPPONENTS:
            continue
        bank = Path(task['folder'])
        stat = read(bank.parent/'fit.json')
        assert stat['steps']==4800 and stat['features']==9352 and stat['actual_calls']==origin['calls']
        f = bank/'causal_scores.npy'
        o = np.load(f, mmap_mode='r')
        scores.update(dict([pin(f)]))
        mask = gaze.mask_from_seal(bank, md)
        assert np.isfinite(o).all()
        np.testing.assert_array_equal(o>0, mask)
        np.testing.assert_array_equal(project_framewise(o, mask, obs), mask)
        tasks[name] = task
        for side, order, number, reference in (('P_AT_'+name,p_score,mask,task),
                                                (name+'_AT_P',o,roster,primary)):
            new = project_framewise(order, number, obs)
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(new[:,cols].sum(axis=1), number[:,cols].sum(axis=1))
            tasks[side] = reference if np.array_equal(number,new) else official.compact.save_mask(
                folder/side, md, new.ravel(), context, side, reference)
            counts[side+'_edits'] = int(np.count_nonzero(new != number))
    assert set(tasks)==set(METHODS) and not guard
    counts.update(actual_calls=origin['calls'], queries=len(md['episodes']))
    return official.seal(folder, dict(key=f'{d}/{v}', tasks=tasks, audit=dict(source=src, control=ctrl,
                  input_scores=scores, prefix=prefix, counts=counts, costs={})))


def jobs():
    f, g, plan = (past.INDEPENDENT/'before_GT.json', kd.OUT/'before_GT.json', main.OUT/'plan.json')
    pm, cm = read(f), read(g)
    assert not pm['GT_open_attempts'] and not cm['GT_open_attempts']
    units = []
    anchors = set(main.CASES)
    for u in read(plan)['units']:
        c = u['case']
        d, v = c['pair'], c['evaluated_video']
        p = past.INDEPENDENT/'units'/d/v
        o = kd.OUT/'units'/'F25'/d/v
        units.append((u, [str(p/'sealed.json'),pm['units'][str(p)]],
                      [str(o/'sealed.json'),cm['units'][str(o)]], (d,v) in anchors))
    assert len(units)==148 and sum(x[3] for x in units)==6
    return units, (f,g,plan)


def generate(pilot=False):
    contract()
    start = perf_counter()
    work, inputs = jobs()
    if pilot:
        work = [u for u in work if u[3]]
    else:
        assert sha(OUT/'pilot.json')
        p = read(OUT/'pilot.json')
        assert not p['GT_open_attempts'] and len(p['units'])==6
    with ProcessPoolExecutor(6 if pilot else 20) as pool:
        units = dict(pool.map(unit, work))
    assert len(units)==len(work)
    queries = sum(verify(item)['audit']['counts']['queries'] for item in units.items())
    assert pilot or queries==3506
    dst = OUT/'pilot.json' if pilot else OUT/'tracking'/'before_GT.json'
    write(dst, dict(units=units, GT_open_attempts=0, totals=dict(videos=len(work), queries=queries),
                    seconds=perf_counter()-start,
                    sources=dict(map(pin, (*inputs, OUT/'PROTOCOL.md', Path(__file__))))))
    print('SEALED', len(units), 'QUERIES', queries, flush=True)


def edits_with_primary(unit, methods):
    # The shared evaluator names its fixed-match reference BASE.
    tasks = dict(unit['tasks'], BASE=unit['tasks']['P_NATIVE'])
    pins = dict(unit['pins'], BASE=unit['pins']['P_NATIVE'])
    return _original_edits(dict(unit, tasks=tasks, pins=pins), methods)


def evaluate():
    dst = OUT/'tracking'
    f = dst/'before_GT.json'
    p = read(f)
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f,h in p['sources'].items())
    comparisons = [('P_AT_P','P_NATIVE')]
    for m in OPPONENTS:
        comparisons.extend((('P_AT_'+m,m), ('P_AT_P',m+'_AT_P'), ('P_NATIVE',m)))
    official.row_edits = edits_with_primary
    r = official.evaluate(dst, methods=METHODS, expected_units=148, comparisons=comparisons,
                          aggregate_existing=(dst/'official_receipts.json').exists())
    scores = r['metrics']['native']
    average = {name:float(np.mean([row[name]['HOTA'] for row in scores.values()])) for name in METHODS}
    write(OUT/'RESULT.json', dict(official=r, means=average, teacher_calls=0, gpu_calls=0,
                                 sources=dict(map(pin, (f, dst/'official_receipts.json', OUT/'pilot.json')))))
    print('OFFICIAL',average,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('pilot', 'generate', 'evaluate'))
    phase = parser.parse_args().phase
    if phase=='evaluate':
        evaluate()
    else:
        generate(pilot=phase=='pilot')
