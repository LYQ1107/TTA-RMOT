"""A/B replay of FACE's production readouts with unused diagnostic masks omitted."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import logit

from scripts import a800_face_ranker_exact_profile as setup
from flex_uda.active.chromatic_evidence import ChromaticGaze, PrefixRanker, score_with_count
from flex_uda.active.identity_edge import student_probability
from scripts.a800_face_identity_edge import EdgeGaze, OrderedPair
from scripts.a800_face_pair_decision import VerifyingGaze, corrected, nominate

OUT = setup.OUT / 'lean'
cold, gaze, age = setup.cold, setup.gaze, setup.age

CHROMATIC = ChromaticGaze.emit
ORDERED = OrderedPair.emit
EDGE = EdgeGaze.emit


def color_only(self, margin, pred):
    direct = PrefixRanker.emit(self, margin, pred)
    prior = self.old(pred, margin)
    mass = self.old((direct > 0).astype(float), margin)
    weight = self.cues['REAL'][1] * self.trust['REAL'].w[self.rules.group, None]
    soft = self.expert('REAL', prior)
    hard = self.expert('REAL', mass)
    count = np.floor((mass + weight * (hard - mass)).sum(1) + .5).astype(int)
    ranked = direct + logit(np.clip(prior + weight * (soft - prior), 1e-8, 1-1e-8)) - logit(np.clip(prior, 1e-8, 1-1e-8))
    self.readouts = {}
    return score_with_count(ranked, count)


def visual_only(self, margin, pred):
    output = VerifyingGaze.emit(self, margin, pred)
    base = output > 0
    self.color_score = self.readouts['COLOR']
    if len(self.tids) > 1:
        alternative = self.visual(margin, pred)
        pairs = self.proposals if self.proposals is not None else nominate(base, alternative, self.tids)
        self.final_pair, self.final_visual = pairs, alternative
        take = corrected(base, pairs, alternative, np.asarray((1., 1.)), self.tids)
    else:
        take = base
    self.readouts = {'BASE': output, 'VISUAL': np.where(take, 1., -1.)}
    return self.readouts['VISUAL']


def visual_with_order(self, margin, pred):
    visual_only(self, margin, pred)
    base = self.readouts['BASE'] > 0
    color = self.color_score
    hits = color > 0
    votes = self.parents.edge @ hits.astype(np.int32)
    tier = np.where(hits, 0, np.where(votes > 0, 1, 2))
    order = np.lexsort((np.broadcast_to(self.tids, color.shape), -np.where(tier == 1, margin, 0.),
                       -np.where(tier == 1, votes, color), tier), axis=1)
    rank = np.argsort(order, axis=1)
    selected = self.readouts['VISUAL'] > 0
    assert np.array_equal(rank < base.sum(1)[:, None], base)
    self.readouts['ORDER'] = -rank.astype('float32') - (~selected) * len(self.tids)
    return self.readouts['VISUAL']


def learned_only(self, margin, pred):
    base = self._ordered_emit(margin, pred) > 0
    learned = base.copy()
    used = set()
    comparisons = self.comparisons
    weight = comparisons.weight
    for (q, a, b), record in sorted(comparisons.live.items(), key=lambda row: (-row[1]['frame'], row[0])):
        if (q, a) in used or (q, b) in used:
            continue
        used.update(((q, a), (q, b)))
        columns = [self.edge_ids[a], self.edge_ids[b]]
        old = base[q, columns]
        student = student_probability(old, pred[q, columns])
        forecast = student + weight * (np.asarray(record['answers']) - student)
        learned[q, columns] = np.where(forecast == .5, old, forecast > .5)
    self.readouts = {'LEARNED': np.where(learned, 1., -1.)}
    return self.readouts['LEARNED']


@contextmanager
def readouts(lean):
    checks = {k: sha256() for k in ('COLOR', 'VISUAL', 'ORDER', 'LEARNED')}
    calls = Counter()

    def audited(fn, keys):
        def call(obj, margin, pred):
            result = fn(obj, margin, pred)
            values = {k: obj.readouts[k] for k in keys if k != 'COLOR'}
            if keys == ('COLOR',):
                values['COLOR'] = result
            for key, value in values.items():
                checks[key].update(np.ascontiguousarray(value).view(np.uint8))
                calls[key] += 1
            return result
        return call

    # The shadow used by pre_visual bypasses EdgeGaze. Both routes use the same ordered data.
    with ExitStack() as stack:
        stack.enter_context(patch.object(ChromaticGaze, 'emit', audited(color_only if lean else CHROMATIC, ('COLOR',))))
        ordered_method = audited(visual_with_order if lean else ORDERED, ('VISUAL', 'ORDER'))
        stack.enter_context(patch.object(OrderedPair, 'emit', ordered_method))
        if lean:
            stack.enter_context(patch.object(EdgeGaze, '_ordered_emit', ordered_method, create=True))
        stack.enter_context(patch.object(EdgeGaze, 'emit', audited(learned_only if lean else EDGE, ('LEARNED',))))
        yield checks, calls


def measure(direction, mode, *, owner=None, readout=None):
    guard = gaze.generation_guard()
    parent = setup.PARENT / 'units' / direction / mode
    doc = age.read(parent / 'sealed.json')
    input_path = parent / 'answers.json'
    assert age.sha(input_path) == doc['answers_sha'] and not doc['GT_open_attempts']
    unit = cold.benchmark_input(direction, Path('/dev/shm/face_cold_overlap_20261204/cold'))
    md = gaze.subset_metadata('KITTI-V2', '0005')
    obs = np.asarray(md['videos']['0005']['observations'])
    reference = gaze.mask_from_seal(parent / 'predictions', md)
    journal = age.read(input_path)
    assert all(max(r['causal_frames']) <= r['frame_id'] for r in journal)
    runs = []
    check = []
    for name, lean in (('A0', False), ('B0', True), ('B1', True), ('A1', False), ('PA', False), ('PB', True)):
        dest = OUT / mode / name
        dest.mkdir(parents=True, exist_ok=False)
        cutoff = 31 if name.startswith('P') else None
        with readouts(lean) as (results, counts):
            t = perf_counter()
            mask, generated, stats, _ = age.primary.replay_case(unit, mode, dest, journal=journal, cutoff=cutoff)
            seconds = perf_counter() - t
        assert not generated
        keys = {a: h.hexdigest() for a, h in results.items()}
        if cutoff is None:
            assert stats['actual_calls'] == len(journal)
            output, _ = readout(md, '0005', mode, dest, mask, journal)
            np.testing.assert_array_equal(output, reference)
            runs.append(dict(lean=lean, seconds=seconds, adaptation=stats['adapt_and_emit_sec'],
                             outputs=keys, counts=counts))
        else:
            assert stats['actual_calls'] == len([x for x in journal if x['frame_id'] <= cutoff])
            assert mask.shape[1] == (obs[:, 0] <= cutoff).sum()
            check.append((mask, keys, counts))
    assert not guard
    np.testing.assert_array_equal(check[0][0], check[1][0])
    assert check[0][1:] == check[1][1:] and all(r['outputs'] == runs[0]['outputs'] and r['counts'] == runs[0]['counts'] for r in runs)
    saved = float(np.mean([r['seconds'] for r in runs if not r['lean']]) - np.mean([r['seconds'] for r in runs if r['lean']]))
    age.write(OUT / mode / 'RESULT.json', dict(runs=runs, prefix=check[0][1], saved=saved,
              input=age.pinned(input_path), GT_open_attempts=0, new_teacher_calls=0))
    print(mode, 'production output SHA equal, elapsed savings', saved, flush=True)


def main():
    setup.configure_before_cuda()
    import torch
    torch.set_num_threads(1)
    for mode in ('F15', 'F25', 'EARLY'):
        with patch.object(cold, 'arm', measure):
            age.run_cold_arm('C2', mode, False)


if __name__ == '__main__':
    main()
