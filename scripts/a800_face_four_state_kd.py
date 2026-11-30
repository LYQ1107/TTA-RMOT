"""Uniform questions on the causal clock, followed by the original full-width offline distillation."""
import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from flex_uda.active.four_state import marginals
from scripts.a800_face_four_state_active import OUT as ACTIVE, Teacher, CORE, cases
from scripts.a800_face_pair_decision import LIVE, PILOT, SEEN
from scripts.a800_face_shared_kd import Material, V6, PAIRS, EXPECTED_WEIGHT_SHA, configure_worker, generation_guard, read, file_sha, atomic_json
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from flex_uda.presence.predictions import seal_mask, verify_predictions

OUT = ACTIVE.parent / 'face_four_state_kd_20261201'


def units():
    return [c for c in cases() if c['evaluated_video'] == CORE[c['target']]]


def collect(c, teacher, folder):
    pair, video = c['pair'], c['evaluated_video']
    material = Material(c)
    ref = (PILOT if (pair, video) in SEEN else LIVE) / 'active' / pair / video
    journal = ref / 'answers.jsonl'
    assert file_sha(journal) == read(ref / 'sealed.json')['files'][journal.name]
    expected = Counter(json.loads(line)['frame_id'] for line in journal.read_text().splitlines())
    seen, paid, targets = set(), 0, defaultdict(list)
    teacher.begin(folder)
    files = {}
    for frame in np.unique(material.frames):
        t = int(frame)
        lo, hi = material.frames.searchsorted(t), material.frames.searchsorted(t, side='right')
        at = material.chronological[lo:hi]
        tracks = material.obs[at, 1].tolist()
        seen.update(tracks)
        nq = len(material.queries)
        size = min(4, max(1, round(.075 * nq * len(seen))) - paid, nq * len(at))
        assert size == expected[t]
        if not size:
            continue
        seed = int.from_bytes(hashlib.sha256(f'0|{pair}|{video}|{t}'.encode()).digest()[:4], 'big')
        rng = np.random.RandomState(seed)
        q, k = np.divmod(rng.choice(nq * len(at), size, replace=False), len(at))
        partners = np.full(size, -1)
        slots = np.flatnonzero((paid + np.arange(size)) % 4 == 0)
        if len(slots) and len(at) > 1:
            slot = slots[0]
            others = np.flatnonzero(np.arange(len(at)) != k[slot])
            partners[slot] = rng.choice(others[np.argsort(np.asarray(tracks)[others])])
        teacher.partners = partners
        uids = q * len(material.obs) + at[k]
        rows = [material.rows[i] for i in material.chronological[:hi]]
        spec = dict(target=material.target, video_id=video, image_root=material.image_root, observations=rows,
                    image_offset=0, extension='.jpg' if material.target == 'SportsMOT' else '.png',
                    delta={'Dance':2, 'SportsMOT':3, 'KITTI-V2':1}[material.target])
        answers = teacher.ask(spec, [material.request(int(uid), t) for uid in uids])
        observed, states = teacher.last
        assert list(observed) == tracks
        assert all(max(ans['clip']['causal_frames']) <= t for ans in answers)
        for j, (uid, ans) in enumerate(zip(uids, answers)):
            targets[int(uid)].append(ans['yes_probability'])
            if partners[j] >= 0:
                other_uid = int(q[j] * len(material.obs) + at[partners[j]])
                targets[other_uid].append(float(marginals(states[j])[1]))
        paid += size
        f = f'batches/{t}.json'
        files[f] = file_sha(folder / f)
    assert paid == sum(expected.values())
    path = folder / 'uniform_targets.json'
    atomic_json(path, {str(k):v for k,v in sorted(targets.items())})
    files[path.name] = file_sha(path)
    stats = dict(calls=paid, new_calls=teacher.physical_calls, cache=paid-teacher.physical_calls,
                 visual_tokens=sum(sum(b['visual_tokens']) for b in teacher.timings), images=sum(sum(b['images']) for b in teacher.timings),
                 seconds=sum(b['seconds'] for b in teacher.timings), paired=sum(sum(j>=0 for j in b['partners']) for b in teacher.timings),
                 peak=max(b['peak'] for b in teacher.timings), source_clock=file_sha(journal))
    return targets, files, stats


def fit(c, teacher, guard):
    from flex_uda.active.fullscope_visual_runtime import Context
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events
    from scripts.a800_foveated_route1_v6_primary import _fit_ordinary_from_subset, probability_scores
    p,v = c['pair'],c['evaluated_video']
    folder = OUT / 'units' / p / v
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'sealed.json').exists():
        for item in read(folder/'sealed.json')['tasks']:
            verify_predictions(Path(item['folder']))
        return
    targets, files, cost = collect(c,teacher,folder)
    shutil.copyfile(V6/'units'/p/v/'unlabeled_normalizer.npz',folder/'unlabeled_normalizer.npz')
    files['unlabeled_normalizer.npz']=file_sha(folder/'unlabeled_normalizer.npz')
    md=subset_metadata(c['target'],v)
    context=Context(c,folder,None,0)
    events=broker_rows_to_events(context,[dict(uid=k,probability=float(np.mean(a))) for k,a in sorted(targets.items())])
    hp=read(V6/'registration.json')['hyperparams']
    assert len(context.mean)==9352 and hp['ordinary_max_steps']==4800
    soft,pooled,stats=_fit_ordinary_from_subset(context,FastVideoFeatureAccessor(context),events,hp,'cuda:0',min_steps=4800)
    assert stats['fit']['steps']==4800 and stats['events']==len(targets)
    tasks=[]
    for method,prob in [('SOFT',soft),('POOLED',pooled)]:
        dst=folder/method;dst.mkdir(exist_ok=True)
        seal_mask(dst,md,probability_scores(prob).ravel()>0,target=c['target'],model=PAIRS[p][0],method=method,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=method,folder=str(dst)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(files=files,tasks=tasks,cost=cost,fit=stats,soft_labels=sum(map(len,targets.values())),
                  protocol='OFFLINE_FULL_VIDEO_STRONG_REFERENCE',GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        main(OUT,'scripts.a800_face_four_state_kd',max_cards=2)
    elif a.phase=='worker':
        configure_worker();guard=generation_guard();OUT.mkdir(parents=True,exist_ok=True)
        teacher=Teacher(OUT/f'worker_{a.shard}.sqlite')
        for c in sorted(units(),key=lambda c:-c['logical_budget'])[a.shard::a.workers]:
            fit(c,teacher,guard)
        teacher.close()
    elif a.phase=='seal':
        receipts={};tasks=[]
        for c in units():
            d=OUT/'units'/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert not s['GT_open_attempts'] and all(file_sha(d/f)==h for f,h in s['files'].items())
            for task in s['tasks']:verify_predictions(Path(task['folder']))
            receipts[str(d)]=file_sha(d/'sealed.json');tasks.extend(s['tasks'])
        assert len(tasks)==12
        atomic_json(OUT/'before_GT.json',dict(units=receipts,tasks=tasks))
    elif a.phase=='eval':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        m=read(OUT/'before_GT.json');assert all(file_sha(Path(k)/'sealed.json')==h for k,h in m['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(m['tasks'],max_workers=6))
    else:ap.error('unknown phase')

