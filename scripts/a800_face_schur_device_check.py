"""Measure FP64 Schur replay on CPU and A800 using independently sealed answers."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_paired_live as live
from scripts.a800_face_roster_choice import mask_from_seal


NAME = 'face_schur_device_check_20261202'
OUT = live.OUT.parent / NAME
bank = live.bank


class CudaLiveRanker(live.LiveRanker):
    schur_device = 'cuda'


def inventory():
    plan = bank.read(live.OUT / 'plan.json')
    selected = {
        d: max((x for x in plan['units'] if x['case']['pair'] == d),
               key=lambda x: (x['calls'], x['case']['evaluated_video']))
        for d in sorted(bank.PAIRS)
    }
    units = {}
    for d, item in selected.items():
        v = item['case']['evaluated_video']
        source = live.OUT / 'MARGIN' / d / v
        stamp = bank.read(source / 'sealed.json')
        assert not stamp['gt'] and stamp['old'] == item['old_sha']
        units[d] = dict(unit=item, source=str(source), stamp=live.sha(source / 'sealed.json'))
    return units


def assess(direction):
    import torch

    bank.configure_worker()
    guard = bank.generation_guard()
    manifest = bank.read(OUT / 'plan.json')
    unit = manifest[direction]
    item = unit['unit']
    source = Path(unit['source'])
    assert live.sha(source / 'sealed.json') == unit['stamp']
    stamp = bank.read(source / 'sealed.json')
    assert live.sha(source / 'actions.json') == stamp['files']['actions.json']
    assert live.sha(source / 'predictions' / 'predictions_seal.json') == stamp['prediction_sha']
    answers = bank.read(source / 'actions.json')
    case = item['case']
    target, video = case['target'], case['evaluated_video']
    md = live.subset_metadata(target, video)
    data = md['videos'][video]
    obs = np.asarray(data['observations'])
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    with Image.open(Path(data['image_root']) / f'{obs[:,0].min():06d}{ext}') as im:
        data['width'] = im.width
    raw_queries = Path(case['temporal_queries'])
    assert live.sha(raw_queries) == case['temporal_queries_sha256']
    queries = bank.read(raw_queries)['queries']
    ids = [q['query_id'] for q in queries]
    texts = [q['query_text'] for q in queries]
    types = live.typed_candidates(data)[0] if target == 'KITTI-V2' else None
    reference = mask_from_seal(source / 'predictions', md)
    destination = OUT / direction
    destination.mkdir(exist_ok=True)
    cutoff = stamp['cut']

    def run(cls, cut=None):
        rankers = []

        def factory(*args):
            ranker = cls(*args, controller=None, times=item['times'], queries=queries, mode='MARGIN',
                         reader=live.Reader(case), dest=destination, video=video, ids=ids, answers=answers)
            rankers.append(ranker)
            return ranker

        readouts = {}
        torch.cuda.synchronize()
        start = perf_counter()
        score, _, stats = live.stream(case, None, destination, cutoff=cut, journal=answers,
            ranker_class=factory, feature_root=live.INPUT / 'student' / direction,
            external_budget=False, extra_readouts=readouts)
        agent = rankers[0]
        if types is not None:
            prediction = live.typed_output(case, md, obs, types, texts, agent, score, cut)
        else:
            prediction = live.outputs(case, readouts['LEARNED'] > 0, agent, md, limit=cut)[
                'SCOPE' if target == 'SportsMOT' else 'HOLD']
        torch.cuda.synchronize()
        return prediction, score, dict(stats, wall_seconds=perf_counter() - start)

    # Use both execution orders and report them. Both replay the same bytes on each video.
    order = ('cpu','cuda') if int(direction[1:]) % 2 else ('cuda','cpu')
    torch.cuda.reset_peak_memory_stats()
    variants = {k: run(CudaLiveRanker if k == 'cuda' else live.LiveRanker) for k in order}
    peak = int(torch.cuda.max_memory_allocated())
    cpu, gpu = variants['cpu'], variants['cuda']
    truncated, prefix_score, _ = run(CudaLiveRanker, cutoff)
    selected_frames = obs[:,0] <= cutoff
    delta = np.abs(cpu[1].astype(np.float64)-gpu[1])
    receipt = dict(direction=direction, video=video, target=target, order=order,
        cpu=cpu[2], cuda=gpu[2], calls=len(answers), new_teacher_calls=0, GPU=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_cuda_bytes=peak, candidate_cells=int(reference.size),
        cpu_changes=int(np.count_nonzero(cpu[0]!=reference)),
        cuda_changes=int(np.count_nonzero(gpu[0]!=reference)),
        cuda_prefix_changes=int(np.count_nonzero(truncated!=gpu[0][:,selected_frames])),
        max_cuda_prefix_score_delta=float(np.max(np.abs(prefix_score[:,selected_frames]-gpu[1][:,selected_frames]))),
        score_max_abs=float(delta.max()), score_mean_abs=float(delta.mean()),
        GT_open_attempts=len(guard), source_stamp=unit['stamp'])
    assert all(x[2]['actual_calls'] == len(answers) for x in variants.values()) and not guard
    bank.atomic_json(destination / 'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


def launch():
    guard = bank.generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    plan = inventory()
    plan_file = OUT / 'plan.json'
    if plan_file.exists():
        assert bank.read(plan_file) == plan
    else:
        bank.atomic_json(plan_file,plan)
    cards, snapshot = bank.admit()
    pending = [d for d in plan if not (OUT / d / 'receipt.json').exists()]
    assert not guard and len(cards) >= len(pending)
    bank.atomic_json(OUT / 'admission.json',dict(plan=live.sha(plan_file), snapshot=snapshot,
                                               allocation=dict(zip(pending,cards))))
    def run(bundle):
        direction, card = bundle
        with (OUT / f'{direction}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_schur_device_check',direction],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),stdout=log,stderr=subprocess.STDOUT,check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as workers:
            list(workers.map(run,zip(pending,cards)))
    reports = {d: bank.read(OUT / d / 'receipt.json') for d in plan}
    assert all(reports[d]['source_stamp'] == plan[d]['stamp'] for d in plan)
    gated = all(r['cpu_changes'] == r['cuda_changes'] == r['cuda_prefix_changes'] == 0 and
                r['GT_open_attempts'] == 0 for r in reports.values())
    result = dict(verified_replay=bool(gated), plan=live.sha(plan_file), directions=reports)
    bank.atomic_json(bank.PUBLIC / f'{NAME}.json',result)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('unit',choices=('launch',*sorted(bank.PAIRS)))
    args = cli.parse_args()
    if args.unit == 'launch':
        launch()
    else:
        assess(args.unit)
