"""Test causal numeric geometry without changing the isolated crop."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.peripheral_foveal_views import compute_ego_homography_lk
from scripts.a800_face_shared_candidate_prefix import (
    EXPECTED_WEIGHT_SHA, FPS, OUT as PRIOR, REPO, PeripheralFovealTeacher, admit,
    atomic_json, configure_worker, crop, digest, file_sha, generation_guard,
    inputs, metadata, read,
)
from scripts.a800_face_predicate_ceiling import predicate

OUT = PRIOR.parent / 'face_measured_crop_20261201'
ARMS = ('CROP', 'MEASURED', 'SWAP')
CLASSES = ('SIDE', 'MOTION')


def choose():
    frames, bank = inputs()
    plan = defaultdict(list)
    tally = Counter()
    for frame in sorted(frames, key=lambda f: (f['target'], f['video'], f['t'])):
        target, video, now = (frame[k] for k in ('target', 'video', 't'))
        if len(frame['track_ids']) < 3 or tally[target, video] == 4:
            continue
        tally[target, video] += 1
        for group in CLASSES:
            queries = (q for q in frame['queries'] if predicate(q['text']) == group)
            for query in sorted(queries, key=lambda q: digest(f"{video}/{now}/{q['query']}"))[:2]:
                entry = bank[query['id']]
                ids = entry['track_ids']
                assert ids == frame['track_ids'] and len(ids) == len(entry['boxes'])
                seed = int(digest(f"0/{target}/{video}/{now}/{query['query']}")[:8], 16)
                sample = np.random.RandomState(seed).choice(len(ids), min(4, len(ids)), replace=False)
                sample = sorted(sample.tolist(), key=lambda i: ids[i])
                following = sorted(range(len(ids)), key=ids.__getitem__)
                plan[target, video, now].append(dict(
                    target=target, video=video, t=now, frame=frame['frame'], group=group,
                    image=frame['image'], image_sha=frame['image_sha'], query=query['query'],
                    key=query['id'], text=query['text'], tracks=[ids[k] for k in sample],
                    boxes=[entry['boxes'][k] for k in sample],
                    swap_tracks=[ids[following[(following.index(k) + 1) % len(ids)]] for k in sample],
                ))
    return list(plan.values())


@lru_cache(maxsize=2)
def motion_bank(target, video):
    data = metadata(target)['videos'][video]
    by_frame, by_track = defaultdict(dict), defaultdict(dict)
    for (frame, track), line in zip(data['observations'], data['lines'], strict=True):
        box = np.array(line.split(',')[2:6], dtype=float)
        by_frame[frame][track] = box
        by_track[track][frame] = box
    return by_frame, by_track, Path(data['image_root'])


def center(box):
    return box[:2] + box[2:] / 2


def side_geometry(boxes, width):
    sorted_ids = sorted(boxes, key=lambda track: (center(boxes[track])[0], track))
    return {track: dict(x=float(center(boxes[track])[0] / width),
                        rank=rank, total=len(sorted_ids))
            for rank, track in enumerate(sorted_ids, 1)}


def displacement(previous, current, matrix):
    start = center(previous)
    end = center(current)
    diag = float(np.hypot(*current[2:]))
    assert diag > 0
    raw = (end - start) / diag
    residual = None
    if matrix is not None and np.isfinite(matrix).all():
        warped = matrix @ np.r_[start, 1.]
        if abs(warped[2]) > 1e-8:
            candidate = end - warped[:2] / warped[2]
            if np.isfinite(candidate).all():
                residual = (candidate / diag).tolist()
    return raw.tolist(), residual


def background(previous, current, previous_boxes, current_boxes):
    def corners(boxes):
        return [np.r_[box[:2], box[:2] + box[2:]] for box in boxes.values()]

    if previous.shape != current.shape:
        return None
    return compute_ego_homography_lk(
        previous, current, corners(previous_boxes), corners(current_boxes), scale=.5
    )[0]


def motion_geometry(item, image, tracks, boxes, histories, image_root):
    """Use the earliest observed instant in the registered causal window."""
    fps = FPS[item['target']]
    now = item['t']
    matrices, rows = {}, {}
    for track in sorted(tracks):
        hist = histories[track]
        prev = next((frame for frame in range(now - int(.30 * fps), now) if frame in hist), None)
        if prev is None:
            rows[track] = dict(previous=None)
            continue
        if prev not in matrices:
            path = image_root / f"{prev:06d}{Path(item['image']).suffix}"
            matrices[prev] = (None, None)
            if path.is_file():
                with Image.open(path) as opened:
                    earlier = np.asarray(opened.convert('L'))
                image_sha = file_sha(path)
                matrices[prev] = (background(earlier, image, boxes[prev], boxes[now]), image_sha)
        matrix, image_sha = matrices[prev]
        raw, residual = displacement(hist[prev], hist[now], matrix)
        rows[track] = dict(previous=prev, elapsed=(now-prev)/fps, raw=raw, residual=residual, image_sha=image_sha)
    return rows


def note(group, row):
    if group == 'SIDE':
        x = row['x']
        return (f"Measured for this crop: horizontal box center {x:.3f} of image width "
                f"(left edge 0, right edge 1), signed offset from image center {x-.5:+.3f}, "
                f"position {row['rank']} of {row['total']} from camera left to right. "
                "These coordinates alone do not identify a team. ")
    if row['previous'] is None:
        return "No earlier observation of this box within 0.30 seconds. "
    dx, dy = row['raw']
    text = (f"Measured for this crop over the preceding {row['elapsed']:.3f} seconds: "
            f"image shift (right, down) ({dx:+.3f}, {dy:+.3f}) box diagonals. ")
    if row['residual'] is None:
        return text + "Reliable background motion estimate is unavailable. "
    rx, ry = row['residual']
    return text + f"Shift relative to the estimated background: ({rx:+.3f}, {ry:+.3f}) box diagonals. "


def contract():
    boxes = {9: np.array([0, 0, 4, 3.]), 3: np.array([1, 0, 4, 3.]), 1: np.array([1, 0, 4, 3.])}
    assert side_geometry(boxes, 10)[1] == dict(x=.3, rank=2, total=3)
    translated = np.array([[1., 0, 1], [0, 1, 0], [0, 0, 1]])
    raw, residual = displacement(boxes[9], boxes[3], translated)
    np.testing.assert_allclose(raw, [.2, 0])
    np.testing.assert_allclose(residual, [0, 0])
    assert displacement(boxes[9], boxes[3], None)[1] is None
    data = {11: boxes[9], 13: boxes[3], 14: boxes[3], 16: boxes[1]}
    item = dict(target='KITTI-V2', t=14, image='000014.png')
    history = motion_geometry(item, np.zeros((5, 5), np.uint8), [3], {14: boxes}, {3: data}, Path('/dev/null'))
    assert history[3]['previous'] == 11 and history[3]['elapsed'] == .3


def process(frame, teacher, guard, ordinal):
    key = frame[0]
    target, video, now = (key[k] for k in ('target', 'video', 't'))
    start = perf_counter()
    image_path = Path(key['image'])
    assert file_sha(image_path) == key['image_sha']
    with Image.open(image_path) as opened:
        image = opened.convert('RGB')
    image_seconds = perf_counter() - start

    # Account for the geometry work once per physical frame, including current gray conversion.
    start = perf_counter()
    by_frame, histories, image_root = motion_bank(target, video)
    bank_seconds = perf_counter() - start
    assert image_path == image_root / f'{now:06d}{image_path.suffix}'
    measures, seconds = {}, {}
    for group in sorted({item['group'] for item in frame}):
        start = perf_counter()
        if group == 'SIDE':
            measures[group] = side_geometry(by_frame[now], image.width)
        else:
            ids = {track for item in frame if item['group'] == group
                   for track in (*item['tracks'], *item['swap_tracks'])}
            measures[group] = motion_geometry(key, np.asarray(image.convert('L')), ids, by_frame, histories, image_root)
            assert all(row['previous'] is None or row['previous'] < now for row in measures[group].values())
        seconds[group] = perf_counter() - start + bank_seconds
        bank_seconds = 0.

    packets = []
    for j, item in enumerate(frame):
        group, tracks = item['group'], item['tracks']
        b = teacher.backend
        for track, box in zip(tracks, item['boxes'], strict=True):
            np.testing.assert_allclose(by_frame[now][track], box, atol=1e-8)
        start = perf_counter()
        images = [b.upstream['crop_with_margin'](image, box, .2, None, 8).resize((320, 320))
                  for box in item['boxes']]
        plain = [teacher.prompts['official_single'].format(
                 coord=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}', sentence=item['text'])
                 for x, y, w, h in item['boxes']]
        crop_seconds = perf_counter() - start
        geometry_seconds = seconds.pop(group, 0.)
        rotated = (ordinal + j) % len(ARMS)
        results = {}
        for arm in ARMS[rotated:] + ARMS[:rotated]:
            start = perf_counter()
            donors = item['swap_tracks'] if arm == 'SWAP' else tracks
            prompts = plain if arm == 'CROP' else [
                note(group, measures[group][donor]) + prompt
                for donor, prompt in zip(donors, plain, strict=True)]
            prompt_seconds = perf_counter() - start
            torch.cuda.reset_peak_memory_stats()
            responses, elapsed = crop(b, images, prompts)
            extra = geometry_seconds + prompt_seconds if arm != 'CROP' else 0.
            elapsed.update(
                geometry=geometry_seconds if arm != 'CROP' else 0.,
                total=elapsed['wall'] + crop_seconds + (image_seconds if j == 0 else 0.) + extra,
                peak=torch.cuda.max_memory_allocated(),
            )
            results[arm] = dict(rows=responses, cost=elapsed, prompt_sha=[digest(p) for p in prompts])
            b.check_versions()
        assert not guard
        packets.append(dict(item=item, arms=results, images=[sha256(im.tobytes()).hexdigest() for im in images],
                            measurement={i: measures[group][i] for i in set(tracks + item['swap_tracks'])}))
    return packets


def worker(shard, phase):
    configure_worker()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    guard = generation_guard()
    frames = read(OUT / 'plan.json')['shards'][str(shard)]
    selected = frames[:1] if phase == 'pilot' else frames[1:]
    teacher = PeripheralFovealTeacher(REPO, [], OUT / f'{phase}_{shard}.sqlite', pf_mode='FACE_V6')
    assert teacher.backend.weight_sha == EXPECTED_WEIGHT_SHA
    receipts = {}
    for ordinal, frame in enumerate(selected, start=int(phase != 'pilot')):
        item = frame[0]
        path = OUT / 'raw' / item['target'] / item['video'] / f"{item['t']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            atomic_json(path, process(frame, teacher, guard, ordinal))
        else:
            assert [p['item'] for p in read(path)] == frame
        receipts[str(path)] = file_sha(path)
    frozen = teacher.backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT / f'{phase}_{shard}.json', dict(gt=len(guard), frozen=frozen, files=receipts))


def launch():
    contract()
    guard = generation_guard()
    frames = choose()
    count = Counter((x['target'], x['group']) for frame in frames for x in frame)
    assert count['KITTI-V2', 'MOTION'] and count['SportsMOT', 'SIDE'] and not guard
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / 'plan.json'
    if plan_path.exists():
        plan = read(plan_path)
        assert sorted((f[0]['key'], f) for f in frames) == sorted(
            (f[0]['key'], f) for section in plan['shards'].values() for f in section)
    else:
        cards, snapshot = admit()
        cards = cards[:6]
        assert cards
        shards = {str(i): [] for i in range(len(cards))}
        for j, f in enumerate(frames):
            shards[str(j % len(cards))].append(f)
        plan = dict(shards=shards, frames=len(frames), lists=sum(count.values()), cards=cards,
                    admission=snapshot, cap=.16, groups={'/'.join(k): v for k, v in count.items()})
        atomic_json(plan_path, plan)
    manifests = {}
    for phase in ('pilot', 'rest'):
        def job(i):
            with (OUT / f'{phase}_{i}.log').open('a') as stream:
                subprocess.run([sys.executable, '-m', 'scripts.a800_face_measured_crop', 'worker', str(i), phase],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=plan['cards'][i]),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(len(plan['cards'])) as pool:
            list(pool.map(job, range(len(plan['cards']))))
        for i in range(len(plan['cards'])):
            receipt = read(OUT / f'{phase}_{i}.json')
            assert receipt['gt'] == 0 and receipt['frozen']['frozen_parameters_unchanged']
            manifests.update(receipt['files'])
        if phase == 'pilot':
            for path in manifests:
                for p in read(Path(path)):
                    assert len(p['images']) == len(p['item']['tracks']) > 0
                    assert all(len(response['rows']) == len(p['images']) for response in p['arms'].values())
                    assert all(np.isfinite(float(r['p'])) for a in p['arms'].values() for r in a['rows'])
    assert not guard and len(manifests) == len(frames)
    assert all(file_sha(Path(f)) == h for f, h in manifests.items())
    atomic_json(OUT / 'before_GT.json', dict(files=manifests, gt=len(guard), plan=file_sha(plan_path)))


if __name__ == '__main__':
    if sys.argv[1] == 'worker':
        worker(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == 'launch':
        launch()
    elif sys.argv[1] == 'contract':
        contract()
        guard = generation_guard()
        frames = choose()
        print(Counter((q['target'], q['group']) for f in frames for q in f), len(frames))
        assert not guard
