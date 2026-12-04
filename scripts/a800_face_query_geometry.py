"""Audit exact reuse of FlexHook query-conditional sampling geometry."""

from argparse import ArgumentParser
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

from scripts import a800_face_raw_source as raw
from flex_tta.runtime.pf_receipts import atomic_json as write, file_sha as sha
from face_geometry_decode import FrameVisualCache, QueryGeometryCache, broadcast_decode

OUT = Path('/dev/shm/face_exact_query_geometry_20261204')
ORIGINAL = Path('/dev/shm/face_exact_region_reuse_20261204')
SOURCE_PYTHON = '/home/szgx/anaconda3/envs/dfot/bin/python'
WATCH = {'C1': 'dancetrack0004', 'C2': '0005', 'C3': 'v_00HRwkvvjtQ_c001'}


def read(path):
    return json.loads(path.read_text())


class ReuseDecoder:
    def __init__(self, base, cache, geometry):
        self.base, self.cache, self.geometry = base, cache, geometry

    def __call__(self, model, prepared, texts):
        self.cache.prepare(prepared['positions'])
        self.geometry.prepare(prepared['positions'], texts)
        return self.base(model, prepared, texts)

    def __getattr__(self, name):
        return getattr(self.base, name)


def extract(direction, video, dest):
    from flex_uda.presence import graph_language_decode

    prior = graph_language_decode.GraphLanguageDecode
    cache = FrameVisualCache()
    geometry = QueryGeometryCache()

    @contextmanager
    def reuse(model, **options):
        with prior(model, **options) as decoder, broadcast_decode(model, cache, geometry):
            yield ReuseDecoder(decoder, cache, geometry)

    with patch.object(graph_language_decode, 'GraphLanguageDecode', reuse):
        raw.extract(direction, video, dest, packed_transfer=True, profile=True, reuse_language=True,
                    graph_decode=True, graph_visual=True)
    write(dest / 'reuse.json', dict(hits=cache.hits, misses=cache.misses,
                                   graph_capture_bypasses=cache.graph_bypasses, geometry=geometry.receipt()))


def pair(task):
    import a800_face_exact_mask_cold as reference

    direction, gpu = task
    options = ('REUSE', 'BASE') if direction == 'C2' else ('BASE', 'REUSE')
    measurements = {}
    for mode in options:
        dest = OUT / 'source_pairs' / direction / mode
        dest.mkdir(parents=True, exist_ok=True)
        receipt = dest / 'wall.json'
        if receipt.exists():
            measurements[mode] = read(receipt)
            assert measurements[mode]['gpu'] == gpu
            continue
        assert not (dest / 'data').exists()
        admission = reference.cold.snapshot()[gpu]
        assert not admission['jobs'] and int(admission['memory.free']) >= 45 * 1024
        env = reference.environment(gpu)
        env['PYTHONPATH'] = os.pathsep.join((str(OUT), env['PYTHONPATH']))
        base = [SOURCE_PYTHON, '-u', str(ORIGINAL / 'a800_face_region_reuse.py'), 'extract',
                direction, WATCH[direction], str(dest / 'data')]
        command = (base if mode == 'BASE' else
                   [SOURCE_PYTHON, '-u', str(Path(__file__).resolve()), 'extract',
                    direction, WATCH[direction], str(dest / 'data')])
        start = perf_counter()
        with (dest / 'run.log').open('x') as log:
            subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        export = dest / 'data' / 'sealed.json'
        e = read(export)
        assert not e['GT_open_attempts'] and not e['teacher_calls']
        measurements[mode] = dict(gpu=gpu, wall_seconds=perf_counter()-start,
             peak_allocated=e['peak_gpu_bytes'], peak_reserved=e['reserved_gpu_bytes'],
             decoder=e['graph_decode'], profiles=e['profile_seconds'], hashes=e['hashes'],
             semantic_reuse=read(dest / 'data' / 'reuse.json') if mode == 'REUSE' else None,
             source=[str(export), sha(export)])
        write(receipt, measurements[mode])
    same = measurements['BASE']['hashes'] == measurements['REUSE']['hashes']
    historic = read(ORIGINAL / 'source_pairs' / direction / 'REUSE' / 'data' / 'sealed.json')
    same_history = historic['hashes'] == measurements['BASE']['hashes']
    print(direction, gpu, 'EXACT', same, same_history,
          {mode: round(r['wall_seconds'], 3) for mode, r in measurements.items()}, flush=True)
    return direction, dict(arms=measurements, same=same, same_history=same_history)


def launch():
    import a800_face_exact_mask_cold as reference

    path = OUT / 'admission.json'
    protocol = sha(OUT / 'PROTOCOL.md')
    if path.exists():
        record = read(path)
        assert record['protocol'] == protocol
        cards = record['cards']
    else:
        snapshot, available = reference.admitted()
        assert len(available) >= 3
        cards = dict(zip(('C1', 'C2', 'C3'), available[:3], strict=True))
        write(path, dict(cards=cards, protocol=protocol))
    with ThreadPoolExecutor(3) as pool:
        runs = dict(pool.map(pair, cards.items()))
    gap = runs['C2']['arms']['BASE']['wall_seconds'] - runs['C2']['arms']['REUSE']['wall_seconds']
    write(OUT / 'PAIRS.json', dict(runs=runs, c2_savings=gap, protocol=protocol))
    assert all(r['same'] and r['same_history'] for r in runs.values())
    start = subprocess.run([SOURCE_PYTHON, '-u', str(OUT / 'a800_face_query_geometry_prefix.py')],
                           env=dict(reference.environment(cards['C2']), PYTHONPATH=os.pathsep.join(
                               (str(OUT), reference.environment(cards['C2'])['PYTHONPATH']))), check=True)
    assert not start.returncode
    p = read(OUT / 'prefix.json')
    write(OUT / 'RESULT.json', dict(runs=runs, prefix=p, c2_savings=gap, passed=gap >= 3.52,
          GT_open_attempts=0, teacher_calls=0, protocol=protocol))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('launch', 'extract'))
    parser.add_argument('direction', nargs='?')
    parser.add_argument('video', nargs='?')
    parser.add_argument('destination', type=Path, nargs='?')
    args = parser.parse_args()
    if args.stage == 'launch':
        launch()
    else:
        extract(args.direction, args.video, args.destination)
