"""Run the same-device zero-cache cold benchmark with exact prepared-region reuse."""

from argparse import ArgumentParser
import os
from pathlib import Path

import a800_face_cold_overlap as original
import a800_face_region_reuse as region

OUT = region.OUT
BASE = Path('/dev/shm/face_cold_overlap_20261204')
stock = original.stock

original.OUT = stock.OUT = OUT
original.COLD = stock.COLD = OUT / 'cold'
stock.PRIOR = BASE / 'cold'
original.SELF = Path(__file__).resolve()
os.environ['FACE_EXACT_MASK_OUTPUT'] = str(OUT)
environment = stock.environment


def region_environment(gpu):
    env = environment(gpu)
    env['PYTHONPATH'] = os.pathsep.join((str(OUT), str(BASE), env['PYTHONPATH']))
    return env


def source(direction, dest, variant):
    assert variant == 'BROADCAST'
    return [region.SOURCE_PYTHON, '-u', str(OUT / 'a800_face_region_reuse.py'), 'extract',
            direction, region.WATCH[direction], str(dest)]


stock.environment = region_environment
stock.source_args = source


def launch():
    ready = OUT / 'RESULT.json'
    result = stock.read(ready)
    assert result['passed'] and result['prefix']['exact'] and not result['prefix']['later_images']
    ref = stock.read(BASE / 'cold_results.json')
    gpu = ref['rows']['F25']['wall']['before']['index']
    snap = original.raw.cold.snapshot()
    assert not snap[gpu]['jobs'] and int(snap[gpu]['memory.free']) >= 45 * 1024
    receipt = original.COLD / 'admission.json'
    stock.write(receipt, dict(cards={'C2': gpu}, protocol=stock.pin(OUT / 'PROTOCOL.md')))
    guard = original.raw.gaze.generation_guard()
    units = {name: original.run_arm('C2', name, gpu) for name in stock.ARMS}
    tasks = [stock.verified(stock.verified(r)['receipt'])['task'] for r in units.values()]
    assert not guard
    stock.write(original.COLD / 'before_GT.json', dict(units=units, tasks=tasks, GT_open_attempts=0,
                sources=dict(map(stock.pin, (receipt, ready, BASE / 'cold_results.json', OUT / 'PROTOCOL.md')))))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('launch', 'evaluate', 'arm', 'appearance'))
    parser.add_argument('direction', nargs='?')
    parser.add_argument('mode', nargs='?')
    args = parser.parse_args()
    if args.stage == 'launch':
        launch()
    elif args.stage == 'evaluate':
        stock.evaluate()
    else:
        getattr(original, args.stage)(args.direction, args.mode)
