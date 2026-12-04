"""Compare both implementations after equal per-card warm-up, on identical images."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

from PIL import Image
import torch

import a800_face_direct_tree as s


def measure(card):
    from scripts.a800_face_causal_pareto_kd import configure
    guard = s.gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22)
    plan = s.read(s.OUT / 'plan.json')
    key = s.read(s.OUT / 'cost_admission.json')['jobs'][card]
    recipe = s.verify(plan['units'][key])
    source = s.verify(recipe['source'])
    teacher = s.engine.raw.IncrementalTeacher(s.engine.cold.kd.ROOT, [],
                     s.OUT / f'cost_{card}.sqlite', pf_mode='FACE_V6')
    s.panel.packed.FP32_HEAD = True
    backend = teacher.backend
    d, v, _, target, md, obs, _, _ = s.prior.metadata(source)
    active = md['videos'][v]
    boxes = {tuple(o): tuple(map(float, line.split(',')[2:6]))
             for o, line in zip(obs, active['lines'], strict=True)}
    src = Path(active['image_root'])
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    texts = [e['query_text'] for e in md['episodes']]
    data = []
    for original in recipe['rows'][:9]:
        t = original['frame']
        image = src / f'{t:06d}{ext}'
        assert s.sha(image) == original['frame_sha']
        with Image.open(image) as im:
            views = s.prior.render(im.convert('RGB'), t, original['tracks'], boxes, backend)
        assert s.m.images_sha(views) == original['pixel_sha']
        methods = [['K4', s.m.score, s.labels(original['queries'])],
                   ['TREE', s.score, s.labels(original['menu'])]]
        i = len(data)
        if i % 2:
            methods.reverse()
        by_name = {}
        for arm, fn, labels in methods:
            queries = [s.prompt(j, texts[q]) for j, q in labels]
            result, wall = s.timed(fn, backend, views, queries, [j for j, _ in labels])
            assert result['language'] == original['cap' if arm == 'K4' else 'language']
            by_name[arm] = dict(seconds=wall, answers=len(labels), visual=result['visual'],
                                language=result['language'])
        data.append(dict(frame=t, method=by_name, warmup=(i == 0)))
        backend.check_versions()
    status = teacher.close()
    assert status['backend_unmodified'] and status['teacher_weight_sha256'] == s.m.EXPECTED_WEIGHT_SHA
    assert not status['cache_hits'] and not guard
    s.write(s.OUT / f'cost_{card}.json', dict(key=key, plan=plan['units'][key], pairs=data,
                                             teacher=status, GT_open_attempts=0,
                                             peak=torch.cuda.max_memory_allocated()))


def launch():
    want = {'C1/dancetrack0004', 'C2/0005', 'C3/v_00HRwkvvjtQ_c001'}
    plan = s.read(s.OUT / 'plan.json')
    assert min(plan['counts'][k]['slots'] for k in want) > 1
    cards = s.engine.cold.snapshot()
    free = [g for g, x in cards.items() if 'A800' in x['name'] and int(x['memory.free']) >= 20 * 1024]
    free.sort(key=lambda g: (len(cards[g]['jobs']), -int(cards[g]['memory.free'])))
    groups = dict(zip(free[:3], sorted(want), strict=True))
    s.write(s.OUT / 'cost_admission.json', dict(inventory=cards, jobs=groups))

    def run(g):
        with (s.OUT / f'cost_{g}.log').open('w') as stream:
            subprocess.run([sys.executable, __file__, g], env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
        p = s.OUT / f'cost_{g}.json'
        r = s.read(p)
        sums = {m: sum(x['method'][m]['seconds'] for x in r['pairs'] if not x['warmup']) for m in ('K4', 'TREE')}
        answers = {m: sum(x['method'][m]['answers'] for x in r['pairs'] if not x['warmup']) for m in ('K4', 'TREE')}
        return r['key'], dict(seconds=sums, answers=answers, pairs=len(r['pairs']) - 1, source=s.pin(p),
                       ratio=(answers['TREE'] / sums['TREE']) / (answers['K4'] / sums['K4']))

    with ThreadPoolExecutor(3) as pool:
        done = dict(pool.map(run, groups))
    s.write(s.OUT / 'cost.json', dict(summary=done, GT_open_attempts=0))
    print(done, flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('gpu', nargs='?')
    x = cli.parse_args()
    measure(x.gpu) if x.gpu else launch()
