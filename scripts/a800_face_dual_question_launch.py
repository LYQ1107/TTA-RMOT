"""Run registered scene/focal policies in separate GPU processes, then seal before evaluation."""
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from flex_tta.runtime.pf_receipts import atomic_json
from scripts.a800_face_dual_question import OUT
from scripts.a800_face_shared_scene_launch import query


def main(root=OUT, module='scripts.a800_face_dual_question',max_cards=4):
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    counts = Counter(s.strip() for s in query('compute-apps', 'gpu_uuid'))
    admitted = []
    while not admitted:
        for line in query('gpu', 'index,uuid,memory.free,utilization.gpu'):
            gpu, uuid, free, utilization = [s.strip() for s in line.split(',')]
            if int(free) > 25000:
                admitted.append((counts[uuid], int(utilization), -int(free), int(gpu)))
        if not admitted:
            time.sleep(10)
    cards = [r[-1] for r in sorted(admitted)[:max_cards]]
    stamp = str(time.time_ns())
    atomic_json(logs / ('admission_' + stamp + '.json'), dict(candidates=admitted, cards=cards, fraction=.16))

    def run(shard):
        with (logs / f'{stamp}_{shard}.log').open('w') as out:
            return subprocess.call([sys.executable, '-m', module, 'worker',
                                    '--shard', str(shard), '--workers', str(len(cards))],
                                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(cards[shard])),
                                   stdout=out, stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(len(cards)) as pool:
        codes = list(pool.map(run, range(len(cards))))
    print('worker codes', codes, flush=True)
    if any(codes):
        raise RuntimeError('Inspect the failed worker log before resuming its batches')
    for phase in ('seal', 'eval'):
        subprocess.run([sys.executable, '-m', module, phase], check=True)


if __name__ == '__main__':
    main()

