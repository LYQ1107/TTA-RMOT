"""Use available A800s while allowing the primary live worker on each card to finish first."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time

from scripts.a800_face_shared_scene_launch import query
from flex_tta.runtime.pf_receipts import atomic_json
from scripts.a800_face_shared_kd import OUT


def primary_cards():
    cards=set()
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            args=p.read_bytes().split(b'\0')
            if b'scripts.a800_face_shared_scene' not in args or b'worker' not in args:continue
            env=(p.parent/'environ').read_bytes().split(b'\0')
            cards.update(int(r.split(b'=')[1]) for r in env if r.startswith(b'CUDA_VISIBLE_DEVICES='))
        except (ProcessLookupError,FileNotFoundError,PermissionError):pass
    return cards


def main():
    logs=OUT/'logs';logs.mkdir(exist_ok=True)
    gpus=query('gpu','index,uuid,memory.free,utilization.gpu')
    cards=[int(line.split(',')[0]) for line in gpus if int(line.split(',')[2])>20000]
    assert cards
    stamp=str(time.time_ns());atomic_json(logs/('admission_'+stamp+'.json'),dict(cards=cards,gpu=gpus,procs=query('compute-apps','gpu_uuid'),fraction=.16))
    for phase in ('collect','fit'):
        def run(item):
            shard,card=item
            while card in primary_cards() or int(query('gpu','memory.free')[card])<20000:time.sleep(8)
            with (logs/f'{stamp}_{phase}_{card}.log').open('w') as f:
                return subprocess.call([sys.executable,'-m','scripts.a800_face_shared_kd',phase,'--shard',str(shard),'--workers',str(len(cards))],
                    stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(card)))
        with ThreadPoolExecutor(len(cards)) as pool:codes=list(pool.map(run,enumerate(cards)))
        print(phase,codes,flush=True)
        if any(codes):raise RuntimeError(phase+' failed; inspect per-card logs')
    for phase in ('seal','eval'):
        subprocess.run([sys.executable,'-m','scripts.a800_face_shared_kd',phase],check=True)


if __name__=='__main__':main()

