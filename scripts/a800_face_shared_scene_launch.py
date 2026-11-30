"""Launch one bounded process per admitted card and continue only after sealed units pass."""
from collections import Counter
from pathlib import Path
import json
import os
import subprocess
import sys
import time


def query(group,fields):
    return subprocess.check_output(['nvidia-smi','--query-'+group+'='+fields,'--format=csv,noheader,nounits'],text=True).strip().splitlines()


def launch():
    from scripts.a800_face_shared_scene import OUT
    from flex_tta.runtime.pf_receipts import atomic_json
    assert json.loads((OUT/'smoke.json').read_text())['prefix_difference']<1e-5
    logs=OUT/'logs';logs.mkdir(exist_ok=True,parents=True)
    procs=Counter(q.strip() for q in query('compute-apps','gpu_uuid'))
    cards=[]
    for line in query('gpu','index,uuid,memory.free,utilization.gpu'):
        idx,uuid,free,util=[s.strip() for s in line.split(',')]
        if int(free)>20000:
            cards.append((procs[uuid],int(util),-int(free),int(idx)))
    cards=sorted(cards)
    if not cards:raise RuntimeError('GPU memory admission is currently unavailable')
    stamp=str(time.time_ns())
    atomic_json(logs/('admission_'+stamp+'.json'),dict(cards=cards,fraction=.16))
    ps=[]
    for shard,(_,_,_,gpu) in enumerate(cards):
        with (logs/f'{stamp}_{shard}.log').open('w') as log:
            ps.append(subprocess.Popen([sys.executable,'-m','scripts.a800_face_shared_scene','worker','--shard',str(shard),'--workers',str(len(cards))],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT))
    codes=[p.wait() for p in ps]
    print('worker exit codes',codes,flush=True)
    if any(codes):raise RuntimeError('Inspect worker logs; existing batches can be resumed without repayment.')
    for phase in ('seal','eval'):
        subprocess.run([sys.executable,'-m','scripts.a800_face_shared_scene',phase],check=True)
    subprocess.run([sys.executable,'-m','scripts.a800_face_shared_scene_report'],check=True)


if __name__=='__main__':launch()

