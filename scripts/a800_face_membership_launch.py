"""Overlap the CPU journal replays with new, safely admitted GPU observations."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
from scripts.a800_face_membership_value import OUT, atomic_json
from scripts.a800_face_shared_scene_launch import query


def launch():
    folder=OUT/'logs'
    folder.mkdir(exist_ok=True,parents=True)
    processes=Counter(r.strip() for r in query('compute-apps','gpu_uuid'))
    cards=[]
    for line in query('gpu','index,uuid,memory.free,utilization.gpu'):
        ix,uid,free,util=(s.strip() for s in line.split(','))
        if int(free)>25000:cards.append((processes[uid],int(util),-int(free),int(ix)))
    cards.sort()
    assert cards,'Admission requires 25,000 MiB of free memory'
    stamp=str(time.time_ns())
    atomic_json(folder/f'{stamp}_admission.json',dict(gpus=cards,process_fraction=.16,worker_count=len(cards),time=time.time()))
    module=[sys.executable,'-m','scripts.a800_face_membership_value']
    def run(job):
        name,device,args=job
        with (folder/f'{stamp}_{name}.log').open('w') as log:
            return name,subprocess.call(module+args,stdout=log,stderr=subprocess.STDOUT,
                                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=device))
    jobs=[('cpu','',['cpu'])]+[(f'gpu{c[-1]}',str(c[-1]),['worker','--shard',str(i),'--workers',str(len(cards))]) for i,c in enumerate(cards)]
    print('Started',stamp,'cards',[c[-1] for c in cards],flush=True)
    with ThreadPoolExecutor(len(jobs)) as pool:results=dict(pool.map(run,jobs))
    atomic_json(folder/f'{stamp}_workers.json',results)
    assert not any(results.values()),results
    for name in ('seal','eval'):
        subprocess.run(module+[name],check=True)
    atomic_json(folder/f'{stamp}_done.json',dict(start_ns=int(stamp),end_ns=time.time_ns()))


if __name__=='__main__':launch()

