"""Repeat the sealed same-device cold protocol with independent setup overlapped."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter, time_ns
from unittest.mock import patch

OUT=Path('/dev/shm/face_cold_overlap_20261204')
REFERENCE=OUT.with_name('face_exact_mask_cold_20261204')
os.environ['FACE_EXACT_MASK_OUTPUT']=str(OUT)

import a800_face_exact_mask_cold as stock
from a800_face_weight_hash_stream import stream_sha

STAGES=stock.ARMS
COLD=OUT/'cold'
raw=stock.raw
read,write,sha,pin=stock.read,stock.write,stock.sha,stock.pin
SELF=Path(__file__).resolve()


def await_setup():
    if sys.stdin.readline()!='sealed\n':
        raise RuntimeError('Source or appearance preparation did not complete')


def appearance(direction,arm):
    import torch
    from flex_uda.active import frozen_appearance
    from scripts import a800_face_chromatic

    start=perf_counter()
    guard=raw.gaze.generation_guard()
    age=stock.age_hook()
    dest=COLD/'units'/direction/arm
    assert not torch.cuda.is_initialized() and not guard
    write(dest/'appearance_preload.json',dict(ready=perf_counter(),module_seconds=perf_counter()-start,
                 GT_open_attempts=0,visual_inputs=0,cuda_initialized=False))
    await_setup()
    age.cold_appearance(direction,arm)
    assert not guard


def arm(direction,mode):
    from flex_uda.teacher import yestrack_backend

    timings=[]
    def digest(model):
        start=perf_counter()
        value=stream_sha(model)
        timings.append(dict(seconds=perf_counter()-start,sha256=value))
        return value

    with patch.object(yestrack_backend,'parameter_sha256',digest):
        stock.cold_worker('arm',direction,mode)
    assert len(timings)==2 and all(x["sha256"]==raw.visual.EXPECTED_WEIGHT_SHA for x in timings)
    write(COLD/'units'/direction/mode/'weight_hashes.json',timings)


def release(child):
    child.stdin.write(b'sealed\n')
    child.stdin.flush()
    child.stdin.close()
    return perf_counter()


def close_on_failure(*children):
    for child in children:
        if not child.stdin.closed:
            child.stdin.close()


def run_arm(direction,mode,gpu):
    dest=COLD/'units'/direction/mode
    marker=dest/'wall.json'
    if marker.exists():
        saved=read(marker)
        assert saved['before']['index']==gpu
        for name in ('receipt','source','appearance','weight_hashes'):
            stock.verified(saved[name])
        return pin(marker)
    if dest.exists():
        dest.rename(dest.with_name(f'{mode}_interrupted_{time_ns()}'))
    dest.mkdir(parents=True)
    before=raw.cold.snapshot()[gpu]
    assert not before['jobs'] and int(before['memory.free'])>=45*1024
    env=stock.environment(gpu)
    cmd=['-u',str(SELF)]
    timer=perf_counter()
    with ((dest/'method.log').open('x') as mlog, (dest/'appearance.log').open('x') as alog,
          subprocess.Popen([sys.executable,*cmd,'arm',direction,mode],env=env,
                           stdin=subprocess.PIPE,stdout=mlog,stderr=subprocess.STDOUT) as method,
          subprocess.Popen([sys.executable,*cmd,'appearance',direction,mode],env=env,
                           stdin=subprocess.PIPE,stdout=alog,stderr=subprocess.STDOUT) as features):
        try:
            with (dest/'source.log').open('x') as log:
                subprocess.run(stock.source_args(direction,dest/'source','BROADCAST'),
                               env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            source_end=release(features)
            if features.wait():
                raise subprocess.CalledProcessError(features.returncode,features.args)
            method_start=release(method)
            if method.wait():
                raise subprocess.CalledProcessError(method.returncode,method.args)
        finally:
            close_on_failure(features,method)
    stop=perf_counter()
    sealed=pin(dest/'sealed.json')
    record=stock.verified(sealed)
    prior=read(dest/'preload.json')
    load=read(dest/'appearance_preload.json')
    hashes=read(dest/'weight_hashes.json')
    assert not record['GT_open_attempts'] and not record['teacher']['cache_hits']
    assert not load['GT_open_attempts'] and not load['visual_inputs'] and not load['cuda_initialized']
    assert not prior['GT_open_attempts'] and not prior['visual_inputs']
    assert all(x['sha256']==record['teacher']['teacher_weight_sha256']==prior['weight_sha256'] for x in hashes)
    write(marker,dict(wall_seconds=stop-timer,stages=dict(source=source_end-timer,
          appearance=method_start-source_end,method=stop-method_start),before=before,
          after=raw.cold.snapshot()[gpu],receipt=sealed,source=pin(dest/'source/sealed.json'),
          appearance=pin(dest/'appearance.json'),weight_hashes=pin(dest/'weight_hashes.json'),
          appearance_preload=dict(load,readiness_seconds=load['ready']-timer,release_wait_seconds=source_end-load['ready']),
          preload=prior))
    print('PIPELINE COLD',direction,mode,gpu,round(stop-timer,3),flush=True)
    return pin(marker)


def launch():
    h=REFERENCE/'hash_results.json'
    r=REFERENCE/'cold_results.json'
    assert read(h)['promote'] and not read(r)['passed']
    reference=read(r)['rows']['F25']['wall']['before']['index']
    assert reference=='0'
    guard=raw.gaze.generation_guard()
    snap=raw.cold.snapshot()
    assert not snap[reference]['jobs'] and int(snap[reference]['memory.free'])>=45*1024
    p=COLD/'admission.json'
    source=raw.cold.primary.OUT/'plan.json'
    write(p,dict(cards={'C2':reference},resources=snap,plan=sha(source),protocol=pin(OUT/'PROTOCOL.md')))
    units={name:run_arm('C2',name,reference) for name in STAGES}
    tasks=[stock.verified(stock.verified(r)['receipt'])['task'] for r in units.values()]
    assert not guard
    write(COLD/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0,
                         sources=dict(map(pin,(p,h,r,OUT/'PROTOCOL.md')))))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('launch','evaluate','arm','appearance'))
    p.add_argument('direction',nargs='?')
    p.add_argument('mode',nargs='?')
    args=p.parse_args()
    if args.stage=='evaluate':
        stock.evaluate()
    elif args.stage=='launch':
        launch()
    else:
        globals()[args.stage](args.direction,args.mode)
