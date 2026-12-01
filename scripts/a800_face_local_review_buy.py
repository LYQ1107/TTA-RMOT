"""Buy a historical crop only at the actual time of each independent review."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker
from scripts.a800_face_linked_fovea import paths
from scripts.a800_face_reserve_live import OUT as BUY, contract, observation_pair
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_local_review_20261202'
OUT=BUY.parent/NAME


def previous(p):
    data=read(p)
    path=BUY/'answers'/data['pair']/data['video']
    leaf=read(path/'sealed.json')
    assert leaf['plan']==file_sha(p) and not leaf['GT_open_attempts']
    assert file_sha(path/'answers.json')==leaf['sha']
    return leaf,read(path/'answers.json')


def collect(p,teacher,worker):
    guard=generation_guard()
    data=read(p)
    d,v,t=(data[k] for k in ('pair','video','target'))
    path=OUT/'answers'/d/v
    leaf=path/'sealed.json'
    if leaf.exists():
        z=read(leaf)
        assert z['plan']==file_sha(p) and z['sha']==file_sha(path/'historical.json')
        return str(path),file_sha(leaf),teacher
    path.mkdir(parents=True,exist_ok=True)
    src,prior=previous(p)
    plan=data['appointments']
    assert len(plan)==len(prior)==src['n']
    rows={}
    seconds=perf_counter()
    if plan:
        if teacher is None:
            teacher=PeripheralFovealTeacher(ROOT,[],worker/'unused.sqlite',pf_mode='FACE_V6')
        bank=subset_metadata(t,v)['videos'][v]
        boxes={tuple(o):list(map(float,l.split(',')[2:6]))
               for o,l in zip(bank['observations'],bank['lines'],strict=True)}
        get=paths(bank['image_root'],t)
        context=[None,None,None]
        for i,pick in sorted(enumerate(plan),key=lambda x:(x[1]['last_frame'],x[0])):
            current=prior[i]['VERIFY']
            r=observation_pair(pick['review'],data['lag'],get,boxes,context,teacher,'LINKED')
            assert r['causal_frames']==current['causal_frames']
            assert min(r['causal_frames'])>pick['first_frame']
            assert r['visual_tokens']==current['visual_tokens'] and r['prompt_sha']==current['prompt_sha']
            assert r['key']!=current['key']
            rows[i]=r
    result=[rows[i] for i in range(len(plan))]
    assert not guard
    atomic_json(path/'historical.json',result)
    atomic_json(leaf,dict(plan=file_sha(p),sha=file_sha(path/'historical.json'),n=len(result),
          elapsed=perf_counter()-seconds, GT_open_attempts=0,
          forward=sum(x['batch_forward_seconds'] for x in result),tokens=sum(x['visual_tokens'] for x in result),
          peak=max((x['allocated_peak_bytes'] for x in result),default=0)))
    if result:
        print(d,v,len(result),flush=True)
    return str(path),file_sha(leaf),teacher


def worker(index):
    configure_worker()
    guard=generation_guard()
    root=OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    source=read(OUT/'gpu_plan.json')
    assert source['prior']==file_sha(BUY/'registry.json')
    teacher=None
    pins={}
    for path,h in source['groups'][index]:
        p=Path(path)
        assert file_sha(p)==h
        folder,digest,teacher=collect(p,teacher,root)
        pins[folder]=digest
    weights=teacher.backend.seal_frozen() if teacher else None
    if teacher:
        teacher.close()
    assert not guard
    atomic_json(root/'sealed.json',dict(units=pins,frozen=weights,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    contract()
    registry=BUY/'registry.json'
    data=read(registry)
    sealed=read(BUY/'answers_before_GT.json')
    assert sealed['registry']==file_sha(registry) and not sealed['GT_open_attempts']
    source=OUT/'gpu_plan.json'
    devices,_=admit()
    assert devices
    if not source.exists():
        paths=sorted(data['plans'].items(),key=lambda row:-data['cost'][row[0]])
        groups=[[] for _ in devices]
        weight=[0]*len(devices)
        for p,h in paths:
            i=min(range(len(devices)),key=lambda j:(weight[j],len(groups[j])))
            groups[i].append((p,h))
            weight[i]+=data['cost'][p]
        atomic_json(source,dict(groups=groups,devices=devices,prior=file_sha(registry)))
    alloc=read(source)
    assert alloc['prior']==file_sha(registry)
    todo=[(i,g) for i,g in enumerate(alloc['devices']) if not (OUT/f'worker_{i}'/'sealed.json').exists()]
    assert all(g in devices for _,g in todo)

    def run(item):
        i,g=item
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_local_review_buy','worker','--index',str(i)],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=subprocess.STDOUT,check=True)

    start=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    all_workers=[read(OUT/f'worker_{i}'/'sealed.json') for i in range(len(alloc['devices']))]
    units={p:h for z in all_workers for p,h in z['units'].items()}
    assert len(units)==148 and not guard
    assert all(not z['frozen'] or z['frozen']['frozen_parameters_unchanged'] for z in all_workers)
    assert sum(read(Path(p)/'sealed.json')['n'] for p in units)==1171
    atomic_json(OUT/'before_GT_answers.json',dict(units=units,wall=perf_counter()-start,
                current=file_sha(BUY/'answers_before_GT.json'),roles=file_sha(registry),GT_open_attempts=0))
    print('sealed 1,171 new linked reviews',flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('launch','worker'))
    p.add_argument('--index',type=int)
    a=p.parse_args()
    worker(a.index) if a.mode=='worker' else launch()
