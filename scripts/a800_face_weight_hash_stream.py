"""Overlap the exact archived teacher SHA256 with its device-to-host transfer."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import torch

from scripts import a800_face_raw_reuse as raw
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from flex_uda.teacher.yestrack_backend import parameter_sha256

OUT=Path('/dev/shm/face_exact_mask_cold_20261204')
CHUNK=16<<20


def pieces(model,chunk):
    for name,param in model.named_parameters():
        header=name.encode()+str(tuple(param.shape)).encode()
        data=param.detach().contiguous().reshape(-1).view(torch.uint8)
        for at in range(0,data.numel(),chunk):
            yield header if at==0 else b'',data[at:at+chunk]
        if not data.numel():
            yield header,data


def stream_sha(model,chunk=CHUNK):
    digest=sha256()
    device=next(model.parameters()).device
    if device.type=='cpu':
        for name,data in pieces(model,chunk):
            digest.update(name)
            digest.update(data.numpy())
        return digest.hexdigest()
    pool=[torch.empty(chunk,dtype=torch.uint8,device='cpu',pin_memory=True) for _ in range(2)]
    source=torch.cuda.current_stream(device=device)
    copy=torch.cuda.Stream(device=device)
    copy.wait_stream(source)
    pending=None
    for i,(header,data) in enumerate(pieces(model,chunk)):
        host=pool[i%2][:data.numel()]
        ready=torch.cuda.Event()
        with torch.cuda.stream(copy):
            host.copy_(data,non_blocking=True)
            data.record_stream(copy)
            ready.record(copy)
        if pending is not None:
            h,old,event=pending
            event.synchronize()
            digest.update(h)
            digest.update(old.numpy())
        pending=header,host,ready
    if pending is not None:
        h,old,event=pending
        event.synchronize()
        digest.update(h)
        digest.update(old.numpy())
    return digest.hexdigest()


def check():
    test=torch.nn.Module()
    test.register_parameter('contiguous',torch.nn.Parameter(torch.arange(75.).reshape(3,25).bfloat16()))
    test.register_parameter('strided',torch.nn.Parameter(torch.arange(10.).reshape(5,2).t()))
    test.register_parameter('empty',torch.nn.Parameter(torch.empty(0)))
    for size in (3,17,64,300):
        assert stream_sha(test,size)==parameter_sha256(test)
    print('PASS digest of precise BF16 bytes, strided weights, parameter headers and chunk boundaries',flush=True)


def worker(gpu,index):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=raw.gaze.generation_guard()
    configure()
    teacher=raw.IncrementalTeacher(raw.cold.kd.ROOT,[],OUT/f'hash_unused_{gpu}.sqlite',pf_mode='FACE_V6')
    base=teacher.backend
    assert base.weight_sha==EXPECTED_WEIGHT_SHA and not base.calls
    methods=('ORIGINAL','PIPELINE') if index==0 else ('PIPELINE','ORIGINAL')
    rows={}
    for name in methods:
        method=parameter_sha256 if name=='ORIGINAL' else stream_sha
        torch.cuda.synchronize()
        start=perf_counter()
        value=method(base.model)
        torch.cuda.synchronize()
        rows[name]=dict(seconds=perf_counter()-start,sha=value)
        base.check_versions()
    assert not guard and not base.calls
    raw.write(OUT/f'hash_gpu_{gpu}.json',dict(gpu=gpu,rows=rows,order=methods,
              expected=base.weight_sha,gpu_peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0,
              forwards=0,extra_pinned_bytes=2*CHUNK))


def run():
    check()
    card=raw.cold.snapshot()
    choices=[k for k,r in sorted(card.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
             if not r['jobs'] and 'A800' in r['name'] and int(r['memory.free'])>=20*1024][:2]
    assert len(choices)==2
    def invoke(row):
        index,gpu=row
        with (OUT/f'hash_gpu_{gpu}.log').open('x') as log:
            subprocess.run([sys.executable,'-u',__file__,gpu,str(index)],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(invoke,enumerate(choices)))
    tests=[raw.read(OUT/f'hash_gpu_{g}.json') for g in choices]
    exact=all(v['sha']==t['expected']==EXPECTED_WEIGHT_SHA for t in tests for v in t['rows'].values())
    saved=[t['rows']['ORIGINAL']['seconds']-t['rows']['PIPELINE']['seconds'] for t in tests]
    raw.write(OUT/'hash_results.json',dict(exact=exact,saved=saved,promote=exact and min(saved)>=1.,
      units=tests,resources={g:card[g] for g in choices},protocol=raw.sha(OUT/'HASH_PROTOCOL.md')))
    assert exact
    print('EXACT WEIGHT HASH SAVINGS',saved,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('gpu',nargs='?')
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.gpu is None:
        run()
    else:
        worker(a.gpu,a.index)
