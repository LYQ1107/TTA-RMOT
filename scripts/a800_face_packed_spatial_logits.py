"""Verify that spatial capture preserves the raw Yes/No logits and hidden states."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

import a800_face_packed_spatial_witness as study

OUT = study.OUT
backend = study.backend_code


def worker(gpu, key, receipt):
    from scripts.a800_face_causal_pareto_kd import configure

    start = perf_counter()
    guard = study.gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22, 0)
    teacher = backend.native.IncrementalTeacher(backend.native.cold.kd.ROOT, [],
                                       OUT/f'logit_worker_{gpu}.sqlite', pf_mode='FACE_V6')
    net = teacher.backend
    backend.packed.FP32_HEAD = True
    readout = study.Capture(net)
    forward_receipt = study.verify(study.read(OUT/'evidence.json')['units'][key])
    strict = study.verify(forward_receipt['strict'])
    plan = study.verify(strict['plan'])
    _, _, (_, md, obs, _, _, _, _, fps, _, _, _), _, _, _ = study.original.setup(key, plan['source'])
    video = md['videos'][key.split('/')[1]]
    boxes = np.array([s.split(',')[2:6] for s in video['lines']], dtype=float)
    tracks = study.pair.focus.lifetime.tracks(obs)
    lookup = {tuple(row): j for j, row in enumerate(obs)}
    texts = study.prior.texts(md)
    results = {}
    original_score = backend.packed.score_tokens
    snapshots = []

    def raw_logits(model, hidden):
        head = model.model.get_output_embeddings()
        labels = [model.yes_id, model.no_id]
        bias = None if head.bias is None else head.bias[labels].float()
        logits = torch.nn.functional.linear(hidden.float(), head.weight[labels].float(), bias)
        snapshots.append((hidden.detach().cpu().clone(), logits.detach().cpu().clone()))
        return original_score(model, hidden)

    for arm in study.ARMS:
        i = next(i for i,x in enumerate(forward_receipt['slots']) if x['measured'][arm]['density'] is not None)
        report = forward_receipt['slots'][i]
        recorded = report['measured'][arm]
        t, q = report['t'], report['queries']
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as file:
            image = file.convert('RGB')
        ids = recorded['tracks']
        pixels, frames = study.prior.pictures(image, boxes, obs, tracks, t, ids[0], fps, False)
        assert dict(hash=backend.images_sha(pixels), frames=frames) == strict['rows'][i]['view'][arm]
        regions = study.geometry(boxes[[lookup[t,k] for k in ids]], image.size, 0)
        group = backend.branch_data(net, pixels, study.prior.prompt(texts, q))
        snapshots.clear()
        with patch.object(backend.packed, 'score_tokens', raw_logits):
            first, price = backend.forward(net, [group])
            readout.start(group, regions)
            second, same = backend.forward(net, [group])
            _ = readout.finish()
        assert price == same == recorded['price']
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first, recorded['probability'])
        assert len(snapshots)==2
        torch.testing.assert_close(snapshots[0][0], snapshots[1][0], rtol=0, atol=0)
        torch.testing.assert_close(snapshots[0][1], snapshots[1][1], rtol=0, atol=0)
        results[arm] = dict(t=t, queries=q, logits=snapshots[0][1].tolist(), branches=2,
                           visual=2*price['visual'], language=2*price['language'],
                           max_logit_error=0, max_hidden_error=0)
    readout.close()
    stats = teacher.close()
    assert not guard and not stats['cache_hits'] and stats['teacher_weight_sha256'] == backend.EXPECTED_WEIGHT_SHA
    study.write(Path(receipt), dict(key=key, arms=results, teacher=stats, GT_open_attempts=0,
                                   seconds=perf_counter()-start))


def launch():
    evidence = study.read(OUT/'evidence.json')
    gpu = backend.native.cold.snapshot()
    valid = [g for g,item in sorted(gpu.items(), key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
             if 'A800' in item['name'] and int(item['memory.free']) >= 20*1024]
    assert valid
    plan = {g:[] for g in valid}
    for i,key in enumerate(sorted(evidence['units'])):
        plan[valid[i%len(valid)]].append(key)
    study.write(OUT/'logit_admission.json', dict(state=gpu, schedule=plan, memory_fraction=.22))

    def queue(item):
        g, keys = item
        records=[]
        for key in keys:
            folder = OUT/'logits'/key
            folder.mkdir(parents=True,exist_ok=True)
            receipt = folder/'sealed.json'
            with (folder/'run.log').open('a') as log:
                subprocess.run([sys.executable,'-u',__file__,'worker',g,key,str(receipt)],check=True,
                    stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
            records.append(study.pin(receipt))
        return records

    with ThreadPoolExecutor(len(valid)) as pool:
        units=[stamp for block in pool.map(queue,plan.items()) for stamp in block]
    assert len(units)==8
    numbers={'answers':0,'branches':0,'visual':0,'language':0}
    for stamp in units:
        x=study.verify(stamp)
        assert not x['GT_open_attempts']
        for arm,r in x['arms'].items():
            assert r['max_logit_error'] == r['max_hidden_error'] == 0
            numbers['answers']+=len(r['queries'])
            for tag in ('branches','visual','language'):
                numbers[tag]+=r[tag]
    study.write(OUT/'logit_audit.json',dict(units=units, numbers=numbers, max_logit_error=0, max_hidden_error=0,
                    source=study.pin(OUT/'evidence.json'), GT_open_attempts=0))
    print('PASS exact answer logits and head inputs',numbers,flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        worker(*sys.argv[2:])
    else:
        launch()
