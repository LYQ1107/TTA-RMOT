"""Time the same five outputs with and without visual-prefix reuse."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

import a800_face_early_branch as run
import a800_face_early_cache as reuse
import a800_face_crop_intervention as counterfactual

OUT=run.OUT
ANCHORS=('C1/dancetrack0004','C2/0005','C3/v_00HRwkvvjtQ_c001')


@torch.inference_mode()
def independent(backend,data,leaves,regions):
    model=backend.model.model
    prefix_len=int(regions[-1][-1])+2
    ordinary=model(**data,use_cache=False).last_hidden_state[0,leaves]
    logits=[counterfactual.logits(backend,ordinary)]
    layers=model.language_model.layers
    for cells in regions:
        mask=data['attention_mask'].clone()
        mask[0,0,prefix_len:,cells]=torch.finfo(mask.dtype).min
        hook=[block.self_attn.register_forward_pre_hook(reuse.layer_mask(mask),with_kwargs=True)
              for block in layers[:len(layers)//2]]
        try:
            out=model(**data,use_cache=False).last_hidden_state[0,leaves]
            logits.append(counterfactual.logits(backend,out))
        finally:
            for h in hook:
                h.remove()
    return torch.stack(logits,dim=1).cpu().numpy()


def worker(gpu,key):
    from scripts.a800_face_causal_pareto_kd import configure
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    guard=run.gaze.generation_guard()
    engine=run.p.p.clock.shared.parent.probe.full.run
    teacher=engine.raw.IncrementalTeacher(engine.cold.kd.ROOT,[],OUT/f'paired_{gpu}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    plan=run.verify(run.read(OUT/'plan.json')['units'][key])
    _,v,_,target,md,obs,_,_=run.p.metadata(run.verify(plan['plan']))
    video=md['videos'][v]
    coords={tuple(o):tuple(map(float,x.split(',')[2:6])) for o,x in zip(obs,video['lines'],strict=True)}
    queries=[e['query_text'] for e in md['episodes']]
    frames=plan['rows']
    records=[]
    for position in sorted({0,len(frames)//2,len(frames)-1}):
        seed=frames[position]
        clock=seed['frame']
        ext='.jpg' if target=='SportsMOT' else '.png'
        img=Path(video['image_root'])/f'{clock:06d}{ext}'
        assert run.sha(img)==seed['frame_sha']
        with Image.open(img) as im:
            views=run.p.render(im.convert('RGB'),clock,seed['tracks'],coords,backend)
        assert run.p.m.images_sha(views)==seed['pixel']
        text=[counterfactual.NEUTRAL,*[queries[i] for i in seed['eval_queries']]]
        data,leaves,groups,price=counterfactual.batch(backend,views,text)
        tasks={'CACHE':lambda:reuse.score(backend,data,leaves,groups)[0],
               'FIVE':partial(independent,backend,data,leaves,groups)}
        # Warm each code path once on exactly the same slot.
        for task in tasks.values():
            task()
        outcomes=[]
        for index in range(4):
            measurements={}
            raw={}
            arms=tuple(tasks) if (index+position)%2==0 else tuple(reversed(tasks))
            for name in arms:
                torch.cuda.synchronize()
                started=perf_counter()
                raw[name]=tasks[name]()
                torch.cuda.synchronize()
                measurements[name]=perf_counter()-started
            diff=np.abs(expit(raw['CACHE'])-expit(raw['FIVE']))
            assert float(diff.max())<=.15
            outcome=dict(time=measurements,prob_max=float(diff.max()),p99=float(np.quantile(diff,.99)))
            outcomes.append(outcome)
        records.append(dict(frame=clock,input_visual=price['visual'],unshared_language=price['language'],
                            cached_language=seed['language'],q=len(text)-1,repetitions=outcomes))
    r=teacher.close()
    assert not guard and not r['cache_hits'] and r['teacher_weight_sha256']==run.p.m.EXPECTED_WEIGHT_SHA
    run.write(OUT/'paired'/key/'sealed.json',dict(key=key,records=records,gpu=gpu,teacher=r,GT_open_attempts=0))


def start():
    audit=run.p.p.clock.shared.parent.probe.full.run.cold.snapshot()
    free=[k for k,v in sorted(audit.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
          if 'A800' in v['name'] and int(v['memory.free'])>=20*1024]
    assert len(free)>=3
    dispatch=dict(zip(free[:3],ANCHORS))
    run.write(OUT/'paired_admission.json',dict(tasks=dispatch,scope='0, floor(mid), last; 4 alternating warm repeats',
                                             state=audit,GT_open_attempts=0))
    def execute(job):
        gpu,key=job
        with (OUT/f'paired_gpu_{gpu}.log').open('a') as f:
            subprocess.run([sys.executable,'-u',__file__,'worker',gpu,key],check=True,
              stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    with ThreadPoolExecutor(3) as threads:
        list(threads.map(execute,dispatch.items()))
    detail={}
    for key in ANCHORS:
        entry=OUT/'paired'/key/'sealed.json'
        part=run.read(entry)
        pairs=[s for r in part['records'] for s in r['repetitions']]
        detail[key]=dict(source=run.pin(entry),size=len(pairs),cache=median(z['time']['CACHE'] for z in pairs),
                         no_cache=median(z['time']['FIVE'] for z in pairs),
                         speed=median(z['time']['FIVE']/z['time']['CACHE'] for z in pairs),
                         maximum=max(z['prob_max'] for z in pairs))
    run.write(OUT/'paired.json',dict(summary=detail,GT_open_attempts=0))
    print('PAIRED COMPONENT',detail,flush=True)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='worker':
        worker(*sys.argv[2:])
    else:
        start()
