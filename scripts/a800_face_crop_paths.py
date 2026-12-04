"""Measure a text-mediated visual knockout on a fixed scene subset."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

from PIL import Image
import numpy as np
import torch

import a800_face_crop_ablation_scope as s
import a800_face_crop_intervention as view

OUT=s.OUT

@torch.inference_mode()
def text_ablation(backend, package, leaves, locations, first_text):
    language=backend.model.model.language_model
    half=len(language.layers)//2
    old=package['attention_mask']
    masked=old.clone()
    masked[0,0,first_text:,locations]=torch.finfo(masked.dtype).min
    assert torch.equal(masked[:,:,:first_text,:],old[:,:,:first_text,:])

    def block(_m,args,kwargs):
        return args,dict(kwargs,attention_mask=masked)

    watchers=[layer.self_attn.register_forward_pre_hook(block,with_kwargs=True)
              for layer in language.layers[:half]]
    try:
        output=backend.model.model(**package,use_cache=False).last_hidden_state[0,leaves]
        return view.logits(backend,output).cpu().numpy()
    finally:
        for hook in watchers:
            hook.remove()


def capture(unit,ref,backend):
    guard=s.gaze.generation_guard()
    stage=s.verify(ref)
    planned=s.verify(stage['plan'])
    design=s.verify(planned['plan'])
    d,v,_,target,md,obs,_,_=s.metadata(design)
    rows=s.verify(stage['rows'])
    clock=planned['rows']
    queries=[e['query_text'] for e in md['episodes']]
    active=md['videos'][v]
    boxes={tuple(o):tuple(map(float,x.split(',')[2:6])) for o,x in zip(obs,active['lines'],strict=True)}
    ext='.jpg' if target=='SportsMOT' else '.png'
    path=Path(active['image_root'])
    selected=sorted({0,len(rows)//2,len(rows)-1})
    data=[]
    usage=Counter()
    for i in selected:
        e,row=rows[i],clock[i]
        now,ids=e['t'],e['tracks']
        file=path/f'{now:06d}{ext}'
        assert s.sha(file)==row['frame_sha']
        with Image.open(file) as handle:
            image=handle.convert('RGB')
        images=s.render(image,now,ids,boxes,backend)
        assert s.m.images_sha(images)==e['pixel']
        text=[view.NEUTRAL,*[queries[q] for q in e['q']]]
        pack,leaves,groups,price=view.batch(backend,images,text)
        assert price==e['invoice']
        offset=int(groups[-1][-1])+2
        assert offset<int(leaves.min())
        timer=perf_counter()
        direct=[]
        for g in groups:
            direct.append(text_ablation(backend,pack,leaves,g,offset))
        torch.cuda.synchronize()
        usage.update(forwards=4,visual=4*price['visual'],language=4*price['language'],seconds=perf_counter()-timer)
        j=1+e['q'].index(row['original_queries'][0])
        z=np.asarray(e['scene_logit'])
        early=z[:,None]-np.stack(direct,axis=-1)
        raw=z[j]-np.asarray(e['removed_logits'])[j]
        neutral=z[0]-np.asarray(e['removed_logits'])[0]
        late=raw-neutral
        corrected=early[j]-early[0]
        data.append(dict(idx=i,frame=now,q=e['q'][j-1],tracks=ids,cols=row['cols'],
                         raw_scene_logit=float(z[j]),late=late.tolist(),early=corrected.tolist(),
                         early_raw=early[j].tolist(),neutral_early=early[0].tolist(),
                         logits_early=[float(x[j]) for x in direct],pixel=e['pixel']))
    assert not guard
    dst=OUT/'paths'/unit/'sealed.json'
    s.write(dst,dict(key=unit,design=stage['plan'],stage=ref,rows=data,prices=usage,GT_open_attempts=0))
    return unit,s.pin(dst)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=s.gaze.generation_guard()
    plan=s.read(OUT/'paths_admission.json')
    src=s.verify(plan['source'])
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    engine=s.p.clock.shared.parent.probe.full.run
    teacher=engine.raw.IncrementalTeacher(engine.cold.kd.ROOT,[],OUT/f'path_{gpu}.sqlite',pf_mode='FACE_V6')
    outputs=dict(capture(k,src['units'][k],teacher.backend) for k in plan['jobs'][gpu])
    report=teacher.close()
    assert not report['cache_hits'] and report['backend_unmodified'] and not guard
    assert report['teacher_weight_sha256']==s.m.EXPECTED_WEIGHT_SHA
    s.write(OUT/f'path_worker_{gpu}.json',dict(units=outputs,teacher=report,GT_open_attempts=0))


def launch():
    start=perf_counter()
    job=OUT/'evidence.json'
    x=s.read(job)
    selected=s.read(OUT/'pilot.json')['units']
    assert len(selected)==16 and set(selected)<=set(x['units'])
    engine=s.p.clock.shared.parent.probe.full.run
    audit=engine.cold.snapshot()
    admitted=[g for g,v in sorted(audit.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
              if 'A800' in v['name'] and int(v['memory.free'])>=20*1024]
    assert admitted
    jobs=defaultdict(list)
    for i,k in enumerate(sorted(selected)):
        jobs[admitted[i%len(admitted)]].append(k)
    s.write(OUT/'paths_admission.json',dict(source=s.pin(job),jobs=jobs,resources=audit))
    def run(g):
        with (OUT/f'path_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=log,
                            stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run,jobs))
    receipts=[s.pin(OUT/f'path_worker_{g}.json') for g in jobs]
    out={}
    for ref in receipts:
        r=s.verify(ref)
        assert not r['GT_open_attempts']
        out.update(r['units'])
    assert set(out)==set(selected)
    costs=Counter()
    total=0
    for ref in out.values():
        z=s.verify(ref)
        costs.update(z['prices'])
        total+=len(z['rows'])
    s.write(OUT/'path_evidence.json',dict(units=out,protocol=s.pin(OUT/'PATH_PROTOCOL.md'),
        receipts=receipts,cost=costs,scope=total,wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED DIRECT AND TEXT PATHS',total,dict(costs),flush=True)


def match(ref):
    from scripts.a800_face_proxy_risk import truth
    x=s.verify(ref)
    p=s.verify(x['design'])
    d,v,_,target,md,obs,_,raw=s.metadata(s.verify(p['plan']))
    records=s.verify(s.verify(p['reference'])['rows'])
    ready=s.read(OUT/'tracking'/'before_GT.json')['units']
    basefile=OUT/'tracking'/'masks'/x['key']/'sealed.json'
    u=s.verify((str(basefile),ready[str(basefile)]))
    mask=s.official.fair.source_mask(u['tasks']['BASE'],u['pins']['BASE'],md)
    y=truth(md,target,v)
    output=defaultdict(Counter)
    for question in x['rows']:
        q,cols,ids=question['q'],question['cols'],question['tracks']
        r=records[question['idx']]
        assert r['queries'][0][0]==q and r['tracks']==ids and r['cols']==cols
        old,_=view.k4_common_scores(r,q)
        methods={'K4':old,'SOURCE':raw[q,cols],'BASE':mask[q,cols].astype(float),
                 'LATE':np.asarray(question['late']),'EARLY':np.asarray(question['early']),
                 'EARLY_WRONG':np.roll(question['early'],1)}
        label=y[q,cols]
        n=int(label.sum())*(4-int(label.sum()))
        k=int(mask[q,cols].sum())
        for name,answer in methods.items():
            rank=np.lexsort((ids,-answer))
            gap=answer[label,None]-answer[None,~label]
            output[name].update(mixed=int(n>0),pairs=n,hits=float((gap>0).sum()+.5*(gap==0).sum()),
                                 choices=k,top=int(label[rank[:k]].sum()),slots=1)
    return x['key'], output


def evaluate():
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    loc=OUT/'path_evidence.json'
    x=s.read(loc)
    assert not x['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(match,x['units'].values()))
    stats=defaultdict(lambda:defaultdict(Counter))
    for k,u in units.items():
        for a,r in u.items():
            stats[k.split('/')[0]][a].update(r)
    s.write(OUT/'path_result.json',dict(source=s.pin(loc),stats=stats,units=units,scale=x['scope']))
    print('PATH QUALITY',stats,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(sys.argv[2])
    else:
        globals()[sys.argv[1]]()
