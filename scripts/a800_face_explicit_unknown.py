"""Evaluate a third, evidence-insufficient answer on the original dual-view gaze."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.special import expit, softmax
from scipy.stats import rankdata
import torch

from scripts import a800_face_answer_polarity as study

OUT = Path('/dev/shm/face_explicit_unknown_20261204')
ARMS = ('ORIGINAL', 'BINARY', 'EXPLICIT')
METHODS = ('ORIGINAL', 'BINARY', 'CONDITIONAL', 'UNKNOWN_GATE')
PAIRED = [('BINARY', 'ORIGINAL'), ('CONDITIONAL', 'BINARY'), ('UNKNOWN_GATE', 'BINARY'),
          ('UNKNOWN_GATE', 'ORIGINAL'), ('UNKNOWN_GATE', 'PARENT')]
bank, live, scene = study.bank, study.live, study.scene
read, sha = bank.read, live.sha
write = bank.atomic_json


def prompts(text, trail):
    original = study.prompts(text, trail)[0]
    template, end = original.rsplit(' Answer Yes or No.', 1)
    assert not end
    rule = (' Judge only from the visible evidence. Answer Yes if it supports the complete description,'
            ' or No if it contradicts the description')
    return (original, template + rule + '.',
            template + rule + ', or Unknown if the evidence is inadequate to decide.')


def probability(row, method):
    if method in ('ORIGINAL', 'BINARY'):
        return float(expit(row['answers'][method]))
    rec = row['measured']['EXPLICIT']
    if method == 'CONDITIONAL':
        return float(expit(rec['yes_logit'] - rec['no_logit']))
    return float(softmax([rec['yes_logit'], rec['no_logit'], rec['unknown_logit']])[0])


def readout(rows, method):
    choices = []
    for row in rows:
        p = probability(row, method)
        choices.append(dict(frame=row['frame'], action=row['action'], role='FIRST',
                            edit=p >= .8, answer=p))
    return choices


def contract():
    a,b,c = prompts('person wearing orange',True)
    assert a.count('person wearing orange') == b.count('person wearing orange') == c.count('person wearing orange') == 1
    assert c.startswith(b[:-1]) and 'Unknown' not in a+b
    row = dict(frame=3, action=dict(q=2,track=1),
               answers=dict(ORIGINAL=3., BINARY=2.),
               measured=dict(EXPLICIT=dict(yes_logit=4.,no_logit=2.,unknown_logit=6.)))
    a,b = (readout([row],mode)[0] for mode in ('CONDITIONAL','UNKNOWN_GATE'))
    assert a['edit'] and not b['edit'] and a['answer'] > b['answer']
    assert readout([row,dict(row,frame=4)],'UNKNOWN_GATE')[:1] == [b]
    print('PASS prompt parity, ternary normalization, and causal first-write policy',flush=True)


def plan():
    study.plan(OUT)
    path = OUT/'plan.json'
    a = read(path)
    a['protocol_sha'] = sha(OUT/'PROTOCOL.md')
    write(path,a)


def observe(backend):
    tokenizer = backend.processor.tokenizer
    token = tokenizer.encode('Unknown',add_special_tokens=False)
    assert len(token)==1 and token[0] not in (backend.yes_id,backend.no_id)
    uid = token[0]
    def capture(module,args,kwargs,response):
        logits = response.logits[:,-1,:].detach().float()
        triples = logits[:,[backend.yes_id,backend.no_id,uid]]
        mass = (torch.logsumexp(triples,dim=1) - torch.logsumexp(logits,dim=1)).exp()
        for rec,unknown,allowed in zip(backend.capture,triples[:,2].cpu().tolist(),mass.cpu().tolist(),strict=True):
            rec.update(unknown_logit=unknown,unknown_token_id=uid,three_token_mass=allowed)
    return backend.model.register_forward_hook(capture,with_kwargs=True)


def worker(slot):
    start = perf_counter()
    bank.configure_worker()
    guard = bank.generation_guard()
    path = OUT/'plan.json'
    a = read(path)
    source = scene.OUT/'plan.json'
    seal = scene.OUT/'replies_before_GT.json'
    assert a['protocol_sha']==sha(OUT/'PROTOCOL.md')
    assert sha(source)==a['input_sha'] and sha(seal)==a['reply_sha']
    units = read(source)['units']
    archive = study.load(seal,'rows')
    teacher = bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    hook = observe(backend)
    output = {}
    for i in a['groups'][slot]:
        old,meta,obs,_,texts,_,_ = scene.parse_inputs(units[i])
        target = scene.PAIRS[old['direction']][1]
        v = old['video']
        video = meta['videos'][v]
        box = np.asarray([r.split(',')[2:6] for r in video['lines']],dtype=float)
        box[:,2:] += box[:,:2]
        root = Path(video['image_root'])
        history = defaultdict(list)
        installed = {r['frame']:r for r in archive[str(i)]}
        rows = []
        extension = '.jpg' if target=='SportsMOT' else '.png'
        for t,indices in scene.by_frame(obs).items():
            for j in indices:
                track = int(obs[j,1])
                history[track] = [x for x in history[track] if x.frame_id>=t-6][-4:]
                history[track].append(SimpleNamespace(frame_id=t,bbox_xyxy=box[j].tolist()))
            if t not in installed:
                continue
            reference=installed[t]
            offer=reference['offers']['FULL']
            q, track=offer['q'],offer['track']
            shot=history[track]
            image=root/f'{t:06d}{extension}'
            assert sha(image)==reference['image']
            with Image.open(image) as im:
                rgb=im.convert('RGB')
            wide,draw=live._draw_peripheral_frame(rgb,shot[-1],shot,max_side=448,draw_trail=True)
            near=live._draw_foveal_crop(rgb,shot[-1],backend.upstream)
            raw=reference['answers']['FULL']
            assert [live.sha256(x.tobytes()).hexdigest() for x in (wide,near)]==raw['render']
            causal=[x.frame_id for x in shot]
            assert max(causal)<=t and causal==raw['causal_frames']
            commands=dict(zip(ARMS,prompts(texts[q],draw),strict=True))
            shift=(len(rows)+slot)%len(ARMS)
            measurements={}
            for arm in ARMS[shift:]+ARMS[:shift]:
                measurements[arm]=backend.forward([[wide,near]],[commands[arm]])[0]
            assert measurements['ORIGINAL']['input_tokens']==raw['input_tokens']
            assert all(x['visual_tokens']==raw['visual_tokens'] for x in measurements.values())
            rows.append(dict(frame=t,action=offer,previous=raw['yes_probability_fp32'],pixels=raw['render'],
                             causal_frames=causal,prompts=commands,measured=measurements,
                             answers={k:float(x['yes_logit']-x['no_logit']) for k,x in measurements.items()}))
        assert len(rows)==len(installed)
        output[str(i)]=rows
    hook.remove()
    end=backend.seal_frozen()
    assert end['final_parameter_sha256']==end['initial_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
    teacher.close()
    assert not guard
    write(OUT/f'worker_{slot}.json',dict(plan=sha(path),rows=output,teacher=end,
        gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
        wall=perf_counter()-start,GT_open_attempts=0,cache_hits=0))


def acquire():
    study.acquire(out=OUT,worker_module=Path(__file__).stem,variants=ARMS)


def generate_one(job):
    return study.generate_unit(job,out=OUT,arms=METHODS,readout=readout)


def generate():
    study.generate(out=OUT,arms=METHODS,generator=generate_one)


def gate(effects, data):
    main=effects['UNKNOWN_GATE-BINARY']
    retain=sum(data[d]['counts']['UNKNOWN_GATE']['true_rows'] for d in ('C2','C5'))
    ref=sum(data[d]['counts']['BINARY']['true_rows'] for d in ('C2','C5'))
    return (main['point']>=.15 and main['ci'][0]>0
            and sum(x['effects']['UNKNOWN_GATE-BINARY']['point']>0 for x in data.values())>=4
            and retain>=.95*ref)


def linked_diagnosis(rows, action):
    delta=[abs(r['previous']-x['answer']) for r,x in zip(rows,action['ORIGINAL'],strict=True)]
    return dict(max_original_delta=max(delta,default=0.),
        slots=len(rows),unknown_top=sum(x['measured']['EXPLICIT']['top_token_id']==
            x['measured']['EXPLICIT']['unknown_token_id'] for x in rows))


def assess(job):
    return study.assess(job,diagnosis=linked_diagnosis)


def anchor_rows(entry):
    from scripts.a800_face_proxy_risk import truth
    path,h = Path(entry[0])/'sealed.json',entry[1]
    assert sha(path)==h
    s=read(path)
    d,v=path.parts[-3:-1]
    assert not s['GT_open_attempts']
    target=scene.PAIRS[d][1]
    md=live.subset_metadata(target,v)
    if not s['rows']:
        return []
    y=truth(md,target,v)
    index={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    out=[]
    for r in s['rows']:
        q,track=r['action']['q'],r['action']['track']
        ex=r['measured']['EXPLICIT']
        u=float(softmax([ex['yes_logit'],ex['no_logit'],ex['unknown_logit']])[2])
        out.append(dict(direction=d,video=v,frame=r['frame'],q=q,track=track,
            truth=bool(y[q,index[r['frame'],track]]),production=float(r['previous']),
            unknown=u,allowed_mass=ex['three_token_mass'],
            **{m:probability(r,m) for m in METHODS}))
    return out


def summarize(rows):
    y=np.asarray([r['truth'] for r in rows],bool)
    n,p=len(y),int(y.sum())
    assert n
    binary=np.array([r['BINARY'] for r in rows])
    common_count=int((abs(binary-.5)>=.3).sum())
    u=np.array([r['unknown'] for r in rows])
    assigned = {}
    for m in METHODS:
        scores=np.array([r[m] for r in rows])
        predict=scores>=.5
        positive=scores>=.8
        cond=np.array([r['CONDITIONAL'] for r in rows]) if m=='UNKNOWN_GATE' else scores
        certainty=1-u if m=='UNKNOWN_GATE' else abs(scores-.5)
        stable=np.argsort(-certainty,kind='stable')[:common_count]
        ranks=rankdata(scores)
        cap=float((ranks[y].sum()-p*(p+1)/2)/(p*(n-p))) if 0<p<n else None
        assigned[m]=dict(brier=float(np.square(scores-y).mean()),auroc=cap,
            tp=int((positive&y).sum()),fp=int((positive&~y).sum()),
            equal_coverage_errors=int(((cond[stable]>=.5)!=y[stable]).sum()),
            classification_errors=int((predict!=y).sum()))
    return dict(n=n,p=p,coverage=common_count,methods=assigned,unknown_ge_half=int((u>=.5).sum()),
                mean_unknown=float(u.mean()),allowed_mass_median=float(np.median([r['allowed_mass'] for r in rows])))


def official_without_cache(source, receipt):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    inputs = read(source)
    assert not inputs['GT_open_attempts']
    assert all(sha(Path(d)/'sealed.json')==h for d,h in inputs['units'].items())
    if receipt.is_file():
        old=read(receipt)
        assert old['seal']==sha(source)
        return old
    outputs=evaluate_many(inputs['tasks'],max_workers=18,use_cache=False)
    result=dict(seal=sha(source),official=outputs)
    write(receipt,result)
    return result


def evaluate():
    scene.PUBLIC=OUT
    scene.official_part=official_without_cache
    study.evaluate(out=OUT,arms=METHODS,comparisons=PAIRED,assessor=assess,gate_fn=gate)
    stage=read(OUT/'before_GT.json')
    with ProcessPoolExecutor(10) as pool:
        rows=[row for block in pool.map(anchor_rows,stage['units'].items()) for row in block]
    assert len(rows)==1934
    selected={d:[r for r in rows if r['direction']==d] for d in scene.PAIRS}
    metrics={d:summarize(items) for d,items in selected.items() if items}
    low=[r for r in rows if .1<r['production']<.9]
    write(OUT/'anchors.json',dict(source=sha(OUT/'before_GT.json'), directions=metrics,
         all=summarize(rows), original_low=summarize(low) if low else {}, rows=rows))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plan','worker','acquire','generate','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    worker(args.slot) if args.phase=='worker' else globals()[args.phase]()
