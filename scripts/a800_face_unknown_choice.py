"""Test whether neutral answer keys and missing imagery elicit abstention."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import softmax
from scipy.stats import rankdata
import torch

import a800_face_explicit_unknown as prior

OUT = Path('/dev/shm/face_unknown_choice_20261204')
KEYS=('A','B','C')
OPTIONS=('Visible evidence supports the complete description.',
         'Visible evidence contradicts the description.',
         'These images do not show enough evidence to decide.')
ROTATIONS=((0,1,2),(2,0,1),(1,2,0))
bank, live, scene = prior.bank, prior.live, prior.scene
read, sha, write = prior.read, prior.sha, prior.write


def source():
    index=prior.OUT/'replies_before_GT.json'
    receipt=read(index)
    assert not receipt['GT_open_attempts']
    shared={}
    for p,h in receipt['files'].items():
        assert sha(p)==h
        unit=read(Path(p))
        assert not unit['GT_open_attempts']
        shared.update(unit['rows'])
    old=scene.OUT/'plan.json'
    units=read(old)['units']
    return index, old, units, shared


def stem(original, rotation):
    prefix, suffix = original.rsplit(' Answer Yes or No.',1)
    assert not suffix
    choices=' '.join(f'{k}. {OPTIONS[i]}' for k,i in zip(KEYS,rotation,strict=True))
    return f'{prefix} {choices} Answer with one letter.'


def choose(rows, cap=36):
    bins = [deque() for _ in range(3)]
    for index, row in sorted(rows, key=lambda x:(x[1]['frame'], int(x[0]),x[1]['action']['track'])):
        p=row['previous']
        bins[0 if p<=.1 else 1 if p<.9 else 2].append((index,row))
    result=[]
    while len(result)<cap and any(bins):
        for q in bins:
            if q and len(result)<cap:
                result.append(q.popleft())
    return result


def contract():
    x='Does the object match "vehicle"? Answer Yes or No.'
    assert len(set(stem(x,p) for p in ROTATIONS))==3
    assert all(stem(x,p).count('"vehicle"')==1 for p in ROTATIONS)
    probs=[.13,.23,.64]
    for r in ROTATIONS:
        selected=np.zeros(3)
        selected[list(r)]=np.asarray(probs)[list(r)]
        np.testing.assert_array_equal(selected,probs)
    assert [x[1]['frame'] for x in choose([('0',dict(frame=i,previous=p,action={'track':1}))
                        for i,p in enumerate([.98,.97,.05,.5])],3)]==[2,3,0]
    print('PASS option permutations, probabilities, and balanced causal address selection',flush=True)


def plan():
    guard=bank.generation_guard()
    f,old,units,shared=source()
    groups=defaultdict(list)
    for i,rows in shared.items():
        d=units[int(i)]['case']['pair']
        groups[d].extend((i,r) for r in rows)
    work=defaultdict(list)
    counts={}
    for d,arr in sorted(groups.items()):
        use=choose(arr)
        counts[d]=len(use)
        for i,r in use:
            work[i].append(int(r['frame']))
    assert sum(counts.values())==216 and not guard
    cards,resources=bank.admit()
    jobs={g:[] for g in cards}
    load=Counter()
    for i,frames in sorted(work.items(),key=lambda q:(-len(q[1]),int(q[0]))):
        g=min(cards,key=load.__getitem__)
        jobs[g].append(i)
        load[g]+=len(frames)
    write(OUT/'plan.json',dict(input_sha=sha(f),scene_sha=sha(old),protocol_sha=sha(OUT/'PROTOCOL.md'),
        assignments=jobs,selected=work,counts=counts,resources=resources,GT_open_attempts=0))


def observe(backend):
    tok=backend.processor.tokenizer
    seq=[tok.encode(t,add_special_tokens=False) for t in KEYS]
    assert all(len(a)==1 for a in seq) and len({a[0] for a in seq})==3
    ids=[a[0] for a in seq]
    def capture(module,args,kwargs,response):
        logits=response.logits[:,-1,:].detach().float()
        keep=logits[:,ids]
        mass=(torch.logsumexp(keep,dim=1)-torch.logsumexp(logits,dim=1)).exp()
        for rec,z,m in zip(backend.capture,keep.cpu().tolist(),mass.cpu().tolist(),strict=True):
            rec.update(key_logits=z,key_mass=m,keys=ids)
    return backend.model.register_forward_hook(capture,with_kwargs=True)


def worker(gpu):
    start=perf_counter()
    bank.configure_worker()
    guard=bank.generation_guard()
    path=OUT/'plan.json'
    plan=read(path)
    assert plan['protocol_sha']==sha(OUT/'PROTOCOL.md')
    f,old,units,shared=source()
    assert plan['scene_sha']==sha(old) and plan['input_sha']==sha(f)
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    hook=observe(backend)
    out=[]
    for i in plan['assignments'][gpu]:
        selected={r['frame']:r for r in shared[i] if r['frame'] in plan['selected'][i]}
        u,meta,obs,_,_,_,_=scene.parse_inputs(units[int(i)])
        d,v=u['direction'],u['video']
        target=scene.PAIRS[d][1]
        video=meta['videos'][v]
        box=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
        box[:,2:] += box[:,:2]
        root=Path(video['image_root'])
        history=defaultdict(list)
        ext='.jpg' if target=='SportsMOT' else '.png'
        for t,indices in scene.by_frame(obs).items():
            for j in indices:
                track=int(obs[j,1])
                history[track]=[a for a in history[track] if a.frame_id>=t-6][-4:]
                history[track].append(SimpleNamespace(frame_id=t,bbox_xyxy=box[j].tolist()))
            if t not in selected:
                continue
            row=selected[t]
            track=row['action']['track']
            shot=history[track]
            with Image.open(root/f'{t:06d}{ext}') as im:
                rgb=im.convert('RGB')
            wide,_=live._draw_peripheral_frame(rgb,shot[-1],shot,max_side=448,draw_trail=True)
            near=live._draw_foveal_crop(rgb,shot[-1],backend.upstream)
            assert [live.sha256(a.tobytes()).hexdigest() for a in (wide,near)]==row['pixels']
            assert [a.frame_id for a in shot]==row['causal_frames'] and shot[-1].frame_id==t
            panels={'REAL':[wide,near],
                    'GRAY':[Image.new('RGB',im.size,'gray') for im in (wide,near)]}
            seq=[(name,r) for name in panels for r in range(len(ROTATIONS))]
            shift=len(out)%len(seq)
            answers={}
            for panel,r in seq[shift:]+seq[:shift]:
                command=stem(row['prompts']['ORIGINAL'],ROTATIONS[r])
                rec=backend.forward([panels[panel]],[command])[0]
                assert rec['visual_tokens']==row['measured']['ORIGINAL']['visual_tokens']
                probs=np.zeros(3)
                probs[list(ROTATIONS[r])]=softmax(rec['key_logits'])
                answers[f'{panel}_{r}']=dict(probs=probs.tolist(),**rec)
            out.append(dict(direction=d,video=v,frame=t,track=track,q=row['action']['q'],
                            previous=row['previous'],binary=prior.probability(row,'BINARY'),arms=answers))
    hook.remove()
    model=backend.seal_frozen()
    assert model['initial_parameter_sha256']==model['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
    teacher.close()
    assert not guard
    write(OUT/f'worker_{gpu}.json',dict(plan=sha(path),rows=out,teacher=model,
            peak=torch.cuda.max_memory_allocated(),wall=perf_counter()-start,GT_open_attempts=0))


def launch():
    path=OUT/'plan.json'
    p=read(path)
    start=perf_counter()
    used=[g for g,work in p['assignments'].items() if work]
    available,_=bank.admit()
    assert set(used)<=set(available)
    def run(g):
        with (OUT/f'g{g}.log').open('a') as stream:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],stdout=stream,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(used)) as pool:
        list(pool.map(run,used))
    receipts={}
    n=0
    for g in used:
        src=OUT/f'worker_{g}.json'
        w=read(src)
        assert w['plan']==sha(path) and not w['GT_open_attempts']
        n+=len(w['rows'])
        receipts[str(src)]=sha(src)
    assert n==216
    write(OUT/'before_GT.json',dict(plan=sha(path),workers=receipts,rows=n,
        wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',n,'neutral-key controls',flush=True)


def auc(y,z):
    n=len(y)
    p=int(y.sum())
    if not 0<p<n:
        return None
    return float((rankdata(z)[y].sum()-p*(p+1)/2)/(p*(n-p)))


def summarize(rows):
    y=np.array([r['truth'] for r in rows],bool)
    binary=np.array([r['binary'] for r in rows])
    errors=(binary>=.5)!=y
    n=int((abs(binary-.5)>=.3).sum())
    b_auc=auc(errors,-abs(binary-.5))
    values={}
    for i in range(len(ROTATIONS)):
        real=np.asarray([r['arms'][f'REAL_{i}']['probs'] for r in rows])
        gray=np.asarray([r['arms'][f'GRAY_{i}']['probs'] for r in rows])
        actual=real[:,0]>=real[:,1]
        conf=np.argsort(real[:,2],kind='stable')[:n]
        yes=real[:,0]>=.8
        values[str(i)]=dict(real_unknown=float((real.argmax(1)==2).mean()),
            gray_unknown=float((gray.argmax(1)==2).mean()),self_errors_auc=auc(actual!=y,real[:,2]),
            original_errors_auc=auc(errors,real[:,2]),equal_coverage_errors=int((actual[conf]!=y[conf]).sum()),
            yes_tp=int((yes&y).sum()),yes_fp=int((yes&~y).sum()))
    label=np.stack([np.asarray([r['arms'][f'REAL_{i}']['probs'] for r in rows]).argmax(1)
                    for i in range(len(ROTATIONS))])
    return dict(n=len(y),p=int(y.sum()),same_coverage=n,baseline_roc=b_auc,
                baseline_equal_coverage_errors=int((errors&(abs(binary-.5)>=.3)).sum()),
                rotation_agree=float((label==label[0]).all(0).mean()),rotations=values)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    staged=OUT/'before_GT.json'
    seal=read(staged)
    assert not seal['GT_open_attempts'] and seal['plan']==sha(OUT/'plan.json')
    selected=defaultdict(list)
    costs=defaultdict(Counter)
    for f,h in seal['workers'].items():
        assert sha(f)==h
        for r in read(Path(f))['rows']:
            selected[r['direction'],r['video']].append(r)
            for a,z in r['arms'].items():
                costs[a].update(vision=z['visual_tokens'],language=z['language_tokens'],
                                forward=z['batch_forward_seconds'],calls=1)
    outcome=defaultdict(list)
    for (d,v),items in sorted(selected.items()):
        target=scene.PAIRS[d][1]
        md=live.subset_metadata(target,v)
        labels=truth(md,target,v)
        idx={tuple(row):j for j,row in enumerate(md['videos'][v]['observations'])}
        for r in items:
            r['truth']=bool(labels[r['q'],idx[r['frame'],r['track']]])
            outcome[d].append(r)
    assert sum(map(len,outcome.values()))==216
    stats={d:summarize(r) for d,r in sorted(outcome.items())}
    total=summarize([r for rows in outcome.values() for r in rows])
    successful={}
    for i in total['rotations']:
        successful[i]=sum(x['baseline_roc'] is not None and x['rotations'][i]['original_errors_auc'] is not None
            and x['rotations'][i]['original_errors_auc']-x['baseline_roc']>=.03 for x in stats.values())
    passed=all(a['gray_unknown']>=.8 for a in total['rotations'].values()) and max(successful.values())>=4
    print('UNKNOWN CONTROL',total,'gate',passed,flush=True)
    write(OUT/'RESULT.json',dict(all=total,by_direction=stats,successful=successful,passed=passed,costs=costs,
       source=sha(staged),wall=seal['wall'],GT_open_attempts=0))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','plan','worker','launch','evaluate'))
    parser.add_argument('gpu',nargs='?')
    options=parser.parse_args()
    worker(options.gpu) if options.stage=='worker' else globals()[options.stage]()
