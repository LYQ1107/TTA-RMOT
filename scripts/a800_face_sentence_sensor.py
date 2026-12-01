"""Read expression-token likelihood along the original frozen YesTrack forward."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from scripts.a800_face_word_sensor import (ROOT as WORD,REPO,PUBLIC,EXPECTED_WEIGHT_SHA,PeripheralFovealTeacher,
                                          generation_guard,configure_worker,admit,atomic_json,file_sha,read,inputs)

ROOT=WORD.parent/'face_sentence_likelihood_20261201'


def schedule(frames):
    videos=defaultdict(list)
    for i,f in enumerate(frames):
        videos[f['target'],f['video']].append((f['frame'],i))
    return sorted(i for seq in videos.values() for _,i in sorted(seq)[:3])


def span(tokenizer,prompt,sentence,actual):
    start=prompt.rindex(sentence)
    stop=start+len(sentence)
    enc=tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True)
    tokens=enc['input_ids']
    hits=[j for j in range(len(actual)-len(tokens)+1) if actual[j:j+len(tokens)]==tokens]
    if len(hits)!=1:
        # The chat boundary can merge the first prompt token with a separator.
        hits=[j-1 for j in range(len(actual)-len(tokens)+2) if actual[j:j+len(tokens)-1]==tokens[1:]]
    assert len(hits)==1,(prompt,hits)
    places=[i for i,(a,b) in enumerate(enc['offset_mapping']) if a<stop and b>start]
    offsets=[enc['offset_mapping'][i] for i in places]
    assert offsets[0][0]<=start and offsets[-1][1]>=stop and places
    pos=[hits[0]+i for i in places]
    assert min(pos)>0 and [actual[j] for j in pos]==[tokens[i] for i in places]
    return pos


def acquire(b,images,prompts,sentences,parity):
    plain=b.forward([[im] for im in images],prompts) if parity else None
    records={}
    def hidden(_mod,_args,out):
        records['hidden']=out.last_hidden_state
    def logits(_mod,_args,out):
        records['logits']=out.logits
    h=b.model.model.register_forward_hook(hidden)
    l=b.model.register_forward_hook(logits)
    try:
        current=b.forward([[im] for im in images],prompts)
    finally:
        h.remove()
        l.remove()
    clock=time.perf_counter()
    actual=b.last_inputs['input_ids'].cpu().tolist()
    locations=[span(b.processor.tokenizer,p,s,seq) for p,s,seq in zip(prompts,sentences,actual,strict=True)]
    rows=[i for i,z in enumerate(locations) for _ in z]
    pos=[j for z in locations for j in z]
    wanted=torch.tensor([actual[i][j] for i,j in zip(rows,pos)],device=b.device)
    prev=torch.tensor(pos,device=b.device)-1
    batch=torch.tensor(rows,device=b.device)
    full=records['logits']
    from_full=full.shape[1]==len(actual[0])
    vals=[]
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            sl=slice(i,i+32)
            before=(full[batch[sl],prev[sl]] if from_full else b.model.lm_head(records['hidden'][batch[sl],prev[sl]]))
            fp=before.float()
            vals.extend((fp.gather(1,wanted[sl,None]).flatten()-torch.logsumexp(fp,dim=1)).cpu().tolist())
    assert np.isfinite(vals).all() and max(vals)<=1e-4
    answers=[]
    at=0
    for i,(r,z) in enumerate(zip(current,locations,strict=True)):
        if plain:
            assert (r['yes_logit'],r['no_logit'])==(plain[i]['yes_logit'],plain[i]['no_logit'])
        answers.append(dict(yes=r['yes_logit'],no=r['no_logit'],soft=r['yes_probability'],visual=r['visual_tokens'],
                      ids=[actual[i][j] for j in z],logps=vals[at:at+len(z)]))
        at+=len(z)
    elapsed=time.perf_counter()-clock
    return answers,dict(forward=current[0]['batch_forward_seconds'],extraction=elapsed,
                logits_already_computed=from_full,parity_samples=len(images) if parity else 0,
                parity_seconds=plain[0]['batch_forward_seconds'] if parity else 0)


def one(i,f,bank,t,parity):
    frame=ROOT/'frames'/str(i)
    frame.mkdir(exist_ok=True,parents=True)
    if (frame/'seal.json').exists():
        s=read(frame/'seal.json')
        assert s['sha']==file_sha(frame/'tokens.json') and s['image']==f['image_sha']
        return
    b=t.backend
    path=Path(f['image'])
    assert file_sha(path)==f['image_sha']
    with Image.open(path) as raw:
        image=raw.convert('RGB')
    prior=Image.new('RGB',(320,320),(127,127,127))
    boxes=bank[f['queries'][0]['id']]['boxes']
    crops=[b.upstream['crop_with_margin'](image,box,.2,None,8).resize((320,320)) for box in boxes]
    hashes=[sha256(c.tobytes()).hexdigest() for c in crops]
    pairs=[]
    for j,(x,y,w,h) in enumerate(boxes):
        coord=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}'
        for r in f['queries']:
            p=t.prompts['official_single'].format(coord=coord,sentence=r['text'])
            pairs.append((j,r,p))
    counts=Counter()
    results=[]
    for ix in range(0,len(pairs),4):
        group=pairs[ix:ix+4]
        imgs=[crops[j] for j,r,p in group]
        prompts=[p for j,r,p in group]
        sentences=[r['text'] for j,r,p in group]
        both={}
        for kind,images in [('real',imgs),('gray',[prior]*len(imgs))]:
            response,cost=acquire(b,images,prompts,sentences,parity and ix==0)
            both[kind]=response
            counts.update({kind+'_'+k:v for k,v in cost.items()})
            counts[kind+'_tokens']+=sum(x['visual'] for x in response)
            counts[kind+'_calls']+=len(images)
        for (j,r,p),a,g in zip(group,both['real'],both['gray'],strict=True):
            assert a['ids']==g['ids'] and a['visual']==g['visual']
            results.append(dict(key=r['id'],q=r['query'],index=j,track=f['track_ids'][j],real=a,gray=g,
                                prompt_sha=sha256(p.encode()).hexdigest(),text=r['text']))
    atomic_json(frame/'tokens.json',results)
    atomic_json(frame/'seal.json',dict(sha=file_sha(frame/'tokens.json'),image=f['image_sha'],weight=b.weight_sha,
               crop_shas=hashes,cost=dict(counts),target=f['target'],video=f['video'],frame=f['frame'],gt=0))


def worker(file,card):
    configure_worker()
    guard=generation_guard()
    frames,bank=inputs()
    p=read(file)
    teacher=PeripheralFovealTeacher(REPO,[],ROOT/('worker'+card+'.sqlite'),pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    for i in p['shards'][card]:
        one(i,frames[i],bank,teacher,i in p['checks'])
    frozen=teacher.backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(ROOT/'logs'/(file.stem+'_'+card+'_receipt.json'),dict(frozen=frozen,gt=len(guard)))


def launch(scope):
    frames,_=inputs()
    all_=schedule(frames)
    checks=[next(i for i in all_ if frames[i]['target']==t) for t in sorted({f['target'] for f in frames})]
    ids=checks if scope=='smoke' else all_
    cards,snap=admit()
    assert cards
    logs=ROOT/'logs'
    logs.mkdir(exist_ok=True,parents=True)
    shards={g:[] for g in cards}
    load=Counter()
    for i in sorted(ids,key=lambda i:-len(frames[i]['queries'])*len(frames[i]['boxes'])):
        if not (ROOT/'frames'/str(i)/'seal.json').exists():
            g=min(cards,key=lambda g:load[g])
            shards[g].append(i)
            load[g]+=len(frames[i]['queries'])*len(frames[i]['boxes'])
    plan=logs/(scope+'.json')
    atomic_json(plan,dict(shards=shards,snapshot=snap,checks=checks,cap=.16))
    def run(g):
        with (logs/(scope+'_'+g+'.log')).open('a') as out:
            subprocess.run([sys.executable,'-m','scripts.a800_face_sentence_sensor','worker',str(plan),g],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=out,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run,[g for g in cards if shards[g]]))
    seals={}
    for i in ids:
        d=ROOT/'frames'/str(i)
        s=read(d/'seal.json')
        assert file_sha(d/'tokens.json')==s['sha'] and s['weight']==EXPECTED_WEIGHT_SHA and s['gt']==0
        seals[i]=file_sha(d/'seal.json')
    atomic_json(ROOT/(scope+'_seal.json'),dict(units=seals))


if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(Path(sys.argv[2]),sys.argv[3])
    else:
        launch(sys.argv[1])
