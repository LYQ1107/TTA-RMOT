"""Calibrate frozen Qwen attention on procedural shapes, then score unmarked real scenes."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageDraw,ImageOps

from flex_uda.active.frozen_spatial_attention import PhraseAttention,region_weights
from scripts.a800_face_transfer_dense_probe import ROOT as DENSE
from scripts.a800_face_group_glance_scope import (PUBLIC,REPO,configure_worker,generation_guard,atomic_json,
    read,file_sha,PeripheralFovealTeacher,EXPECTED_WEIGHT_SHA)
from scripts.a800_face_pair_decision import LIVE,cases,subset_metadata
import json

OUT=LIVE.parent/'face_token_attention_20261201'
PALETTE={'red':(210,48,43),'blue':(53,107,215),'green':(41,161,66),'yellow':(226,191,34)}
SHAPES=('circle','square','triangle','diamond')


def synthetic(seed,n):
    rng=np.random.RandomState(seed);results=[]
    for _ in range(n):
        im=Image.new('RGB',(384,384),(106,106,106));draw=ImageDraw.Draw(im)
        colors=rng.permutation(list(PALETTE));shapes=rng.permutation(SHAPES);boxes=[]
        for j,(color,shape) in enumerate(zip(colors,shapes)):
            x=96+(j%2)*192+rng.randint(-22,23);y=96+(j//2)*192+rng.randint(-22,23);r=47
            rect=(x-r,y-r,x+r,y+r);boxes.append((np.array(rect)/384).tolist())
            if shape=='circle':draw.ellipse(rect,fill=PALETTE[color])
            elif shape=='square':draw.rectangle(rect,fill=PALETTE[color])
            elif shape=='triangle':draw.polygon([(x,y-r),(x+r,y+r),(x-r,y+r)],fill=PALETTE[color])
            else:draw.polygon([(x,y-r),(x+r,y),(x,y+r),(x-r,y)],fill=PALETTE[color])
        for j in range(4):
            results.append((im,'the '+colors[j]+' '+shapes[j],boxes,j))
    return results


def contract():
    boxes=[[0,0,1,1],[0,0,.5,.5],[.25,0,.75,1]]
    w=region_weights(boxes,2,2)
    np.testing.assert_allclose(w,[[.25]*4,[1,0,0,0],[.25]*4])
    assert len(synthetic(17,32))==128


def prep():
    guard=generation_guard();OUT.mkdir(exist_ok=True,parents=True)
    f=DENSE/'schedule.jsonl';assert file_sha(f)==read(DENSE/'schedule_sha.json')['sha']
    raw=[json.loads(l) for l in f.read_text().splitlines()]
    by=defaultdict(list)
    for q in raw:by[q['target'],q['video']].append(q)
    registry={(c['target'],c['evaluated_video']):c for c in cases()}
    frames=[]
    for (target,v),qs in sorted(by.items()):
        c=registry[target,v];bank=subset_metadata(target,v)['videos'][v]
        rf=Path(c['temporal_queries']);assert file_sha(rf)==c['temporal_queries_sha256']
        texts={r['query_id']:r['query_text'] for r in read(rf)['queries']}
        obs=np.asarray(bank['observations'])
        mot=np.asarray([s.split(',')[:6] for s in bank['lines']],float)
        for fnum in sorted({r['frame'] for r in qs}):
            rows=[r for r in qs if r['frame']==fnum]
            ix=np.flatnonzero(mot[:,0]==fnum)
            tracklist=rows[0]['track_ids']
            assert all(r['track_ids']==tracklist for r in rows)
            match={int(obs[j,1]):j for j in ix};assert set(match)==set(tracklist)
            ii=[match[t] for t in tracklist]
            t,=set(int(obs[j,0]) for j in ii)
            img=Path(bank['image_root'])/(f'{t:06d}.jpg' if target=='SportsMOT' else f'{t:06d}.png')
            with Image.open(img) as handle:W,H=handle.size
            boxes=mot[ii,2:6].copy();boxes[:,2:]+=boxes[:,:2];boxes/=np.array([W,H,W,H])
            region_weights(boxes,12,12)
            frames.append(dict(target=target,video=v,frame=fnum,t=t,track_ids=tracklist,boxes=boxes.tolist(),image=str(img),image_sha=file_sha(img),
                queries=[dict(id=r['list_id'],query=r['query'],text=texts[r['query']]) for r in rows]))
    assert len(frames)==198 and sum(len(r['queries']) for r in frames)==3706 and not guard
    atomic_json(OUT/'inputs.json',frames)
    atomic_json(OUT/'input_seal.json',dict(inputs=file_sha(OUT/'inputs.json'),schedule=file_sha(f),GT_open_attempts=len(guard)))


def responses(teacher,reader,batch):
    ims,phrases,boxes=zip(*[x[:3] for x in batch])
    prompts=['In this image, can you see '+s+'? Answer Yes or No.' for s in phrases]
    if reader is not None:reader.start(phrases,boxes)
    ans=teacher.backend.forward([[im] for im in ims],prompts)
    assert all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in ans)
    return ans,reader.finish() if reader is not None else None


def calibration():
    configure_worker();guard=generation_guard()
    teacher=PeripheralFovealTeacher(REPO,[],OUT/'synth.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    train=synthetic(17,32);test=synthetic(23,16)
    plain,_=responses(teacher,None,train[:4])
    reader=PhraseAttention(teacher.backend)
    repeat,_=responses(teacher,reader,train[:4])
    for a,b in zip(plain,repeat):
        assert a['yes_logit']==b['yes_logit'] and a['no_logit']==b['no_logit']
    stages={};groups={};clock=time.perf_counter()
    for name,rows in [('fit',train),('confirmation',test)]:
        matrices=[];timing=0.
        for j in range(0,len(rows),4):
            ans,mat=responses(teacher,reader,rows[j:j+4]);matrices+=mat;timing+=ans[0]['batch_forward_seconds']
        dense=np.stack(matrices);y=np.array([r[3] for r in rows])
        nf,nhead,nbox=dense.shape
        other=np.arange(nbox)[None,:]!=y[:,None]
        true=dense[np.arange(nf),:,y][:,:,None]
        scores=(((true>dense)+.5*(true==dense))*other[:,None,:]).sum((0,2))/(nf*3)
        if name=='fit':
            n=max(1,nhead//16)
            groups={'selected':np.argsort(-scores,kind='stable')[:n].tolist(),'all':list(range(nhead)),
                    'random':np.random.RandomState(0).choice(nhead,n,replace=False).tolist()}
        result={}
        for k,chosen in groups.items():
            boxes=dense[:,chosen,:].mean(1);pos=boxes[np.arange(nf),y][:,None]
            result[k]=dict(R1=float((boxes.argmax(1)==y).mean()),AUC=float((((pos>boxes)+.5*(pos==boxes))*other).sum()/(nf*3)))
        np.save(OUT/(name+'_synthetic.npy'),dense)
        stages[name]=dict(metrics=result,forward=timing,raw_sha=file_sha(OUT/(name+'_synthetic.npy')),per_head_AUC=scores.tolist(),n=nf)
    reader.close();teacher.close()
    assert not guard
    atomic_json(OUT/'calibration.json',dict(groups=groups,stages=stages,calls=200,parity_calls=8,wall=time.perf_counter()-clock,
        GT_open_attempts=len(guard),weight=EXPECTED_WEIGHT_SHA))
    print(stages['confirmation']['metrics'],flush=True)


def worker(shard,n):
    configure_worker();guard=generation_guard()
    c=read(OUT/'calibration.json');f=OUT/'inputs.json';assert file_sha(f)==read(OUT/'input_seal.json')['inputs']
    frames=read(f);todo=[[] for _ in range(n)];loads=np.zeros(n)
    for j in sorted(range(len(frames)),key=lambda j:-len(frames[j]['queries'])):
        i=loads.argmin();todo[i].append(j);loads[i]+=len(frames[j]['queries'])+1
    t=PeripheralFovealTeacher(REPO,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    assert t.backend.weight_sha==c['weight']==EXPECTED_WEIGHT_SHA
    capture=PhraseAttention(t.backend);start=time.time();d=OUT/'frames';d.mkdir(exist_ok=True)
    for j in todo[shard]:
        path=d/f'{j}.json'
        if path.exists():continue
        f=frames[j];img=Path(f['image']);assert file_sha(img)==f['image_sha']
        with Image.open(img) as handle:im=ImageOps.contain(handle.convert('RGB'),(672,672))
        queries=['a visible object']+[r['text'] for r in f['queries']]
        entries=[];forward=0
        for i in range(0,len(queries),4):
            group=queries[i:i+4]
            partial=OUT/'batches'/str(j)/f'{i}.json'
            if not partial.exists():
                probs,maps=responses(t,capture,[(im,s,f['boxes']) for s in group])
                rows=[dict(text=q,prob=r['yes_probability'],yes=r['yes_logit'],no=r['no_logit'],tokens=r['visual_tokens'],
                      scores={k:m[h].mean(0).tolist() for k,h in c['groups'].items()}) for q,r,m in zip(group,probs,maps,strict=True)]
                partial.parent.mkdir(exist_ok=True,parents=True)
                atomic_json(partial,dict(rows=rows,seconds=probs[0]['batch_forward_seconds'],image=f['image_sha'],weight=c['weight']))
            receipt=read(partial)
            assert receipt['image']==f['image_sha'] and receipt['weight']==c['weight'] and [r['text'] for r in receipt['rows']]==group
            entries.extend(receipt['rows']);forward+=receipt['seconds']
        assert not guard
        atomic_json(path,dict(rows=entries,forward=forward,frame=j,image_sha=f['image_sha'],weight=c['weight'],GT_open_attempts=0))
    capture.close();t.close()
    atomic_json(OUT/f'worker_{shard}.json',dict(start=start,end=time.time(),assigned=len(todo[shard])))


def seal():
    frames=read(OUT/'inputs.json');all_files={};calls=0;secs=0.;tokens=0
    for i,f in enumerate(frames):
        file=OUT/'frames'/f'{i}.json';r=read(file)
        assert r['frame']==i and r['image_sha']==f['image_sha'] and not r['GT_open_attempts'] and r['weight']==EXPECTED_WEIGHT_SHA
        assert [x['text'] for x in r['rows']]==['a visible object']+[q['text'] for q in f['queries']]
        calls+=len(r['rows']);secs+=r['forward'];tokens+=sum(x['tokens'] for x in r['rows'])
        all_files[str(file)]=file_sha(file)
    assert calls==3904
    for name in ['inputs.json','input_seal.json','calibration.json','fit_synthetic.npy','confirmation_synthetic.npy']:
        all_files[str(OUT/name)]=file_sha(OUT/name)
    atomic_json(OUT/'before_GT.json',dict(files=all_files,real_calls=calls,synthetic_calls=200,real_tokens=tokens,real_forward=secs,GT_open_attempts=0))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['contract','prep','calibration','worker','seal']);a.add_argument('--shard',type=int);a.add_argument('--workers',type=int,default=4);opt=a.parse_args()
    if opt.phase=='worker':worker(opt.shard,opt.workers)
    else:globals()[opt.phase]()

