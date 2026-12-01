"""Ask the frozen teacher about candidate counts, then physically inspect a boundary identity."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from flex_uda.active.count_comparison import condition, contract, controls, decide, prior, survival, threshold
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_entailment import ROOT as PARENT, task, mask_from_seal, subset_metadata
from scripts.a800_face_group_glance import FONT
from scripts.a800_face_point_glance import (PAIRS, REPO, PUBLIC, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher,
    configure_worker, generation_guard, inputs, admit, atomic_json, file_sha, read)

ROOT = PARENT.parent / 'face_count_threshold_20261201'
DOMAINS = ('KITTI-V2', 'SportsMOT', 'Dance')
KINDS = ('LOCAL', 'DIFFUSE')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def panel(image, boxes, ids, backend):
    # Number each physical identity once, in the same order in both parts of the canvas.
    marked = image.copy()
    pen = ImageDraw.Draw(marked)
    order = np.argsort(ids)
    for label, j in enumerate(order, 1):
        x, y, width, height = boxes[j]
        pen.rectangle((x, y, x+width, y+height), outline='cyan', width=max(2,image.width//400))
        pen.text((x, y), str(label), font=FONT, fill='white', stroke_width=2, stroke_fill='black')
    cols = min(6, len(ids))
    out = Image.new('RGB', (672, 280+124*((len(ids)+cols-1)//cols)), '#252525')
    top = ImageOps.contain(marked, (672,280))
    out.paste(top, ((672-top.width)//2, (280-top.height)//2))
    pen = ImageDraw.Draw(out)
    for i,j in enumerate(order):
        crop = backend.upstream['crop_with_margin'](image, boxes[j], .2, None, 8)
        thumb = ImageOps.contain(crop, (672//cols-4,100))
        x,y = i%cols*(672//cols),280+i//cols*124
        out.paste(thumb,(x+(672//cols-thumb.width)//2,y+22+(100-thumb.height)//2))
        pen.text((x+2,y), str(i+1),font=FONT, fill='white')
    return out


def inspect_plan(domain, video, frames, bank, full):
    md = subset_metadata(domain,video)
    row = {tuple(obs):i for i,obs in enumerate(md['videos'][video]['observations'])}
    qi = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    tasks = {}
    provenance = {}
    for d,(model,t) in PAIRS.items():
        if t != domain:
            continue
        root = PARENT/d/video
        assert file_sha(root/'sealed.json') == full[str(root)]
        folder = Path(task(root,'STRICT')['folder'])
        held = mask_from_seal(folder, md)
        provenance[d] = dict(source=str(folder), unit=file_sha(root/'sealed.json'))
        for f in frames:
            ids = np.array(f['track_ids'])
            qlist = sorted(f['queries'], key=lambda q:digest(video+'/'+q['query']))[:6]
            positions = [row[f['t'],int(identity)] for identity in ids]
            for q in qlist:
                base = held[qi[q['query']],positions]
                raw = bank[q['id']]
                assert raw['track_ids'] == f['track_ids']
                order = np.lexsort((ids,-np.array(raw['margins'][model],float),~base))
                tasks[d,q['id']] = (order, int(base.sum()), q)
    return tasks, provenance


def acquire_frame(f, bank, tasks, teacher, trust):
    started = time.perf_counter()
    path = Path(f['image'])
    assert file_sha(path) == f['image_sha']
    with Image.open(path) as src:
        im = src.convert('RGB')
    ids = np.asarray(f['track_ids'])
    boxes = bank[f['queries'][0]['id']]['boxes']
    xyxy=np.array(boxes,float)
    xyxy[:,2:]+=xyxy[:,:2]
    np.testing.assert_allclose(xyxy/[im.width,im.height,im.width,im.height],f['boxes'],atol=1e-8,rtol=1e-8)
    grid = panel(im,boxes,ids,teacher.backend)
    imgs={-1:grid}
    requests={}
    decisions=[]
    keys={q['id'] for q in f['queries']}
    for (direction,key),(order,k,q) in tasks.items():
        if key not in keys:
            continue
        assert bank[key]['boxes']==boxes
        for kind in KINDS:
            mass=prior(len(ids),k,kind)
            h=threshold(mass)
            i,j=controls(mass,h,ids[order])
            ask=[]
            for comparison in (f'at least {h}', f'fewer than {h}'):
                prompt=(f'The top shows one current scene. Each numbered candidate appears once more as a close-up below. '
                        f'Count a candidate once. For location words use its position in the original scene. '
                        f'Description: "{q["text"]}". Is the number of matching numbered candidates {comparison}? Answer Yes or No.')
                ask.append((-1,prompt))
            for ix in order[[i,j]]:
                x,y,width,height=boxes[ix]
                if ix not in imgs:
                    imgs[ix]=teacher.backend.upstream['crop_with_margin'](im,boxes[ix],.2,None,8).resize((320,320))
                coord=f'{(x+width/2)/im.width:.3f} {(y+height/2)/im.height:.3f}'
                ask.append((int(ix),teacher.prompts['official_single'].format(coord=coord,sentence=q['text'])))
            links=[requests.setdefault(s,len(requests)) for s in ask]
            decisions.append(dict(direction=direction,key=key,kind=kind,order=order.tolist(),k=k,h=h,
                                  i=i,j=j,links=links))
    answers=[];cost=Counter()
    pixels={int(j):hashlib.sha256(img.tobytes()).hexdigest() for j,img in imgs.items()}
    # Group like-shaped views so the large panel is not padded into the single-person batches.
    seq=sorted(requests,key=lambda x:(x[0]!=-1,requests[x]))
    by_index={}
    for group in ([x for x in seq if x[0]==-1],[x for x in seq if x[0]!=-1]):
        for off in range(0,len(group),4):
            pack=group[off:off+4]
            out=teacher.backend.forward([[imgs[j]] for j,_ in pack],[s for _,s in pack])
            cost['forward_seconds']+=out[0]['batch_forward_seconds']
            for (idx,msg),rec in zip(pack,out,strict=True):
                by_index[requests[idx,msg]]=dict(view=idx,prompt=msg,prompt_sha=digest(msg),pixels=pixels[idx],
                    p=rec['yes_probability'],yes=rec['yes_logit'],no=rec['no_logit'],tokens=rec['visual_tokens'])
                cost['tokens']+=rec['visual_tokens'];cost['calls']+=1
    answers=[by_index[i] for i in range(len(requests))]
    updates=defaultdict(list)
    for d in decisions:
        mass=prior(len(ids),d['k'],d['kind']);s=survival(mass);h=d['h'];i,j=d['i'],d['j']
        p,negative,crop,other=(answers[a]['p'] for a in d['links'])
        alternatives=dict(GE=p,LT=1-negative,DUAL=(p+1-negative)/2)
        base=np.arange(len(ids))<d['k']
        masks={'PARENT':base.copy()}
        control=base.copy();control[[i,j]]=[crop>.5,other>.5];masks['TWO_CROPS']=control
        weights={}
        for arm,y in alternatives.items():
            tail=survival(condition(mass,h,y))
            ts=trust[d['direction'],d['kind'],arm]
            weights[arm]=ts.weight
            one=decide(tail,base);masks[arm+'_COUNT']=one.copy()
            one[i]=crop>.5;masks[arm+'_FIXED']=one
            adapted=decide(s+ts.weight*(tail-s),base);adapted[i]=crop>.5
            masks[arm+'_RSI']=adapted
            updates[d['direction'],d['kind'],arm].append((s[i],tail[i],crop))
        d['weights']=weights;d['masks']={k:np.flatnonzero(v).tolist() for k,v in masks.items()}
    for key,rows in updates.items():
        a,b,y=np.asarray(rows).T;trust[key].update(a,b,y)
    cost['wall_seconds']=time.perf_counter()-started
    return dict(target=f['target'],video=f['video'],t=f['t'],frame=f['frame'],image=f['image_sha'],
                ids=ids.tolist(),decisions=decisions,answers=answers,cost=cost)


def worker(domain):
    configure_worker()
    guard=generation_guard(); fs,bank=inputs(); full=read(PARENT/'full_seal.json')['units']
    groups=defaultdict(list)
    for f in fs:
        if f['target']==domain and len(f['track_ids'])>=2:
            groups[f['video']].append(f)
    teacher=PeripheralFovealTeacher(REPO,[],ROOT/(domain+'.sqlite'),pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    hashes={}
    for v,frames in sorted(groups.items()):
        dest=ROOT/'units'/domain/(v+'.json');dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            frames=sorted(frames,key=lambda f:f['t'])[:4]
            tasks,src=inspect_plan(domain,v,frames,bank,full)
            trust=defaultdict(Trust)
            rows=[acquire_frame(f,bank,tasks,teacher,trust) for f in frames]
            assert not guard
            atomic_json(dest,dict(video=v,frames=rows,source=src,gt=len(guard),weight=teacher.backend.weight_sha))
        hashes[str(dest)]=file_sha(dest)
        print(domain,v,flush=True)
    frozen=teacher.backend.seal_frozen();teacher.close();assert not guard
    atomic_json(ROOT/(domain+'_done.json'),dict(units=hashes,weight=frozen,gt=len(guard),
                peak=torch.cuda.max_memory_allocated()))


def main():
    proof=contract()
    ROOT.mkdir(parents=True,exist_ok=True)
    cards,snapshot=admit()
    if not cards:raise RuntimeError('No GPU passes the shared experiment admission')
    cards=cards[:3]
    atomic_json(ROOT/'admission.json',dict(cards=cards,snapshot=snapshot,cap=.16,contract=proof))
    def lane(i):
        for domain in DOMAINS[i::len(cards)]:
            if (ROOT/(domain+'_done.json')).exists():continue
            with (ROOT/(domain+'.log')).open('w') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_count_threshold',domain],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as ex:list(ex.map(lane,range(len(cards))))
    units={};peaks={}
    for domain in DOMAINS:
        s=read(ROOT/(domain+'_done.json'));assert not s['gt']
        units.update(s['units']);peaks[domain]=s['peak']
    assert len(units)==24 and all(file_sha(Path(k))==v for k,v in units.items())
    atomic_json(ROOT/'forecast_seal.json',dict(files=units,gt=0,weight=EXPECTED_WEIGHT_SHA,peaks=peaks))


if __name__=='__main__':
    if len(sys.argv)==1:main()
    elif sys.argv[1]=='contract':print(contract())
    else:worker(sys.argv[1])
