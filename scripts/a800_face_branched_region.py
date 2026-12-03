"""Compare shared-scene candidate-specific visual attention against unfenced decoding."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from scripts import a800_face_packed_clock_full as clock
from scripts.a800_face_measurement_tables import table

NAME='face_branched_region_20261204'
MODULE='scripts.a800_face_branched_region'
OUT=Path('/dev/shm')/NAME
PUBLIC=clock.PUBLIC
PROTOCOL=PUBLIC/(NAME+'_PROTOCOL.md')
archive, gaze, read, sha, write = clock.archive, clock.gaze, clock.read, clock.sha, clock.write
packed = clock.packed
MODES=('TWO_SINGLE','LARGE','SMALL','OPEN','SWAP')
COLORS=((39,239,129),(255,175,32))
MARKS=('A','B')


def make_attention(head, crop_lengths, prompt_lengths, arm, device='cpu'):
    areas = np.cumsum([0,head,*crop_lengths,*prompt_lengths])
    ranges = [slice(a,b) for a,b in zip(areas[:-1],areas[1:],strict=True)]
    n=int(areas[-1])
    mask=torch.zeros((n,n),device=device,dtype=torch.bool)
    for region in ranges:
        length=region.stop-region.start
        mask[region,:head]=True
        mask[region,region]=torch.ones((length,length),device=device,dtype=torch.bool).tril()
    for i,question in enumerate(ranges[3:]):
        if arm=='OPEN':
            mask[question,head:areas[3]]=True
        else:
            which=1-i if arm=='SWAP' else i
            mask[question,ranges[1+which]]=True
    return mask


def contract():
    for arm in ('LARGE','SMALL','OPEN','SWAP'):
        mask=make_attention(3,[2,2],[2,2],arm)
        assert mask.shape==(11,11) and not mask.triu(1).any()
        assert not mask[:3,3:].any()
        assert not mask[3:5,5:].any() and not mask[5:7,3:5].any()
        assert not mask[7:9,9:].any() and not mask[9:11,7:9].any()
        assert (mask[7:9,3:5].all().item(),mask[7:9,5:7].all().item()) == (
            arm!='SWAP',arm in ('SWAP','OPEN'))
        assert (mask[9:11,3:5].all().item(),mask[9:11,5:7].all().item()) == (
            arm in ('SWAP','OPEN'),arm!='SWAP')
    print('PASS one-way common scene, crop isolation, isolated text and correct crop swap',flush=True)


def candidate_plan(obs,raw,base,types,paid,key):
    frames=gaze.by_frame(obs)
    paid_now=defaultdict(set)
    for t,q,k,*_ in paid:
        paid_now[t].add((q,k))
    selected=[]
    used=set()
    for i,(t,q,k,*_) in enumerate(paid):
        if i%11:
            continue
        ix=frames[t]
        j,=ix[obs[ix,1]==k]
        others=[r for r in ix if types[r]==types[j] and (q,int(obs[r,1])) not in paid_now[t]
                and (t,q,int(obs[r,1])) not in used]
        if not others:
            continue
        peer=min(others,key=lambda r:(base[q,r]==base[q,j],-raw[q,r],int(obs[r,1])))
        ids=[int(k),int(obs[peer,1])]
        cols=[int(j),int(peer)]
        bit=sha256(f'{key}/{t}/{q}/{k}/layout'.encode()).digest()[0]&1
        if bit:
            ids.reverse()
            cols.reverse()
        selected.append(dict(slot=i,frame=t,query=q,tracks=ids,columns=cols,focal=int(k),
                             prior=base[q,cols].tolist(),margin=raw[q,cols].tolist()))
        used.add((t,q,int(obs[peer,1])))
    return selected


def plan_one(item):
    guard=gaze.generation_guard()
    source,h=item
    p=Path(source)
    assert sha(p)==h
    parent=read(p)
    assert not parent['GT_open_attempts']
    d,v,_,target,md,obs,base,raw=archive.bank(parent['unit'])
    ty=clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    paid=parent['paid']
    key=f'{d}/{v}'
    picks=candidate_plan(obs,raw,base,ty,paid,key)
    mid=int((obs[0,0]+obs[-1,0])//2)
    keep=obs[:,0]<=mid
    prefix=candidate_plan(obs[keep],raw[:,keep],base[:,keep],ty[keep],[row for row in paid if row[0]<=mid],key)
    assert prefix==[r for r in picks if r['frame']<=mid]
    dest=OUT/'plan'/d/(v+'.json')
    write(dest,dict(source=[source,h],key=key,target=target,rows=picks,slots=(len(paid)+10)//11,
                    queries=len(md['episodes']),GT_open_attempts=len(guard)))
    assert not guard
    return str(dest),sha(dest)


def plan():
    guard=gaze.generation_guard()
    contract()
    p=archive.OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts'] and len(z['plans'])==148
    assert all(sha(Path(f))==h for f,h in z['margin_hashes'].items())
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(plan_one,z['plans'].items()))
    counts=defaultdict(Counter)
    for f in units:
        s=read(Path(f))
        counts[s['key'].split('/')[0]].update(eligible=len(s['rows']),slots=s['slots'],units=1)
    assert not guard
    write(OUT/'plan.json',dict(units=units,source=sha(p),protocol=sha(PROTOCOL),counts=counts,GT_open_attempts=0))
    print('PANEL PLAN',dict(counts),flush=True)


def letterbox(im, size):
    im=ImageOps.contain(im,size,Image.Resampling.BICUBIC)
    off=((size[0]-im.width)//2,(size[1]-im.height)//2)
    canvas=Image.new('RGB',size,(32,32,32))
    canvas.paste(im,off)
    return canvas,off,im.size


def scene(image, tracks, tail, size):
    canvas,off,drawn=letterbox(image,size)
    draw=ImageDraw.Draw(canvas)
    def position(x,y):
        return round(off[0]+x*drawn[0]/image.width),round(off[1]+y*drawn[1]/image.height)
    for i,k in enumerate(tracks):
        color=COLORS[i]
        traveled=tail[k]
        x,y,w,h=traveled[-1]
        a,b=position(x,y)
        c,d=position(x+w,y+h)
        trail=[position(x0+w0/2,y0+h0) for x0,y0,w0,h0 in traveled]
        if len(trail)>1:
            draw.line(trail,fill=color,width=1)
        draw.rectangle((a,b,c,d),outline=color,width=2)
        tx,ty=max(0,min(a,size[0]-13)),max(0,b-12)
        draw.rectangle((tx,ty,tx+11,ty+11),fill=(16,16,16),outline=color)
        draw.text((tx+2,ty-1),MARKS[i],fill=color)
    return canvas


def conversation(utterance):
    prefix=('The first image is a wide view with two candidates marked A in green and B in orange. '
            'Short lines indicate only earlier positions of the same candidate. '
            'The second image is a close-up of the specified candidate. ')
    return [f'{prefix}For candidate {letter} only, does this description match the marked object? '
            f'Description: {utterance}. Answer Yes or No.' for letter in MARKS]


def split(ids, config):
    images=[i for i,t in enumerate(ids) if t==config.vision_start_token_id]
    assert len(images)==3
    stop=images[-1]+1
    while ids[stop]==config.image_token_id:
        stop+=1
    assert stop>images[-1]+1
    return ids[:images[1]],ids[images[1]:images[2]],ids[images[2]:stop+1],ids[stop+1:]


def encode_panel(backend, images, prompts):
    proc=backend.processor.image_processor
    # Keep the preset panel dimensions. The stock single-crop path is untouched.
    with patch.object(proc,'size',dict(proc.size,shortest_edge=32**2)):
        return packed.regular.joint.encode_views(backend,images,prompts)


@torch.inference_mode()
def candidate_scores(backend, images, prompts, arm, audit=False):
    """The shared scene and each crop keep their independent conversation positions."""
    model=backend.model
    visual,ids,bind=encode_panel(backend,images,prompts)
    head,left,right,first=split(ids[0],model.config)
    same=split(ids[1],model.config)
    assert (head,left,right)==same[:3]
    tails=[first,same[-1]]
    pieces=[head,left,right,*tails]
    data=bind([token for piece in pieces for token in piece])
    raw=data['input_ids']
    grid=data['image_grid_thw']
    assert len(grid)==3
    own=[]
    for i,crop in enumerate((left,right)):
        text=head+crop+tails[i]
        key=raw.new_tensor(text)[None,:]
        pos,_=model.model.get_rope_index(input_ids=key,image_grid_thw=grid[[0,i+1]])
        own.append(pos)
    h=len(head)
    assert torch.equal(own[0][:,:,:h],own[1][:,:,:h])
    budget=[len(left),len(right)]
    suffix=[len(x) for x in tails]
    data['position_ids']=torch.cat([own[0][:,:,:h],
                *[x[:,:,h:h+n] for x,n in zip(own,budget,strict=True)],
                *[x[:,:,h+n:] for x,n in zip(own,budget,strict=True)]],dim=2)
    mask=make_attention(h,budget,suffix,arm,backend.device)
    data['attention_mask']=torch.zeros_like(mask,dtype=model.dtype).masked_fill(~mask,torch.finfo(model.dtype).min)[None,None]
    indexes=raw.new_tensor([h+sum(budget)+suffix[0]-1,raw.shape[1]-1])
    hidden=model.model(**data,use_cache=False).last_hidden_state[0,indexes]
    p=packed.score_tokens(backend,hidden).cpu().tolist()
    if not audit:
        return p,visual
    r=[]
    for i,crop in enumerate((left,right)):
        vir,check,attach=encode_panel(backend,[images[0],images[i+1]],[prompts[i]])
        assert check[0]==head+crop+tails[i],(len(check[0]),h+len(crop)+len(tails[i]))
        normal=attach(check[0])
        h0=model.model(**normal,use_cache=False).last_hidden_state[:,-1]
        score=packed.score_tokens(backend,h0).item()
        r.append((score,vir))
    return p,visual,r


def images_for(im, tracks, tail, backend):
    fn=backend.upstream['crop_with_margin']
    raw=[fn(im,tail[k][-1],.20,None,8) for k in tracks]
    assert all(x is not None for x in raw)
    solo=[i.resize((320,320)) for i in raw]
    shared={}
    for mode,size,edge in (('LARGE',(256,128),288),('SMALL',(256,96),192)):
        shared[mode]=[scene(im,tracks,tail,size),*[letterbox(c,(edge,edge))[0] for c in raw]]
    return solo,shared


def process(file,h,teacher,guard):
    assert sha(file)==h
    p=read(file)
    d,v=p['key'].split('/')
    target=p['target']
    root=OUT/'answers'/d/v
    seal=root/'sealed.json'
    if seal.exists():
        old=read(seal)
        assert old['plan']==h and sha(root/'rows.json')==old['rows_sha'] and not old['GT_open_attempts']
        return sha(seal)
    f,digest=p['source']
    assert sha(Path(f))==digest and not p['GT_open_attempts']
    z=read(Path(f))
    _,_,_,_,md,obs,_,_=archive.bank(z['unit'])
    active=md['videos'][v]
    sources=Path(active['image_root'])
    box={tuple(o):tuple(map(float,line.split(',')[2:6])) for o,line in zip(obs,active['lines'],strict=True)}
    extension='.jpg' if target=='SportsMOT' else '.png'
    backend=teacher.backend
    prices=defaultdict(Counter)
    result=[]
    parity=[]
    start=perf_counter()

    @lru_cache(maxsize=2)
    def frame(t):
        file=sources/f'{t:06d}{extension}'
        with Image.open(file) as image:
            return image.convert('RGB'),sha(file)

    for i,r in enumerate(p['rows']):
        q=md['episodes'][r['query']]['query_text']
        t=r['frame']
        im,img_sha=frame(t)
        present=r['tracks']
        trails={}
        for k in present:
            earlier=[]
            for t0 in range(t,t-5,-1):
                if (t0,k) not in box:
                    break
                earlier.append(box[t0,k])
            assert earlier
            trails[k]=earlier[::-1]
        before=perf_counter()
        solo,panel=images_for(im,present,trails,backend)
        prep=perf_counter()-before
        prompts=conversation(q)
        coords=[f'{(x+w/2)/im.width:.3f} {(y+h/2)/im.height:.3f}' for x,y,w,h in (box[t,k] for k in present)]
        singles=[teacher.prompts['official_single'].format(coord=co,sentence=q) for co in coords]
        values={}
        order=MODES[i%len(MODES):]+MODES[:i%len(MODES)]
        for a in order:
            torch.cuda.synchronize(backend.device)
            begin=perf_counter()
            if a=='TWO_SINGLE':
                out=backend.forward([[c] for c in solo],singles)
                probs=[x['yes_probability'] for x in out]
                visual=sum(x['visual_tokens'] for x in out)
                picture=images_sha(solo)
            else:
                images=panel['SMALL' if a=='SMALL' else 'LARGE']
                probs,visual=candidate_scores(backend,images,prompts,a)
                picture=images_sha(images)
            torch.cuda.synchronize(backend.device)
            cost=perf_counter()-begin
            prices[a].update(panels=1,boxes=2,visual=visual,seconds=cost,prepare_seconds=prep)
            values[a]=dict(p=probs,visual=visual,images_sha256=picture)
            backend.check_versions()
        assert values['TWO_SINGLE']['visual']==200
        assert values['LARGE']['visual']<=200 and values['SMALL']['visual']<=100
        assert all(values[a]['visual']==values['LARGE']['visual'] and values[a]['images_sha256']==values['LARGE']['images_sha256']
                   for a in ('OPEN','SWAP'))
        if not parity:
            begin=perf_counter()
            out,budget,audit=candidate_scores(backend,panel['LARGE'],prompts,'LARGE',audit=True)
            torch.cuda.synchronize(backend.device)
            assert out==values['LARGE']['p'] and budget==values['LARGE']['visual']
            parity=np.abs(np.asarray(out)-[p for p,_ in audit]).tolist()
            prices['AUDIT'].update(panels=3,boxes=4,visual=budget+sum(n for _,n in audit),seconds=perf_counter()-begin)
        result.append(dict(r,image_sha256=img_sha,arms=values))
    assert not guard
    root.mkdir(parents=True,exist_ok=True)
    payload=root/'rows.json'
    write(payload,result)
    write(seal,dict(plan=h,rows_sha=sha(payload),n=len(result),prices=prices,parity=parity,
                    peak=torch.cuda.max_memory_allocated(backend.device),GT_open_attempts=0,
                    wall=perf_counter()-start,device=os.environ['CUDA_VISIBLE_DEVICES']))
    return sha(seal)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    routing=read(OUT/'admission.json')
    plan=OUT/'plan.json'
    assert routing['plan']==sha(plan)
    pins=read(plan)['units']
    teacher=clock.shared.parent.probe.full.run.raw.IncrementalTeacher(clock.shared.parent.probe.full.run.cold.kd.ROOT,
            [],OUT/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    packed.FP32_HEAD=True
    start=perf_counter()
    sources={}
    for f in routing['jobs'][gpu]:
        path=Path(f)
        h=process(path,pins[f],teacher,guard)
        receipt=OUT/'answers'/path.parent.name/path.stem/'sealed.json'
        sources[str(receipt)]=h
    status=teacher.close()
    assert status['backend_unmodified'] and not status['cache_hits'] and not guard
    write(OUT/f'gpu_{gpu}.json',dict(units=sources,teacher=status,seconds=perf_counter()-start,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    f=OUT/'plan.json'
    z=read(f)
    assert z['protocol']==sha(PROTOCOL) and not z['GT_open_attempts']
    files=[Path(p) for p in z['units']]
    pending=[p for p in files if not (OUT/'answers'/p.parent.name/p.stem/'sealed.json').exists()]
    start=perf_counter()
    if pending:
        inventory=clock.shared.parent.probe.full.run.cold.snapshot()
        candidates=[g for g,row in sorted(inventory.items(),key=lambda x:len(x[1]['jobs']))
                    if 'A800' in row['name'] and int(row['memory.free'])>=20*1024]
        assert candidates
        steps={g:0 for g in candidates}
        jobs={g:[] for g in candidates}
        weights={f:len(read(f)['rows']) for f in pending}
        for p in sorted(pending,key=lambda f:-weights[f]):
            gpu=min(candidates,key=steps.get)
            jobs[gpu].append(str(p))
            steps[gpu]+=weights[p]
        jobs={g:r for g,r in jobs.items() if r}
        write(OUT/'admission.json',dict(jobs=jobs,plan=sha(f),inventory=inventory))
        print('POOL',steps,flush=True)
        def execute(g):
            with (OUT/f'log_{g}.txt').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],check=True,stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(execute,jobs))
    units,cost,parity={},defaultdict(Counter),[]
    for p in files:
        proof=OUT/'answers'/p.parent.name/p.stem/'sealed.json'
        r=read(proof)
        assert r['plan']==z['units'][str(p)] and r['rows_sha']==sha(proof.with_name('rows.json'))
        assert not r['GT_open_attempts']
        for a,x in r['prices'].items():
            cost[a].update(x)
        parity.extend(r['parity'])
        units[str(proof)]=sha(proof)
    assert not guard and len(units)==148 and parity
    error=dict(mean=mean(parity),p99=float(np.quantile(parity,.99)),max=max(parity),answers=len(parity))
    status=error['mean']<=.015 and error['p99']<=.075
    write(OUT/'before_GT.json',dict(units=units,plan=sha(f),cost=cost,error=error,parity=status,wall_seconds=perf_counter()-start,
                                   peak=max(read(Path(p))['peak'] for p in units),GT_open_attempts=0))
    print('PANEL SEALED',len(units),error,'parity',status,flush=True)


def score_unit(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    proof=Path(f)
    r=read(proof)
    assert sha(proof)==h and not r['GT_open_attempts']
    d,v=proof.parent.parent.name,proof.parent.name
    p=OUT/'plan'/d/(v+'.json')
    assert sha(p)==r['plan']
    case=read(p)
    target=case['target']
    if not r['n']:
        return d,v,[]
    data=proof.with_name('rows.json')
    assert r['rows_sha']==sha(data)
    md=gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    cohort=[]
    for row in read(data):
        q=row['query']
        columns=row['columns']
        assert obs[columns].tolist()==[[row['frame'],k] for k in row['tracks']]
        lab=y[q,columns]
        k=sum(row['prior'])
        out=dict(focal=row['tracks'].index(row['focal']),labels=lab.astype(int).tolist(),count=k,metrics={})
        for a,x in row['arms'].items():
            p=np.asarray(x['p'])
            chosen=np.lexsort((row['tracks'],-p))[:k]
            pred=p>=.5
            out['metrics'][a]=dict(brier=float(np.square(p-lab).mean()),tp=int((pred&lab).sum()),
                   fp=int((pred&~lab).sum()),tn=int((~pred&~lab).sum()),fn=int((~pred&lab).sum()),
                   fixed_tp=int(lab[chosen].sum()),mixed_win=float((p[lab]>p[~lab]).item()+.5*(p[lab]==p[~lab]).item()) if lab.sum()==1 else 0.,
                   empty_fp=int(not lab.any() and pred.any()),yes_new=int(pred[1-out['focal']]),
                   true_new=int(pred[1-out['focal']] and lab[1-out['focal']]))
        cohort.append(out)
    return d,v,cohort


def evaluate():
    start=perf_counter()
    p=OUT/'before_GT.json'
    receipt=read(p)
    assert not receipt['GT_open_attempts'] and receipt['plan']==sha(OUT/'plan.json')
    with ProcessPoolExecutor(12) as pool:
        runs=list(pool.map(score_unit,receipt['units'].items()))
    groups,base=defaultdict(lambda:defaultdict(Counter)),defaultdict(Counter)
    clusters=defaultdict(lambda:defaultdict(Counter))
    for d,v,rows in runs:
        key=archive.recording(v) if d in ('C3','C4') else v
        coef=clusters[d][key]
        for a in rows:
            y=sum(a['labels'])
            base[d].update(n=1,mixed=int(y==1),empty=int(y==0),double=int(y==2),fixed=a['count'])
            coef.update(n=1)
            for mode,metrics in a['metrics'].items():
                groups[d][mode].update(metrics)
                coef[mode]+=metrics['brier']-a['metrics']['TWO_SINGLE']['brier']
    scores={}
    for d,counter in sorted(base.items()):
        scores[d]={}
        for mode,m in groups[d].items():
            scores[d][mode]=dict(m,brier=m['brier']/counter['n'],mixed_accuracy=m['mixed_win']/max(counter['mixed'],1),
                                 fixed_hit=m['fixed_tp']/max(counter['fixed'],1))
    ranges={}
    for d,video in clusters.items():
        if d in ('C2','C5'):
            continue
        chosen=list(video.values())
        ix=np.random.RandomState(0).randint(len(chosen),size=(2000,len(chosen)))
        den=np.asarray([z['n'] for z in chosen])[ix].sum(1)
        ranges[d]={a:np.quantile(np.asarray([z[a] for z in chosen])[ix].sum(1)/den,[.025,.975]).tolist() for a in MODES}
    effects={}
    for a in ('LARGE','SMALL'):
        effects[a]=dict(
            brier_delta=mean(r[a]['brier']-r['TWO_SINGLE']['brier'] for r in scores.values()),
            kitti={d:dict(brier=scores[d][a]['brier']-scores[d]['TWO_SINGLE']['brier'],
                         ranking=scores[d][a]['mixed_accuracy']-scores[d]['TWO_SINGLE']['mixed_accuracy'])
                   for d in ('C2','C5')})
    swap=mean(r['SWAP']['brier']-r['LARGE']['brier'] for r in scores.values())
    qualifications={a:receipt['parity'] and swap>=.01 and x['brier_delta']<=.005
                    and all(v['brier']<=.015 and v['ranking']>=0 for v in x['kitti'].values()) for a,x in effects.items()}
    result=dict(counts=base,metrics=scores,effects=effects,swap_penalty=swap,
                qualifies=qualifications,Brier_CI=ranges,cost=receipt['cost'],calibration=receipt['error'],
                GT_open_attempts=0,data_seal=sha(p),future_frames=0,seconds=perf_counter()-start,
                wall=receipt['wall_seconds'],peak=receipt['peak'],plan=read(OUT/'plan.json')['counts'])
    write(PUBLIC/(NAME+'.json'),result)
    rows=[[d,a,base[d]['n'],base[d]['mixed'],m['brier'],m['mixed_accuracy'],m['fixed_tp'],
           m['tp'],m['fp'],m['fn'],m['empty_fp']] for d,x in scores.items() for a,m in x.items()]
    details=[[a,m['panels'],m['visual'],m['seconds']] for a,m in receipt['cost'].items()]
    text=['# 多候选共享全景的独立中央凹问答',
          f'{sum(z["n"] for z in base.values()):,} 个实拍双候选名单，加入了之前没有在该帧付费询问的对象。'
          f'结果的完整预算、物理位置与答复已封存。晋级判定 {qualifications}。',
          table(['方向','方法','名单','恰一个正确','Brier','恰一目标排第一','固定人数命中','TP','FP','FN','空组选人'],rows),
          table(['方法','实际面板计算','视觉 token','累计墙钟秒'],details),
          f'打包相对同输入的独立重算，概率差均值 {receipt["error"]["mean"]:.5f}，p99 {receipt["error"]["p99"]:.5f}。'
          f'交换 crop 读取权后，相对 LARGE 的六方向 Brier 差为 {swap:+.5f}。'
          '实际筛选和像素渲染未访问目标 GT。仅在完整概率封存后统计匹配。独立前向预处理的墙钟和官方 RMOT 全视频延迟分开。',
          f'[预登记]({PROTOCOL.name}) · [完整指标和费用]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print('PANEL RESULTS',effects,'swap',swap,'admit',qualifications,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','launch','worker','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
