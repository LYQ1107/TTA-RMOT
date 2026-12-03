"""Add candidate-addressed peripheral suffixes while preserving the paid focal observation."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.stats import rankdata
import torch

from scripts import a800_face_packed_clock_full as clock
from scripts.a800_face_latest_count_identity import visible_age
from scripts.a800_face_measurement_tables import table

NAME='face_retinal_peer_20261204'
MODULE='scripts.a800_face_retinal_peer'
OUT=Path('/dev/shm')/NAME
PUBLIC=clock.PUBLIC
PROTOCOL=PUBLIC/(NAME+'_PROTOCOL.md')
gaze, archive, read, write, sha=clock.gaze,clock.archive,clock.read,clock.write,clock.sha
packed=clock.packed
joint=packed.regular.joint


def proposals(obs,raw,base,book,texts,names,target,types):
    frames=gaze.by_frame(obs)
    age=visible_age(obs)
    ttl=max(1,archive.FPS[target]//2)
    originals=defaultdict(set)
    for t,q,k,*_ in book:
        originals[t].add((q,k))
    selected=[]
    seen={}
    for t,q,k,*_ in book:
        ix=frames[t]
        focal,=ix[obs[ix,1]==k]
        same=ix[types[ix]==types[focal]]
        rank=(rankdata(raw[q,same],method='average')-.5)/len(same)
        options=defaultdict(list)
        for j,u in enumerate(same):
            track=int(obs[u,1])
            if (q,track) in originals[t] or seen.get((q,track),-ttl-1)>=max(t-ttl+1,t-int(age[u])):
                continue
            observed=bool(base[q,u])
            leverage=1.-rank[j] if observed else rank[j]
            options[observed].append((track,float(leverage)))
        missing,active=[sorted(options[a],key=lambda z:(-z[1],z[0])) for a in (False,True)]
        alternates=(missing[:1]+active[:1]+sorted(missing[1:]+active[1:],key=lambda x:(-x[1],x[0])))[:2]
        extra=[]
        added={track for track,_ in missing}
        for track,confidence in alternates:
            extra.append([track,'ADD' if track in added else 'REMOVE',confidence])
            seen[q,track]=t
        seen[q,k]=t
        selected.append(extra)
    return selected


def restricted_bbox(raw,viewport):
    x,y,w,h=raw
    a,b,c,d=viewport
    x0,x1=max(a,x),min(c,x+w)
    y0,y1=max(b,y),min(d,y+h)
    if w<=0 or h<=0 or x1<=x0 or y1<=y0:
        return None
    area=(x1-x0)*(y1-y0)/(w*h)
    if area<.7:
        return None
    return ((x0-a)/(c-a),(y0-b)/(d-b),(x1-a)/(c-a),(y1-b)/(d-b))


def visual_region(grid, fraction):
    height,width=grid
    x0,y0,x1,y1=fraction
    y,x=np.indices((height,width))
    touch=(x<width*x1)&(x+1>width*x0)&(y<height*y1)&(y+1>height*y0)
    return np.flatnonzero(touch.ravel())


def legal_mask(root_lengths,peer_lengths,visible,device='cpu'):
    tail=np.cumsum([root_lengths,*peer_lengths])
    extent=int(tail[-1])
    mask=torch.zeros((extent,extent),device=device,dtype=torch.bool)
    mask[:root_lengths,:root_lengths]=torch.ones((root_lengths,root_lengths),device=device,dtype=torch.bool).tril()
    for i,ix in enumerate(visible):
        a,b=map(int,tail[i:i+2])
        mask[a:b,ix]=True
        mask[a:b,a:b]=torch.ones((b-a,b-a),device=device,dtype=torch.bool).tril()
    return mask


def contract():
    packed.contract()
    clock.shared.contract()
    sample=np.array([[t,k] for t in (1,2,12) for k in (1,2,3)])
    raw=np.tile([.3,.8,.1],3)[None,:]
    base=np.tile([True,False,True],3)[None,:]
    book=[(t,0,1,'FRAME_BOX',.75) for t in (1,2,12)]
    result=proposals(sample,raw,base,book,['cars'],['q'],'KITTI-V2',np.ones(9,int))
    assert [x[:2] for x in result[0]]==[[2,'ADD'],[3,'REMOVE']] and result[1]==[] and result[2]==result[0]
    region=restricted_bbox((12.,10.,4.,8.),(10.,6.,30.,26.))
    np.testing.assert_allclose(region,(.1,.2,.3,.6))
    assert restricted_bbox((6.,10.,8.,8.),(10.,6.,30.,26.)) is None
    assert visual_region((4,5),(.2,.25,.4,.5)).tolist()==[6]
    mask=legal_mask(6,[3,2],[[0,1,4],[0,2,4]])
    assert not mask.triu(1).any()
    assert mask[8].nonzero().flatten().tolist()==[0,1,4,6,7,8]
    assert mask[10].nonzero().flatten().tolist()==[0,2,4,9,10]
    print('PASS unmodified focal attention, pair-to-ROI registration and isolated peer suffixes',flush=True)


def peer_prompt(text,roi):
    x0,y0,x1,y1=roi
    return ('In this image, judge only the object at normalized coordinates '
            f'x={(x0+x1)/2:.3f}, y={(y0+y1)/2:.3f} in box '
            f'[{x0:.3f}, {y0:.3f}, {x1:.3f}, {y1:.3f}]. '
            'A red outline, if visible elsewhere, may indicate a different object. '
            f'Does the object at the specified position match this description: {text}? Answer Yes or No.')


@torch.inference_mode()
def infer(backend,images,prompt,extras,arm='ROI'):
    visual,ids,bind=joint.encode_views(backend,images,[prompt])
    anchor=ids[0]
    model=backend.model
    prepared=bind(anchor)
    grid=prepared['image_grid_thw']
    m=backend.processor.image_processor.merge_size
    h,w=int(grid[0,1])//m,int(grid[0,2])//m
    anchors=[i for i,x in enumerate(anchor) if x==model.config.image_token_id][:h*w]
    assert len(anchors)==h*w and anchors==list(range(anchors[0],anchors[-1]+1))
    end=anchors[-1]+2
    source=anchor[:end]
    first=[i for i in range(end) if i not in anchors]
    tails,blocked,rois,kept=[],[],[],[]
    tok=backend.processor.tokenizer
    proc=backend.processor
    for key,desc,roi in extras:
        visible=visual_region((h,w),roi)
        if len(visible)<2:
            continue
        t=joint.ref.chat(proc,[images[0]],peer_prompt(desc,roi))
        pair=t.split(proc.image_token)
        assert len(pair)==2
        p=tok.encode((proc.image_token*(h*w)).join(pair),add_special_tokens=False)
        assert p[:end]==source
        tails.append(p[end:])
        if arm=='OPEN':
            area=np.arange(h*w)
        elif arm=='SHAM':
            yy,xx=np.indices((h,w))
            x=(roi[0]+roi[2])*.5*w
            y=(roi[1]+roi[3])*.5*h
            dist=((xx+.5-x)**2+(yy+.5-y)**2).ravel()
            area=np.argsort(-dist,kind='stable')[:len(visible)]
        else:
            area=visible
        visible_ix=np.asarray(anchors)[area]
        blocked.append([*first,*visible_ix.tolist()])
        rois.append(dict(key=key,tokens=area.tolist(),roi=roi,grid=[h,w]))
        kept.append(key)
    sizes=[len(r) for r in tails]
    x=anchor+[k for tail in tails for k in tail]
    data=bind(x)
    n=len(anchor)
    pos,_=model.model.get_rope_index(input_ids=prepared['input_ids'],image_grid_thw=grid)
    peer_start,_=model.model.get_rope_index(input_ids=prepared['input_ids'][:,:end],image_grid_thw=grid[:1])
    base_position=int(peer_start.max())+1
    following=[torch.arange(base_position,base_position+len(row),device=backend.device).expand(3,1,-1) for row in tails]
    data['position_ids']=torch.cat((pos,*following),dim=2)
    mask=legal_mask(n,sizes,blocked,backend.device)
    data['attention_mask']=torch.zeros_like(mask,dtype=model.dtype).masked_fill(~mask,torch.finfo(model.dtype).min)[None,None]
    ending=prepared['input_ids'].new_tensor(n-1+np.cumsum([0,*sizes]))
    hidden=model.model(**data,use_cache=False).last_hidden_state[0,ending]
    return packed.score_tokens(backend,hidden).cpu().tolist(),visual,rois,kept


def acquire(file, proof, teacher, guard):
    start=perf_counter()
    p=read(file)
    assert sha(file)==proof and not p['GT_open_attempts']
    d,v=p['key'].split('/')
    root=OUT/'evidence'/d/v
    receipt=root/'sealed.json'
    if receipt.exists():
        r=read(receipt)
        assert r['plan']==proof and r['scores']==sha(root/'scores.json') and not r['GT_open_attempts']
        return
    src,digest=p['src']
    book,book_sha=p['book']
    assert sha(Path(src))==digest and sha(Path(book))==book_sha
    z=read(Path(src))
    _,_,_,target,meta,obs,_,_=archive.bank(z['unit'])
    tab=meta['videos'][v]
    boxes=np.asarray([x.split(',')[2:6] for x in tab['lines']],float)
    index={tuple(x):j for j,x in enumerate(obs)}
    original=read(Path(book))
    history=[]
    spec=dict(target=target,video_id=v,image_root=tab['image_root'],observations=history,image_offset=0,
         extension='.jpg' if target=='SportsMOT' else '.png',delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([spec])
    backend=teacher.backend
    answers,audit,errors=[],[],[]
    cost=Counter()
    old=0
    for i,(r,extra) in enumerate(zip(original,p['selected'],strict=True)):
        begin=perf_counter()
        f,q,k,view,reference=z['paid'][i]
        end=np.searchsorted(obs[:,0],f,side='right')
        if end!=old:
            history.extend(dict(frame_id=int(t),track_id=int(u),bbox_xywh=b.tolist())
                       for (t,u),b in zip(obs[old:end],boxes[old:end],strict=True))
            teacher.set_videos([spec])
            old=end
        key,images,prompt,info=clock.prepare_for(teacher,meta,v,target,f,k,view,q)
        assert key==r['key'] and info['clip']['causal_frames']==r['causal_frames']
        selected=[]
        context='PERIPHERAL' if len(images)==2 else 'CROP'
        if extra:
            width,height=teacher.views.frame((target,v),f)[0].size
            if len(images)==2:
                viewport=(0,0,width,height)
            else:
                viewport=backend.upstream['xywh_to_xyxy_with_margin'](
                      boxes[index[f,k]],(width,height),.20,None,8)
            phrase=meta['episodes'][q]['query_text']
            for tr,role,rank in extra:
                roi=restricted_bbox(boxes[index[f,tr]],viewport)
                if roi is None:
                    cost['out_of_view']+=1
                else:
                    selected.append((tr,phrase,roi))
        ready=perf_counter()
        if selected:
            probs,visual,regions,kept=infer(backend,images,prompt,selected)
        else:
            probs,visual=packed.score(backend,'SINGLE',images,[prompt])
            regions,kept=[],[]
        finish=perf_counter()
        errors.append(abs(probs[0]-reference))
        if kept and not audit:
            open_probs,tokens,_,_=infer(backend,images,prompt,selected,'OPEN')
            wrong,swap_tokens,_,_=infer(backend,images,prompt,selected,'SHAM')
            ref,ref_tokens=packed.score(backend,'SINGLE',images,[prompt])
            assert visual==tokens==swap_tokens==ref_tokens
            audit.append(dict(slot=i,frame=f,query=q,tracks=kept,roi=probs,open=open_probs,wrong=wrong,
                              anchor_exact_error=abs(probs[0]-ref[0]),pixels=info['input']['visual']))
            cost.update(audit_forwards=3,audit_queries=2*len(probs)+1,audit_visual_tokens=3*visual,
                        audit_seconds=perf_counter()-finish)
        roles={u:(role,rank) for u,role,rank in extra}
        for tr,prob,region in zip(kept,probs[1:],regions,strict=True):
            answers.append(dict(t=f,q=-1,track=tr,slot=i,context=context,roi=region,roles=[roles[tr]],
                                probabilities=[[q,info['input']['visual'],prob]]))
        cost.update(calls=1,tokens=visual,packed=int(bool(kept)),new_queries=len(kept),prepare_seconds=ready-begin,
                    score_seconds=finish-ready,too_few_patches=len(selected)-len(kept))
        if kept:
            cost.update(**{context:len(kept)})
    backend.check_versions()
    assert not guard and cost['calls']==p['calls'] and cost['tokens']==p['tokens'],(d,v,cost,p['tokens'])
    root.mkdir(parents=True,exist_ok=True)
    scores=root/'scores.json'
    write(scores,answers)
    write(receipt,dict(plan=proof,scores=sha(scores),errors=errors,cost=cost,audit=audit,
                       seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
                       device=os.environ['CUDA_VISIBLE_DEVICES'],
                       GT_open_attempts=0))
    print('PEERS SEALED',d,v,cost['new_queries'],flush=True)


def audit_one(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    p=Path(f)
    z=read(p)
    assert sha(p)==h and not z['GT_open_attempts']
    d,v=p.parent.parent.name,p.parent.name
    target=gaze.PAIRS[d][1]
    if not z['audit']:
        return d,Counter()
    md=gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    ix={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    count=Counter()
    for row in z['audit']:
        n=len(row['tracks'])
        lab=y[row['query'],[ix[row['frame'],t] for t in row['tracks']]]
        count.update(n=n,pos=int(lab.sum()))
        for k in ('open','roi','wrong'):
            pred=np.array(row[k][1:])
            count.update({k:float(np.square(pred-lab).sum())})
    return d,count


def summarize():
    measures=read(OUT/'evidence_seal.json')
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(audit_one,measures['units'].items()))
    summary=defaultdict(Counter)
    for d,m in rows:
        summary[d].update(m)
    summary=dict(summary)
    write(PUBLIC/(NAME+'_AUDIT.json'),dict(audit=summary,source=sha(OUT/'evidence_seal.json')))
    p=PUBLIC/(NAME+'.md')
    with p.open('a') as f:
        f.write('\n## 可见位置与区域屏蔽对照\n\n'+table(
            ['方向','周边新答复','单裁剪内新答复','候选不在视野','patch 太少','对照候选','ROI Brier','全景 Brier','错区域 Brier'],
            [[d,c.get('PERIPHERAL',0),c.get('CROP',0),c.get('out_of_view',0),c.get('too_few_patches',0),
              summary[d]['n'],*[summary[d][a]/summary[d]['n'] if summary[d]['n'] else None for a in ('roi','open','wrong')]]
             for d,c in sorted(measures['cost'].items())])+'\n')
        f.write('\n新增支路只读取实际原视觉输入；不在画面时放弃。原付费焦点完全沿用封存答复，'
                '只读出未付费同帧候选的独立评分。审计只测具备两个合格 patch 的真实组合。\n')


def install():
    clock.NAME,clock.MODULE,clock.OUT,clock.PROTOCOL=NAME,MODULE,OUT,PROTOCOL
    clock.shortlist,clock.acquire,clock.contract=proposals,acquire,contract


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','launch','worker','predict','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    install()
    if args.stage=='worker':
        clock.worker(args.gpu)
    else:
        getattr(clock,args.stage)()
        if args.stage=='evaluate':
            summarize()
