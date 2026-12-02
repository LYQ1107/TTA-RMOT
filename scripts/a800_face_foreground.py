"""Test causal foreground chroma on the same hard first-verification addresses."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import partial
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit

from scripts import a800_face_answer_polarity as shared
from scripts.a800_face_scene_route_parity import load

scene, bank, live = shared.scene, shared.bank, shared.live
NAME = 'face_foreground_20261202'
OUT = scene.OUT.parent / NAME
VIEWS = ('ORIGINAL','STATIC','TEMPORAL','SHAM')
ARMS = (*VIEWS,'ADAPTIVE')
N = 80
CONTRASTS = (('STATIC','ORIGINAL'),('TEMPORAL','ORIGINAL'),('TEMPORAL','STATIC'),
             ('TEMPORAL','SHAM'),('ADAPTIVE','TEMPORAL'),('ADAPTIVE','ORIGINAL'),('TEMPORAL','PARENT'))


def prepare(rgb, ob, upstream):
    patch=live._draw_foveal_crop(rgb,ob,upstream)
    grid=cv2.resize(np.asarray(patch),(N,N),interpolation=cv2.INTER_AREA)
    x1,y1,x2,y2=ob.bbox_xyxy
    limits=upstream['xywh_to_xyxy_with_margin']((x1,y1,x2-x1,y2-y1),rgb.size,.20,None,8)
    a,b,c,d=limits
    r=(np.array((x1-a,y1-b,x2-a,y2-b))*N/np.array((c-a,d-b,c-a,d-b))).round().astype(int)
    return patch, grid, np.clip(r,0,N)


def selection(box):
    x1,y1,x2,y2=box
    inside=np.zeros((N,N),bool)
    inside[y1:y2,x1:x2]=True
    return inside


def segment(rgb, box, prior=None, supports=None):
    x1,y1,x2,y2=box
    inside=selection(box)
    if x2-x1<5 or y2-y1<5 or inside.all():
        return inside
    labels=np.where(inside,cv2.GC_PR_FGD,cv2.GC_BGD).astype(np.uint8)
    w,h=x2-x1,y2-y1
    if prior is not None:
        labels[inside & supports & ~prior]=cv2.GC_PR_BGD
    a,b=x1+round(.39*w),x1+round(.61*w)
    c,d=y1+round(.32*h),y1+round(.65*h)
    labels[c:max(c+1,d),a:max(a+1,b)]=cv2.GC_FGD
    cv2.setRNGSeed(0)
    cv2.grabCut(rgb,labels,None,np.zeros((1,65)),np.zeros((1,65)),2,cv2.GC_INIT_WITH_MASK)
    return (labels==cv2.GC_FGD) | (labels==cv2.GC_PR_FGD)


def propagate(now, nb, previous, pb, prev_fg):
    """Warp the earlier mask by box alignment, then by bidirectional dense flow."""
    x,y,w,h=np.array((nb[0],nb[1],nb[2]-nb[0],nb[3]-nb[1]),float)
    i,j,a,b=np.array((pb[0],pb[1],pb[2]-pb[0],pb[3]-pb[1]),float)
    if min(w,h,a,b)<5:
        return np.zeros((N,N),bool),np.zeros((N,N),bool)
    mat=np.array([[w/a,0,x-i*w/a],[0,h/b,y-j*h/b]])
    gray0=cv2.cvtColor(previous,cv2.COLOR_RGB2GRAY)
    gray0=cv2.warpAffine(gray0,mat,(N,N),borderMode=cv2.BORDER_REPLICATE)
    prior=cv2.warpAffine(prev_fg.astype(np.uint8),mat,(N,N),flags=cv2.INTER_NEAREST)
    gray1=cv2.cvtColor(now,cv2.COLOR_RGB2GRAY)
    params=(.5,2,11,3,5,1.2,0)
    flow=cv2.calcOpticalFlowFarneback(gray1,gray0,None,*params)
    backwards=cv2.calcOpticalFlowFarneback(gray0,gray1,None,*params)
    yy,xx=np.indices((N,N),dtype=np.float32)
    px,py=xx+flow[:,:,0],yy+flow[:,:,1]

    def sample(array, flags=cv2.INTER_LINEAR):
        return cv2.remap(array,px,py,flags,borderMode=cv2.BORDER_REPLICATE)

    drift=np.linalg.norm(flow+sample(backwards),axis=-1)
    error=np.abs(gray1.astype(float)-sample(gray0))
    valid=(drift<=1.5)&(error<=35)&(px>=0)&(px<N-1)&(py>=0)&(py<N-1)
    return sample(prior,cv2.INTER_NEAREST).astype(bool),valid & selection(nb)


def render(patch, keep):
    pixels=np.asarray(patch).copy()
    old=pixels.astype(np.float32)
    y=np.dot(old,np.array([.299,.587,.114],np.float32))[:,:,None]
    subdued=np.rint(.20*old+.80*y).astype(np.uint8)
    remove=~np.repeat(np.repeat(keep,4,axis=0),4,axis=1)
    pixels[remove]=subdued[remove]
    return Image.fromarray(pixels)


def shifted(keep, box):
    x1,y1,x2,y2=box
    shifted=keep.copy()
    shifted[y1:y2,x1:x2]=np.roll(keep[y1:y2,x1:x2],(x2-x1)//2,axis=1)
    return shifted


def quality(inside, mask):
    return float(mask.sum()/max(1,inside.sum()))


def replay(rows, mode):
    selected=[]
    hits,seen=1.,2.
    for r in rows:
        skill=hits/seen
        if mode=='ADAPTIVE':
            view='TEMPORAL' if r['geometry']['usable'] and r['geometry']['reliable']>=.60 and skill>=.50 else 'STATIC'
        else:
            view=mode
        p=float(expit(r['answers'][view]))
        selected.append(dict(frame=r['frame'],action=r['action'],role='FIRST',edit=p>=.8,answer=p,
                             observation=view,prior_reliability=skill))
        if r['geometry']['usable']:
            seen+=1
            hits+=r['geometry']['reliable']>=.60
    return selected


def audited_readout(rows, mode):
    out=replay(rows,mode)
    reduced=[dict(r,answers={z['observation']:r['answers'][z['observation']]})
             for r,z in zip(rows,out,strict=True)]
    assert replay(reduced,mode)==out
    return out


def contract():
    cv2.setNumThreads(1)
    y,x=np.indices((N,N))
    rgb=np.stack(((x*4)%255,(y*5)%255,((x+y)*7)%255),axis=-1).astype(np.uint8)
    box=np.array([10,12,68,72])
    lo=segment(rgb,box)
    assert np.all(~lo | selection(box)) and 0<lo.sum()<N*N
    roi=Image.fromarray(np.repeat(np.repeat(rgb,4,axis=0),4,axis=1))
    control=shifted(lo,box)
    assert control.sum()==lo.sum()
    image=np.asarray(render(roi,lo))
    keep=np.repeat(np.repeat(lo,4,axis=0),4,axis=1)
    assert np.array_equal(image[keep],np.asarray(roi)[keep])
    ref,support=propagate(rgb,box,rgb,box,lo)
    assert (ref&lo).sum()>.96*lo.sum() and support.sum()>.95*selection(box).sum()
    r=dict(frame=1,action={'q':0,'track':7},geometry=dict(usable=True,reliable=.75),answers=dict(STATIC=-1,TEMPORAL=2))
    z=audited_readout([r],'ADAPTIVE')
    assert z[0]['edit'] and z[0]['observation']=='TEMPORAL'
    assert replay([r,dict(r,frame=2)],'ADAPTIVE')[:1]==z
    print('PASS unchanged foreground, equal-area control, causal registration and single-reply choice')


def worker(slot):
    import torch

    bank.configure_worker()
    cv2.setNumThreads(1)
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    conf=bank.read(p)
    source=scene.OUT/'plan.json'
    seal=scene.OUT/'replies_before_GT.json'
    assert live.sha(source)==conf['input_sha'] and live.sha(seal)==conf['reply_sha']
    units=bank.read(source)['units']
    archive=load(seal,'rows')
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    output={}
    for idx in conf['groups'][slot]:
        old,meta,obs,_,texts,_,_=scene.parse_inputs(units[idx])
        target=scene.PAIRS[old['direction']][1]
        v=old['video']
        box=np.asarray([z.split(',')[2:6] for z in meta['videos'][v]['lines']],float)
        box[:,2:]+=box[:,:2]
        root=Path(meta['videos'][v]['image_root'])
        ext='.jpg' if target=='SportsMOT' else '.png'
        history=defaultdict(list)
        byf={r['frame']:r for r in archive[str(idx)]}
        rows=[]
        for f,ix in scene.by_frame(obs).items():
            for j in ix:
                tr=int(obs[j,1])
                history[tr]=[x for x in history[tr] if x.frame_id>=f-6][-4:]
                history[tr].append(SimpleNamespace(frame_id=f,bbox_xyxy=box[j].tolist()))
            if f not in byf:
                continue
            before=byf[f]
            offer=before['offers']['FULL']
            q,tr=offer['q'],offer['track']
            shot=history[tr]
            name=root/f'{f:06d}{ext}'
            raw=before['answers']['FULL']
            assert live.sha(name)==before['image']
            with Image.open(name) as im:
                rgb=im.convert('RGB')
            a0,has_trail=live._draw_peripheral_frame(rgb,shot[-1],shot,max_side=448,draw_trail=True)
            start_mask=perf_counter()
            a1,grid,coords=prepare(rgb,shot[-1],b.upstream)
            assert [live.sha256(x.tobytes()).hexdigest() for x in (a0,a1)]==raw['render']
            frames=[o.frame_id for o in shot]
            assert max(frames)<=f and frames==raw['causal_frames']
            inside=selection(coords)
            static=segment(grid,coords)
            temp=static
            reliable,prior_frame=0.,None
            if len(shot)>1 and min(coords[2:]-coords[:2])>=5:
                prior_frame=int(shot[-2].frame_id)
                assert prior_frame<f
                with Image.open(root/f'{prior_frame:06d}{ext}') as im:
                    _,prev,prev_box=prepare(im.convert('RGB'),shot[-2],b.upstream)
                prior,valid=propagate(grid,coords,prev,prev_box,segment(prev,prev_box))
                reliable=quality(inside,valid)
                if valid.any():
                    temp=segment(grid,coords,prior,valid)
            sham=shifted(temp,coords)
            assert np.all(~temp|inside) and np.all(~sham|inside) and sham.sum()==temp.sum()
            image=(a1,render(a1,static),render(a1,temp),render(a1,sham))
            change=dict(usable=prior_frame is not None,reliable=reliable,static=quality(inside,static),
                        temporal=quality(inside,temp),prior=prior_frame,changed=int((temp!=static).sum()),
                        sham_moved=int((temp!=sham).sum()),removed=int(N*N-temp.sum()),
                        cpu_seconds=perf_counter()-start_mask)
            prompt=shared.prompts(texts[q],has_trail)[0]
            reply=b.forward([[a0,x] for x in image],[prompt]*len(image))
            assert all((u['visual_tokens'],u['input_tokens'])==(raw['visual_tokens'],raw['input_tokens']) for u in reply)
            rows.append(dict(frame=f,action=offer,previous=raw['yes_probability_fp32'],pixels=raw['render'],
                        crops=[live.sha256(x.tobytes()).hexdigest() for x in image],causal_frames=frames,
                        geometry=change,prompt=prompt,measured=dict(zip(VIEWS,reply,strict=True)),
                        answers={k:float(z['yes_logit']-z['no_logit']) for k,z in zip(VIEWS,reply,strict=True)}))
        assert len(rows)==len(byf)
        output[str(idx)]=rows
    end=b.seal_frozen()
    assert end['initial_parameter_sha256']==end['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
    teacher.close()
    assert not guard
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(plan=live.sha(p),rows=output,teacher=end,
                     gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=torch.cuda.max_memory_allocated(),
                     wall=perf_counter()-start,GT_open_attempts=0))


def diagnose(rows, actions):
    pre=np.asarray([x['previous'] for x in rows])
    now=np.asarray([x['answer'] for x in actions['ORIGINAL']])
    shapes=[x['geometry'] for x in rows]
    return dict(slots=len(rows),repeated_threshold_flips=int(((pre>=.8)!=(now>=.8)).sum()),
           max_original_delta=float(np.max(np.abs(pre-now),initial=0.)),
           with_prior=sum(x['usable'] for x in shapes),reliable=sum(x['reliable']>=.60 for x in shapes),
           changed=sum(x['changed']>0 for x in shapes),sham_moved=sum(x['sham_moved']>0 for x in shapes),
           pixels_changed=sum(x['changed'] for x in shapes),pixels_moved=sum(x['sham_moved'] for x in shapes),
           chroma_removed=sum(x['removed'] for x in shapes),mask_cpu_seconds=sum(x['cpu_seconds'] for x in shapes),
           adaptive_temporal=sum(x['observation']=='TEMPORAL' for x in actions['ADAPTIVE']))


def gate(effects, data):
    z=effects['TEMPORAL-ORIGINAL']
    return (z['point']>=.3 and z['ci'][0]>0 and effects['TEMPORAL-STATIC']['ci'][0]>0
            and effects['TEMPORAL-SHAM']['ci'][0]>0
            and sum(x['effects']['TEMPORAL-ORIGINAL']['point']>0 for x in data.values())>=4)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plan','worker','acquire','generate','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    phases=dict(contract=contract,plan=partial(shared.plan,OUT),
                worker=partial(worker,args.slot),acquire=partial(shared.acquire,OUT,'scripts.a800_face_foreground',VIEWS),
                generate=partial(shared.generate,OUT,ARMS,partial(shared.generate_unit,out=OUT,arms=ARMS,readout=audited_readout)),
                evaluate=partial(shared.evaluate,OUT,ARMS,CONTRASTS,partial(shared.assess,diagnosis=diagnose),gate))
    phases[args.phase]()
