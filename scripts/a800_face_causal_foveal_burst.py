"""Compare causal RGB burst reconstruction and integer-aligned denoising."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
from functools import lru_cache
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from flex_uda.active.attribute_fixation import query_rules
from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_registered_motion_readout as reference
from scripts.a800_face_kitti_epipolar_motion import flow
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_raw_reuse import IncrementalTeacher

NAME = 'face_causal_foveal_burst_20261204'
OUT = Path('/dev/shm')/NAME
PROTOCOL = reference.PUBLIC/f'{NAME}_PROTOCOL.md'
ARMS = ('BASE', 'INTEGER', 'SUBPIX')
STEP = {'KITTI-V2': 1, 'Dance': 2, 'SportsMOT': 3}
read, write, sha = reference.read, reference.write, reference.sha


def query_groups(target, queries):
    groups = defaultdict(list)
    for q, attributes in zip(queries, query_rules([q['query_text'] for q in queries]), strict=True):
        text = q['query_text']
        if target == 'KITTI-V2':
            category, _ = intent(text)
            if attributes and category:
                groups['vehicle_appearance' if category == 1 else 'pedestrian_appearance'].append((q, category))
        elif target == 'Dance':
            groups['clothing'].append((q, None))
        elif reference.family(target, text):
            groups['role'].append((q, None))
        elif attributes:
            groups['clothing'].append((q, None))
    return groups


def census(video, target, queries, frames, boxes, types, selected, cut=None):
    groups = query_groups(target, queries)
    qids = {q['query_id']: j for j, q in enumerate(queries)}
    bounds = np.rint(np.linspace(min(frames), max(frames)+1, 7)).astype(int)
    rows = []
    for lower, upper in zip(bounds[:-1], bounds[1:], strict=True):
        for t in range(int(lower), int(upper)):
            if cut is not None and t > cut:
                return rows
            now, start = frames.get(t, {}), t - 3*STEP[target]
            live = sorted(tid for tid, i in now.items() if
                          np.all(boxes[i,2:]-boxes[i,:2] >= [12,18]) and
                          all(tid in frames.get(u,{}) for u in range(start,t+1)))
            if len(live) < 2:
                continue
            for tag, opts in sorted(groups.items()):
                options = []
                for q, category in opts:
                    ids = [k for k in live if category is None or types[now[k]] == category]
                    if len(ids) < 2:
                        continue
                    picked = selected[qids[q['query_id']], [now[k] for k in ids]]
                    options.append((not (picked.any() and not picked.all()),
                                    reference.digest(video,t,q['query_id']), q, ids))
                if options:
                    _, _, q, tracks = min(options, key=lambda item: item[:2])
                    rows.append(dict(current=t, history=[t-j*STEP[target] for j in (3,2,1)],
                                     query=q, tag=tag, tracks=tracks))
            break
    return rows


def register(prior, current, audit=None):
    def reject(reason):
        if audit is not None:
            audit[reason]+=1
        return None
    h,w = current.shape[:2]
    base = cv2.resize(prior,(w,h),interpolation=cv2.INTER_LINEAR)
    old, now = [cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in (base,current)]
    mask = np.zeros((h,w),dtype=np.uint8)
    x,y=max(2,w//10),max(2,h//10)
    mask[y:h-y,x:w-x]=255
    points = cv2.goodFeaturesToTrack(old, 70, .01, 2., mask=mask)
    if points is None or len(points)<6:
        return reject('features')
    points=points[:,0]
    dest, keep = flow(old,now,points)
    if keep.sum()<6:
        return reject('bidirectional_flow')
    mat, inlier = cv2.estimateAffinePartial2D(points[keep],dest[keep],method=cv2.RANSAC,
                                              ransacReprojThreshold=1.5)
    if mat is None or inlier.sum()<6 or inlier.mean()<.65:
        return reject('similarity_inliers')
    scale=np.hypot(*mat[0,:2])
    if not .85 <= scale <= 1.18:
        return reject('similarity_scale')
    hh,ww=prior.shape[:2]
    fy,fx=np.indices((hh,ww),dtype=np.float32)
    old_xy=np.stack(((fx+.5)*w/ww-.5,(fy+.5)*h/hh-.5),axis=-1)
    mapped=(old_xy@mat[:,:2].T+mat[:,2]).astype(np.float32)
    mx,my=mapped.transpose(2,0,1)
    match=cv2.remap(current,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    delta=np.abs(match.astype(np.int16)-prior).max(axis=2)
    inside=(mx>=1)&(mx<w-2)&(my>=1)&(my<h-2)
    if not inside.any() or np.median(delta[inside])>18:
        return reject('rgb_residual')
    keep=inside&(delta<=28)
    if audit is not None:
        audit['accepted']+=1
    return mapped[keep],prior[keep],int(inlier.sum())


def coordinates(xy, subpixel):
    physical = xy if subpixel else np.floor(xy+.5)
    return 2*physical+.5


def accumulate(xy, rgb, size):
    lower=np.floor(xy).astype(int)
    phase=xy-lower
    count=int(np.prod(size))
    mass=np.zeros(count,dtype=np.float32)
    sums=np.zeros((count,3),dtype=np.float32)
    for dx,dy in ((0,0),(0,1),(1,0),(1,1)):
        ux,uy=lower[:,0]+dx,lower[:,1]+dy
        index=uy*size[1]+ux
        weight=(phase[:,0] if dx else 1-phase[:,0])*(phase[:,1] if dy else 1-phase[:,1])
        mass+=np.bincount(index,weights=weight,minlength=count).astype(np.float32)
        for chan in range(3):
            sums[:,chan]+=np.bincount(index,weights=weight*rgb[:,chan],minlength=count).astype(np.float32)
    return mass.reshape(size),sums.reshape(*size,3)


def fuse(current, histories, box, subpixel):
    h,w=current.shape[:2]
    size=2*h,2*w
    xy=np.concatenate([coordinates(r[0],subpixel) for r in histories])
    rgb=np.concatenate([r[1] for r in histories])
    mass,sums=accumulate(xy,rgb,size)
    kernel=(5,5)
    confidence=cv2.GaussianBlur(mass,kernel,.70)
    smooth=cv2.GaussianBlur(sums,kernel,.70)/np.maximum(confidence[...,None],1e-8)
    current=cv2.resize(current.astype(np.float32),size[::-1],interpolation=cv2.INTER_CUBIC)
    x0,y0,x1,y1=box
    mx,my=np.meshgrid(np.arange(size[1])*.5-.25,np.arange(size[0])*.5-.25)
    interior=(mx>x0+1)&(mx<x1-1)&(my>y0+1)&(my<y1-1)
    alpha=.60*confidence/(.30+confidence)*interior
    fused=(1-alpha[...,None])*current+alpha[...,None]*smooth
    return Image.fromarray(np.clip(np.rint(fused),0,255).astype(np.uint8)), int((mass>0).sum())


def crop(full,box,upstream):
    x,y,xx,yy=box
    rect=(x,y,xx-x,yy-y)
    l,t,r,b=upstream['xywh_to_xyxy_with_margin'](rect,full.size,.20,None,8)
    values=np.asarray(upstream['crop_with_margin'](full,rect,.20,None,8))
    assert values.shape==(b-t,r-l,3)
    return values,(x-l,y-t,xx-l,yy-t)


def contract():
    assert np.array_equal(coordinates(np.asarray([[1.1,1.45],[4.1,2.05]]),False),[[2.5,2.5],[8.5,4.5]])
    assert not np.array_equal(coordinates(np.asarray([[1.1,1.62]]),True),
                              coordinates(np.asarray([[1.1,1.62]]),False))
    a=np.full((12,15,3),150,dtype=np.uint8)
    histories=[(np.array([[4.2,6.6],[4.4,5.2]]),np.full((2,3),150),8)]*2
    for sub in (True,False):
        im,_=fuse(a,histories,(0,0,15,12),sub)
        assert im.size==(30,24) and np.all(np.asarray(im)==a[0,0])
    rand=np.random.RandomState(3)
    textured=rand.randint(0,256,(62,56,3),dtype=np.uint8)
    shifted=cv2.warpAffine(textured,np.float32([[1,0,3],[0,1,2]]),(56,62))
    xy,rgb,points=register(textured,shifted)
    assert points>=6 and len(rgb)>100 and (xy>=1).all()
    print('PASS subpixel placement, DC preservation, integer control and causal translation',flush=True)


def phase_diagnostic():
    guard=reference.generation_guard()
    h,w=62,70
    u,v=np.meshgrid(np.arange(w),np.arange(h))
    def pixels(x,y,f):
        texture=127+48*np.sin(2*np.pi*(f*x+.03*y))+32*np.cos(2*np.pi*(f*y-.05*x))
        return np.repeat(np.clip(np.rint(texture),0,255).astype(np.uint8)[...,None],3,axis=-1)
    summary={}
    for f in (.15,.25,.35,.42):
        now=pixels(u,v,f)
        clean=pixels((np.arange(2*w)[None,:]+.5)/2-.5,(np.arange(2*h)[:,None]+.5)/2-.5,f)
        hist=[]
        for x,y in ((.35,0),(0,.35),(.35,.35)):
            xx,yy=u+x,v+y
            sel=(xx>=1)&(xx<w-2)&(yy>=1)&(yy<h-2)
            hist.append((np.column_stack((xx[sel],yy[sel])),pixels(xx,yy,f)[sel],12))
        outputs=[cv2.resize(now,(2*w,2*h),interpolation=cv2.INTER_CUBIC)]
        outputs.extend(np.asarray(fuse(now,hist,(0,0,w,h),sub)[0]) for sub in (False,True))
        summary[str(f)]=dict(zip(ARMS,(float(np.abs(o.astype(float)-clean)[6:-6,6:-6].mean())
                                      for o in outputs),strict=True))
    assert all(x['SUBPIX']!=x['INTEGER'] for x in summary.values()) and not guard
    write(OUT/'phase_diagnostic.json',dict(pixel_mae=summary,phase=.35,synthetic=True,GT_open_attempts=0))
    print(summary,flush=True)


def plan():
    guard=reference.generation_guard()
    contract()
    previous=reference.OUT/'plan.json'
    base=read(previous)
    assert base['GT_open_attempts']==0
    cases={}
    for entry in reference.cohort('full'):
        v=entry['evaluated_video']
        if v not in base['cases'] or entry['pair']!=base['cases'][v]['direction']:
            continue
        c=base['cases'][v]
        t=c['target']
        md,bank,boxes,frames=reference.setup(v,t)
        q=Path(entry['temporal_queries'])
        assert sha(q)==entry['temporal_queries_sha256']==c['query_sha']
        queries=read(q)['queries']
        assert [x['query_id'] for x in queries]==[e['expression_id'] for e in md['episodes']]
        donor=Path(c['formal_path'])
        assert sha(donor/'predictions_seal.json')==c['formal_sha']
        selected=reference.mask_from_seal(donor,md)
        types=typed_candidates(bank)[0] if t=='KITTI-V2' else None
        lists=census(v,t,queries,frames,boxes,types,selected)
        cut=(min(frames)+max(frames))//2
        assert census(v,t,queries,frames,boxes,types,selected,cut)==[r for r in lists if r['current']<=cut]
        cases[v]=dict(c,lists=lists)
    assert len(cases)==8 and not guard
    write(OUT/'plan.json',dict(cases=cases,previous=sha(previous),protocol=sha(PROTOCOL),GT_open_attempts=0))
    print('PLAN',{v:(len(c['lists']),sum(len(x['tracks']) for x in c['lists']))
                  for v,c in cases.items()},flush=True)


def collect(video):
    import torch

    guard=reference.generation_guard()
    reference.configure()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    start=perf_counter()
    root=OUT/video
    root.mkdir(exist_ok=True)
    plan_path=OUT/'plan.json'
    c=read(plan_path)['cases'][video]
    t=c['target']
    _,bank,boxes,frames=reference.setup(video,t)
    history=[]
    obs=np.asarray(bank['observations'])
    spec=dict(target=t,video_id=video,image_root=bank['image_root'],observations=history,
              image_offset=0,extension='.jpg' if t=='SportsMOT' else '.png',delta=STEP[t])
    teacher=IncrementalTeacher(reference.ROOT,[],root/'no_reuse.sqlite',pf_mode='FACE_V6')
    timing={a:defaultdict(float) for a in ARMS}
    past={};current=None
    records=[];render_seconds=0.
    for item in c['lists']:
        f=item['current']
        if f!=current:
            end=int(np.searchsorted(obs[:,0],f,side='right'))
            for i in range(len(history),end):
                x,y,xx,yy=boxes[i]
                history.append(dict(frame_id=int(obs[i,0]),track_id=int(obs[i,1]),bbox_xywh=[x,y,xx-x,yy-y]))
            teacher.set_videos([spec])
            past={};current=f
        for offset in range(0,len(item['tracks']),4):
            subset=item['tracks'][offset:offset+4]
            q=item['query']
            ready={a:[] for a in ARMS}
            qs=[];meta=[]
            for track in subset:
                request=dict(target=t,video_id=video,frame_id=f,track_id=track,
                             query_text=q['query_text'],query_id=q['query_id'],view=q['view'])
                key,ims,prompt,info=teacher.prepare(request)
                assert max(info['clip']['causal_frames'])<=f and ims[-1].size==(320,320)
                if track not in past:
                    clock=perf_counter()
                    current_image=teacher.views.frame((t,video),f)[0]
                    present, box=crop(current_image,boxes[frames[f][track]],teacher.backend.upstream)
                    old=[]
                    for prior in item['history']:
                        assert prior<f
                        raw=teacher.views.frame((t,video),prior)[0]
                        patch,_=crop(raw,boxes[frames[prior][track]],teacher.backend.upstream)
                        result=register(patch,present)
                        if result is not None:
                            old.append((prior,result))
                    variants={}
                    if len(old)>=2:
                        for arm in ARMS[1:]:
                            image, occupied=fuse(present,[r for _,r in old],box,arm=='SUBPIX')
                            variants[arm]=(image.resize(ims[-1].size,Image.Resampling.BICUBIC),occupied)
                    past[track]=variants, [prior for prior,_ in old]
                    render_seconds+=perf_counter()-clock
                variants,used=past[track]
                ready['BASE'].append(ims)
                for arm in ARMS[1:]:
                    ready[arm].append([*ims[:-1],variants[arm][0]] if variants else ims)
                qs.append(prompt)
                meta.append(dict(frame=f,track=track,query=q['query_id'],tag=item['tag'],key=key,
                                 history=used,burst=bool(variants),sites={a:x[1] for a,x in variants.items()}))
            answers={}
            turn=(f+offset//4)%3
            for arm in (*ARMS[turn:],*ARMS[:turn]):
                clock=perf_counter()
                values=teacher.backend.forward(ready[arm],qs)
                timing[arm]['wall']+=perf_counter()-clock
                timing[arm]['forward']+=values[0]['batch_forward_seconds']
                timing[arm]['calls']+=len(values)
                timing[arm]['tokens']+=sum(r['visual_tokens'] for r in values)
                assert all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in values)
                answers[arm]=[dict(p=r['yes_probability'], tokens=r['visual_tokens'],images=images_sha(ims))
                              for r,ims in zip(values,ready[arm],strict=True)]
            for i, row in enumerate(meta):
                data={arm:answers[arm][i] for arm in ARMS}
                assert len({r['tokens'] for r in data.values()})==1
                if not row['burst']:
                    assert len({r['images'] for r in data.values()})==1 and len({r['p'] for r in data.values()})==1
                records.append(dict(row,arms=data))
    proof=teacher.backend.seal_frozen()
    device=torch.cuda.max_memory_allocated()
    close=teacher.close()
    assert not close['cache_hits'] and not guard and proof['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    assert all(a['calls']==len(records) for a in timing.values())
    out=root/'answers.json'
    write(out,records)
    write(root/'sealed.json',dict(plan=sha(plan_path),scores=sha(out),timing=timing,wall=perf_counter()-start,
                                  render_wall=render_seconds,peak_bytes=device,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                                  weight=EXPECTED_WEIGHT_SHA,GT_open_attempts=0))
    print(video,len(records),sum(row['burst'] for row in records),'with accepted history',flush=True)


def launch():
    guard=reference.generation_guard()
    path=OUT/'plan.json'
    m=read(path)
    assert m['protocol']==sha(PROTOCOL) and m['GT_open_attempts']==0
    devices=reference.snapshot()
    eligible=[g for g,d in devices.items() if 'A800' in d['name'] and int(d['memory.free'])>=24*1024]
    eligible.sort(key=lambda g:(len(devices[g]['jobs']),int(devices[g]['utilization.gpu']),
                                -int(devices[g]['memory.free']),int(g)))
    remaining=[v for v in m['cases'] if not (OUT/v/'sealed.json').exists()]
    assert eligible
    jobs={g:remaining[i::len(eligible)] for i,g in enumerate(eligible) if i<len(remaining)}
    write(OUT/'admission.json',dict(jobs=jobs,devices=devices,plan=sha(path)))
    def run(g):
        for v in jobs[g]:
            with (OUT/(v+'.log')).open('a') as out:
                subprocess.run([sys.executable,'-B','-u','-m','scripts.a800_face_causal_foveal_burst','collect',v],
                               check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=out,stderr=out)
    start=perf_counter()
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    seals={}
    for v in m['cases']:
        p=OUT/v/'sealed.json'
        r=read(p)
        assert r['GT_open_attempts']==0 and r['plan']==sha(path) and r['scores']==sha(p.with_name('answers.json'))
        assert r['weight']==EXPECTED_WEIGHT_SHA
        seals[v]=sha(p)
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(path),videos=seals,wall=perf_counter()-start,GT_open_attempts=0))


def coverage_unit(item):
    import yaml
    from flex_uda.a100.runtime import relocate
    from flex_uda.teacher.yestrack_backend import upstream_functions

    video,c=item
    guard=reference.generation_guard()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    target=c['target']
    _,bank,boxes,frames=reference.setup(video,target)
    path=Path(bank['image_root'])
    ext='jpg' if target=='SportsMOT' else 'png'
    config=yaml.safe_load((reference.ROOT/'configs/teacher/base_qwen2b.yaml').read_text())
    upstream=upstream_functions(relocate(config['yestrack_source']))

    @lru_cache(maxsize=5)
    def load(frame):
        with Image.open(path/f'{frame:06d}.{ext}') as f:
            return f.convert('RGB')

    observed={}
    counts=Counter()
    for item in c['lists']:
        f=item['current']
        for track in item['tracks']:
            if (f,track) in observed:
                continue
            now,_=crop(load(f),boxes[frames[f][track]],upstream)
            good=[]
            for prior in item['history']:
                assert prior<f
                past,_=crop(load(prior),boxes[frames[prior][track]],upstream)
                if register(past,now,counts) is not None:
                    good.append(prior)
            observed[f,track]=good
    p=OUT/video/'sealed.json'
    r=read(p)
    answers=p.with_name('answers.json')
    assert r['scores']==sha(answers) and r['GT_open_attempts']==0
    assert all(observed[row['frame'],row['track']]==row['history'] for row in read(answers))
    assert not guard and sum(counts.values())==3*len(observed)
    return video,dict(tracks=len(observed),acceptance=counts,GT_open_attempts=0)


def coverage():
    manifest=OUT/'plan.json'
    plan=read(manifest)
    assert not plan['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        evidence=dict(pool.map(coverage_unit,plan['cases'].items()))
    write(OUT/'coverage.json',dict(plan=sha(manifest),videos=evidence))
    summary=Counter()
    for r in evidence.values():
        summary.update(r['acceptance'])
    print('EXACT RGB SUPPORT',dict(summary),flush=True)


def assess():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'plan.json'
    sealed=OUT/'before_GT.json'
    s=read(sealed)
    assert s['plan']==sha(p) and s['GT_open_attempts']==0
    groups=defaultdict(list);costs={};support={}
    for v,c in read(p)['cases'].items():
        t=c['target']
        pin=OUT/v/'sealed.json'
        assert s['videos'][v]==sha(pin)
        costs[v]=read(pin)
        responses=pin.with_name('answers.json')
        assert costs[v]['scores']==sha(responses)
        all_rows=read(responses)
        support[v]=[sum(r['burst'] for r in all_rows),len(all_rows)]
        md,bank,_,frames=reference.setup(v,t)
        donor=Path(c['formal_path'])
        assert c['formal_sha']==sha(donor/'predictions_seal.json')
        old=reference.mask_from_seal(donor,md)
        y=truth(md,t,v)
        qs={ep['expression_id']:j for j,ep in enumerate(md['episodes'])}
        lists=defaultdict(list)
        for r in all_rows:
            lists[r['query'],r['frame']].append(r)
        for (q,f),rows in lists.items():
            for split, use in (('ALL',rows),('SUPPORTED',[r for r in rows if r['burst']])):
                if not use:
                    continue
                ids=[r['track'] for r in use]
                ix=[frames[f][k] for k in ids]
                label, mask=y[qs[q],ix],old[qs[q],ix]
                block=dict(ids=ids,truth=label,k=int(mask.sum()),formal_hits=int((label&mask).sum()),
                           probs={a:np.array([r['arms'][a]['p'] for r in use]) for a in ARMS})
                for key in (f'{t}/{split}',f'{t}/{v}/{split}',f'{t}/{rows[0]["tag"]}/{split}'):
                    groups[key].append(block)
    scores={k:{a:reference.metrics(rows,a) for a in ARMS} for k,rows in groups.items()}
    main={t:scores[t+'/ALL'] for t in STEP}
    k=main['KITTI-V2']
    gate=dict(kitti_hits=all(k['SUBPIX']['hits']-k[a]['hits']>=2 for a in ARMS[:2]),
              kitti_brier=all(k['SUBPIX']['brier']<k[a]['brier'] for a in ARMS[:2]),
              control_hits=all(main[t]['SUBPIX']['hits']>=main[t]['BASE']['hits'] for t in ('Dance','SportsMOT')),
              total_hits=sum(x['SUBPIX']['hits']-x['BASE']['hits'] for x in main.values())>=4)
    calls=int(sum(value['calls'] for c in costs.values() for value in c['timing'].values()))
    result=dict(gates=gate,scores=scores,support=support,teacher_calls=calls,costs=costs,
                sealed_sha=sha(sealed),GT_open_attempts=0)
    write(OUT/'assessment.json',result)
    fields=('lists','mixed','rows','positives','auc','brier','recall','fpr','hits','formal_hits')
    report=['# 同视觉预算的因果中央凹原色重建',
            f'预登记晋级 {all(gate.values())}。八段 DEV 录像，共实付 {calls} 次。'
            f'生成墙钟 {s["wall"]:.2f} 秒，生成 GT 打开 0 次。',
            reference.table(['范围','读出','名单','有正负','候选','匹配正例','名单 AUROC','Brier',
                             '召回','误报率','固定人数命中','正式命中'],
                            [[t,a,*[r[f] for f in fields]] for t,values in sorted(scores.items())
                             for a,r in values.items()]),
            reference.table(['录像','GPU','支持','候选','重建秒','总秒','峰值显存 GiB'],
                            [[v,x['gpu'],*support[v],x['render_wall'],x['wall'],x['peak_bytes']/2**30]
                             for v,x in costs.items()]),
            f'[预登记]({PROTOCOL.name}) · [完整成本及指标]({NAME}.json)']
    (OUT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('RESULT',gate,main,support,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','phase_diagnostic','plan','collect','launch','coverage','assess'))
    parser.add_argument('video',nargs='?')
    args=parser.parse_args()
    if args.phase=='collect':
        collect(args.video)
    else:
        globals()[args.phase]()
