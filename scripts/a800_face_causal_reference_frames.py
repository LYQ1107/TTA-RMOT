"""Hold scale and membership fixed while changing the temporal reference window."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

import a800_face_native_causal_video as old

gaze,native,official = old.gaze,old.native,old.official
read,write,pin,verify,sha = old.read,old.write,old.pin,old.verify,old.sha
OUT = Path('/dev/shm/face_causal_reference_frames_20261204')
ARMS = ('FIX_ORDER','TRACK_ORDER','FIX_REPEAT','FIX_REVERSE','DUAL_ORDER','DUAL_REPEAT')
ORDER = dict.fromkeys(ARMS,'VIDEO_ORDER')
ORDER.update(FIX_REPEAT='VIDEO_REPEAT',FIX_REVERSE='VIDEO_REVERSE',DUAL_REPEAT='VIDEO_REPEAT')
CUT = (160,160,224,224)


def windows(boxes):
    xy0 = np.asarray(boxes)[:,:2]
    xy1 = xy0+np.asarray(boxes)[:,2:]
    centers = (xy0+xy1)*.5
    now = np.rint(centers[-1]).astype(int)
    reach = np.maximum(abs(xy0-now),abs(xy1-now)).max()
    radius = max(8,int(np.ceil(1.20*reach))+2)
    middle = np.r_[now-radius,now+radius]
    drift = np.rint(centers-centers[-1]).astype(int)
    following = middle + np.hstack((drift,drift))
    assert (xy0>=middle[:2]).all() and (xy1<=middle[2:]).all()
    assert (xy0>=following[:,:2]).all() and (xy1<=following[:,2:]).all()
    return middle,following


def frame_views(frames, boxes, backend_crop):
    fixed,track = windows(boxes)
    side = int(fixed[2]-fixed[0])
    drawn = []
    flo = []
    dual = []
    bounds = []
    for i,(frame,b,b2) in enumerate(zip(frames,boxes,track,strict=True)):
        x,y,w,h = b
        rgb=frame.copy()
        ImageDraw.Draw(rgb).rectangle((x,y,x+w,y+h),outline=(255,0,0),width=max(1,round(side/112)))
        resample=Image.Resampling.LANCZOS
        fixed_view=rgb.crop(tuple(fixed)).resize((224,224),resample)
        follow_view=rgb.crop(tuple(b2)).resize((224,224),resample)
        foveal=backend_crop(frame,b,.2,None,8).resize((64,64),resample)
        combined=fixed_view.copy()
        combined.paste(foveal,CUT[:2])
        drawn.append(fixed_view)
        flo.append(follow_view)
        dual.append(combined)
        dim=np.asarray(frame.size)
        intersection=np.maximum(0,np.minimum(fixed[2:],dim)-np.maximum(fixed[:2],0))
        covered=float(np.prod(intersection)/side**2)
        intersection_follow=np.maximum(0,np.minimum(b2[2:],dim)-np.maximum(b2[:2],0))
        follow_covered=float(np.prod(intersection_follow)/side**2)
        obj=224*(np.array([x,y,x+w,y+h])-np.tile(fixed[:2],2))/side
        overlap=np.maximum(0,np.minimum(obj[2:],CUT[2:])-np.maximum(obj[:2],CUT[:2]))
        bounds.append(dict(fixed_covered=covered,track_covered=follow_covered,
                           inset_intersection=float(np.prod(overlap)*side**2/224**2/(w*h))))
    assert drawn[-1].tobytes()==flo[-1].tobytes()
    return dict(FIX=drawn,TRACK=flo,DUAL=dual),side,bounds


def contract():
    im=Image.new('RGB',(160,96),(200,180,160))
    b=np.float64([[10,30,12,9],[29,30,12,9],[39,32,12,9],[49,32,12,9]])
    ImageDraw.Draw(im).rectangle((49,32,61,41), fill=(40,180,220))
    def fake_crop(frame,box,*unused):
        x,y,w,h=box
        return frame.crop((x,y,x+w,y+h))
    frames,side,support=frame_views([im]*4,b,fake_crop)
    assert frames['FIX'][0].tobytes()!=frames['TRACK'][0].tobytes()
    assert frames['FIX'][-1].tobytes()==frames['TRACK'][-1].tobytes()
    assert frames['FIX'][-1].tobytes()!=frames['DUAL'][-1].tobytes()
    assert side>=80 and len(support)==4
    print('PASS identical scale, current frame parity, target inclusion and inset rendering',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    source=old.OUT/'plan.json'
    prior=read(source)
    assert not prior['GT_open_attempts']
    units=prior['units']
    counts={k:verify(stamp)['num'] for k,stamp in units.items()}
    assert sum(counts.values())==349 and sum(len(verify(s)['lists']) for s in units.values())==138
    assert not guard
    write(OUT/'plan.json',dict(units=units,counts=counts,GT_open_attempts=0,
                   sources=dict(map(pin,(source,OUT/'PROTOCOL.md',old.OUT/'before_GT.json')))))
    print('SEALED IDENTICAL TEMPORAL ADDRESSES',counts,flush=True)


def acquire(stamp, teacher, guard):
    p=verify(stamp)
    key=p['key']
    folder=OUT/'answers'/key
    seal=folder/'seal.json'
    if seal.exists():
        d=read(seal)
        assert d['plan']==list(stamp) and not d['GT_open_attempts']
        verify(d['scores'])
        return pin(seal)
    ref=verify(p['parent'])
    md,obs,*_=old.base.old.inputs(ref['before'],ref['evidence'])
    m=md['videos'][key.split('/')[1]]
    text=[q['query_text'] for q in md['episodes']]
    boxes=np.asarray([s.split(',')[2:6] for s in m['lines']],float)
    directory=Path(m['image_root'])
    prompt=teacher.prompts['official_single']
    backend=teacher.backend
    rows=[]
    cost=defaultdict(Counter)
    begin=perf_counter()
    for item in p['lists']:
        t,q=item['t'],item['q']
        images=[]
        for offset in old.OFFSETS:
            with Image.open(directory/f'{t-offset:06d}.png') as im:
                images.append(im.convert('RGB'))
        candidates=[]
        for at in range(0,len(item['candidates']),4):
            batch=item['candidates'][at:at+4]
            jobs=[]
            replies={}
            for row in batch:
                location=row['cols']
                assert obs[location,0].tolist()==[t-i for i in old.OFFSETS]
                assert (obs[location,1]==row['k']).all()
                b=boxes[location]
                x,y,w,h=b[-1]
                coord=f'{(x+w/2)/images[-1].width:.3f} {(y+h/2)/images[-1].height:.3f}'
                views,side,bounds=frame_views(images,b,backend.upstream['crop_with_margin'])
                jobs.append(dict(row=row,views=views,side=side,bounds=bounds,text=prompt.format(coord=coord,sentence=text[q])))
            order=len(rows)%len(ARMS)
            for arm in ARMS[order:]+ARMS[:order]:
                start=perf_counter()
                replies[arm]=old.score(backend,[r['text'] for r in jobs],
                    [r['views'][arm.split('_')[0]] for r in jobs],ORDER[arm])
                caps=replies[arm]
                assert all(np.isfinite(a['yes_probability_fp32']) and a['visual_tokens']==98 for a in caps)
                cost[arm].update(calls=len(caps),batches=1,vision=98*len(caps),
                    text=sum(a['language_tokens'] for a in caps),forward=caps[0]['batch_forward_seconds'],
                    prepare_and_forward=perf_counter()-start)
            for i,r in enumerate(jobs):
                packs={a:[native.images_sha([im]) for im in parts] for a,parts in r['views'].items()}
                candidates.append(dict(**r['row'],views_sha=packs,side=r['side'],bounds=r['bounds'],
                                       arms={a:payload[i] for a,payload in replies.items()}))
        rows.append(dict(t=t,q=q,candidates=candidates))
    assert not guard
    scores=folder/'scores.json'
    write(scores,rows)
    write(seal,dict(key=key,plan=stamp,scores=pin(scores),cost=cost,wall=perf_counter()-begin,
                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(seal)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    p=read(OUT/'plan.json')
    a=read(OUT/'admission.json')
    assert a['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                        OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    tasks={k:acquire(p['units'][k],teacher,guard) for k in a['jobs'][gpu]}
    meta=teacher.close()
    assert meta['backend_unmodified'] and not meta['cache_hits'] and meta['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    assert not guard
    write(OUT/f'worker_{gpu}.json',dict(units=tasks,teacher=meta,GT_open_attempts=0))


def launch(entrypoint=__file__):
    t=perf_counter()
    path=OUT/'plan.json'
    p=read(path)
    assert not p['GT_open_attempts'] and all(sha(Path(x))==h for x,h in p['sources'].items())
    usage=native.native.cold.snapshot()
    eligible=[g for g,r in sorted(usage.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    todo={k:n for k,n in p['counts'].items() if n}
    cards=eligible[:len(todo)]
    assert cards
    jobs={g:[] for g in cards}
    mass=Counter()
    for key,count in sorted(todo.items(),key=lambda z:-z[1]):
        gpu=min(cards,key=mass.__getitem__)
        jobs[gpu].append(key)
        mass[gpu]+=count
    write(OUT/'admission.json',dict(plan=sha(path),jobs=jobs,resources=usage))
    print('A800 REFERENCE WINDOWS',jobs,flush=True)
    def call(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',entrypoint,'worker',gpu],stdout=fd,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(call,cards))
    workers=[pin(OUT/f'worker_{g}.json') for g in cards]
    results={k:v for r in workers for k,v in verify(r)['units'].items()}
    assert set(results)==set(todo)
    stats=defaultdict(Counter)
    for x in results.values():
        r=verify(x)
        assert not r['GT_open_attempts']
        for a,c in r['cost'].items():
            stats[a].update(c)
    assert {r['calls'] for r in stats.values()}=={349}
    assert {r['vision'] for r in stats.values()}=={34202}
    assert len({r['batches'] for r in stats.values()})==1
    write(OUT/'before_GT.json',dict(units=results,workers=workers,cost=stats,wall=perf_counter()-t,
             sources=dict(map(pin,(path,OUT/'admission.json',OUT/'PROTOCOL.md'))),GT_open_attempts=0))
    print('SEALED REFERENCE WINDOW ANSWERS',len(results),flush=True)


def evaluated(job):
    from scripts.a800_face_proxy_risk import truth
    cur,reference,previous=map(verify,job)
    key=cur['key']
    d,v=key.split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    gt=truth(md,'KITTI-V2',v)
    src=official.fair.source_mask(reference['tasks']['MIXED_RSI'],reference['pins']['MIXED_RSI'],md)
    x,y=map(verify,(cur['scores'],previous['scores']))
    totals=defaultdict(Counter)
    overlap=Counter()
    rows=[]
    for r,a in zip(x,y,strict=True):
        assert (r['t'],r['q'])==(a['t'],a['q'])
        q=r['q']
        cs=r['candidates']
        assert [(c['k'],c['cols']) for c in cs]==[(c['k'],c['cols']) for c in a['candidates']]
        idx=np.array([c['cols'][-1] for c in cs])
        ids=np.array([c['k'] for c in cs])
        y0=gt[q,idx]
        target=src[q,idx]
        k=int(target.sum())
        nhit=int((target&y0).sum())
        mixed=bool(y0.any() and not y0.all())
        scores={arm:np.array([c['arms'][arm]['yes_probability_fp32'] for c in cs]) for arm in ARMS}
        scores['PRIOR_NATIVE']=np.array([c['arms']['VIDEO_ORDER']['yes_probability_fp32'] for c in a['candidates']])
        metrics={}
        for arm,s in scores.items():
            val=dict(n=len(cs),positive=int(y0.sum()),lists=1,anchor_hits=nhit,
                     error=float(((s-y0)**2).sum()),hits=int(y0[np.lexsort((ids,-s))[:k]].sum()))
            if mixed:
                m=s[y0,None]-s[None,~y0]
                val.update(mixed=1,auc=float(((m>0)+.5*(m==0)).mean()))
            totals[arm].update(val)
            metrics[arm]=val
        for c in cs:
            bounds=c['bounds']
            overlap.update(candidates=1,positive_inset=sum(o['inset_intersection']>0 for o in bounds),
                 fixed_pad=sum(o['fixed_covered']<1 for o in bounds),
                 track_pad=sum(o['track_covered']<1 for o in bounds),
                 any_overlap=int(any(o['inset_intersection']>0 for o in bounds)))
        rows.append(dict(frame=r['t'],q=q,n=len(cs),k=k,metrics=metrics))
    return key,totals,overlap,rows


def evaluate():
    start=perf_counter()
    p=OUT/'before_GT.json'
    freeze=read(p)
    assert not freeze['GT_open_attempts'] and all(sha(Path(x))==h for x,h in freeze['sources'].items())
    source=old.previous.OUT/'tracking'/'before_GT.json'
    refs={k:stamp for stamp in read(source)['units'].items()
          if (k:=str(Path(stamp[0]).parent.relative_to(source.parent/'masks'))) in freeze['units']}
    previous=read(old.OUT/'before_GT.json')['units']
    with ProcessPoolExecutor(8) as pool:
        runs=list(pool.map(evaluated,[(s,refs[k],previous[k]) for k,s in freeze['units'].items()]))
    table=defaultdict(lambda:defaultdict(Counter))
    support=Counter()
    for key,group,count,_ in runs:
        for arm,r in group.items():
            table[key[:2]][arm].update(r)
        support.update(count)

    def metric(group):
        return {a:dict(r,AUROC=r['auc']/r['mixed'] if r['mixed'] else None,Brier=r['error']/r['n']) for a,r in group.items()}
    direction={d:metric(r) for d,r in table.items()}
    gates={}
    for d,r in direction.items():
        chosen=r['DUAL_ORDER']
        controls=[r[a] for a in ('FIX_ORDER','TRACK_ORDER','DUAL_REPEAT')]
        gates[d]=(chosen['mixed']>=20 and chosen['AUROC']-max(c['AUROC'] for c in controls)>=.02
                  and min(c['Brier'] for c in controls)-chosen['Brier']>=.01
                  and chosen['hits']>=chosen['anchor_hits'])
    peak=max(verify(s)['peak'] for s in freeze['units'].values())
    write(OUT/'RESULT.json',dict(direction=direction,by_video={k:metric(r) for k,r,_,_ in runs},
          lists={k:rows for k,_,_,rows in runs},support=support,gates=gates,passed=all(gates.values()),
          cost=freeze['cost'],wall=freeze['wall'],peak=peak,workers=len(freeze['workers']),
          eval_wall=perf_counter()-start,GT_open_attempts=0,sources=dict(map(pin,(p,source,old.OUT/'before_GT.json')))))
    print('TEMPORAL REFERENCE DIAGNOSIS',gates,{k:{a:(r['AUROC'],r['Brier'],r['hits']) for a,r in q.items()} for k,q in direction.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','launch','worker','evaluate','test'))
    parser.add_argument('gpu',nargs='?')
    args=parser.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        dict(prepare=prepare,launch=launch,evaluate=evaluate,test=contract)[args.stage]()
