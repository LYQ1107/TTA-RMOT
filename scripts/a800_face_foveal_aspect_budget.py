"""Test native aspect-preserving foveal grids at a capped Qwen3-VL budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_causal_foveal_burst as burst
from scripts import a800_face_registered_motion_readout as original
from scripts.a800_face_kitti_tracker_type import typed_candidates

NAME='face_foveal_aspect_budget_20261204'
OUT=Path('/dev/shm')/NAME
PROTOCOL=original.PUBLIC/f'{NAME}_PROTOCOL.md'
ARMS=('BASE','SQUARE_PAD','GRID_PAD')
PARTNER={'C1':'C6','C2':'C5','C3':'C4'}
read, write, sha=original.read, original.write, original.sha


@lru_cache(maxsize=1024)
def grid(w,h):
    """Respect the frozen processor's 32-pixel visual merge factor."""
    def rank(size):
        x,y=size
        scale=min(x/w,y/h)
        return (-int(round(w*scale))*int(round(h*scale)),abs(np.log(x*h/(y*w))),x*y,x,y)
    return min(((32*x,32*y) for x in range(3,34) for y in range(3,34) if x*y<=100),key=rank)


def padded(crop,size):
    border=np.concatenate((crop[0],crop[-1],crop[:,0],crop[:,-1]))
    rgb=tuple(np.median(border,axis=0).astype(int))
    content=ImageOps.contain(Image.fromarray(crop),size,Image.Resampling.BICUBIC)
    canvas=Image.new('RGB',size,rgb)
    canvas.paste(content,((size[0]-content.width)//2,(size[1]-content.height)//2))
    return canvas,content.size


def stats(boxes,frames):
    sizes=boxes[:,2:]-boxes[:,:2]
    short=sizes.min(1)
    ratio=np.divide(sizes.max(1),short,out=np.full(len(short),np.inf),where=short>0)
    cover=np.zeros(len(boxes))
    for locations in frames.values():
        ix=np.asarray(list(locations.values()))
        if len(ix)<2:
            continue
        b=boxes[ix]
        lo=np.maximum(b[:,None,:2],b[None,:,:2])
        hi=np.minimum(b[:,None,2:],b[None,:,2:])
        inter=np.maximum(hi-lo,0).prod(2)
        np.fill_diagonal(inter,0)
        area=sizes[ix].prod(1)
        cover[ix]=np.divide(inter.max(1),area,out=np.zeros(len(ix)),where=area>0)
    return dict(total=len(boxes),frames=len(frames),
                short_bins=np.histogram(short,bins=[-np.inf,16,32,64,np.inf])[0].tolist(),
                distorted=[int((ratio>=x).sum()) for x in (1.5,2.,3.)],
                overlap_025=int((cover>=.25).sum()),
                short_lt32_and_aspect_ge15=int(((short<32)&(ratio>=1.5)).sum()))


def census_unit(item):
    target,video=item
    guard=original.generation_guard()
    _,_,boxes,frames=original.setup(video,target)
    summary=stats(boxes,frames)
    assert not guard
    return video,dict(target=target,**summary)


def inventory():
    guard=original.generation_guard()
    jobs={(c['target'],c['evaluated_video']) for c in original.cohort('full')}
    assert len(jobs)==74
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        rows=dict(pool.map(census_unit,sorted(jobs)))
    assert not guard
    previous=burst.OUT/'before_GT.json'
    parent=read(previous)
    fallback={}
    for video,h in parent['videos'].items():
        cert=burst.OUT/video/'sealed.json'
        assert h==sha(cert)
        content=cert.with_name('answers.json')
        assert read(cert)['scores']==sha(content)
        md=original.read(burst.OUT/'plan.json')['cases'][video]
        _,_,boxes,frames=original.setup(video,md['target'])
        counts=Counter()
        for x in read(content):
            box=boxes[frames[x['frame']][x['track']]]
            wh=box[2:]-box[:2]
            counts['addresses']+=1
            counts['native_short_lt32']+=int(wh.min()<32)
            counts['stretched_ge_15']+=int(wh.max()>=1.5*wh.min())
            counts['burst_supported']+=int(x['burst'])
        fallback[video]=dict(target=md['target'],**counts)
    write(OUT/'inventory.json',dict(videos=rows,prior_burst=fallback,prior_burst_seal=sha(previous),
                                   wall=perf_counter()-start,GT_open_attempts=0))
    print('INVENTORY',len(rows),sum(s['total'] for s in rows.values()),flush=True)


def contract():
    assert grid(70,70)==(320,320)
    assert grid(160,40)==(640,160) and grid(40,160)==(160,640)
    for x,y in ((19,23),(24,53),(83,30),(60,10)):
        w,h=grid(x,y)
        assert w*h<=320*320 and w%32==h%32==0
        image=np.full((y,x,3),120,dtype=np.uint8)
        pad,content=padded(image,(w,h))
        assert pad.size==(w,h) and np.all(np.asarray(pad)==120)
        assert content[0]<=w and content[1]<=h
    m=stats(np.array([[0,0,10,20],[5,0,15,20],[80,0,100,30]]),{0:{4:0,5:1},1:{4:2}})
    assert m['overlap_025']==2 and m['distorted']==[3,2,0]
    print('PASS same visual cap, rotation transposition, preserved color and occlusion census',flush=True)


def choose(video,target,queries,frames,boxes,types,donors,cut=None):
    groups=burst.query_groups(target,queries)
    if target=='KITTI-V2':
        for q in queries:
            tag,c=original.query_group(q['query_text'])
            if tag in ('moving','still','direction'):
                groups[tag].append((q,c))
    if not groups:
        groups['whole']=[(q,None) for q in queries]
    qids={q['query_id']:i for i,q in enumerate(queries)}
    edges=np.rint(np.linspace(min(frames),max(frames)+1,9)).astype(int)
    rows=[]
    for lo,hi in zip(edges[:-1],edges[1:],strict=True):
        for f in range(int(lo),int(hi)):
            if cut is not None and f>cut:
                return rows
            cols=frames.get(f,{})
            sizes=boxes[list(cols.values()),2:]-boxes[list(cols.values()),:2]
            if len(cols)<2 or not (sizes.max(1)>=1.5*sizes.min(1)).any():
                continue
            for tag,options in sorted(groups.items()):
                candidates=[]
                for query,category in options:
                    tracks=[k for k,i in sorted(cols.items()) if category is None or types[i]==category]
                    if len(tracks)<2:
                        continue
                    index=[cols[k] for k in tracks]
                    q=qids[query['query_id']]
                    edge=any(d[q,index].any() and not d[q,index].all() for d in donors)
                    candidates.append((not edge,original.digest(video,f,query['query_id']),query,tracks))
                if candidates:
                    _,_,q,tracks=min(candidates,key=lambda a:a[:2])
                    rows.append(dict(current=f,query=q,tracks=tracks,tag=tag))
            break
    return rows


def plan():
    guard=original.generation_guard()
    contract()
    source=burst.OUT/'plan.json'
    parent=read(source)
    assert parent['GT_open_attempts']==0
    ids=read(original.FORMAL/'reproduction.json')
    assert ids['passed'] and ids['GT_open_attempts']==0
    cases={}
    for item in original.cohort('full'):
        v,t,d=(item[k] for k in ('evaluated_video','target','pair'))
        if v not in parent['cases'] or d!=parent['cases'][v]['direction']:
            continue
        md,bank,boxes,frames=original.setup(v,t)
        q=Path(item['temporal_queries'])
        assert sha(q)==item['temporal_queries_sha256']==parent['cases'][v]['query_sha']
        queries=read(q)['queries']
        assert [r['query_id'] for r in queries]==[e['expression_id'] for e in md['episodes']]
        donors={}
        roster=[]
        for direction in (d,PARTNER[d]):
            r=original.FORMAL/'reproduction'/direction/v/'unit.json'
            assert sha(r)==ids['units'][str(r)]
            folder=Path(read(r)['formal_path'])
            donors[direction]=dict(folder=str(folder),sha=sha(folder/'predictions_seal.json'))
            roster.append(original.mask_from_seal(folder,md))
        types=typed_candidates(bank)[0] if t=='KITTI-V2' else None
        full=choose(v,t,queries,frames,boxes,types,roster)
        cut=(min(frames)+max(frames))//2
        assert choose(v,t,queries,frames,boxes,types,roster,cut)==[r for r in full if r['current']<=cut]
        cases[v]=dict(target=t,direction=d,donors=donors,lists=full,queries_sha=sha(q))
    assert not guard and len(cases)==8 and all(c['lists'] for c in cases.values())
    write(OUT/'plan.json',dict(previous=sha(source),protocol=sha(PROTOCOL),cases=cases,GT_open_attempts=0))
    print('PLAN',{v:(len(c['lists']),sum(len(x['tracks']) for x in c['lists']))
                  for v,c in cases.items()},flush=True)


def worker(video):
    import torch

    guard=original.generation_guard()
    original.configure()
    start=perf_counter()
    root=OUT/video
    root.mkdir(exist_ok=True)
    spec_path=OUT/'plan.json'
    c=read(spec_path)['cases'][video]
    t=c['target']
    _,bank,boxes,frames=original.setup(video,t)
    obs=np.asarray(bank['observations'])
    xt='.jpg' if t=='SportsMOT' else '.png'
    history=[]
    spec=dict(target=t,video_id=video,image_root=bank['image_root'],observations=history,
              image_offset=0,extension=xt,delta=burst.STEP[t])
    teacher=burst.IncrementalTeacher(original.ROOT,[],root/'no_cache.sqlite',pf_mode='FACE_V6')
    charge={a:defaultdict(float) for a in ARMS}
    rows=[];render=0.
    for row in c['lists']:
        f,q=row['current'],row['query']
        last=int(np.searchsorted(obs[:,0],f,side='right'))
        for i in range(len(history),last):
            x,y,xx,yy=boxes[i]
            history.append(dict(frame_id=int(obs[i,0]),track_id=int(obs[i,1]),bbox_xywh=[x,y,xx-x,yy-y]))
        teacher.set_videos([spec])
        current=teacher.views.frame((t,video),f)[0]
        for begin in range(0,len(row['tracks']),4):
            tracks=row['tracks'][begin:begin+4]
            views={a:[] for a in ARMS}
            prompts=[];meta=[]
            for track in tracks:
                clock=perf_counter()
                req=dict(target=t,video_id=video,frame_id=f,track_id=track,query_id=q['query_id'],
                         query_text=q['query_text'],view=q['view'])
                key,images,prompt,info=teacher.prepare(req)
                assert max(info['clip']['causal_frames'])<=f and images[-1].size==(320,320)
                box=boxes[frames[f][track]]
                raw,_=burst.crop(current,box,teacher.backend.upstream)
                h,w=raw.shape[:2]
                side=grid(w,h)
                normal,sq=padded(raw,(320,320))
                adaptive,rect=padded(raw,side)
                views['BASE'].append(images)
                views['SQUARE_PAD'].append([*images[:-1],normal])
                views['GRID_PAD'].append([*images[:-1],adaptive])
                prompts.append(prompt)
                wh=box[2:]-box[:2]
                meta.append(dict(track=track,frame=f,query=q['query_id'],tag=row['tag'],key=key,
                                 native=(w,h),box_wh=wh.tolist(),rect=side,content=[sq,rect]))
                render+=perf_counter()-clock
            first=(f+begin//4)%len(ARMS)
            answers={}
            for arm in (*ARMS[first:],*ARMS[:first]):
                started=perf_counter()
                out=teacher.backend.forward(views[arm],prompts)
                a=charge[arm]
                a['wall']+=perf_counter()-started
                a['forward']+=out[0]['batch_forward_seconds']
                a['calls']+=len(out)
                a['tokens']+=sum(r['visual_tokens'] for r in out)
                assert all(r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for r in out)
                answers[arm]=[dict(p=r['yes_probability'],tokens=r['visual_tokens'],images=images_sha(im))
                              for r,im in zip(out,views[arm],strict=True)]
            for i,m in enumerate(meta):
                data={a:answers[a][i] for a in ARMS}
                n=data['BASE']['tokens']
                assert n==data['SQUARE_PAD']['tokens'] and data['GRID_PAD']['tokens']<=n
                assert data['GRID_PAD']['tokens']-n==m['rect'][0]*m['rect'][1]//1024-100
                rows.append(dict(m,arms=data))
    proof=teacher.backend.seal_frozen()
    usage=teacher.close()
    assert not guard and not usage['cache_hits'] and proof['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    assert all(a['calls']==len(rows) for a in charge.values())
    p=root/'answers.json'
    write(p,rows)
    write(root/'sealed.json',dict(plan=sha(spec_path),scores=sha(p),timing=charge,render_wall=render,
                                  wall=perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                                  peak_bytes=torch.cuda.max_memory_allocated(),GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))
    print(video,len(rows),{a:int(c['tokens']) for a,c in charge.items()},flush=True)


def launch():
    guard=original.generation_guard()
    p=OUT/'plan.json'
    m=read(p)
    assert m['protocol']==sha(PROTOCOL) and m['GT_open_attempts']==0
    smi=original.snapshot()
    cards=[g for g,x in smi.items() if 'A800' in x['name'] and int(x['memory.free'])>=24*1024]
    cards.sort(key=lambda g:(len(smi[g]['jobs']),int(smi[g]['utilization.gpu']),-int(smi[g]['memory.free']),int(g)))
    todo=[v for v in m['cases'] if not (OUT/v/'sealed.json').exists()]
    assert cards
    lanes={g:todo[i::len(cards)] for i,g in enumerate(cards) if i<len(todo)}
    write(OUT/'admission.json',dict(lanes=lanes,snapshot=smi,plan=sha(p)))
    def run(g):
        for v in lanes[g]:
            with (OUT/(v+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-B','-u','-m','scripts.a800_face_foveal_aspect_budget','worker',v],
                               check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=log)
    start=perf_counter()
    if lanes:
        with ThreadPoolExecutor(len(lanes)) as pool:
            list(pool.map(run,lanes))
    certs={}
    for v in m['cases']:
        p0=OUT/v/'sealed.json'
        data=read(p0)
        assert data['plan']==sha(p) and data['scores']==sha(p0.with_name('answers.json'))
        assert data['GT_open_attempts']==0 and data['weight']==EXPECTED_WEIGHT_SHA
        certs[v]=sha(p0)
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(p),videos=certs,wall=perf_counter()-start,GT_open_attempts=0))


def assess():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'plan.json'
    seal_path=OUT/'before_GT.json'
    seal=read(seal_path)
    assert seal['plan']==sha(p) and seal['GT_open_attempts']==0
    groups=defaultdict(list);costs={};geometry=defaultdict(list)
    for v,c in read(p)['cases'].items():
        t,d=c['target'],c['direction']
        md,_,_,frames=original.setup(v,t)
        donors={}
        for direction,rec in c['donors'].items():
            root=Path(rec['folder'])
            assert sha(root/'predictions_seal.json')==rec['sha']
            donors[direction]=original.mask_from_seal(root,md)
        labels=truth(md,t,v)
        qids={a['expression_id']:i for i,a in enumerate(md['episodes'])}
        pin=OUT/v/'sealed.json'
        assert seal['videos'][v]==sha(pin)
        costs[v]=read(pin)
        f=pin.with_name('answers.json')
        assert costs[v]['scores']==sha(f)
        lists=defaultdict(list)
        for r in read(f):
            lists[r['frame'],r['query']].append(r)
            geometry[t].append([*r['native'],*r['content'][0],*r['content'][1],*r['box_wh']])
        for (frame,query),rows in lists.items():
            for scope,subset in (('all',rows),('aspect',[
                x for x in rows if max(x['box_wh'])>=1.5*min(x['box_wh'])])):
                if not subset:
                    continue
                tracks=[r['track'] for r in subset]
                ix=[frames[frame][k] for k in tracks]
                q=qids[query]
                y=labels[q,ix]
                probs={a:np.asarray([r['arms'][a]['p'] for r in subset]) for a in ARMS}
                for direction in (d,PARTNER[d]):
                    old=donors[direction][q,ix]
                    result=dict(ids=tracks,truth=y,k=int(old.sum()),formal_hits=int((old&y).sum()),probs=probs)
                    for key in (f'{direction}/{scope}',f'{direction}/{v}/{scope}',f'{direction}/{rows[0]["tag"]}/{scope}'):
                        groups[key].append(result)
    scores={k:{a:original.metrics(rows,a) for a in ARMS} for k,rows in sorted(groups.items())}
    comparison={d:scores[d+'/all'] for d in ('C1','C2','C3','C4','C5','C6')}
    def stronger(d,a,key,delta):
        z=comparison[d]
        return z['GRID_PAD'][key]-z[a][key]>=delta
    gate=dict(kitti_hits=all(stronger(d,a,'hits',2) for d in ('C2','C5') for a in ARMS[:2]),
              kitti_brier=all(comparison[d]['GRID_PAD']['brier']<comparison[d][a]['brier']
                              for d in ('C2','C5') for a in ARMS[:2]),
              control_hits=all(stronger(d,'BASE','hits',0) for d in ('C1','C3','C4','C6')),
              control_brier=any(comparison[d]['BASE']['brier']-comparison[d]['GRID_PAD']['brier']>=.01
                               for d in ('C1','C3')))
    inventory=read(OUT/'inventory.json')
    assert inventory['GT_open_attempts']==0
    aggregate={}
    for t,points in geometry.items():
        box=np.asarray(points)
        target=[r for r in inventory['videos'].values() if r['target']==t]
        aggregate[t]=dict(candidates=len(box),geometry=np.median(box,axis=0).tolist(),
                          physical_videos=len(target),total=sum(r['total'] for r in target),
                          bins=np.sum([r['short_bins'] for r in target],axis=0).tolist(),
                          distorted=np.sum([r['distorted'] for r in target],axis=0).tolist(),
                          occluded=sum(r['overlap_025'] for r in target))
    cost={a:{k:sum(r['timing'][a][k] for r in costs.values()) for k in ('calls','wall','forward','tokens')} for a in ARMS}
    write(OUT/'assessment.json',dict(gates=gate,scores=scores,geometry=aggregate,cost=cost,
                                     workers=costs,inventory_sha=sha(OUT/'inventory.json'),sealed_SHA=sha(seal_path),GT_open_attempts=0))
    cols=('lists','mixed','rows','positives','auc','brier','recall','fpr','hits','formal_hits')
    report=['# 保形中央凹网格的原预算验证',
            f'预登记晋级 {all(gate.values())}。八段真实 DEV 录像，实际调用 {int(sum(x["calls"] for x in cost.values()))} 次。'
            f'生成墙钟 {seal["wall"]:.2f} 秒，生成 GT 打开 0 次。',
            original.table(['目标','录像','候选','原短边<16 / 16–31 / 32–63 / ≥64','宽高比≥1.5 / 2 / 3','相交覆盖≥.25'],
                           [[t,z['physical_videos'],z['total'],z['bins'],z['distorted'],z['occluded']] for t,z in aggregate.items()]),
            original.table(['范围','方案','名单','有正负','候选','正匹配','名单 AUROC','Brier','召回','误报','固定人数命中','正式命中'],
                           [[k,a,*[r[col] for col in cols]] for k,values in scores.items() for a,r in values.items()]),
            original.table(['方案','调用','视觉 token','前向秒','教师墙钟秒'],
                           [[a,int(r['calls']),int(r['tokens']),r['forward'],r['wall']] for a,r in cost.items()]),
            f'[预登记]({PROTOCOL.name}) · [详细数据和成本]({NAME}.json)']
    (OUT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('RESULT',gate,comparison,aggregate,cost,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','inventory','plan','worker','launch','assess'))
    parser.add_argument('video',nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.video)
    else:
        globals()[args.phase]()
