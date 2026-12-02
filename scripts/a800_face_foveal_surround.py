"""Price-matched foveal surround suppression on current RGB and frozen MOT."""
from argparse import ArgumentParser
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from scripts import a800_face_paired_live as live
from scripts.a800_face_pair_rank_graph import CLOCK, PAIRS, PUBLIC, by_frame, load_unit, native_scores

bank = live.bank
NAME = 'face_foveal_surround_20261202'
OUT = CLOCK.parent / NAME
ARMS = ('BASE', 'SURROUND', 'SHAM')
PER_VIDEO = 8
SIDE = 320
MASK_MIN = .01
MASK_MAX = .15


def foveal_masks(box, neighbors, bounds):
    """Protect the tracker box, then make equal-area scene/control masks."""
    scale = SIDE / (np.array(bounds[2:])-bounds[:2])
    start = np.array(bounds[:2])
    grid = np.arange(SIDE) + .5
    def region(rect, pad=0):
        lo = (np.array(rect[:2])-start)*scale-pad
        hi = (np.array(rect[2:])-start)*scale+pad
        return ((grid>=lo[0]) & (grid<hi[0]))[None,:] & ((grid>=lo[1]) & (grid<hi[1]))[:,None]
    target = region(box, pad=3)
    other = np.zeros_like(target)
    for b in neighbors:
        other |= region(b)
    surround = other & ~target
    background = ~(other | target)
    count = min(int(surround.sum()), int(background.sum()), round(MASK_MAX*SIDE**2))
    if count < MASK_MIN*SIDE**2:
        return np.zeros_like(target), np.zeros_like(target)
    def closest(mask, key):
        ids = np.flatnonzero(mask)
        ids = ids[np.argsort(key.flat[ids], kind='stable')[:count]]
        out = np.zeros_like(mask)
        out.flat[ids] = True
        return out
    surround = closest(surround, distance_transform_edt(~target))
    sham = closest(background, distance_transform_edt(~surround[:,::-1]))
    assert not np.any((surround|sham)&target) and surround.sum()==sham.sum() and not (surround&sham).any()
    return surround, sham


def extent(box):
    a,b,c,d=box
    return a-.2*(c-a),b-.2*(d-b),c+.2*(c-a),d+.2*(d-b)


def intrusion(box, boxes):
    """Loose rectangle screen used only for planning."""
    lo=np.maximum(boxes[:,:2],extent(box)[:2])
    hi=np.minimum(boxes[:,2:],extent(box)[2:])
    area=np.maximum(hi-lo,0).prod(1)
    own=np.maximum(np.minimum(hi,box[2:])-np.maximum(lo,box[:2]),0).prod(1)
    return float(np.maximum(area-own,0).max()) / np.prod(np.asarray(extent(box)[2:])-extent(box)[:2])


def boxes_for(md,v):
    return np.array([live.xyxy([float(x) for x in line.split(',')[2:6]]) for line in md['videos'][v]['lines']])


def contract():
    box=(30,20,70,80)
    others=[(65,29,95,75)]
    mask, sham=foveal_masks(box,others,(0,0,100,100))
    assert mask.any() and mask.sum()==sham.sum()
    assert not mask[:,96:224].any() and not sham[64:256,96:224].any()
    assert intrusion(box,np.array([box,*others]))>.01
    clean,_=foveal_masks(box,[box],(0,0,100,100))
    assert not clean.any()
    rgb=np.full((SIDE,SIDE,3),200,np.uint8)
    np.testing.assert_array_equal(intervene(rgb,mask)[~mask],rgb[~mask])
    assert (intervene(rgb,mask)[mask]<200).all()
    print('PASS target protection, equal-area disjoint sham, geometry and immutable unmasked pixels',flush=True)


def intervene(rgb, mask):
    changed=rgb.copy()
    changed[mask]=np.rint(.25*rgb[mask]+.75*127).astype(np.uint8)
    return changed


def plan_unit(job):
    pin,h,case=job
    guard=bank.generation_guard()
    assert live.sha(pin)==h
    r=bank.read(Path(pin))
    d,v,t=r['direction'],r['video'],case['target']
    assert (d,v)==(case['pair'],case['evaluated_video'])
    _,_,md,ids,obs,base,_,_=load_unit(d,v,r['parent'])
    j=Path(r['journal'])
    assert live.sha(j)==r['journal_sha']
    assert live.sha(Path(r['parent']['folder'])/'predictions_seal.json')==r['parent_sha']
    statements=Path(case['temporal_queries'])
    assert live.sha(statements)==case['temporal_queries_sha256']
    texts=bank.read(statements)['queries']
    assert list(ids)==[x['query_id'] for x in texts]
    source,boxes=native_scores(d,v,md),boxes_for(md,v)
    frames=by_frame(obs)
    rows={}
    seen=set()
    batch=defaultdict(list)
    for a in bank.read(j):
        assert max(a['causal_frames'])<=a['frame_id']
        batch[a['frame_id']].append((ids[a['query_id']],a['track_id']))
    for frame,paid in sorted(batch.items()):
        if frame-1 not in frames:
            seen.update(paid)
            continue
        loc={int(obs[k,1]):int(k) for k in frames[frame]}
        previous={int(obs[k,1]):int(k) for k in frames[frame-1]}
        present=sorted(loc.keys()&previous.keys())
        local=boxes[frames[frame]]
        out=[]
        if len(present)>=2:
            levels={tr:intrusion(boxes[loc[tr]],local) for tr in present}
            for q in sorted({i for i,_ in paid}):
                for a in present:
                    if not base[q,previous[a]]:
                        continue
                    choices=[b for b in present if not base[q,previous[b]] and (q,b) not in seen]
                    if not choices:
                        continue
                    s=source[q,loc[a]]
                    b=min(choices,key=lambda b:(abs(source[q,loc[b]]-s),b))
                    z=max(levels[a],levels[b])
                    if z<MASK_MIN:
                        continue
                    out.append((-z,abs(float(source[q,loc[b]]-s)),q,a,b))
        if out:
            intr,_,q,a,b=min(out)
            rows[frame]=dict(frame=frame,q=q,text=texts[q]['query_text'],tracks=[a,b],
                             prior_boundary=True,estimated_intrusion=-intr, novel_outsider=(q,b) not in seen)
        seen.update(paid)
    selected=[]
    # The panel samples deterministic relative time bins after the stream. Each score is causal.
    for _,candidates in sorted(bucket(rows,PER_VIDEO).items()):
        selected.append(min(candidates,key=lambda x:(-x['estimated_intrusion'],x['frame'])))
    assert not guard
    return dict(case=case,clock=h,rows=selected)


def bucket(rows,n):
    result=defaultdict(list)
    if rows:
        first,last=min(rows),max(rows)
        for f,z in rows.items():
            result[n*(f-first)//(last-first+1)].append(z)
    return result


def plan():
    guard=bank.generation_guard()
    started=perf_counter()
    grid={(c['pair'],c['evaluated_video']):c for c in live.cohort('full')}
    s=CLOCK/'before_GT.json'
    clock=bank.read(s)
    jobs=[]
    for pin,h in sorted(clock['units'].items()):
        r=bank.read(Path(pin))
        jobs.append((pin,h,grid[r['direction'],r['video']]))
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(plan_unit,jobs))
    hist=Counter()
    for u in units:
        hist[u['case']['pair']]+=len(u['rows'])
    assert not guard and len(units)==148 and all(hist.values())
    bank.atomic_json(OUT/'plan.json',dict(units=units,clock=live.sha(s),rows=hist,
                                        GT_open_attempts=0,planning_seconds=perf_counter()-started))
    print('panel sealed before GPU',dict(hist),flush=True)


def render(backend,unit):
    case=unit['case']
    d,t,v=case['pair'],case['target'],case['evaluated_video']
    md=live.subset_metadata(t,v)
    data=md['videos'][v]
    obs=np.asarray(data['observations'])
    boxes=boxes_for(md,v)
    lookup={tuple(k):i for i,k in enumerate(obs)}
    frames=by_frame(obs)
    tracks=defaultdict(list)
    for f,tr in obs:
        tracks[tr].append(int(f))
    for seq in tracks.values():
        seq.sort()
    for row in unit['rows']:
        f=row['frame']
        path=Path(data['image_root'])/(f'{f:06d}'+('.jpg' if t=='SportsMOT' else '.png'))
        with Image.open(path) as handle:
            rgb=handle.convert('RGB')
        digest=live.sha(path)
        values={m:[] for m in ARMS}
        ledger=[]
        for tr in row['tracks']:
            box=boxes[lookup[f,tr]]
            w,h=box[2:]-box[:2]
            bbox=SimpleNamespace(frame_id=f,bbox_xyxy=box.tolist())
            history=tracks[tr]
            past=bisect_right(history,f)
            trace=[a for a in history[max(0,past-5):past] if a>=f-6]
            causal=[SimpleNamespace(frame_id=a,bbox_xyxy=boxes[lookup[a,tr]].tolist()) for a in trace]
            peripheral,trail=live._draw_peripheral_frame(rgb,bbox,causal,max_side=448,draw_trail=True)
            standard=live._draw_foveal_crop(rgb,bbox,backend.upstream)
            bounds=backend.upstream['xywh_to_xyxy_with_margin']((*box[:2],w,h),rgb.size,.2,None,8)
            other=boxes[frames[f][obs[frames[f],1]!=tr]]
            a,b=foveal_masks(box,other,bounds)
            raw=np.asarray(standard)
            prompt=live.PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if trail else '',
                                      text=json.dumps(row['text'],ensure_ascii=False))
            for name,arr in zip(ARMS,(raw,intervene(raw,a),intervene(raw,b)),strict=True):
                values[name].append(([peripheral,Image.fromarray(arr)],prompt))
            ledger.append(dict(frames=trace,pixels=int(a.sum()),peripheral_sha=live.sha256(peripheral.tobytes()).hexdigest(),
                               foveal_sha=[live.sha256(values[m][-1][0][1].tobytes()).hexdigest() for m in ARMS]))
        yield dict(row,direction=d,target=t,video=v,image_sha=digest,render=ledger),values


def worker(slot):
    import torch

    bank.configure_worker()
    guard=bank.generation_guard()
    start=perf_counter()
    allocation=bank.read(OUT/'allocation.json')
    path=OUT/'plan.json'
    assert live.sha(path)==allocation['plan']
    plan=bank.read(path)
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    assert backend.weight_sha==bank.EXPECTED_WEIGHT_SHA
    done,batch=[],[]
    count=0
    def fire():
        nonlocal count
        count+=1
        output=[{} for _ in batch]
        for m in ARMS[count%3:]+ARMS[:count%3]:
            x=[q for _,a in batch for q in a[m]]
            result=backend.forward([z[0] for z in x],[z[1] for z in x])
            for i,o in enumerate(output):
                o[m]=result[2*i:2*i+2]
        for (r,_),o in zip(batch,output,strict=True):
            assert len({tuple(x['visual_tokens'] for x in a) for a in o.values()})==1
            assert len({tuple(x['input_tokens'] for x in a) for a in o.values()})==1
            done.append(dict(r,measurements=o))
        batch.clear()
    for i in allocation['shards'][slot]:
        for row in render(backend,plan['units'][i]):
            batch.append(row)
            if len(batch)==2:
                fire()
    if batch:
        fire()
    stamp=backend.seal_frozen()
    teacher.close()
    assert stamp['frozen_parameters_unchanged'] and stamp['forward_batches']==count*len(ARMS) and not guard
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(rows=done,plan=allocation['plan'],teacher=stamp,
        GT_open_attempts=0,peak=torch.cuda.max_memory_allocated(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        wall=perf_counter()-start))
    print(slot,len(done),flush=True)


def launch():
    guard=bank.generation_guard()
    path=OUT/'plan.json'
    plan=bank.read(path)
    start=perf_counter()
    cards,snap=bank.admit()
    a=OUT/'allocation.json'
    if not a.exists():
        work=[i for i,u in enumerate(plan['units']) if u['rows']]
        assert cards and len(work)>=len(cards)
        shards=[[] for _ in cards]
        load=[0]*len(shards)
        for i in sorted(work,key=lambda k:-len(plan['units'][k]['rows'])):
            j=min(range(len(load)),key=lambda k:(load[k],k))
            load[j]+=len(plan['units'][i]['rows'])
            shards[j].append(i)
        bank.atomic_json(a,dict(shards=shards,plan=live.sha(path),snapshot=snap,cards=cards))
    allocation=bank.read(a)
    assert allocation['plan']==live.sha(path)
    files=[OUT/f'worker_{i}.json' for i in range(len(allocation['shards']))]
    todo=[i for i,path in enumerate(files) if not path.exists()]
    assert len(todo)<=len(cards)
    def run(slot,gpu):
        with (OUT/f'worker_{slot}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_foveal_surround','worker',str(slot)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),check=True,stdout=log,stderr=subprocess.STDOUT)
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(lambda t:run(*t),zip(todo,cards)))
    observed=set()
    total=0
    for f in files:
        w=bank.read(f)
        assert not w['GT_open_attempts'] and w['plan']==allocation['plan']
        assert w['teacher']['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
        total+=len(w['rows'])
        for r in w['rows']:
            assert max(max(x['frames']) for x in r['render'])<=r['frame']
            observed.add((r['direction'],r['video'],r['frame'],r['q']))
    assert len(observed)==total==sum(plan['rows'].values()) and not guard
    bank.atomic_json(OUT/'before_GT.json',dict(files={str(f):live.sha(f) for f in files},plan=allocation['plan'],
                     GT_open_attempts=0,rows=total,seconds=perf_counter()-start))
    print('responses sealed',total,flush=True)


def summarize():
    from scripts.a800_face_proxy_risk import truth

    src=OUT/'before_GT.json'
    s=bank.read(src)
    assert not s['GT_open_attempts'] and s['plan']==live.sha(OUT/'plan.json')
    data=defaultdict(list)
    costs=defaultdict(Counter)
    logs=[]
    for f,h in s['files'].items():
        assert live.sha(f)==h
        rec=bank.read(Path(f))
        logs.append({k:rec[k] for k in ('gpu','wall','peak','teacher')})
        for row in rec['rows']:
            data[row['direction'],row['video']].append(row)
            for m,readouts in row['measurements'].items():
                costs[m].update(requests=len(readouts),visual_tokens=sum(x['visual_tokens'] for x in readouts),
                                input_tokens=sum(x['input_tokens'] for x in readouts),
                                forward_seconds=sum(x['batch_forward_seconds']/x['batch_size'] for x in readouts))
    groups=defaultdict(dict)
    for (d,v),rows in sorted(data.items()):
        t=PAIRS[d][1]
        md=live.subset_metadata(t,v)
        obs=np.asarray(md['videos'][v]['observations'])
        key={tuple(a):int(i) for i,a in enumerate(obs)}
        gt=truth(md,t,v)
        totals,arms=Counter(),defaultdict(Counter)
        for r in rows:
            y=gt[r['q'],[key[r['frame'],tr] for tr in r['tracks']]].astype(int)
            mixed=int(y[0]!=y[1])
            render=any(a['pixels'] for a in r['render'])
            totals.update(pairs=1,mixed=mixed,positive=int(y.sum()),negative=2-int(y.sum()),
                          masked_pairs=int(render),masked_mixed=int(render and mixed),outsider_TP=int(y[1]))
            for m in ARMS:
                x=np.array([a['yes_probability_fp32'] for a in r['measurements'][m]])
                pick=int(y[x.argmax()])
                c=arms[m]
                c.update(rank=(.5 if x[0]==x[1] else pick) if mixed else 0,
                         hit=pick,TP=int((y*(x>.5)).sum()),FP=int(((1-y)*(x>.5)).sum()),
                         brier=float(((x-y)**2).sum()),active_rank=(.5 if x[0]==x[1] else pick) if render and mixed else 0,outsider_rank=int(x[1]>x[0] and y[1]==1),
                         outsider_harm=int(x[1]>x[0] and y[1]==0 and y[0]==1))
        groups[d][v]=(totals,dict(arms))
    results,replicates={},defaultdict(list)
    for d,videos in sorted(groups.items()):
        count,arm=Counter(),defaultdict(Counter)
        clusters=defaultdict(lambda:np.zeros((4,)))
        for v,(totals,rows) in videos.items():
            count.update(totals)
            for m,c in rows.items():
                arm[m].update(c)
            cluster=live.recording(v) if PAIRS[d][1]=='SportsMOT' else v
            clusters[cluster]+=np.array([totals['mixed'],*(rows[m]['rank'] for m in ARMS)])
        a=np.stack(list(clusters.values()))
        boot=a[np.random.RandomState(0).randint(len(a),size=(2000,len(a)))].sum(1)
        effects={}
        for control in ('BASE','SHAM'):
            delta=(boot[:,2]-boot[:,1+ARMS.index(control)])/np.maximum(boot[:,0],1)
            point=(arm['SURROUND']['rank']-arm[control]['rank'])/count['mixed'] if count['mixed'] else None
            effects[control]=dict(point=point,interval=np.quantile(delta,[.025,.975]).tolist() if len(a)>4 else None)
            if point is not None:
                replicates[control].append(delta)
        results[d]=dict(values=arm,totals=count,videos=len(videos),pairs=effects)
    macro={}
    for m in ('BASE','SHAM'):
        points=[r['pairs'][m]['point'] for r in results.values()]
        if any(v is None for v in points):
            macro[m]=dict(point=None,interval=None,positive=sum(v is not None and v>0 for v in points))
        else:
            macro[m]=dict(point=float(np.mean(points)),interval=np.quantile(np.mean(replicates[m],0),[.025,.975]).tolist(),
                          positive=sum(v>0 for v in points))
    support=sum(r['totals']['positive'] for r in results.values())
    tpr={m:sum(r['values'][m]['TP'] for r in results.values())/max(1,support) for m in ARMS}
    eligible=all(macro[m]['point'] is not None and macro[m]['interval'][0]>0 for m in ('BASE','SHAM'))
    passed=eligible and macro['BASE']['point']>=.03 and macro['BASE']['positive']>=4 and tpr['SURROUND']>=tpr['BASE']-.02
    bank.atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,promote=bool(passed),true_positive_rates=tpr,
        directions=results,costs=costs,workers=logs,seal=live.sha(src),panel=s['plan'],
        wall_acquisition=s['seconds'],GT_open_attempts=0))
    print('CALIBRATED PANEL',macro,'TPR',tpr,'promote=',passed,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['contract','plan','launch','worker','summarize'])
    ap.add_argument('slot',type=int,nargs='?')
    args=ap.parse_args()
    worker(args.slot) if args.phase=='worker' else globals()[args.phase]()
