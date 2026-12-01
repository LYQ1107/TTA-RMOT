"""Run a strictly chronological attribute update on each original paid action stream."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.opposed_exchange import Trust
from flex_uda.active.visual_conjunction import Conjunction,contract,visual_features
from scripts.a800_face_roster_choice import OUT as MENU,STRICT,EDGE,PAIRS,cohort,read,file_sha,atomic_json,generation_guard,subset_metadata,metadata,margin_bank,task
from scripts.a800_face_chromatic import Reader
from scripts.a800_face_spatial_factor import countmatch,seal_mask,verify_predictions

OUT=MENU.parent/'face_visual_conjunction_20261201'
MODES=('INDEPENDENT','INTERCEPT','SHARED','SHUFFLED','RECURSIVE','RECURSIVE_AT_PARENT','PARENT_AT_RECURSIVE')


def stack(case):
    t,v=case['target'],case['evaluated_video'];d=case['pair']
    md=subset_metadata(t,v);s=MENU/'proposals'/d/v
    assert read(MENU/'sealed.json')['units'][str(s)]==file_sha(s/'seal.json')
    assert read(s/'seal.json')['sha']==file_sha(s/'masks.npz')
    with np.load(s/'masks.npz') as ar:base=ar['a']
    bank=md['videos'][v];obs=np.array(bank['observations']);boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)
    times=obs[:,0];first=int(times.min())
    pic=Path(bank['image_root'])/(f'{first:06d}'+('.jpg' if t=='SportsMOT' else '.png'))
    with Image.open(pic) as im:size=im.size
    visual=Reader(case);assert np.array_equal(visual.obs,obs)
    assert np.all(visual.times[visual.index]<=times)
    feat=visual_features(obs,boxes,size,visual.hist[visual.index])
    qs=Path(case['temporal_queries']);assert file_sha(qs)==case['temporal_queries_sha256']
    text=read(qs)['queries'];ids=[q['query_id'] for q in text];words=[q['query_text'] for q in text]
    episodes=[e for e in metadata(t)['episodes'] if e['video_id']==v]
    assert ids==[e['expression_id'] for e in episodes]==[e['expression_id'] for e in md['episodes']]
    source=margin_bank(t,PAIRS[d][0]);margin=np.stack([source[e['start']:e['start']+len(obs)] for e in episodes]).astype(float)
    a=EDGE/'RSI'/d/v/'actions.json';assert file_sha(a)==read(a.parent/'sealed.json')['files']['actions.json']
    paid=defaultdict(list);lookup={name:q for q,name in enumerate(ids)}
    for z in read(a):
        assert max(z['causal_frames'])<=z['frame_id']
        paid[z['frame_id']].append((lookup[z['query_id']],z['track_id'],z['probability']))
    ix=np.argsort(times,kind='stable')
    blocks=np.split(ix,np.flatnonzero(np.diff(times[ix]))+1)
    return md,words,feat,obs,base,margin,blocks,paid,visual.sha


def predict(inputs,limit=None,observer=None):
    md,words,x,obs,base,margin,blocks,paid,_=inputs
    models=[Conjunction(words,x.shape[1],False),Conjunction(words,1),Conjunction(words,x.shape[1])]
    trust=Trust();last={}
    upto=blocks if limit is None else blocks[:limit]
    masks={m:np.zeros_like(base) for m in MODES}
    audits=[]
    for ix in upto:
        f=int(obs[ix[0],0]);ids=obs[ix,1];local=x[ix]
        before=base[:,ix];source=margin[:,ix]
        signed=np.where(before,abs(source),-abs(source));prob=expit(signed)
        corrections=[model.correction(local if j!=1 else np.ones((len(ix),1))) for j,model in enumerate(models)]
        mix=trust.weight
        if observer is not None:
            observer(f,ids,ix,last,source,base,corrections[2],mix)
        alt=expit(signed+corrections[2]);combined=prob+mix*(alt-prob)
        def decode(values,midpoint):
            return np.where(values==midpoint,before,values>midpoint)
        permutation=np.argsort(ids,kind='stable');sham=np.empty_like(permutation)
        sham[permutation]=np.roll(permutation,1)
        for m,delta in zip(MODES[:4],[*corrections,corrections[2][:,sham]],strict=True):
            masks[m][:,ix]=decode(signed+delta,0)
        adaptive=decode(combined,.5)
        masks['RECURSIVE'][:,ix]=adaptive
        masks['RECURSIVE_AT_PARENT'][:,ix]=countmatch(adaptive,combined,ids,before)
        masks['PARENT_AT_RECURSIVE'][:,ix]=countmatch(before,prob,ids,adaptive)
        if f in paid:
            qs,tr,answers=np.array(paid[f]).T;qs=qs.astype(int)
            where={tr:j for j,tr in enumerate(ids)}
            js=np.array([where[int(track)] for track in tr])
            old=np.array([last.get(int(track),(-2,-1)) for track in tr])
            prior=source[qs,js].copy()
            common=old[:,0]==f-1
            prior[common]=np.where(base[qs[common],old[common,1]],abs(prior[common]),-abs(prior[common]))
            expected=expit(prior+corrections[2][qs,js])
            for j,model in enumerate(models):
                pred=model.observe(qs,np.ones((len(qs),1)) if j==1 else local[js],prior,answers)
                if j==2:np.testing.assert_allclose(pred,expected,atol=1e-12)
            parent=expit(prior);current=parent+mix*(expected-parent)
            trust.update(parent,expected,answers)
            audits.append(dict(frame=f,n=len(qs),weight=mix,after=trust.weight,
                 base_loss=float(((parent-answers)**2).sum()),shared_loss=float(((expected-answers)**2).sum()),
                 recursive_loss=float(((current-answers)**2).sum()),with_prior_identity=int(common.sum())))
        last={int(tr):(f,int(pos)) for tr,pos in zip(ids,ix,strict=True)}
    return masks,audits


def run(case):
    start=time.perf_counter();guard=generation_guard();d,v,t=case['pair'],case['evaluated_video'],case['target']
    dest=OUT/d/v;dest.mkdir(parents=True,exist_ok=True);inputs=stack(case)
    md,_,_,_,base,_,blocks,paid,pixel_sha=inputs
    masks,events=predict(inputs)
    tasks=[];old=task(STRICT/d/v,'STRICT')
    for m,mask in masks.items():
        if np.array_equal(base,mask):
            tasks.append(dict(old,method=m));continue
        f=dest/m;seal_mask(f,md,mask.ravel(),target=t,model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(f);tasks.append(dict(pair=d,video=v,method=m,folder=str(f)))
    assert not guard and sum(e['n'] for e in events)==sum(len(a) for a in paid.values())
    atomic_json(dest/'sealed.json',dict(parent=old,tasks=tasks,events=events,visual_sha=pixel_sha,
                gt=len(guard),seconds=time.perf_counter()-start))
    return str(dest),file_sha(dest/'sealed.json'),tasks


def prefix(case):
    guard=generation_guard();inputs=stack(case)
    d,v=case['pair'],case['evaluated_video'];n=max(1,len(inputs[6])//2);cut=inputs[6][:n];ix=np.concatenate(cut)
    times=inputs[3][:,0];end=times[ix].max();start=np.flatnonzero(times<=end);new=np.full(len(times),-1,int);new[start]=np.arange(len(start))
    bank=inputs[0]['videos'][v]
    boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)[start]
    first=int(times[start].min())
    image_suffix='.jpg' if case['target']=='SportsMOT' else '.png'
    with Image.open(Path(bank['image_root'])/(f'{first:06d}'+image_suffix)) as im:size=im.size
    visual=Reader(case)
    sample_indices=visual.index[start]
    assert np.all(visual.times[sample_indices]<=times[start])
    features=visual_features(inputs[3][start],boxes,size,visual.hist[sample_indices])
    np.testing.assert_array_equal(features,inputs[2][start])
    truncated=(*inputs[:2],features,inputs[3][start],inputs[4][:,start],inputs[5][:,start],
               [new[b] for b in cut],{f:rows for f,rows in inputs[7].items() if f<=end},inputs[8])
    original,history=predict(inputs);small,log=predict(truncated)
    for m in MODES:np.testing.assert_array_equal(small[m],original[m][:,start])
    assert log==[r for r in history if r['frame']<=end] and not guard
    return dict(pair=d,video=v,checks=small['SHARED'].size*len(MODES),prefix_end=int(end))


def main():
    contract()
    cases=cohort('full');root=OUT;root.mkdir(exist_ok=True)
    if len(sys.argv)>1 and sys.argv[1]=='prefix':
        one=[next(c for c in cases if c['pair']==d) for d in ('C1','C2','C3')]
        with ProcessPoolExecutor(3) as pool:rows=list(pool.map(prefix,one))
        atomic_json(root/'prefix_check.json',dict(units=rows))
    else:
        with ProcessPoolExecutor(10) as pool:units=list(pool.map(run,cases))
        assert len(units)==148
        atomic_json(root/'full_seal.json',dict(units={d:h for d,h,_ in units},tasks=[t for _,_,ts in units for t in ts]))


if __name__=='__main__':main()
