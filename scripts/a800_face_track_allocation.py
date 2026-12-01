"""Test how far the first verified identity can influence an otherwise frozen roster."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
from scripts.a800_face_visual_conjunction import PAIRS,EDGE,STRICT,MENU,task,cohort,read,file_sha,atomic_json,generation_guard,subset_metadata,seal_mask,verify_predictions
from scripts.a800_face_identity_edge_full import official_part

OUT=MENU.parent/'face_track_allocation_20261201'
LIVE=('LOCAL','FIRST','LAST')
IDEAL=('PAID','ENTRY','ANY_TIME')


def input_data(c):
    d,t,v=c['pair'],c['target'],c['evaluated_video']
    md=subset_metadata(t,v);bank=md['videos'][v];obs=np.array(bank['observations'])
    menu=MENU/'proposals'/d/v;seal=read(menu/'seal.json')
    assert seal['gt']==0 and read(MENU/'sealed.json')['units'][str(menu)]==file_sha(menu/'seal.json')
    assert file_sha(menu/'masks.npz')==seal['sha']
    with np.load(menu/'masks.npz') as ar:base=ar['a']
    questions=EDGE/'RSI'/d/v/'actions.json';assert file_sha(questions)==seal['action_sha']
    by=defaultdict(list);qi={e['expression_id']:q for q,e in enumerate(md['episodes'])}
    for a in read(questions):
        assert max(a['causal_frames'])<=a['frame_id']
        by[qi[a['query_id']],a['track_id']].append((a['frame_id'],a['probability']))
    columns={}
    for tr in np.unique(obs[:,1]):
        ix=np.flatnonzero(obs[:,1]==tr);ix=ix[np.argsort(obs[ix,0])]
        assert np.all(np.diff(obs[ix,0])>0)
        columns[int(tr)]=ix
    return md,obs,base,by,columns


def live_masks(base,obs,paid,cols):
    masks={m:base.copy() for m in LIVE};cover=np.zeros_like(base)
    for (q,tr),events in paid.items():
        ix=cols[tr];times=obs[ix,0]
        frame=np.array([f for f,_ in events],int);prob=np.array([p for _,p in events])
        assert np.all(np.diff(frame)>0)
        pos=np.searchsorted(times,frame);np.testing.assert_array_equal(times[pos],frame)
        where=np.searchsorted(frame,times,side='right')-1;known=where>=0
        cover[q,ix[known]]=True
        masks['LOCAL'][q,ix[pos]]=np.where(prob==.5,base[q,ix[pos]],prob>.5)
        if prob[0]!=.5:masks['FIRST'][q,ix[known]]=prob[0]>.5
        p=prob[where[known]]
        masks['LAST'][q,ix[known]]=np.where(p==.5,base[q,ix[known]],p>.5)
    return masks,cover


def prepare(c):
    guard=generation_guard();d,t,v=c['pair'],c['target'],c['evaluated_video']
    md,obs,base,paid,cols=input_data(c);start=time.perf_counter()
    dest=OUT/'live'/d/v;dest.mkdir(parents=True,exist_ok=True)
    masks,cover=live_masks(base,obs,paid,cols)
    f=dest/'coverage.npz';np.savez_compressed(f,cover=cover)
    tasks=[]
    for m,mask in masks.items():
        assert not np.any((mask!=base)&~cover)
        folder=dest/m
        seal_mask(folder,md,mask.ravel(),target=t,model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder);tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,seconds=time.perf_counter()-start,coverage=file_sha(f),rows=base.size,
                 covered=int(cover.sum()),paid=sum(map(len,paid.values())),pairs=len(paid),all_pairs=len(base)*len(cols),gt=len(guard)))
    return str(dest),file_sha(dest/'sealed.json'),tasks


def suffix_gains(y,b):
    error=(y!=b).astype(np.int64)
    return np.cumsum(
        np.column_stack((error-y,error-(~y)))[::-1],axis=0)[::-1]


def optimum(gains,start=None):
    if start is None:
        pos,bit=np.unravel_index(gains.argmax(),gains.shape)
    else:
        pos=start;bit=int(gains[pos].argmax())
    return int(gains[pos,bit]),int(pos),int(bit)


def contract():
    for n in range(1,5):
        for ybits in product((False,True),repeat=n):
            for bbits in product((False,True),repeat=n):
                y=np.array(ybits);b=np.array(bbits);z=suffix_gains(y,b)
                for i,bit in product(range(n),(0,1)):
                    value=(b[i:]!=y[i:]).sum()-(bit!=y[i:]).sum()
                    assert z[i,bit]==value
                assert optimum(z)==min(((int(z[i,bit]),i,bit) for i,bit in product(range(n),(0,1))),key=lambda x:(-x[0],x[1],x[2]))
    # Exactly B=2 disjoint track-query choices, with arbitrary activation times.
    rng=np.random.RandomState(17)
    for _ in range(10):
        y=rng.rand(3,4)>.5;b=rng.rand(3,4)>.5
        gains=[suffix_gains(t,p) for t,p in zip(y,b)]
        greedy=sum(sorted((max(0,optimum(z)[0]) for z in gains),reverse=True)[:2])
        choices=[(0,0,0),*((1,i,k) for i,k in product(range(4),(0,1)))]
        brute=max(sum(gains[j][i,k] for j,(act,i,k) in enumerate(row) if act)
                  for row in product(choices,repeat=3) if sum(s[0] for s in row)<=2)
        assert greedy==brute


def oracle(c):
    from scripts.a800_face_identity_edge_bound import episode
    from scripts.a800_face_proxy_risk import truth
    from scripts.a100_mechanism_offline import gt_root
    d,t,v=c['pair'],c['target'],c['evaluated_video']
    md,obs,base,paid,cols=input_data(c)
    live=OUT/'live'/d/v;claim=read(live/'sealed.json')
    assert read(OUT/'before_GT.json')['units'][str(live)]==file_sha(live/'sealed.json')
    assert file_sha(live/'coverage.npz')==claim['coverage']
    with np.load(live/'coverage.npz') as ar:cover=ar['cover']
    y=truth(md,t,v);budget=claim['paid']
    lists={m:[] for m in IDEAL}
    for q,ep in enumerate(md['episodes']):
        for tr,idx in cols.items():
            g=suffix_gains(y[q,idx],base[q,idx])
            start=int(np.searchsorted(obs[idx,0],paid[q,tr][0][0])) if (q,tr) in paid else None
            for m in IDEAL:
                if m=='PAID' and start is None:continue
                val,i,b=optimum(g,start if m=='PAID' else 0 if m=='ENTRY' else None)
                if val>0:lists[m].append((-val,ep['expression_id'],tr,q,i,b))
    receipts=[];stats={};out=OUT/'oracle'/d/v
    out.mkdir(parents=True,exist_ok=True)
    initial=int((base!=y).sum())
    bank=md['videos'][v];raw=np.array([row.split(',')[:6] for row in bank['lines']],float)
    fs=raw[:,0].astype(int);_,ids=np.unique(raw[:,1],return_inverse=True)
    nf=max(fs.max(),max(x['frame_count'] for x in md['episodes']))+1
    pad=np.full((nf,np.bincount(fs).max()),len(raw),int)
    for f in np.unique(fs):
        i=np.flatnonzero(fs==f);pad[f,:len(i)]=i
    boxes=np.vstack((raw[:,2:6],np.zeros(4)))
    from scripts.a800_face_predicate_ceiling import matrices
    fixed=matrices(Path(task(STRICT/d/v,'STRICT')['folder']))
    upper=np.zeros((2,19));ng=0;gt_opens=0
    for q,ep in enumerate(md['episodes']):
        file=gt_root(t)/'gt_template'/v/ep['expression_id']/'gt.txt'
        arr=np.array([x.split(',')[:8] for x in file.read_text().splitlines() if x.strip()],float).reshape(-1,8)
        gt_opens+=1
        if cover[q].any():
            st,g=episode(arr,fs,ids,boxes,pad,base[q],cover[q]);upper+=st[1];ng+=g
        else:
            upper+=fixed[v+'+'+ep['expression_id']]
            ng+=int(np.count_nonzero((arr[:,6]!=0)&(arr[:,7]==1)))
    for m,ll in lists.items():
        mask=base.copy();ll=sorted(ll)[:budget];total=0
        for neg,_,tr,q,i,b in ll:mask[q,cols[tr][i:]]=bool(b);total-=neg
        assert initial-int((mask!=y).sum())==total
        if m=='PAID':assert not np.any((mask!=base)&~cover)
        dst=out/m
        seal_mask(dst,md,mask.ravel(),target=t,model=PAIRS[d][0],method=m,status='SEALED_ORACLE_AFTER_GT',
                  GT_open_attempts=gt_opens,extra=dict(offline_oracle_uses_GT=True,matched_gt_files=len(md['episodes']),truth_source='sealed candidate one-to-one GT'))
        stats[m]=dict(reduction=total,switches=len(ll),sha=file_sha(dst/'predictions_seal.json'))
        receipts.append(dict(folder=str(dst),method=m,pair=d,video=v))
    assert stats['ANY_TIME']['reduction']>=max(stats['ENTRY']['reduction'],stats['PAID']['reduction'])
    atomic_json(out/'sealed.json',dict(upper=upper.tolist(),source=file_sha(live/'sealed.json'),stats=stats,initial=initial,GT=ng,tasks=receipts))
    return str(out),file_sha(out/'sealed.json'),receipts


def batch(name,fn):
    contract()
    with ProcessPoolExecutor(12) as pool:rows=list(pool.map(fn,cohort('full')))
    assert len(rows)==148
    atomic_json(OUT/name,dict(units={d:h for d,h,_ in rows},tasks=[t for _,_,ts in rows for t in ts]))


def evaluate_oracle():
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    seal=OUT/'oracle_seal.json';master=read(seal)
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    with ProcessPoolExecutor(14) as pool:paths=list(pool.map(oracle_evaluate,master['tasks']))
    atomic_json(OUT/'oracle_official.json',dict(source=file_sha(seal),
                official={p:file_sha(Path(p)/'official_completion.json') for p in paths}))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='live':batch('before_GT.json',prepare)
    elif mode=='oracle':batch('oracle_seal.json',oracle)
    elif mode=='evaluate':official_part(OUT/'before_GT.json',OUT/'live_official.json')
    elif mode=='eval_oracle':evaluate_oracle()
