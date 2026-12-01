"""Offline upper certificates for immutable tracker IDs and for a fixed within-frame ranking."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_conditional_transfer import OUT,PUBLIC,PAIRS,RAW,cases,metadata,read,file_sha,atomic_json

ALPHA=np.arange(1,20,dtype=float)/20
GRID=np.linspace(0,1,501)


def dual(weight,cost):
    free=cost==0
    base=weight[free].sum()
    w=weight[~free]
    f=cost[~free]
    if not len(f):
        return np.full(len(GRID),base)
    order=np.argsort(w/f)
    ratio=(w/f)[order]
    after=np.searchsorted(ratio,GRID,side='right')
    sum_w=np.r_[np.cumsum(w[order][::-1])[::-1],0.]
    sum_f=np.r_[np.cumsum(f[order][::-1])[::-1],0.]
    return base+sum_w[after]-GRID*sum_f[after]


def certificate(cost_curves,gt_total):
    assert gt_total>0
    unconstrained=np.minimum(1,cost_curves[:,0]/gt_total)
    # The positive slack keeps the certificate conservative in floating point.
    passes=cost_curves+1e-10*gt_total <= gt_total*GRID[None,:]
    upper=np.array([GRID[np.flatnonzero(row)[0]] if row.any() else 1. for row in passes])
    upper=np.minimum(np.minimum(1,unconstrained+1e-10),upper)
    return dict(any_selection_HOTA_upper=float(100*np.sqrt(np.minimum(1,unconstrained+1e-10)).mean()),
                prefix_HOTA_upper=float(100*np.sqrt(upper).mean()),prefix_ratio_upper=upper.tolist(),
                any_ratio_upper=unconstrained.tolist(),GT_Dets=int(gt_total))


def episode(gt,ignored,pad,candidate_box,track,score):
    g=len(gt)
    result=np.zeros((19,len(GRID)))
    if not g:
        return result
    frames=gt[:,0].astype(int)
    gid,gi=np.unique(gt[:,1],return_inverse=True)
    freq=np.bincount(gi)
    assert len(np.unique(gt[:,:2],axis=0))==g
    candidates=pad[frames]
    boxes=candidate_box[candidates]
    xy=gt[:,None,2:4]
    wh=gt[:,None,4:6]
    lo=np.maximum(xy,boxes[:,:,:2])
    hi=np.minimum(xy+wh,boxes[:,:,:2]+boxes[:,:,2:])
    inter=np.maximum(0,hi-lo).prod(2)
    area=wh.prod(2)+boxes[:,:,2:].prod(2)-inter
    iou=inter/np.maximum(area,np.finfo(float).tiny)
    idx,col=np.nonzero(iou>=ALPHA[0]-1e-9)
    if not len(idx):
        return result
    ov=iou[idx,col]
    ranks=np.argsort(np.argsort(-score[pad],axis=1,kind='stable'),axis=1)
    rank=ranks[frames[idx],col]
    physical=track[candidates[idx,col]]
    nt=int(track.max())+1
    pairs=gi[idx]*nt+physical
    for ai,a in enumerate(ALPHA):
        ok=ov>=a-1e-9
        r=idx[ok]
        at=rank[ok]
        code=pairs[ok]
        if not len(r):
            continue
        potential=np.bincount(code)
        weight=np.zeros(g)
        np.maximum.at(weight,r,potential[code]/freq[gi[r]])
        first=np.full(g,pad.shape[1],int)
        np.minimum.at(first,r,at)
        reachable=first<pad.shape[1]
        f=frames[reachable]
        matchable_per_frame=np.bincount(f,minlength=len(pad))
        any_edge=np.zeros(pad.shape,bool)
        any_edge[frames[r],at]=True
        k=first[reachable]
        no_edge=k+1-np.cumsum(any_edge,axis=1)[f,k]
        penalty=np.maximum(0,no_edge-ignored[f])/matchable_per_frame[f]
        result[ai]=dual(weight[reachable],penalty)
    return result


def contract():
    gt=np.array([[t,10,0,0,5,5] for t in range(1,5)],float)
    box=np.array([[8,8,2,2],[0,0,5,5]]*4+[[0,0,0,0]],float)
    ids=np.array([3,0,3,0,3,1,3,1,4])
    pad=np.array([[8,8],[0,1],[2,3],[4,5],[6,7]])
    out=episode(gt,np.zeros(5),pad,box,ids,np.array([2.,1.]*4+[-np.inf]))
    result=certificate(out,4)
    assert 70.7106<result['any_selection_HOTA_upper']<70.711
    assert 50<=result['prefix_HOTA_upper']<=50.21
    exempt=episode(gt,np.ones(5),pad,box,ids,np.array([2.,1.]*4+[-np.inf]))
    assert np.isclose(certificate(exempt,4)['prefix_HOTA_upper'],result['any_selection_HOTA_upper'])
    print('PASS exact split-track case and conservative distractor discount')


def one(case, rank_data=None):
    pair,v=case['pair'],case['evaluated_video']
    target=PAIRS[pair][1]
    bank=metadata(target)['videos'][v]
    rows=np.array([list(map(float,l.split(',')[:6])) for l in bank['lines']])
    fs=rows[:,0].astype(int)
    _,ids=np.unique(rows[:,1],return_inverse=True)
    eps=[e for e in metadata(target)['episodes'] if e['video_id']==v]
    nf=max(max(e['frame_count'] for e in eps),int(fs.max()))+1
    nt=np.bincount(fs).max()
    sentinel=len(fs)
    pad=np.full((nf,nt),sentinel,int)
    for t in np.unique(fs):
        idx=np.flatnonzero(fs==t)
        pad[t,:len(idx)]=idx
        assert len(np.unique(ids[idx]))==len(idx)
    boxes=np.vstack([rows[:,2:6],np.zeros(4)])
    track=np.r_[ids,ids.max()+1]
    if rank_data is None:
        src=RAW/pair/v
        orig=read(src/'sealed.json')
        direct=next(t for t in orig['tasks'] if t['method']=='DIRECT')
        done=read(Path(direct['folder'])/'official_completion.json')
        assert file_sha(src/'scores.npy')==orig['scores_sha']
        scores=np.load(src/'scores.npy',mmap_mode='r')
    else:
        score_file, expected_sha, official_receipt=rank_data
        assert file_sha(score_file)==expected_sha
        scores=np.load(score_file,mmap_mode='r')
        done=read(official_receipt)
    assert scores.shape==(len(eps),len(fs))
    gtbase=gt_root(target)/'gt_template'/v
    curves=np.zeros((19,len(GRID)))
    G=0
    for q,e in enumerate(eps):
        path=gtbase/e['expression_id']/'gt.txt'
        data=path.read_text().strip()
        if not data:
            continue
        raw=np.array([[float(x) for x in l.split(',')[:8]] for l in data.splitlines()])
        keep=(raw[:,6].astype(int)!=0)&(raw[:,7].astype(int)==1)
        assert np.all((raw[:,0]>=0)&(raw[:,0]<nf))
        ignored=np.bincount(raw[~keep,0].astype(int),minlength=nf)
        curves+=episode(raw[keep],ignored,pad,boxes,track,np.r_[scores[q],-np.inf])
        G+=int(keep.sum())
    assert G==int(done['metrics']['GT_Dets'])
    if G:
        assert certificate(curves,G)['prefix_HOTA_upper']+1e-7>=done['HOTA_unrounded']
    return pair,v,G,curves


def main():
    contract()
    # No search uses these GT calculations. Begin only after all original rankings and the new replays are sealed.
    master=OUT/'replay'/'all_sealed_before_GT.json'
    assert len(read(master)['units'])==148
    summed={p:np.zeros((19,len(GRID))) for p in PAIRS}
    total={p:0 for p in PAIRS}
    units={}
    with ProcessPoolExecutor(8) as pool:
        for pair,v,G,curves in pool.map(one,cases()):
            summed[pair]+=curves
            total[pair]+=G
            values=certificate(curves,G) if G else dict(GT_Dets=0)
            units[pair+'/'+v]={k:x for k,x in values.items() if k not in ('prefix_ratio_upper','any_ratio_upper')}
    result={p:certificate(summed[p],total[p]) for p in PAIRS}
    atomic_json(PUBLIC/'face_fixed_mot_upper_bound_20261201.json',dict(results=result,units=units,
                original_rank='RAW/DIRECT',new_teacher_calls=0,offline_uses_GT=True,
                prerequisite_sha=file_sha(master),ratio_grid_step=float(GRID[1])))


if __name__=='__main__':
    main()
