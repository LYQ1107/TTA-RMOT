"""Post-seal HOTA witnesses and fractional upper bounds for a fixed two-roster menu."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import numpy as np

from scripts.a800_face_roster_choice import OUT,STRICT,PAIRS,task,cohort,read,file_sha,atomic_json,subset_metadata
from scripts.a800_face_predicate_ceiling import ROOT as DONOR,matrices,hota,seal_mask,oracle_evaluate,PUBLIC,table
from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_mot_hota_bound import GRID,ALPHA,dual

MODES=('FRAME','PAID')


def envelope(num,fp):
    """Supremum of sum(N-lambda*FP) with an independent binary choice per group."""
    j=np.arange(num.shape[1])
    low=np.argmin(fp,axis=0);hi=1-low
    x=num[low,j];f=fp[low,j]
    dx=num[hi,j]-x;df=fp[hi,j]-f
    good=dx>0
    return x.sum()-GRID*f.sum()+dual(dx[good],df[good])


def grouped(values,bins):
    return np.stack([np.bincount(bins,weights=x,minlength=int(bins.max())+1) for x in values])


def masks_f1(a,b,y,gt_counts,fs,bins):
    options=np.stack([a,b])
    n=len(bins)
    sel=np.stack([np.bincount(fs,x,minlength=n) for x in options])
    tp=np.stack([np.bincount(fs,x&y,minlength=n) for x in options])
    def picks(tp,sel,g):
        den=sel+g
        f1=np.divide(2*tp,den,out=np.ones_like(tp),where=den>0)
        return f1[1]>f1[0]+1e-12
    full=picks(tp,sel,gt_counts)
    segments=picks(grouped(tp,bins),grouped(sel,bins),np.bincount(bins,gt_counts))
    segments[0]=False
    return [np.where(switch[fs],b,a) for switch in (full,segments[bins])]


def bounds(gt,ignore,gt_counts,fs,tid,pad,boxes,bins,a,b,actual_a):
    n=len(bins);g=len(gt);options=np.stack((a,b))
    counts=np.stack([np.bincount(fs,x,minlength=n) for x in options])
    union=(a|b);curves=np.zeros((2,len(ALPHA),len(GRID)))
    forced=np.array([np.array_equal(a,b),np.all((a==b)|(bins[fs]==0))])
    if g:
        frame=gt[:,0].astype(int);_,gi=np.unique(gt[:,1],return_inverse=True);freq=np.bincount(gi)
        candidates=pad[frame];rect=boxes[candidates];xy=gt[:,None,2:4];wh=gt[:,None,4:6]
        lengths=(np.minimum(xy+wh,rect[:,:,:2]+rect[:,:,2:])-np.maximum(xy,rect[:,:,:2])).clip(0)
        intersection=lengths.prod(2)
        iou=intersection/(wh.prod(2)+rect[:,:,2:].prod(2)-intersection).clip(1e-20)
        row,col=np.nonzero(iou>=ALPHA[0]-1e-9)
        ov=iou[row,col];cand=candidates[row,col]
        assert (cand<len(fs)).all()
        ok=union[cand];row,ov,cand=row[ok],ov[ok],cand[ok]
        codes=gi[row]*(tid.max()+1)+tid[cand]
    for j,alpha in enumerate(ALPHA):
        num=np.zeros((2,n));fp=counts.copy()
        if g:
            ok=ov>=alpha-1e-9;r=row[ok];c=cand[ok];code=codes[ok]
            if len(code):
                potential=np.bincount(code)[code]/freq[gi[r]]
                for i,opt in enumerate(options):
                    e=opt[c];r1,c1=r[e],c[e];z=potential[e]
                    u=np.zeros(g);v=np.zeros(len(fs))
                    np.maximum.at(u,r1,z);np.maximum.at(v,c1,z)
                    num[i]=np.minimum(np.bincount(frame,u,minlength=n),np.bincount(fs,v,minlength=n))
                    touched=np.bincount(fs[v>0],minlength=n)
                    fp[i]-=np.minimum(touched,gt_counts)
        fp=np.maximum(0,fp-ignore)
        for m,static in enumerate(forced):
            if static:
                # This entire video-expression reproduces A. Its exact sufficient
                # statistics stay additive when the other expressions change.
                curves[m,j]=actual_a[0,j]-GRID*(actual_a[1,j]-g)
            elif m==0:
                curves[m,j]=envelope(num,fp)
            else:
                ni=grouped(num,bins);fi=grouped(fp,bins)
                ni[1,0]=ni[0,0];fi[1,0]=fi[0,0]
                curves[m,j]=envelope(ni,fi)
    return curves,forced


def contract():
    rng=np.random.RandomState(17)
    for n in range(1,7):
        num=rng.rand(2,n);fp=rng.randint(0,4,(2,n))
        best=np.max([num[z,np.arange(n)].sum()-GRID*fp[z,np.arange(n)].sum()
                     for choice in product(range(2),repeat=n) for z in [list(choice)]],axis=0)
        np.testing.assert_allclose(envelope(num,fp),best,atol=1e-12)
    a=np.array([1,0,1,0],bool);y=~a
    f=np.array([1,1,2,2]);b=np.array([0,0,1]);gt=np.array([0,1,1])
    left,right=masks_f1(a,~a,y,gt,f,b)
    assert np.array_equal(left,y) and np.array_equal(right,[1,0,0,1])


@lru_cache(maxsize=None)
def donor():
    return {x['folder']:x for x in read(DONOR/'oracle_seal.json')['tasks']}


def unit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    dst=OUT/'oracle'/p/v;dst.mkdir(exist_ok=True,parents=True)
    src=OUT/'proposals'/p/v;master=read(OUT/'sealed.json')
    assert master['units'][str(src)]==file_sha(src/'seal.json')
    claim=read(src/'seal.json');assert claim['gt']==0 and file_sha(src/'masks.npz')==claim['sha']
    md=subset_metadata(t,v);bank=md['videos'][v]
    raw=np.array([list(map(float,l.split(',')[:6])) for l in bank['lines']])
    fs=raw[:,0].astype(int);_,tid=np.unique(raw[:,1],return_inverse=True)
    nf=max(int(fs.max()),max(e['frame_count'] for e in md['episodes']))+1
    pad=np.full((nf,np.bincount(fs).max()),len(fs),int)
    for frame in np.unique(fs):
        ix=np.flatnonzero(fs==frame);pad[frame,:len(ix)]=ix
    boxes=np.vstack((raw[:,2:6],np.zeros(4)))
    obs={line:i for i,line in enumerate(bank['lines'])}
    src_truth=DONOR/'oracle'/t/v
    truth=read(src_truth/'predictions_seal.json')
    assert file_sha(src_truth/'predictions_seal.json')==donor()[str(src_truth)]['pred']
    ep_rows={x['expression']:x for x in truth['episodes']}
    with np.load(src/'masks.npz') as data:
        a,b,bins=data['a'],data['b'],data['bins']
        # KITTI score and action clocks use raw image indices, while TrackEval uses MOT frame numbers.
        assert np.array_equal(data['frames']+int(t=='KITTI-V2'),fs)
        assert np.array_equal(np.asarray(bank['observations'])[:,1],raw[:,1])
    fixed_stats=matrices(Path(task(STRICT/p/v,'STRICT')['folder']))
    masks=np.zeros((2,*a.shape),bool);curves=np.zeros((2,19,len(GRID)));total=0;fixed=np.zeros(2,int)
    for q,ep in enumerate(md['episodes']):
        name=ep['expression_id'];f=gt_root(t)/'gt_template'/v/name/'gt.txt'
        d=np.array([l.split(',')[:8] for l in f.read_text().splitlines() if l.strip()],float).reshape(-1,8)
        valid=(d[:,6]!=0)&(d[:,7]==1);gt=d[valid];total+=len(gt)
        counts=np.bincount(gt[:,0].astype(int),minlength=nf);ignore=np.bincount(d[~valid,0].astype(int),minlength=nf)
        inc=np.zeros(nf,int)
        # The sealed bins apply to candidate frames. Empty frames inherit the
        # preceding bin; no question can be asked about a missing candidate.
        inc[fs]=bins[q];inc=np.maximum.accumulate(inc);assert np.array_equal(inc[fs],bins[q])
        e=ep_rows[name];f=Path(e['prediction_path']);assert file_sha(f)==e['prediction_sha256']
        y=np.zeros(len(fs),bool);y[[obs[l] for l in f.read_text().splitlines()]]=True
        masks[:,q]=masks_f1(a[q],b[q],y,counts,fs,inc)
        delta,static=bounds(gt,ignore,counts,fs,tid,pad,boxes,inc,a[q],b[q],fixed_stats[v+'+'+name])
        curves+=delta;fixed+=static
    curve=dst/'curves.npz';np.savez_compressed(curve,values=curves)
    tasks=[]
    for m,mask in zip(MODES,masks):
        folder=dst/m
        seal_mask(folder,md,mask.ravel(),target=t,model=PAIRS[p][0],method=m,GT_open_attempts=len(md['episodes']),
            status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,source=claim['sha']))
        tasks.append(dict(pair=p,video=v,method=m,folder=str(folder),sha=file_sha(folder/'predictions_seal.json')))
    rows=int(np.count_nonzero(a!=b))
    atomic_json(dst/'seal.json',dict(curve=file_sha(curve),G=total,fixed=fixed.tolist(),tasks=tasks,changed_rows=rows,
        changeable_paid_rows=int(np.count_nonzero((a!=b)&(bins>0))),queries=len(md['episodes']),calls=claim['questions']))
    return str(dst),file_sha(dst/'seal.json')


def generate():
    contract();master=read(OUT/'sealed.json');assert len(master['units'])==148
    with ProcessPoolExecutor(10) as pool:units=dict(pool.map(unit,cohort('full')))
    atomic_json(OUT/'oracle_seal.json',dict(units=units,source=file_sha(OUT/'sealed.json')))


def official():
    s=read(OUT/'oracle_seal.json');complete=[]
    for d,h in s['units'].items():
        dr=Path(d);assert file_sha(dr/'seal.json')==h
        for t in read(dr/'seal.json')['tasks']:
            assert file_sha(Path(t['folder'])/'predictions_seal.json')==t['sha']
            complete.append(t)
    with ProcessPoolExecutor(14) as pool:done=list(pool.map(oracle_evaluate,complete))
    assert len(done)==296
    atomic_json(OUT/'official.json',dict(tasks=done,source=file_sha(OUT/'oracle_seal.json')))


def report():
    official_claim=read(OUT/'official.json')
    assert official_claim['source']==file_sha(OUT/'oracle_seal.json')
    refs=read(PUBLIC/'face_entailment_20261201.json')['directions']
    ctrl=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    grid=GRID[1]-GRID[0];rows=[];results={}
    for p in PAIRS:
        curves=np.zeros((2,19,len(GRID)));stats=np.zeros((2,2,19));g=0;fixed=np.zeros(2,int)
        changed=available=queries=calls=0
        for d in sorted((OUT/'oracle'/p).iterdir()):
            r=read(d/'seal.json');f=d/'curves.npz';assert file_sha(f)==r['curve']
            with np.load(f) as z:curves+=z['values']
            g+=r['G'];fixed+=r['fixed'];changed+=r['changed_rows'];available+=r['changeable_paid_rows']
            queries+=r['queries'];calls+=r['calls']
            for i,m in enumerate(MODES):
                stats[i]+=sum(matrices(d/m).values())
        actual=list(map(hota,stats))
        upper=[]
        for m in range(2):
            ratio=[]
            for j in range(19):
                valid=np.flatnonzero(curves[m,j]+1e-9*g<=GRID*g)
                ratio.append(float(GRID[valid[0]]) if len(valid) else 1.)
            upper.append(float(100*np.sqrt(ratio).mean()))
        base=refs[p]['metrics']['STRICT']['HOTA'];full=ctrl[p]['reference']['100_SINGLE']['HOTA']
        assert upper[0]+1e-7>=upper[1] and min(upper)>=base
        assert np.all(np.array(actual)<=np.array(upper)+1e-6)
        rows.append([p,base,full,actual[0],upper[0],actual[1],upper[1],upper[1]-full,int(fixed[1]),queries])
        results[p]=dict(witness=actual,upper=upper,parent=base,full_single=full,paid=calls,queries=queries,
                fixed_queries=fixed.tolist(),disagreement_rows=changed,reachable_paid_rows=available,GT=g)
    val=np.array([r[1:8] for r in rows]);rows.append(['六向均值',*val.mean(0),'',''])
    name='face_roster_choice_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=results,rows=rows,grid=grid,uses_GT=True,
                oracle=file_sha(OUT/'oracle_seal.json'),physical_teacher_calls=0))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 两名单比较在实际付费时钟下能到哪里',
        '【GT，仅诊断】在全 148 个方向–视频与 3,506 个表达上，逐帧／逐付费区间用匹配 F1 选一份名单，生成预测后用官方 TrackEval 计算 HOTA。放宽上界容许理想比较者和各阈值独立选择；实际可构造列给出可被这类选择实现的诊断分数。',
        table(['方向','父 STRICT','满费单框','逐帧构造','逐帧上界','原时钟构造','原时钟上界','原时钟上界减满费单框','时钟下名单完全固定的句数','总句数'],rows),
        '原时钟每次只能在同一表达的现有提问帧切换，至下一个提问保持 A 或 B。允许每帧选择可绕过提问预算，仅用来分辨提案不足和覆盖不足。网格保守向上至多 0.002（HOTA 平方比值单位）；关联与可匹配人数的放宽还可能扩大上界。全部 GT 读取发生在两个输入名单和时钟封存以后。全部为开发集。',
        '[口径](face_roster_choice_protocol_20261201.md) · [机器结果](face_roster_choice_20261201.json)'])+'\n')


if __name__=='__main__':globals()[sys.argv[1]]()
