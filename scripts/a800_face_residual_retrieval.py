"""Retrieve unseen candidates with signed, track-held-out frozen PCD memory."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.team_evidence import ProperMixture
from scripts import a800_face_posterior_roster as host
from scripts import a800_face_posterior_roster_transfer as audit
from scripts.a800_face_measurement_tables import table

NAME='face_residual_retrieval_20261203'
OUT=host.OUT.with_name(NAME)
PUBLIC=host.PUBLIC
gaze,read,sha,write=host.gaze,host.read,host.sha,host.write
ARMS=('RAW_AT_BASE','ORTH_AT_BASE','FUSED_AT_BASE','FUSED_NATIVE','BASE_AT_FUSED')
METHODS=('BASE_PRIOR','RAW','ORTH','FUSED')
GROUPS=('ON_POLICY','UNASKED','UNSEEN_PAIR')


def unit_vector(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>1e-5)


def project(features,margin):
    centered=features-features.mean(axis=1,keepdims=True)
    c=margin-margin.mean(axis=1,keepdims=True)
    slope=np.einsum('qn,qnd->qd',c,centered,optimize=False)
    mass=np.einsum('qn,qn->q',c,c,optimize=False)
    slope=np.divide(slope,mass[:,None],out=np.zeros_like(slope),where=mass[:,None]>1e-9)
    residual=centered-c[:,:,None]*slope[:,None,:]
    return centered,residual


class VisualMemory:
    def __init__(self,n_queries,dimension):
        self.mass=np.zeros((2,2,n_queries),dtype=np.int32)
        self.total=np.zeros((2,2,n_queries,dimension),dtype=np.float32)
        self.entries=defaultdict(dict)

    def put(self,q,track,sign,vector):
        previous=self.entries[track].get(q)
        if previous is not None:
            old_sign,old_vector=previous
            self.total[:,old_sign,q]-=old_vector
            self.mass[:,old_sign,q]-=np.any(old_vector,axis=-1)
        self.entries[track][q]=sign,vector.copy()
        self.total[:,sign,q]+=vector
        self.mass[:,sign,q]+=np.any(vector,axis=-1)

    def score(self,features,ids):
        center=unit_vector(self.total)
        good=(self.mass>0).all(axis=1)[:, :, None]
        supported=np.broadcast_to(good,features.shape[:-1]).copy()
        dots=np.einsum('mqnd,mqd->mqn',features,center[:,1]-center[:,0],optimize=False)
        for j,t in enumerate(ids):
            for q,(sign,before) in self.entries.get(t,{}).items():
                v=unit_vector(self.total[:,sign,q]-before)
                adjustment=np.einsum('md,md->m',features[:,q,j],v-center[:,sign,q],optimize=False)
                dots[:,q,j]+=(2*sign-1)*adjustment
                supported[:,q,j]&=self.mass[:,sign,q]>np.any(before,axis=-1)
        supported&=np.any(features,axis=-1)
        return np.where(supported,.5*dots,0.),supported


def calibrated(lr,score,valid):
    mass=valid.sum(axis=2,keepdims=True)
    avg=np.divide(score.sum(axis=2,keepdims=True),mass,out=np.zeros(mass.shape,dtype=score.dtype),where=mass>0)
    var=np.divide(((score-avg)**2*valid).sum(axis=2,keepdims=True),mass,
                  out=np.zeros_like(avg),where=mass>0)
    return expit(lr+1.5*np.tanh(score/np.maximum(.15,np.sqrt(var))))


def replay(obs,base,margin,pcd_at,paid,uniform,dimension):
    events=defaultdict(list)
    for f,q,t,_,value in paid:
        events[f].append((q,t,value))
    uniform_by_frame=defaultdict(list)
    exact={(f,q,t) for f,q,t,*_ in paid}
    for i,f,q,tr in uniform:
        if (f,q,tr) not in exact:
            uniform_by_frame[f].append((i,q,tr))
    memory=VisualMemory(len(base),dimension)
    appeared=defaultdict(set)
    weight,gate=ProperMixture(),ProperMixture()
    forecast=[]
    nominations=[]
    masks={a:np.empty_like(base) for a in ARMS}
    for f,ix in gaze.by_frame(obs).items():
        old,raw=base[:,ix],margin[:,ix]
        ids=obs[ix,1]
        lr=np.where(old,.75,-.75)+.35*np.tanh(raw)
        p0=expit(lr)
        valid=np.zeros((2,*p0.shape),bool)
        p_raw=p_orth=p_new=p0
        current=events.get(f,())
        if current or np.any((memory.mass>0).all(axis=1)):
            raw_x,orth_x=project(pcd_at(ix),raw)
            feature=unit_vector(np.stack((raw_x,orth_x)))
            score,valid=memory.score(feature,ids)
            p_raw,p_orth=calibrated(lr,score,valid)
            mixed=(1.-weight.weight)*p_raw+weight.weight*p_orth
            p_new=p0+gate.weight*(mixed-p0)
        else:
            mixed=p0
        probabilities=(p0,p_raw,p_orth,p_new)
        native=p_new>.5
        fixed=old.sum(axis=1)
        roster_order=raw+(np.ptp(raw,axis=1,keepdims=True)+1.)*old
        for name,p in zip(ARMS[:3],probabilities[1:],strict=True):
            masks[name][:,ix]=host.take(p,old,fixed,ids)
        masks['FUSED_NATIVE'][:,ix]=native
        masks['BASE_AT_FUSED'][:,ix]=host.take(roster_order,old,native.sum(axis=1),ids)
        if valid.any():
            shortlist=(~old)&valid.any(axis=0)
            for j,tr in enumerate(ids):
                known=appeared.get(tr)
                if known:
                    shortlist[list(known),j]=False
            for q in np.flatnonzero(shortlist.sum(axis=1)>=2):
                candidate=np.flatnonzero(shortlist[q])
                nominees=[ix[candidate[np.lexsort((ids[candidate],-p[q,candidate]))[0]]]
                          for p in probabilities]
                nominations.append([int(q),*map(int,nominees)])
        if not current and f not in uniform_by_frame:
            continue
        location={tr:i for i,tr in enumerate(ids)}

        def record(index,q,j,tr):
            forecast.append([index,q,int(ix[j]),q not in appeared.get(tr,()),
                             valid[:,q,j].tolist(),[float(p[q,j]) for p in probabilities]])

        for index,q,tr in uniform_by_frame.get(f,()):
            record(index,q,location[tr],tr)
        for q,tr,p in current:
            j=location[tr]
            record(-1,q,j,tr)
            if valid[:,q,j].all():
                weight.observe(p_raw[q,j],p_orth[q,j],p)
                gate.observe(p0[q,j],mixed[q,j],p)
        # All forecasts and scalar mixture updates above use the frozen frame.
        for q,tr,p in current:
            appeared[tr].add(q)
            if p>=.8 or p<=.2:
                memory.put(q,tr,int(p>=.8),feature[:,q,location[tr]])
    return masks,forecast,np.asarray(nominations,dtype=np.int32).reshape(-1,5),[weight.weight,gate.weight]


def contract():
    x=np.array([[[1.,1.],[2.,1.],[3.,0.]]],dtype='float32')
    m=np.array([[.5,0.,-.5]],dtype='float32')
    raw,orth=project(x,m)
    np.testing.assert_allclose(orth.mean(axis=1),0.,atol=1e-7)
    np.testing.assert_allclose(np.einsum('qn,qnd->qd',m,orth),0.,atol=1e-7)
    np.testing.assert_array_equal(unit_vector(project(x[:,:2],m[:,:2])[1]),0.)
    cache=VisualMemory(1,2)
    cache.put(0,3,1,np.array([[1.,0.],[1.,0.]],np.float32))
    cache.put(0,4,0,np.array([[-1.,0.],[-1.,0.]],np.float32))
    feature=np.array([[[[1.,0.],[1.,0.]]]]*2,np.float32)
    score,valid=cache.score(feature,[3,9])
    np.testing.assert_array_equal(score[:,0],[[0.,1.],[0.,1.]])
    np.testing.assert_array_equal(valid[:,0],[[False,True],[False,True]])
    cache.put(0,3,0,np.array([[1.,0.],[1.,0.]],np.float32))
    assert not cache.score(feature,[3,9])[1].any()
    obs=np.array([(f,tr) for f in range(3) for tr in (3,4,9)])
    bank=np.tile(x,(1,3,1))
    margins=np.tile(m,(1,3))
    base=obs[:,1][None,:]==3
    paid=[(0,0,3,'CROP',.95),(0,0,4,'CROP',.05),(1,0,9,'CROP',.99),(2,0,3,'CROP',.02)]
    full,forecast,_,_=replay(obs,base,margins,lambda i:bank[:,i],paid,[],2)
    short,pre,_,_=replay(obs[:6],base[:,:6],margins[:,:6],lambda i:bank[:,i],paid[:3],[],2)
    assert pre==forecast[:3] and not any(any(r[4]) for r in pre[:2])
    assert pre[2][4][0]
    for arm,z in short.items():
        np.testing.assert_array_equal(z,full[arm][:,:6])
    np.testing.assert_array_equal(full['FUSED_NATIVE'].reshape(-1,3).sum(1),
                                  full['BASE_AT_FUSED'].reshape(-1,3).sum(1))
    print('PASS least-squares residual, held-physical-ID prototypes, past-only feedback, counts and prefix',flush=True)


def load_pcd(target,source,video,meta,obs):
    from flex_uda.active.joint_observation_inputs import use_verified_local_features
    from flex_uda.active import observation_learning_inputs as features

    use_verified_local_features()
    folder=features.HISTORY/'features'/target/source/'videos'/video
    manifest=folder/'seal.json'
    rec=read(manifest)
    assert rec['status']=='FEATURES_SEALED' and (rec['target'],rec['model'],rec['video_id'])==(target,source,video)
    for f in ('pcd.npy','observations.npy','metadata.json','index.npy'):
        assert sha(folder/f)==rec['files_sha256'][f]
    archive=read(folder/'metadata.json')
    old=np.load(folder/'observations.npy',mmap_mode='r')
    positions={tuple(row):i for i,row in enumerate(old)}
    original={q['expression_id']:(i,q['query_text']) for i,q in enumerate(archive['queries'])}
    qidx=[]
    for q in meta['episodes']:
        i,text=original[q['expression_id']]
        assert text==q['query_text']
        qidx.append(i)
    tridx=np.array([positions[tuple(row)] for row in obs])
    index=np.load(folder/'index.npy',mmap_mode='r').reshape(len(original),len(old),3)
    qidx=np.array(qidx)
    for i in qidx:
        np.testing.assert_array_equal(index[i,tridx,1:],obs)
        np.testing.assert_array_equal(index[i,tridx,0],i)
    pcd=np.load(folder/'pcd.npy',mmap_mode='r').reshape(len(original),len(old),768)
    assert pcd.dtype==np.float16

    def frame(ix):
        a=np.asarray(pcd[qidx[:,None],tridx[ix][None,:]],dtype=np.float32)
        assert np.isfinite(a).all()
        return a

    return frame,str(manifest),sha(manifest)


def worker(job):
    packet,pin,uniform_pin=job
    path=Path(packet)
    assert sha(path)==pin
    ref=read(path)
    assert not ref['GT_open_attempts']
    prior=ref['unit']
    d,v,source,target,md,obs,base,score=host.archive.bank(prior)
    pcd,feature_path,feature_pin=load_pcd(target,source,v,md,obs)
    qidx={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    rows=audit.uniform_unit(d,v,uniform_pin)
    proxy=[]
    for i,row in enumerate(rows):
        req=row['request']
        f=req['frame_id']
        assert max(row['causal_frames'])<=f
        proxy.append((i,f,qidx[req['query_id']],req['track_id']))
    paid=ref['paid']
    assert len(paid)==prior['calls']
    mask,forecasts,shortlist,weights=replay(obs,base,score,pcd,paid,proxy,768)
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    keep=obs[:,0]<=cut
    old_rows=np.flatnonzero(keep)
    earlier=replay(obs[keep],base[:,keep],score[:,keep],lambda i:pcd(old_rows[i]),
                   [r for r in paid if r[0]<=cut],[r for r in proxy if r[1]<=cut],768)
    for a,b in earlier[0].items():
        np.testing.assert_array_equal(mask[a][:,keep],b)
    def primary_index(rows):
        return [[i,q,int(old_rows[j]),*r] for i,q,j,*r in rows]
    assert primary_index(earlier[1])==[r for r in forecasts if obs[r[2],0]<=cut]
    cohort=earlier[2].copy()
    cohort[:,1:]=old_rows[cohort[:,1:]]
    np.testing.assert_array_equal(cohort,shortlist[obs[shortlist[:,1],0]<=cut])
    root=OUT/d/v
    root.mkdir(parents=True,exist_ok=True)
    write(root/'forecasts.json',forecasts)
    np.savez_compressed(root/'shortlist.npz',rows=shortlist)
    tasks={'BASE':dict(prior['task'],method='BASE')}
    files={f:sha(root/f) for f in ('forecasts.json','shortlist.npz')}
    changes={}
    for arm,x in mask.items():
        if arm.endswith('_AT_BASE'):
            np.testing.assert_array_equal(x.sum(axis=1),base.sum(axis=1))
        folder=root/arm
        gaze.seal_mask(folder,md,x.ravel(),target=target,model=source,method=arm,GT_open_attempts=0)
        files[f'{arm}/predictions_seal.json']=sha(folder/'predictions_seal.json')
        tasks[arm]=dict(pair=d,video=v,method=arm,folder=str(folder))
        changes[arm]=[int(z.sum()) for z in (x&~base,base&~x)]
    p=root/'unit.json'
    write(p,dict(prior=prior,tasks=tasks,files=files,cut=cut,paid_path=packet,paid_sha=pin,
         features=feature_path,feature_sha=feature_pin,uniform_sha=uniform_pin,uniform_count=len(rows),
         final_weights=weights,changes=changes,GT_open_attempts=0))
    return str(p),sha(p)


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    contract()
    origin=host.archive.OUT/'before_GT.json'
    comparative=audit.UNIFORM/'before_GT.json'
    original,uniform=read(origin),read(comparative)
    assert not original['GT_open_attempts'] and not uniform['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in original['source'].items())
    jobs=[]
    for f,h in original['plans'].items():
        path=Path(f)
        assert sha(path)==h
        job=read(path)['unit']['task']
        old=audit.UNIFORM/'units'/'FULL'/job['pair']/job['video']
        jobs.append((f,h,uniform['units'][str(old)]))
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(worker,jobs))
    assert len(units)==148 and not guard
    refs=[read(Path(f)) for f in units]
    totals={k:sum(r['prior'][k] for r in refs) for k in ('episodes','calls','tokens')}
    assert totals==dict(episodes=3506,calls=14038,tokens=2422554)
    assert sum(r['uniform_count'] for r in refs)==55019
    p=OUT/'before_GT.json'
    write(p,dict(units=units,parents={str(f):sha(f) for f in (origin,comparative)},totals=totals,
                    seconds=perf_counter()-start,new_calls=0,GPU_hours=0,GT_open_attempts=0))
    print('SEALED all 148 PCD retrieval units',flush=True)


def diagnose(obj):
    from scripts.a800_face_proxy_risk import truth

    path,data=obj
    d,v,source,target,md,obs,base,_=host.archive.bank(data['prior'])
    answer=audit.uniform_unit(d,v,data['uniform_sha'])
    labels=truth(md,target,v)
    qidx={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    assert sha(Path(data['paid_path']))==data['paid_sha']
    book=read(Path(data['paid_path']))['paid']
    paid={(f,q,t):p for f,q,t,_,p in book}
    aligned=np.zeros((3,11))
    for index,q,j,unseen,valid,props in read(path/'forecasts.json'):
        f,t=obs[j]
        key=(f,q,t)
        if index<0:
            target_p=paid[key]
            strata=[0]
        else:
            request=answer[index]['request']
            assert key==(request['frame_id'],qidx[request['query_id']],request['track_id'])
            assert key not in paid
            target_p=answer[index]['answer']['yes_probability']
            strata=[1,2] if unseen else [1]
        p=np.asarray(props)
        row=[1,*valid,*((p-target_p)**2),*((p-float(labels[q,j]))**2)]
        aligned[strata]+=row
    short=np.load(path/'shortlist.npz')['rows']
    q=short[:,0,None]
    nominees=short[:,1:]
    at_one=labels[q,nominees]
    shortlist=[len(short),*at_one.sum(axis=0).astype(int).tolist(),
               *[(nominees[:,0]!=nominees[:,j]).sum().item() for j in range(1,len(METHODS))]]
    effects={}
    for a in ARMS:
        mask=gaze.mask_from_seal(Path(data['tasks'][a]['folder']),md)
        new,drop=(mask&~base),(base&~mask)
        effects[a]=[int(z.sum()) for z in (new&labels,new&~labels,drop&labels,drop&~labels)]
    return d,v,aligned,shortlist,effects


def paired_ratios(rows, target, extract):
    by_video={}
    for _,v,*rest in rows:
        name=host.archive.recording(v) if target=='SportsMOT' else v
        data=np.asarray(extract(rest),dtype=float)
        by_video[name]=by_video.get(name,0.)+data
    counts=np.stack(list(by_video.values()))
    counts=counts[counts[:,0]>0]
    if not len(counts):
        return {k:dict(delta=None,ci95=None,clusters=0) for k in METHODS[1:]}
    n,base,*test=counts.sum(axis=0)
    delta=(np.asarray(test)-base)/n
    ci=[None]*(len(METHODS)-1)
    if target!='KITTI-V2':
        draw=np.random.RandomState(0).randint(len(counts),size=(2000,len(counts)))
        values=counts[draw].sum(axis=1)
        ci=np.quantile((values[:,2:]-values[:,1:2])/values[:,:1],[.025,.975],axis=0).T.tolist()
    return {k:dict(delta=float(d),ci95=c,clusters=len(counts)) for k,d,c in zip(METHODS[1:],delta,ci,strict=True)}


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    p=OUT/'before_GT.json'
    sealed=read(p)
    assert not sealed['GT_open_attempts'] and all(sha(Path(f))==h for f,h in sealed['parents'].items())
    units=[]
    for f,h in sealed['units'].items():
        path=Path(f)
        assert sha(path)==h
        unit=read(path)
        assert sha(Path(unit['features']))==unit['feature_sha']
        assert not unit['GT_open_attempts']
        assert all(sha(path.parent/file)==k for file,k in unit['files'].items())
        units.append((path.parent,unit))
    tasks=[u['tasks'][a] for _,u in units for a in ARMS]
    for t in tasks:
        gaze.verify_predictions(Path(t['folder']))
    official_file=OUT/'official_evaluation.json'
    if official_file.exists():
        official_stamp=read(official_file)
        assert official_stamp['seal']==sha(p)
        receipt=official_stamp['receipt']
    else:
        receipt=evaluate_many(tasks,max_workers=20,use_cache=False)
        write(official_file,dict(seal=sha(p),receipt=receipt))
    with ProcessPoolExecutor(12) as pool:
        rows=list(pool.map(diagnose,units))
    metrics,paired={},{}
    data,nomination,edits,diagnostic_intervals={},{},{},{}
    reference=read(PUBLIC/(host.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        cases=[u for _,u in units if u['prior']['task']['pair']==d]
        videos=defaultdict(dict)
        scores={}
        for a in ('BASE',*ARMS):
            scores[a],details,error=result([u['tasks'][a] for u in cases])
            assert error==0
            for v,x in details.items():
                key=host.archive.recording(v) if target=='SportsMOT' else v
                videos[key][a]=videos[key].get(a,0.)+x
        assert abs(scores['BASE']['HOTA']-reference['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=scores
        comparisons=[(a,'BASE') for a in ARMS]+[('ORTH_AT_BASE','RAW_AT_BASE'),
                     ('FUSED_AT_BASE','ORTH_AT_BASE'),('FUSED_NATIVE','BASE_AT_FUSED')]
        paired[d]={f'{a}-{b}':host.archive.intervals(videos,a,b,target=='KITTI-V2') for a,b in comparisons}
        filtered=[(a,n,e) for k,_,a,n,e in rows if k==d]
        data[d]=np.sum([a for a,_,_ in filtered],axis=0).tolist()
        nomination[d]=np.sum([n for _,n,_ in filtered],axis=0).tolist()
        edits[d]={a:np.sum([e[a] for _,_,e in filtered],axis=0).tolist() for a in ARMS}
        target_rows=[row for row in rows if row[0]==d]
        diagnostic_intervals[d]=dict(
            nomination=paired_ratios(target_rows,target,lambda r:r[1][:5]),
            unasked_truth=paired_ratios(target_rows,target,lambda r:np.r_[r[0][1,0],r[0][1,7:]]))
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*ARMS)}
    totals=np.sum(list(data.values()),axis=0)
    assert np.array_equal(totals[:2,0],[14038,54585]) and 0<totals[2,0]<=totals[1,0]
    brier=totals[1,7:]/totals[1,0]
    gates=dict(rank=macro['FUSED_AT_BASE']-macro['BASE']>=.40,
               positive=sum(r['FUSED_AT_BASE']['HOTA']>r['BASE']['HOTA'] for r in metrics.values())>=4,
               native=macro['FUSED_NATIVE']>=macro['BASE'],unasked=bool(brier[-1]<brier[0]))
    pins={}
    keys=set()
    for task in tasks:
        folder=Path(task['folder'])
        rfile=folder/'official_completion.json'
        r=read(rfile)
        assert r['status']=='PASS' and r['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert r['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        assert not r['official_episode_reuse']['cached']
        pins[str(rfile)]=sha(rfile)
        keys.update((task['pair'],p['video'],p['expression'],p['prediction_sha256'])
                    for p in read(folder/'predictions_seal.json')['episodes'])
    write(OUT/'official_receipts.json',dict(official=pins,seal=sha(p),evaluation=sha(official_file)))
    report(dict(seal=sha(p),official_sha=sha(OUT/'official_receipts.json'),official_receipt=receipt,
                exact_recompute_error=0.,episodes=len(keys),tasks=len(pins),GT_open_attempts=0,
                generation_seconds=sealed['seconds'],evaluation_seconds=perf_counter()-start,
                metrics=metrics,macro=macro,paired=paired,calibration=data,totals=totals.tolist(),
                nominations=nomination,edits=edits,diagnostic_intervals=diagnostic_intervals,
                gates=gates,passed=all(gates.values())))


def report(d):
    metric=('HOTA','DetA','AssA','IDF1','TP50','FP50','FN50','rows')
    briers=dict(d['calibration'],aggregate=d['totals'])
    fields=[['方向','地址分组','样本数','RAW 支持','ORTH 支持',
              *[k+' 教师 Brier' for k in METHODS],*[k+' GT Brier' for k in METHODS]]]
    for pair,groups in briers.items():
        for name,(n,raw,orth,*losses) in zip(GROUPS,groups,strict=True):
            fields.append([pair,name,int(n),int(raw),int(orth),*[f'{x/n:.6f}' for x in losses]])
    summary=[
        '# 冻结 PCD 残差检索与跨身份排序',
        f'148 方向–视频、3,506 条表达。FUSED_AT_BASE 宏 HOTA {d["macro"]["FUSED_AT_BASE"]:.6f}，'
        f'较 BASE {d["macro"]["FUSED_AT_BASE"]-d["macro"]["BASE"]:+.6f}。'
        f'晋级门槛通过状态为 {d["passed"]}。',
        table(['方案','宏 HOTA','较 BASE'],[[a,h,h-d['macro']['BASE']] for a,h in d['macro'].items()]),
        table(['方向','方案',*metric],[[p,a,*[x[k] for k in metric]] for p,r in d['metrics'].items() for a,x in r.items()]),
        '## 原名单之外的提名',
        table(['方向','同时可比的帧–句','BASE top-1 真匹配','RAW top-1 真匹配','ORTH top-1 真匹配',
               'FUSED top-1 真匹配','RAW 更换 top-1','ORTH 更换 top-1','FUSED 更换 top-1'],
              [[p,*r] for p,r in d['nominations'].items()]),
        '提名比较固定在原名单未收录、该句此前未询问且至少一种记忆有跨身份支持的候选。至少两个这样的候选才纳入。'
        '匹配标签只在封存后加入；提名对照单独描述候选来源，实际换位由全量固定人数官评验证。',
        table(['方向','方案','新增匹配','新增误选','删除匹配','删除误选'],
              [[p,a,*e] for p,r in d['edits'].items() for a,e in r.items()]),
        '## 真实答复前的预测质量',
        table(fields[0],fields[1:]),
        'Brier 越低越好。已问和独立地址分开统计；独立地址来自原均匀时钟，受到时钟和候选范围限制。'
        '零新教师调用、零额外模型和零新 GPU；固定原 14,038 问及 2,422,554 视觉 token。',
        table(['方向','对照','点差','95% 配对区间'],
              [[p,a,b['delta'],b['ci95']] for p,r in d['paired'].items() for a,b in r.items()]),
        'Dance/SportsMOT 对原视频作 2,000 次成对聚类 bootstrap，种子为 0。KITTI 仅点估计。',
        table(['方向','诊断','方案','相对原先验点差','95% 原视频聚类区间'],
              [[p,kind,k,r['delta'],r['ci95']] for p,g in d['diagnostic_intervals'].items()
                for kind,b in g.items() for k,r in b.items()]),
        f'封存 {d["tasks"]} 套新名单，官评 {d["episodes"]} 条唯一序列。'
        f'CPU 生成 {d["generation_seconds"]:.2f} 秒，评测及归因 {d["evaluation_seconds"]:.2f} 秒。'
        '这些时间对应冻结特征回放。真值打开尝试数为 0，HOTA 精确聚合复算差 0.0，所有中途前缀逐位一致。数据为 DEV。',
        table(['预登记条件','通过'],list(d['gates'].items())),
        f'[预登记]({NAME}_PROTOCOL.md) · [机器值及封存摘要]({NAME}.json)'
    ]
    write(PUBLIC/(NAME+'.json'),d)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
    print('MACRO',d['macro'],'GATES',d['gates'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
