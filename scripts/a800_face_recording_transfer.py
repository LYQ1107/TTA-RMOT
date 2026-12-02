"""Forward transfer of learned cue interactions to unseen recording identities."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.a100.runtime import ROOT, relocate
from scripts import a800_face_paired_live as live
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import parse as color_rules, read_features
from scripts.a800_face_pair_rank_graph import (
    CLOCK, PAIRS, PUBLIC, by_frame, load_unit, native_scores, official_part, hota,
)

bank = live.bank
NAME = 'face_recording_transfer_20261202'
OUT = CLOCK.parent / NAME
ARMS = ('SOURCE', 'ADDITIVE', 'HALF', 'INTERACTION', 'SHAM', 'FEEDBACK')
MODES = ('PARENT', *ARMS)
GAP = .10
RIDGE = 16.
MIN_QUERIES = 32
CONTRASTS = [(a, b) for a, b in (
    ('SOURCE','PARENT'), ('ADDITIVE','PARENT'), ('INTERACTION','PARENT'),
    ('SHAM','PARENT'), ('HALF','PARENT'), ('FEEDBACK','PARENT'),
    ('FEEDBACK','SOURCE'), ('FEEDBACK','ADDITIVE'), ('FEEDBACK','HALF'), ('FEEDBACK','SHAM'),
)]


def q_features(texts):
    feature = np.zeros((len(texts), 33))
    for j, (text, q) in enumerate(zip(texts, parse_v4_query_semantics(texts), strict=True)):
        feature[j, :6] = [q['ent'], q['side'], q['mot'], q['hdir'], q['bri'], q['garm']]
        for zone, color in color_rules(text)[0]:
            feature[j, 6+9*zone+color] = 1.
    return feature


def v_features(obs, boxes, colors, fps, frames):
    """Only frame-relative positions and strictly past short-range MOT displacements."""
    xy = boxes[:, :2] + boxes[:, 2:]/2
    w, h = boxes[:, 2:].T
    x = np.zeros((len(obs), 6))
    prev = {}
    for f, idx in frames.items():
        centers = xy[idx]
        x[idx, 1] = -np.clip((centers[:, 0]-np.median(centers[:, 0])) /
                             max(1., np.ptp(centers[:, 0])/2), -1, 1)
        x[idx, 0] = np.clip(np.log(np.maximum(w[idx], 1.)/np.maximum(h[idx], 1.)), -1, 1)
        x[idx, 5] = np.clip(np.log(np.maximum(h[idx], 1.)/max(1., np.median(h[idx]))), -1, 1)
        for i in idx:
            t = int(obs[i, 1])
            k = prev.get(t)
            if k is not None:
                dt = f-obs[k, 0]
                if 0 < dt <= max(1, .5*fps):
                    delta = (xy[i]-xy[k])*fps/(max(1., (h[i]+h[k])/2)*dt)
                    x[i, 2] = np.clip(np.linalg.norm(delta)-.5, -1, 1)
                    x[i, 3] = np.clip(delta[0], -1, 1)
            prev[t] = i
    rgb = np.nan_to_num(colors, nan=0.)
    x[:, 4] = (rgb[:, :, 0] + .5*rgb[:, :, 2] - rgb[:, :, 1]).mean(1)
    flat = rgb.reshape(len(obs), 27)
    return np.column_stack((x,flat))


def sample(parts,q,v,p,y):
    basic=np.column_stack((np.ones(len(p)),p-.5,q,v))
    full=np.column_stack((basic,q*v))
    gram, rhs = parts
    gram += full.T @ full
    rhs += full.T @ (y-p)


def fits(cov,rhs,na):
    n=len(rhs)
    r=cov+RIDGE*np.eye(n)
    return np.linalg.solve(r[:na,:na],rhs[:na]),np.linalg.solve(r,rhs)


def fields(q,v,p,beta,interaction=True):
    """Dense equation without constructing a frame×query×feature tensor."""
    baseline = 1+1+2*q.shape[1]
    i=q.shape[1]
    root = p + beta[0] + beta[1]*(p-.5)
    root += (q@beta[2:2+i])[:,None] + (v@beta[2+i:baseline])[None,:]
    shared=(q*beta[baseline:]) @ v.T if interaction else np.zeros_like(p)
    return root+shared,root,shared


def exchange(values, base, protect, min_gap):
    eligible=~protect
    in_score=np.where(eligible & base,values,np.inf)
    out_score=np.where(eligible & ~base,values,-np.inf)
    q=np.arange(len(base))
    low,high=in_score.argmin(1),out_score.argmax(1)
    win=out_score[q,high]>in_score[q,low]+min_gap
    return q[win],high[win],low[win]


def play(obs,p,base,q,v,answers,beta,no_change=False):
    a,b=beta
    modes={m:base.copy() for m in ARMS}
    past=set()
    nums,den=.5,1.
    checks=np.zeros(4)
    logs=[]
    for f,ordered in by_frame(obs).items():
        ix=ordered[np.argsort(obs[ordered,1],kind='stable')]
        order={int(obs[i,1]):j for j,i in enumerate(ix)}
        current=answers.get(f,())
        same={(s,t) for s,t,_ in current}
        keep=np.zeros((len(q),len(ix)),bool)
        for s,t in same|past:
            if t in order:
                keep[s,order[t]]=True
        orig=p[:,ix]
        vision=v[ix]
        raw,center,delta=fields(q,vision,orig,b)
        add,_,_=fields(q,vision,orig,a,False)
        add,full=np.clip(add,0,1),np.clip(raw,0,1)
        sham=np.clip(center+np.roll(delta,1,axis=1),0,1)
        w=np.clip(nums/den,0,1)
        adaptive=add+w*(full-add)
        if not no_change:
            choices=(orig,add,.5*(add+full),full,sham,adaptive)
            for m,x in zip(ARMS,choices,strict=True):
                j,g,l=exchange(x,base[:,ix],keep,GAP)
                modes[m][j,ix[g]]=True
                modes[m][j,ix[l]]=False
        # All current predictions precede any answer in this batch.
        for s,t,y in current:
            if (s,t) in past or no_change:
                continue
            j=order[t]
            z=add[s,j]
            diff=full[s,j]-z
            nums+=diff*(y-z)
            den+=diff*diff
            checks += [1.,(z-y)**2,(full[s,j]-y)**2,(adaptive[s,j]-y)**2]
            logs.append([int(f),s,t,float(w),float(z),float(full[s,j]),float(y)])
        past.update(same)
    return modes,logs,checks,float(np.clip(nums/den,0,1))


def contract():
    q=np.array([[0.,1.],[1.,0.]])
    v=np.array([[1.,0.],[-1.,0.],[0.,1.]])
    p=np.full((2,3),.5)
    b=np.array([0.,0.,0.,0.,0.,0.,.4,0.])
    f,r,z=fields(q,v,p,b)
    np.testing.assert_allclose(f,r+z)
    assert f[1,0]>.8 and f[1,1]<.2
    obs=np.array([(f0,i) for f0 in (1,2,3) for i in (10,20,30)])
    orig=np.tile(p,(1,3)); vis=np.tile(v,(3,1))
    orig[1,2::3]=0.
    base=np.tile(np.array([[True,False,False],[False,True,False]]),(1,3))
    recent={1:[(1,10,.9)],3:[(1,30,.1)]}
    out,logs,_,_=play(obs,orig,base,q,vis,recent,(np.zeros(6),b))
    assert not out['INTERACTION'][1,0] and not out['INTERACTION'][1,3]  # direct paid identity protected
    assert out['INTERACTION'][1,1]
    assert logs[0][3] == .5 and logs[1][3] >= .5
    early,checks,_,_=play(obs[:6],orig[:,:6],base[:,:6],q,vis[:6],{1:recent[1]},(np.zeros(6),b))
    assert checks==logs[:1]
    for m in ARMS:
        np.testing.assert_array_equal(early[m],out[m][:,:6])
    acc=(np.zeros((8,8)),np.zeros(8))
    sample(acc,q,v[[0,1]],np.array([.2,.7]),np.array([.5,.4]))
    short,long=fits(*acc,6)
    np.testing.assert_allclose((acc[0]+RIDGE*np.eye(8))@long,acc[1])
    assert short.shape==(6,)
    print('PASS quadratic solve, paid protection, held feedback, fixed counts and prefix',flush=True)


def recording(target,video):
    return live.recording(video) if target=='SportsMOT' else video


def load(job):
    case, name, pin=job
    path=Path(name)
    assert live.sha(path)==pin
    old=bank.read(path)
    d,v,t=old['direction'],old['video'],case['target']
    model,_,meta,ids,obs,parent,_,_=load_unit(d,v,old['parent'])
    j=Path(old['journal'])
    assert live.sha(j)==old['journal_sha'] and not old['GT_open_attempts']
    assert live.sha(Path(old['parent']['folder'])/'predictions_seal.json')==old['parent_sha']
    statements=Path(case['temporal_queries'])
    assert live.sha(statements)==case['temporal_queries_sha256']
    text=bank.read(statements)['queries']
    assert [a['query_id'] for a in text]==list(ids)
    slots={(f,tr):i for i,(f,tr) in enumerate(obs)}
    current=defaultdict(list)
    observed=[]
    for row in bank.read(j):
        f, q, tr, y=row['frame_id'], ids[row['query_id']], row['track_id'], row['probability']
        assert f>=max(row['causal_frames'])
        current[f].append((q,tr,y))
        observed.append((q,slots[f,tr],y))
    assert len(observed)==old['calls']
    frames=by_frame(obs)
    midpoint=(min(frames)+max(frames))//2
    colors,_,color_pin=read_features(t,v,obs,midpoint)
    box=np.array([line.split(',')[2:6] for line in meta['videos'][v]['lines']],float)
    q=q_features([r['query_text'] for r in text])
    vis=v_features(obs,box,colors[-1],FPS[t],frames)
    early=obs[:,0]<=midpoint
    np.testing.assert_array_equal(v_features(obs[early],box[early],colors[-1,early],FPS[t],
                                            by_frame(obs[early])),vis[early])
    p=expit(native_scores(d,v,meta).astype(float))
    obs_a=np.asarray(observed)
    qi,vi=obs_a[:,:2].astype(int).T
    fit=(q[qi],vis[vi],p[qi,vi],obs_a[:,2])
    return old,meta,(obs,p,parent,q,vis,current),fit,color_pin


def direction(items):
    guard=bank.generation_guard()
    d=items[0][0]['pair']
    target=PAIRS[d][1]
    groups=defaultdict(list)
    dim=101
    cov,rhs=np.zeros((dim,dim)),np.zeros(dim)
    for item in items:
        groups[recording(target,item[0]['evaluated_video'])].append(item)
    count=0
    final=[]
    history=[]
    for k,group in sorted(groups.items()):
        start=perf_counter()
        beta=fits(cov,rhs,68)
        recent_cov,recent_rhs=np.zeros_like(cov),np.zeros_like(rhs)
        admitted=count>=MIN_QUERIES
        for item in group:
            case=item[0]
            v=case['evaluated_video']
            old,meta,data,fit,color_pin=load(item)
            obs,p,base,q,vis,replies=data
            assert 2+3*q.shape[1]==dim
            masks,logs,checks,w=play(*data,beta,not admitted)
            cut=(obs[:,0].min()+obs[:,0].max())//2
            early=obs[:,0]<=cut
            early_masks,early_logs,_,_=play(obs[early],p[:,early],base[:,early],q,vis[early],
                       {f:a for f,a in replies.items() if f<=cut},beta,not admitted)
            for m in ARMS:
                np.testing.assert_array_equal(early_masks[m],masks[m][:,early])
            assert early_logs==[x for x in logs if x[0]<=cut]
            root=OUT/'units'/d/v
            tasks=[]
            for m,mask in masks.items():
                path=root/m
                live.seal_mask(path,meta,mask.ravel(),target=target,model=PAIRS[d][0],method=m,
                               GT_open_attempts=len(guard))
                live.verify_predictions(path)
                tasks.append(dict(pair=d,video=v,method=m,folder=str(path)))
            audit=root/'forecast.json'
            bank.atomic_json(audit,dict(logs=logs,checks=checks.tolist(),weight=w))
            bank.atomic_json(root/'sealed.json',dict(tasks=tasks, parent=dict(old['parent'],method='PARENT'),
                original=item[2],past_recordings=list(history),history_count=count, color_sha=color_pin,
                forecast=live.sha(audit),queries=len(q),calls=old['calls'],wall=perf_counter()-start,
                GT_open_attempts=len(guard)))
            final.append((str(root),live.sha(root/'sealed.json')))
            sample((recent_cov,recent_rhs),*fit)
        # Publishing sufficient statistics only after all clips of this recording.
        cov+=recent_cov
        rhs+=recent_rhs
        count+=sum(bank.read(Path(item[1]))['calls'] for item in group)
        history.append(k)
    assert not guard
    return final


def generate():
    guard=bank.generation_guard()
    start=perf_counter()
    path=CLOCK/'before_GT.json'
    clock=bank.read(path)
    assert not clock['GT_open_attempts']
    cases={(r['pair'],r['evaluated_video']):r for r in live.cohort('full')}
    source=bank.read(ROOT/'results/multidomain_generality/margin_paths.json')['files']
    inputs={}
    for d, (model,target) in PAIRS.items():
        want=next(x for x in source if (x['model'],x['target'],x['coverage'])==(model,target,'complete'))
        path_m=relocate(want['path'])
        assert live.sha(path_m)==want['sha256']
        inputs[d]=[str(path_m),want['sha256']]
    work=defaultdict(list)
    for name,pin in sorted(clock['units'].items()):
        z=bank.read(Path(name))
        k=z['direction'],z['video']
        work[k[0]].append((cases[k],name,pin))
    with ProcessPoolExecutor(6) as pool:
        units=dict(z for part in pool.map(direction,work.values()) for z in part)
    done=[bank.read(Path(k)/'sealed.json') for k in units]
    assert len(units)==148 and sum(x['queries'] for x in done)==3506
    assert sum(x['calls'] for x in done)==14038 and not guard
    tasks=[t for x in done for t in x['tasks']]
    bank.atomic_json(OUT/'before_GT.json',dict(tasks=tasks,units=units,input_clock=live.sha(path),
                     margins=inputs,GT_open_attempts=0,generation=perf_counter()-start))
    print('sealed',len(tasks),'full TrackEval jobs',flush=True)


def audit(item):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_roster_choice import mask_from_seal

    name,h=item
    path=Path(name)
    assert live.sha(path/'sealed.json')==h
    r=bank.read(path/'sealed.json')
    assert r['forecast']==live.sha(path/'forecast.json')
    d,v=path.parts[-2:]
    t=PAIRS[d][1]
    meta=live.subset_metadata(t,v)
    source=native_scores(d,v,meta)
    oracle=truth(meta,t,v)
    b=mask_from_seal(Path(r['parent']['folder']),meta)
    per={}
    for x in r['tasks']:
        mask=mask_from_seal(Path(x['folder']),meta)
        a,g=mask&~b,b&~mask
        per[x['method']]=dict(add_true=int((a&oracle).sum()),lose_true=int((g&oracle).sum()),
            add_false=int((a&~oracle).sum()),drop_false=int((g&~oracle).sum()),
            negative_margin_true=int((a&oracle&(source<=0)).sum()))
    check=bank.read(path/'forecast.json')['checks']
    return d,v,r,check,per


def evaluate():
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    src=OUT/'before_GT.json'
    seal=bank.read(src)
    assert not seal['GT_open_attempts']
    eval_result=official_part(src, OUT/'official.json')['official']
    by=defaultdict(list)
    with ProcessPoolExecutor(10) as pool:
        for row in pool.map(audit,seal['units'].items()):
            by[row[0]].append(row)
    output,macro_boot={},defaultdict(list)
    for d,rows in sorted(by.items()):
        jobs=defaultdict(list)
        ds=defaultdict(Counter)
        fc=np.zeros(4)
        for _,v,r,checks,changes in rows:
            fc+=checks
            for k,x in changes.items():
                ds[k].update(x)
            for t in [r['parent'],*r['tasks']]:
                jobs[t['method']].append(t)
        metrics,arrays,maxerr={},defaultdict(dict),0.
        for m in MODES:
            score, stats, error=result(jobs[m])
            metrics[m]=score
            maxerr=max(maxerr,error)
            for v,x in stats.items():
                rec=recording(PAIRS[d][1],v)
                arrays[rec][m]=arrays[rec].get(m,0)+x
        assert all(y['rows']==metrics['PARENT']['rows'] for y in metrics.values())
        cells=np.stack([np.stack([x[m] for m in MODES]) for _,x in sorted(arrays.items())])
        point=hota(cells.sum(0))
        np.testing.assert_allclose(point,[metrics[m]['HOTA'] for m in MODES],rtol=0,atol=1e-10)
        n=len(cells)
        boot=hota(cells[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1))
        effects={}
        for a,b in CONTRASTS:
            i,j=map(MODES.index,(a,b))
            key=a+'-'+b
            delta=boot[:,i]-boot[:,j]
            macro_boot[key].append(delta)
            effects[key]=dict(point=float(point[i]-point[j]),
                              interval=np.quantile(delta,[.025,.975]).tolist() if n>4 else None)
        output[d]=dict(metrics=metrics,effects=effects,edits=ds,forecast=fc.tolist(),clusters=n,
                       videos=len(rows),eligible=sum(r['history_count']>=MIN_QUERIES for _,_,r,_,_ in rows),exact=maxerr)
    macro={m:float(np.mean([x['metrics'][m]['HOTA'] for x in output.values()])) for m in MODES}
    effects={key:dict(point=float(np.mean([x['effects'][key]['point'] for x in output.values()])),
           interval=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist()) for key,draws in macro_boot.items()}
    key='FEEDBACK-PARENT'
    signs=sum(x['effects'][key]['point']>0 for x in output.values())
    hit=(signs>=4 and effects[key]['point']>=.30 and all(effects['FEEDBACK-'+m]['interval'][0]>0
          for m in ('PARENT','SOURCE','ADDITIVE','SHAM')) and macro['FEEDBACK']>macro['HALF'])
    bank.atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,effects=effects,directions=output,promote=bool(hit),
      generation=seal['generation'],evaluation=perf_counter()-start,official=eval_result,seal=live.sha(src),
      new_GPU_hours=0,new_teacher_calls=0,paid=14038,GT_open_attempts=0))
    print('full official',macro,'promote',hit,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['contract','generate','evaluate'])
    globals()[ap.parse_args().phase]()
