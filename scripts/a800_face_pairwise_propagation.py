"""Exact causal ridge propagation from paired frozen visual feedback."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from flex_uda.active.team_evidence import ProperMixture
from scripts import a800_face_retrieval_live as live
from scripts.a800_face_cross_identity_graph import track_geometry
from scripts.a800_face_measurement_tables import table

NAME = 'face_pairwise_propagation_20261203'
OUT = live.OUT.with_name(NAME)
PUBLIC = live.PUBLIC
gaze, read, sha, write = live.gaze, live.read, live.sha, live.write
archive = live.archive
VARIANTS = ('POINT_SIGNED', 'PAIR_LOCAL', 'PAIR_SIGNED', 'PAIR_ADAPT')
FORECASTS = ('BASE', *VARIANTS)
ARMS = (*[v+'_AT_BASE' for v in VARIANTS], 'PAIR_ADAPT_NATIVE', 'BASE_AT_PAIR_ADAPT')
FOLDS = 4


class Ridge:
    """Grow one FP64 Cholesky factor when a completed packet arrives."""

    def __init__(self, query_kernel, dimension, penalty=.5):
        self.kernel = query_kernel
        self.penalty = penalty
        self.x = np.empty((0,dimension),dtype=np.float64)
        self.q = np.empty(0,dtype=int)
        self.y = np.empty(0,dtype=np.float64)
        self.factor = np.empty((0,0),dtype=np.float64)
        self.weight = np.zeros((len(query_kernel),dimension),dtype=np.float64)

    def similarities(self, x, q, z, r):
        return self.kernel[np.ix_(q,r)] * (x@z.T)

    def append(self, vectors, queries, target):
        x = np.asarray(vectors,dtype=np.float64)
        q = np.asarray(queries,dtype=int)
        y = np.asarray(target,dtype=np.float64)
        gram = self.similarities(x,q,x,q)+self.penalty*np.eye(len(x))
        size = len(self.x)
        factor = np.zeros((size+len(x),size+len(x)),dtype=np.float64)
        if size:
            cross = self.similarities(self.x,self.q,x,q)
            solved = solve_triangular(self.factor,cross,lower=True,check_finite=False)
            gram -= solved.T@solved
            factor[:size,:size] = self.factor
            factor[size:,:size] = solved.T
        factor[size:,size:] = np.linalg.cholesky(gram)
        self.factor = factor
        self.x = np.concatenate((self.x,x))
        self.q = np.concatenate((self.q,q))
        self.y = np.concatenate((self.y,y))
        z = solve_triangular(self.factor,self.y,lower=True,check_finite=False)
        alpha = solve_triangular(self.factor.T,z,lower=False,check_finite=False)
        self.weight = (self.kernel[:,self.q]*alpha)@self.x


def held_fold(video, track):
    return int.from_bytes(sha256(f'0/{video}/{track}'.encode()).digest()[:8],'big')%FOLDS


def features(pcd, geometry):
    unit = archive.unit_vector(pcd-pcd.mean(axis=1,keepdims=True))
    kin = archive.unit_vector(geometry)*.25
    expanded = np.broadcast_to(kin,(len(pcd),*kin.shape))
    return np.concatenate((unit,expanded),axis=-1)/np.sqrt(1.+1./16)


def pair_data(ledger):
    events={}
    for i,entry in enumerate(ledger):
        values=[entry['arms'][a] for a in live.POLICIES]
        q,p=[v['query'] for v in values]
        assert q==p and entry['frame'] not in events
        assert len({v['track'] for v in values})==2
        assert all(max(v['answer']['clip']['causal_frames'])<=entry['frame'] for v in values)
        tokens=[v['answer']['visual_tokens'] for v in values]
        assert tokens[0]==tokens[1]
        events[entry['frame']]=(i,q,[v['track'] for v in values],
                                 [v['answer']['yes_probability'] for v in values])
    return events


def playback(obs, base, margin, frame_pcd, geometry, kernel, ledger, witness, video, dimension):
    # The two policies' packets are consumed together after all frame outputs.
    events=pair_data(ledger)
    audits=defaultdict(list)
    for index,frame,q,tr in witness:
        audits[frame].append((index,q,tr))
    folds={tr:held_fold(video,tr) for tr in np.unique(obs[:,1])}
    ranked={arm:np.empty_like(base) for arm in ARMS}
    states=[tuple(Ridge(k,dimension) for k in (kernel,np.eye(len(kernel)),kernel))
            for _ in range(FOLDS)]
    trust=[ProperMixture() for _ in states]
    observed=[]
    metrics=[]
    reach=np.zeros((4,2),dtype=np.int64)
    for f,ix in gaze.by_frame(obs).items():
        ids=obs[ix,1]
        folded=np.array([folds[t] for t in ids])
        old,raw=base[:,ix],margin[:,ix]
        prior=expit(np.where(old,.75,-.75)+.35*np.tanh(raw))
        forecasts=np.broadcast_to(prior,(len(FORECASTS),*prior.shape)).copy()
        event=events.get(f)
        version=[len(s[-1].q) for s in states]
        if event or any(version):
            x=features(frame_pcd(ix),geometry[ix])
            for fold,engines in enumerate(states):
                visible=np.flatnonzero(folded==fold)
                if not len(visible) or not version[fold]:
                    continue
                visual=x[:,visible]
                anchor=prior[:,visible]
                for j,mod in enumerate(engines,1):
                    delta=np.einsum('qnd,qd->qn',visual,mod.weight,optimize=False)
                    forecasts[j][:,visible]=np.clip(anchor+np.clip(delta,-.35,.35),.01,.99)
                forecasts[4][:,visible]=anchor+trust[fold].weight*(forecasts[3][:,visible]-anchor)
        n=old.sum(axis=1)
        for k,p in zip(ARMS[:len(VARIANTS)],forecasts[1:],strict=True):
            ranked[k][:,ix]=archive.host.take(p,old,n,ids)
        native=forecasts[-1]>.5
        ranked['PAIR_ADAPT_NATIVE'][:,ix]=native
        priority=raw+(np.ptp(raw,axis=1,keepdims=True)+1.)*old
        ranked['BASE_AT_PAIR_ADAPT'][:,ix]=archive.host.take(priority,old,native.sum(axis=1),ids)
        for j,p in enumerate(forecasts[1:]):
            scope=p!=prior
            reach[j]+=[int((scope & ~old).sum()),int((scope & old).sum())]
        if not event and f not in audits:
            continue
        location={tr:j for j,tr in enumerate(ids)}
        for index,q,tr in audits.get(f,()):
            j=location[tr]
            observed.append([index,q,int(ix[j]),version[folded[j]],forecasts[:,q,j].tolist()])
        if event:
            index,q,tracks,answers=event
            cols=np.array([location[t] for t in tracks])
            values=forecasts[:,q,cols]
            distinct=folded[cols]
            metrics.append([index,q,*map(int,ix[cols]),[version[k] for k in distinct],values.tolist()])
            residual=np.asarray(answers)-values[0]
            block=x[q,cols]
            # Both labels from a pair stay out of any state whose held fold
            # contains either physical ID. Diff and point arms share this support.
            for fold,(point,local,shared) in enumerate(states):
                if fold in distinct:
                    continue
                for b,p,y in zip(values[0],values[3],answers,strict=True):
                    trust[fold].observe(b,p,y)
                point.append(block,[q,q],residual)
                diff=(block[1]-block[0])[None,:]
                local.append(diff,[q],[residual[1]-residual[0]])
                shared.append(diff,[q],[residual[1]-residual[0]])
    return ranked,observed,metrics,reach.tolist(),[len(s[-1].q) for s in states],[w.weight for w in trust]


def contract():
    qk=np.array([[1.,-.3],[-.3,1.]])
    x=np.array([[1.,0.],[1.,1.],[-.5,.2]])
    y=[.2,-.5,.9]
    q=[0,0,1]
    state=Ridge(qk,2)
    state.append(x[:1],q[:1],y[:1])
    state.append(x[1:],q[1:],y[1:])
    gram=qk[np.ix_(q,q)]*(x@x.T)+.5*np.eye(3)
    np.testing.assert_allclose(state.factor@state.factor.T,gram,atol=1e-12)
    np.testing.assert_allclose(state.weight,(qk[:,q]*np.linalg.solve(gram,y))@x,atol=1e-12)
    obs=np.array([(f,t) for f in range(3) for t in (1,2,3,4)])
    bank=np.tile(np.array([[[1.,0.],[0.,1.],[1.,1.],[-1.,1.]]]),(2,3,1))
    margins=np.linspace(-1.,1.,24).reshape(2,12)
    base=np.tile(np.array([[True,False,False,False],[False,True,False,False]]),(1,3))
    geom=np.zeros((len(obs),2))
    def packet(frame):
        return dict(frame=frame,arms={k:dict(query=0,track=t,
             answer=dict(yes_probability=p,visual_tokens=100,clip=dict(causal_frames=[frame])))
             for k,(t,p) in zip(live.POLICIES,((1,.15),(2,.93)),strict=True)})
    ledger=[packet(0),packet(1)]
    result=playback(obs,base,margins,lambda i:bank[:,i],geom,qk,ledger,[(0,1,0,3)],'test',4)
    cut=playback(obs[:8],base[:,:8],margins[:,:8],lambda i:bank[:,i],geom[:8],qk,ledger,[(0,1,0,3)],'test',4)
    assert cut[1:3]==result[1:3] and all(n==0 for n in result[2][0][4])
    assert result[2][1][4]==[0,0]
    assert all(result[4][k]==0 for k in (held_fold('test',1),held_fold('test',2)))
    for a,mask in cut[0].items():
        np.testing.assert_array_equal(mask,result[0][a][:,:8])
    print('PASS block ridge, held-physical-ID exclusion, no same-frame label access and full prefix',flush=True)


def witness_addresses(rows,query,exclude):
    ix={r['expression_id']:i for i,r in enumerate(query)}
    out=[]
    for i,row in enumerate(rows):
        r=row['request']
        f,q,tr=r['frame_id'],ix[r['query_id']],r['track_id']
        assert max(row['causal_frames'])<=f
        if (f,q,tr) not in exclude:
            out.append((i,f,q,tr))
    return out


def prepare_unit(job):
    spec,f,pin=job
    lead=Path(f)
    assert sha(lead)==pin
    answer=read(lead)
    assert not answer['GT_open_attempts']
    actual=lead.with_name('answers.json')
    assert sha(actual)==answer['files']['answers.json']
    ledger=read(actual)
    assert len(ledger)==answer['count'] and answer['cost'].get('calls',0)==2*len(ledger)
    old,model,meta,obs,base,margin,query=live.inputs(spec['file'],spec['pin'],spec['case'])
    d,v,target=spec['case']['pair'],spec['case']['evaluated_video'],spec['case']['target']
    frame,pcd,pcd_pin=archive.load_pcd(target,model,v,meta,obs)
    assert pcd_pin==old['feature_sha']
    dims=read(Path(pcd).with_name('metadata.json'))
    boxes=np.array([r.split(',')[2:6] for r in meta['videos'][v]['lines']],float)
    ordered=np.argsort(obs[:,0],kind='stable')
    geom=np.empty((len(obs),6))
    geom[ordered]=track_geometry(obs[ordered],boxes[ordered],dims['width'],dims['height'],live.FPS[target])
    kernel,*_=build_v4_signed_query_kernel([r['query_text'] for r in query],np.zeros(0))
    old_book=Path(old['paid_path'])
    assert sha(old_book)==old['paid_sha']
    paid={(f,q,tr) for f,q,tr,*_ in read(old_book)['paid']}
    for a,b in pair_data(ledger).items():
        paid.update((a,b[1],tr) for tr in b[2])
    uniform=archive.audit.uniform_unit(d,v,old['uniform_sha'])
    check=witness_addresses(uniform,meta['episodes'],paid)
    raw,audits,forecasts,reach,counts,weights=playback(obs,base,margin,frame,geom,kernel,ledger,check,v,774)
    cut=spec['cut']
    mask=obs[:,0]<=cut
    rows=np.flatnonzero(mask)
    order=ordered[mask[ordered]]
    np.testing.assert_array_equal(geom[order],track_geometry(obs[order],boxes[order],
                                                             dims['width'],dims['height'],live.FPS[target]))
    shorter=playback(obs[mask],base[:,mask],margin[:,mask],lambda ix:frame(rows[ix]),geom[mask],
                     kernel,[e for e in ledger if e['frame']<=cut],[e for e in check if e[1]<=cut],v,774)
    for k,a in shorter[0].items():
        np.testing.assert_array_equal(a,raw[k][:,mask])
    mapped=[[i,q,int(rows[j]),*r] for i,q,j,*r in shorter[1]]
    assert mapped==[e for e in audits if obs[e[2],0]<=cut]
    mapped=[[i,q,int(rows[j]),int(rows[k]),*r] for i,q,j,k,*r in shorter[2]]
    assert mapped==[e for e in forecasts if obs[e[2],0]<=cut]
    dest=OUT/d/v
    write(dest/'forecasts.json',dict(audit=audits,pairs=forecasts))
    tasks={'BASE':answer['tasks']['BASE']}
    files={'forecasts.json':sha(dest/'forecasts.json')}
    for arm,x in raw.items():
        if arm.endswith('_AT_BASE'):
            for col in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(x[:,col].sum(1),base[:,col].sum(1))
        if arm=='BASE_AT_PAIR_ADAPT':
            for col in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(x[:,col].sum(1),raw['PAIR_ADAPT_NATIVE'][:,col].sum(1))
        t=dest/arm
        gaze.seal_mask(t,meta,x.ravel(),target=target,model=model,method=arm,GT_open_attempts=0)
        files[f'{arm}/predictions_seal.json']=sha(t/'predictions_seal.json')
        tasks[arm]=dict(pair=d,video=v,folder=str(t),method=arm)
    unit=dest/'unit.json'
    write(unit,dict(tasks=tasks,files=files,live=f,live_sha=pin,pcd=pcd,pcd_sha=pcd_pin,
                    original=old['prior'],uniform_sha=old['uniform_sha'],cut=cut,reach=reach,
                    fold_samples=counts,trust=weights,paired_count=len(ledger),GT_open_attempts=0))
    return str(unit),sha(unit)


def prepare():
    start=perf_counter()
    contract()
    guard=gaze.generation_guard()
    latest=live.OUT/'before_GT.json'
    official=live.OUT/'official_receipts.json'
    plan=live.OUT/'plan.json'
    old=read(latest)
    assert not old['GT_open_attempts'] and read(official)['seal']==sha(latest)
    assert old['plan']==sha(plan)
    indexed={(r['case']['pair'],r['case']['evaluated_video']):r for r in read(plan)['units']}
    jobs=[]
    for f,h in old['units'].items():
        task=read(Path(f))['tasks']['BASE']
        jobs.append((indexed[task['pair'],task['video']],f,h))
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(prepare_unit,jobs))
    assert len(units)==148 and not guard
    verified=[read(Path(f)) for f in units]
    assert sum(u['paired_count'] for u in verified)==513
    totals={k:sum(r['original'][k] for r in verified) for k in ('episodes','calls','tokens')}
    assert totals==dict(episodes=3506,calls=14038,tokens=2422554)
    write(OUT/'before_GT.json',dict(units=units,parents={str(f):sha(f) for f in (latest,official,plan)},
                                  original=totals,extra_paid_calls=1026,extra_paid_tokens=194912,
                                  new_calls=0,GPU_hours=0,GT_open_attempts=0,seconds=perf_counter()-start))
    print('SEALED all causal point and pair propagations',flush=True)


def diagnose(job):
    from scripts.a800_face_proxy_risk import truth

    path,data=job
    d,v,_,t,md,obs,base,_=archive.host.archive.bank(data['original'])
    labels=truth(md,t,v)
    old=Path(data['live'])
    assert sha(old)==data['live_sha']
    ledger=old.with_name('answers.json')
    assert sha(ledger)==read(old)['files']['answers.json']
    observed=read(ledger)
    uniform=archive.audit.uniform_unit(d,v,data['uniform_sha'])
    results=read(path/'forecasts.json')
    n=len(FORECASTS)
    pair=np.zeros((2,n+1))
    individual=np.zeros((2,n+1))
    independent=np.zeros((2,n+1))
    support=Counter()
    for index,q,j,k,fit,x in results['pairs']:
        gt=labels[q,[j,k]].astype(float)
        event=observed[index]
        rows=[event['arms'][a] for a in live.POLICIES]
        assert [r['track'] for r in rows]==obs[[j,k],1].tolist()
        assert event['frame']==obs[j,0]==obs[k,0]
        y=np.array([r['answer']['yes_probability'] for r in rows])
        x=np.asarray(x)
        for c,z in enumerate((y,gt)):
            pair[c]+=[1,*((x[:,1]-x[:,0]-(z[1]-z[0]))**2)]
            individual[c]+=[2,*((x-z)**2).sum(1)]
        support['new_pairs_supported']+=int(min(fit)>0)
    for index,q,j,fit,x in results['audit']:
        row=uniform[index]
        assert (row['request']['frame_id'],row['request']['track_id'])==tuple(obs[j])
        assert row['request']['query_id']==md['episodes'][q]['expression_id']
        x=np.asarray(x)
        for c,z in enumerate((row['answer']['yes_probability'],float(labels[q,j]))):
            independent[c]+=[1,*((x-z)**2)]
        support['independent_supported']+=int(fit>0)
    edits={}
    for arm in ARMS:
        mask=gaze.mask_from_seal(Path(data['tasks'][arm]['folder']),md)
        add,drop=mask&~base,base&~mask
        edits[arm]=[int(z.sum()) for z in (add&labels,add&~labels,drop&labels,drop&~labels)]
    return d,v,np.stack((pair,individual,independent)),support,edits


def independent_shifts(sealed):
    records=[]
    for f,pin in sealed['units'].items():
        path=Path(f)
        assert sha(path)==pin
        receipt=read(path)
        forecast=path.with_name('forecasts.json')
        assert sha(forecast)==receipt['files']['forecasts.json']
        records.extend([fit,p[0],p[3],p[4]] for _,_,_,fit,p in read(forecast)['audit'])
    samples=np.array(records)
    report={}
    for name,column in (('PAIR_SIGNED',2),('PAIR_ADAPT',3)):
        delta=np.abs(samples[:,column]-samples[:,1])
        positive=delta[delta>0]
        report[name]=dict(total=len(samples),known_fold_history=int((samples[:,0]>0).sum()),
                          nonzero_shifts=len(positive),p50_p90_p99_max=np.quantile(positive,[.5,.9,.99,1.]).tolist())
    return report


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    p=OUT/'before_GT.json'
    seal=read(p)
    assert not seal['GT_open_attempts'] and all(sha(Path(f))==h for f,h in seal['parents'].items())
    units=[]
    for f,pin in seal['units'].items():
        path=Path(f)
        assert sha(path)==pin
        unit=read(path)
        assert not unit['GT_open_attempts'] and sha(Path(unit['pcd']))==unit['pcd_sha']
        assert all(sha(path.parent/f)==h for f,h in unit['files'].items())
        units.append((path.parent,unit))
    tasks=[u['tasks'][a] for _,u in units for a in ARMS]
    for t in tasks:
        gaze.verify_predictions(Path(t['folder']))
    manifest=OUT/'evaluation.json'
    if manifest.exists():
        latest=read(manifest)
        assert latest['seal']==sha(p)
        official=latest['official']
    else:
        official=evaluate_many(tasks,max_workers=20,use_cache=False)
        write(manifest,dict(seal=sha(p),official=official))
    with ProcessPoolExecutor(12) as pool:
        outcomes=list(pool.map(diagnose,units))
    metrics,paired,calibration,support,reach,changes={},{},{},{},{},{}
    base=read(PUBLIC/(live.NAME+'.json'))
    for d,(_,t) in gaze.PAIRS.items():
        selected=[u for _,u in units if u['tasks']['BASE']['pair']==d]
        ratings,series={},defaultdict(dict)
        for a in ('BASE',*ARMS):
            ratings[a],by_video,error=result([u['tasks'][a] for u in selected])
            assert error==0
            for v,vals in by_video.items():
                k=archive.host.archive.recording(v) if t=='SportsMOT' else v
                series[k][a]=series[k].get(a,0.)+vals
        assert abs(ratings['BASE']['HOTA']-base['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=ratings
        checks=[(a,'BASE') for a in ARMS]+[('PAIR_SIGNED_AT_BASE','PAIR_LOCAL_AT_BASE'),
                ('PAIR_ADAPT_AT_BASE','POINT_SIGNED_AT_BASE'),('PAIR_ADAPT_AT_BASE','PAIR_SIGNED_AT_BASE'),
                ('PAIR_ADAPT_NATIVE','BASE_AT_PAIR_ADAPT')]
        paired[d]={f'{a}-{b}':archive.host.archive.intervals(series,a,b,t=='KITTI-V2') for a,b in checks}
        rows=[(r,n,e) for k,_,r,n,e in outcomes if k==d]
        calibration[d]=np.sum([r for r,_,_ in rows],axis=0).tolist()
        volume=Counter()
        for _,n,_ in rows:
            volume.update(n)
        support[d]=dict(volume)
        reach[d]=np.sum([u['reach'] for u in selected],axis=0).tolist()
        changes[d]={a:np.sum([e[a] for _,_,e in rows],axis=0).tolist() for a in ARMS}
    totals=np.sum(list(calibration.values()),axis=0)
    assert totals[0,0,0]==513 and totals[1,0,0]==1026
    pins={}
    for t in tasks:
        folder=Path(t['folder'])
        file=folder/'official_completion.json'
        r=read(file)
        assert r['status']=='PASS' and r['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert r['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        assert not r['official_episode_reuse']['cached']
        pins[str(file)]=sha(file)
    write(OUT/'official_receipts.json',dict(source=sha(p),evaluation=sha(manifest),receipts=pins))
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*ARMS)}
    adapt=macro['PAIR_ADAPT_AT_BASE']
    gates=dict(baseline=adapt-macro['BASE']>=.30,
               across=sum(x['PAIR_ADAPT_AT_BASE']['HOTA']>x['BASE']['HOTA'] for x in metrics.values())>=4,
               equal_cost_point=adapt-macro['POINT_SIGNED_AT_BASE']>=.10,
               native=macro['PAIR_ADAPT_NATIVE']>=macro['BASE'])
    report(dict(metrics=metrics,paired=paired,calibration=calibration,support=support,reach=reach,
                changes=changes,totals=totals.tolist(),macro=macro,gates=gates,passes=all(gates.values()),
                probability_shifts=independent_shifts(seal),
                original=seal['original'],extra_calls=seal['extra_paid_calls'],extra_tokens=seal['extra_paid_tokens'],
                official=official,source=sha(p),official_sha=sha(OUT/'official_receipts.json'),
                generation_seconds=seal['seconds'],new_calls=0,GPU_hours=0,GT_open_attempts=0,
                exact_recompute_max_error=0.))


def report(doc):
    macro=doc['macro']
    subset=('成对差值','成对地址单点','独立均匀地址')
    comparisons=dict(doc['calibration'],aggregate=doc['totals'])
    rows=[]
    for d,layers in comparisons.items():
        for group,p in zip(subset,layers,strict=True):
            for target,(n,*stats) in zip(('教师','候选真值'),p,strict=True):
                rows.append([d,group,target,int(n),*[format(x/n,'.6f') if n else None for x in stats]])
    fields=('HOTA','DetA','AssA','IDF1','TP50','FP50','FN50','rows')
    blocks=[
        '# 真实成对反馈的因果核传播',
        '六方向，148 单元、3,506 条表达。成对与点蒸馏采用相同双臂实付账本。'
        f'成对递归固定人数的六向宏 HOTA 为 {macro["PAIR_ADAPT_AT_BASE"]:.6f}，'
        f'较 BASE {macro["PAIR_ADAPT_AT_BASE"]-macro["BASE"]:+.6f}，'
        f'较同费用点对照 {macro["PAIR_ADAPT_AT_BASE"]-macro["POINT_SIGNED_AT_BASE"]:+.6f}。'
        f'预登记试验门槛通过状态为 {doc["passes"]}。',
        table(['方案','六向宏 HOTA','相对 BASE'],[[k,v,v-macro['BASE']] for k,v in macro.items()]),
        table(['方向','方案',*fields],[[d,a,*[m[k] for k in fields]] for d,r in doc['metrics'].items() for a,m in r.items()]),
        '## 反馈外推及选择改动',
        table(['方向','观测分组','评价目标','样本',*FORECASTS],rows),
        '仅在已封存后计算教师与真值误差。成对差值使用均方差，其余为 Brier。'
        '独立均匀地址排除了原主动账本以及 513 对的精确同址。',
        table(['读出','独立地址','折模型有历史','改分数','非零绝对修正 p50/p90/p99/最大值'],
              [[d,*r.values()] for d,r in doc['probability_shifts'].items()]),
        table(['方向','读取','改分的旧榜外行','改分的旧榜内行'],
              [[d,a,*v] for d,r in doc['reach'].items() for a,v in zip(VARIANTS,r,strict=True)]),
        table(['方向','方案','新增真匹配','新增误选','移除匹配','移除误选'],
              [[d,a,*r] for d,s in doc['changes'].items() for a,r in s.items()]),
        table(['方向','真实成对预测俱有先验支撑','独立地址具有先验支撑'],
              [[d,r.get('new_pairs_supported',0),r.get('independent_supported',0)] for d,r in doc['support'].items()]),
        table(['方向','比较','点差','95% 原视频区间'],
              [[d,a,r['delta'],r['ci95']] for d,s in doc['paired'].items() for a,r in s.items()]),
        '原视频配对聚类 2,000 次，种子 0。KITTI 为点估计。',
        '## 冻结输入与运行成本',
        '原付费 14,038 次、2,422,554 视觉 token，配对输入共同另含 1,026 次及 194,912 视觉 token。'
        '本轮没有新 VLM 或 GPU。GT-free 生成尝试打开 GT 为 0，并通过真因果半前缀一致性。',
        f'CPU 回放封存墙钟 {doc["generation_seconds"]:.2f} 秒，'
        f'官评 {doc["official"].get("total_wall_seconds",0):.2f} 秒。'
        '这里只计冻结输入回放，原图冷启动速度保留独立验收。'
        '全单元固定原人数和共享新人数的对照已断言，官评复算误差 0.0。全部是 DEV。',
        table(['预登记条件','通过'],list(doc['gates'].items())),
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标及封存摘要]({NAME}.json)',
    ]
    write(PUBLIC/(NAME+'.json'),doc)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
    print('MACRO',macro,'GATES',doc['gates'],flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','prepare','evaluate','refresh_report'))
    phase=p.parse_args().phase
    if phase=='refresh_report':
        doc=read(PUBLIC/(NAME+'.json'))
        source=OUT/'before_GT.json'
        assert doc['source']==sha(source)
        doc['probability_shifts']=independent_shifts(read(source))
        report(doc)
    else:
        globals()[phase]()
