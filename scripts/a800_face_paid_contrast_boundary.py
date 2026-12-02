"""Replay paid strong contrasts as held-track same-frame roster comparisons."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations_with_replacement
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from flex_uda.active.team_evidence import ProperMixture
from scripts import a800_face_pairwise_propagation as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_paid_contrast_boundary_20261203'
OUT = prior.OUT.with_name(NAME)
PUBLIC = prior.PUBLIC
gaze, read, sha, write = prior.gaze, prior.read, prior.sha, prior.write
archive = prior.archive.host.archive
MODES = ('POINT', 'LOCAL', 'SIGNED', 'RECURSIVE')
FOLDS = tuple(combinations_with_replacement(range(prior.FOLDS),2))
THRESHOLD = .25


def matched(paid):
    """Greedily pair unused opposite receipts within one frame/query/view."""
    waiting = defaultdict(list)
    pairs = []
    for f,q,tr,view,p in paid:
        if .2 < p < .8:
            continue
        anchor = waiting[f,q,view]
        for j in range(len(anchor)-1,-1,-1):
            other,value = anchor[j]
            if other != tr and (value >= .8) != (p >= .8):
                anchor.pop(j)
                a,b = sorted(((other,value),(tr,p)))
                pairs.append((f,q,a[0],b[0],a[1],b[1],view))
                break
        else:
            anchor.append((tr,p))
    return pairs


class Heads:
    def __init__(self, kernel, dimension):
        self.models = (prior.Ridge(kernel,dimension),prior.Ridge(np.eye(len(kernel)),dimension),
                       prior.Ridge(kernel,dimension))
        self.trust = ProperMixture()

    def scores(self, x):
        y = np.stack([np.einsum('qnd,qd->qn',x,m.weight,optimize=False) for m in self.models])
        return np.concatenate((y,(self.trust.weight*y[-1])[None]),axis=0)

    def add(self, q, vector, answer, predicted_difference):
        delta = vector[1]-vector[0]
        target = answer[1]-answer[0]
        point,local,shared = self.models
        point.append(vector,[q,q],np.asarray(answer)-.5)
        for model in (local,shared):
            model.append(delta[None],[q],[target])
        self.trust.observe(0.,predicted_difference,target)


def choice(scores, baseline, folds, key, forward):
    """Vectorized maximum outsider-to-incumbent score contrast for one fold order."""
    a,b = key if forward else key[::-1]
    outsiders = ~baseline & (folds==a)
    insiders = baseline & (folds==b)
    inc = np.argmax(np.where(outsiders,scores,-np.inf),axis=2)
    out = baseline.shape[1]-1-np.argmin(np.where(insiders,scores,np.inf)[:,:,::-1],axis=2)
    high = np.take_along_axis(scores,inc[:,:,None],axis=2)[:,:,0]
    low = np.take_along_axis(scores,out[:,:,None],axis=2)[:,:,0]
    valid = outsiders.any(1)&insiders.any(1)
    return np.where(valid,high-low,-np.inf),inc,out


def stream(obs, base, pcd, geometry, kernel, pairs, video, dimension):
    events = defaultdict(list)
    for pair in pairs:
        events[pair[0]].append(pair)
    states = {k:Heads(kernel,dimension) for k in FOLDS}
    trained = set()
    id_fold = {t:prior.held_fold(video,t) for t in np.unique(obs[:,1])}
    output = {arm:base.copy() for arm in MODES}
    records = []
    changes = np.zeros(len(MODES),dtype=np.int64)
    for f,ix in gaze.by_frame(obs).items():
        actions = events.get(f,())
        if not trained and not actions:
            continue
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        ids = obs[ix,1]
        fold = np.array([id_fold[t] for t in ids])
        old = base[:,ix]
        x = prior.features(pcd(ix),geometry[ix])
        support = {k:states[k].scores(x) for k in sorted(trained)}
        size = (len(MODES),len(base))
        score = np.full(size,-np.inf)
        pos = np.zeros(size,dtype=int)
        neg = np.zeros(size,dtype=int)
        candidates = (old.any(1)&(~old).any(1)).any()
        if candidates:
            for key,a in support.items():
                for order in ((True,) if key[0]==key[1] else (True,False)):
                    val,j,k = choice(a,old,fold,key,order)
                    better = (val > score) | ((val==score)&((j<pos)|((j==pos)&(k>neg))))
                    score = np.where(better,val,score)
                    pos = np.where(better,j,pos)
                    neg = np.where(better,k,neg)
            for c,name in enumerate(MODES):
                q = np.flatnonzero(score[c] > THRESHOLD)
                output[name][q,ix[neg[c,q]]] = False
                output[name][q,ix[pos[c,q]]] = True
                changes[c]+=len(q)
        if not actions:
            continue
        loc = dict(zip(ids,range(len(ids)),strict=True))
        updates=[]
        for _,q,a,b,pa,pb,view in actions:
            i,j=loc[a],loc[b]
            key=tuple(sorted((fold[i],fold[j])))
            found=support.get(key)
            predicted=np.zeros(len(MODES)) if found is None else found[:,q,j]-found[:,q,i]
            records.append([int(f),q,a,b,pa,pb,view,len(states[key].models[-1].q),predicted.tolist()])
            updates.append((q,i,j,pa,pb,float(predicted[2])))
        # Every forecast above uses the same strictly earlier parameter version.
        for q,i,j,pa,pb,estimated in updates:
            for key,state in states.items():
                if fold[i] not in key and fold[j] not in key:
                    state.add(q,x[q,[i,j]],[pa,pb],estimated)
                    trained.add(key)
    return output,records,changes.tolist(),{
        '/'.join(map(str,k)):len(s.models[-1].q) for k,s in states.items()}


def contract():
    prior.contract()
    rows=[(0,1,3,'CROP',.9),(0,1,9,'CROP',.95),(0,1,4,'CROP',.01),
          (0,1,7,'CLIP',.08),(0,1,6,'CROP',.02),(1,1,11,'CROP',.05)]
    assert matched(rows)==[(0,1,4,9,.01,.95,'CROP'),(0,1,3,6,.9,.02,'CROP')]
    old=np.array([[True,True,False,False]])
    score=np.array([[[0.,0.,.8,.8]]]*len(MODES))
    values=choice(score,old,np.array([0,0,1,1]),(0,1),False)
    assert values[1].tolist()==[[2]]*len(MODES) and values[2].tolist()==[[1]]*len(MODES)
    np.testing.assert_allclose(values[0],.8)
    obs=np.array([(f,t) for f in (0,1,2) for t in (1,2,3,4)])
    base=np.tile(old,(1,3))
    geom=np.zeros((len(obs),2))
    bank=np.tile(np.array([[[0.,0.],[1.,1.],[1.,0.],[-1.,1.]]]),(1,3,1))
    pairs=matched([(0,0,1,'CROP',.9),(0,0,2,'CROP',.1),(1,0,1,'CROP',.8),(1,0,2,'CROP',.2)])
    full,rec,_,support=stream(obs,base,lambda ix:bank[:,ix],geom,np.eye(1),pairs,'test',4)
    blocked={prior.held_fold('test',1),prior.held_fold('test',2)}
    assert all(not count for pair,count in support.items() if set(map(int,pair.split('/')))&blocked)
    assert rec[0][-2]==rec[1][-2]==0
    short,*_=stream(obs[:8],base[:,:8],lambda ix:bank[:,ix],geom[:8],np.eye(1),pairs,'test',4)
    for arm,z in short.items():
        np.testing.assert_array_equal(z,full[arm][:,:8])
    print('PASS disjoint same-frame pairing, two-ID-held-out ranking, tie rules and causality',flush=True)


def generate_unit(entry):
    f,pin=entry
    path=Path(f)
    assert sha(path)==pin
    source=read(path)
    assert not source['GT_open_attempts']
    unit=source['unit']
    d,v,model,t,meta,obs,base,_=archive.bank(unit)
    paid=source['paid']
    assert len(paid)==unit['calls']
    pairs=matched(paid)
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    keep=obs[:,0]<=cut
    before=matched([r for r in paid if r[0]<=cut])
    assert before==[r for r in pairs if r[0]<=cut]
    feature_seal=None
    if pairs:
        frame,feat,feature_sha=prior.archive.load_pcd(t,model,v,meta,obs)
        feature_seal=[feat,feature_sha]
        dims=read(Path(feat).with_name('metadata.json'))
        boxes=np.asarray([r.split(',')[2:6] for r in meta['videos'][v]['lines']],float)
        order=np.argsort(obs[:,0],kind='stable')
        geom=np.empty((len(obs),6))
        geom[order]=prior.track_geometry(obs[order],boxes[order],dims['width'],dims['height'],prior.live.FPS[t])
        query,*_=prior.build_v4_signed_query_kernel([r['query_text'] for r in meta['episodes']],np.zeros(0))
        maps,records,changes,support=stream(obs,base,frame,geom,query,pairs,v,774)
        primary=np.flatnonzero(keep)
        prefix,pre_records,*_=stream(obs[keep],base[:,keep],lambda ix:frame(primary[ix]),
                                    geom[keep],query,before,v,774)
        assert pre_records==[r for r in records if r[0]<=cut]
        for arm in MODES:
            np.testing.assert_array_equal(prefix[arm],maps[arm][:,keep])
    else:
        maps={arm:base for arm in MODES}
        records=[];changes=[0]*len(MODES);support={}
    dest=OUT/d/v
    files={}
    write(dest/'pair_forecasts.json',records)
    files['pair_forecasts.json']=sha(dest/'pair_forecasts.json')
    tasks={'BASE':dict(unit['task'],method='BASE')}
    for k,arm in enumerate(MODES):
        z=maps[arm]
        assert int((base&~z).sum())==int((z&~base).sum())==changes[k]
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(z[:,ix].sum(1),base[:,ix].sum(1))
        folder=dest/arm
        gaze.seal_mask(folder,meta,z.ravel(),target=t,model=model,method=arm,GT_open_attempts=0)
        files[f'{arm}/predictions_seal.json']=sha(folder/'predictions_seal.json')
        tasks[arm]=dict(pair=d,video=v,folder=str(folder),method=arm)
    dest=dest/'unit.json'
    write(dest,dict(tasks=tasks,files=files,original=unit,original_input=f,original_sha=pin,
                    paired=len(pairs),changes=changes,fold_support=support,feature_seal=feature_seal,
                    cut=cut,GT_open_attempts=0))
    return str(dest),sha(dest)


def prepare():
    start=perf_counter()
    contract()
    guard=gaze.generation_guard()
    main=archive.OUT/'before_GT.json'
    r=read(main)
    assert not r['GT_open_attempts'] and len(r['plans'])==148
    assert all(sha(Path(f))==pin for f,pin in r['source'].items())
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(generate_unit,r['plans'].items()))
    done=[read(Path(p)) for p in units]
    count=sum(u['paired'] for u in done)
    assert len(units)==148 and not guard
    totals={k:sum(u['original'][k] for u in done) for k in ('episodes','calls','tokens')}
    assert count==419 and totals==dict(episodes=3506,calls=14038,tokens=2422554)
    write(OUT/'before_GT.json',dict(input_sha=sha(main),units=units,totals=totals,paired_count=count,
                         GT_open_attempts=0,additional_calls=0,GPU_hours=0,seconds=perf_counter()-start))
    print('SEALED',count,'paid strong contrasts and',len(units)*len(MODES),'predictions',flush=True)


def diagnose(job):
    from scripts.a800_face_proxy_risk import truth

    folder,u=job
    d,v,_,t,meta,obs,base,_=archive.bank(u['original'])
    labels=truth(meta,t,v)
    loc={tuple(r):j for j,r in enumerate(obs)}
    stats=Counter()
    mse=np.zeros((2,len(MODES)+1))
    for f,q,a,b,pa,pb,view,prior_count,s in read(folder/'pair_forecasts.json'):
        p,j=loc[f,a],loc[f,b]
        assert (pa>=.8)!=(pb>=.8)
        y,z=(float(labels[q,k]) for k in (p,j))
        teacher=pb-pa
        ground=z-y
        sign=1 if teacher > 0 else -1
        h,l=(j,p) if sign>0 else (p,j)
        stats.update(pairs=1,supported=int(bool(prior_count)),true_preference=int(ground*sign>0),
                     wrong_preference=int(ground*sign<0),both_true=int(y==1 and z==1),
                     neither=int(y==0 and z==0),
                     current_boundary=int(not base[q,h] and base[q,l]),
                     current_helpful=int(not base[q,h] and base[q,l] and ground*sign>0),
                     harmful_when_swapped=int(not base[q,h] and base[q,l] and ground*sign<0))
        forecast=np.r_[0.,s]
        mse+=np.stack(((forecast-teacher)**2,(forecast-ground)**2))
    edits={}
    for arm in MODES:
        z=gaze.mask_from_seal(Path(u['tasks'][arm]['folder']),meta)
        added,removed=z&~base,base&~z
        edits[arm]=[int(x.sum()) for x in (added&labels,added&~labels,removed&labels,removed&~labels)]
    return d,v,stats,mse,edits


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    p=OUT/'before_GT.json'
    frozen=read(p)
    assert not frozen['GT_open_attempts'] and frozen['input_sha']==sha(archive.OUT/'before_GT.json')
    units=[]
    for f,pin in frozen['units'].items():
        path=Path(f)
        assert sha(path)==pin
        r=read(path)
        assert not r['GT_open_attempts'] and sha(Path(r['original_input']))==r['original_sha']
        assert all(sha(path.parent/k)==h for k,h in r['files'].items())
        if r['feature_seal']:
            key,h=r['feature_seal']
            assert sha(Path(key))==h
        units.append((path.parent,r))
    tasks=[r['tasks'][arm] for _,r in units for arm in MODES]
    for q in tasks:
        gaze.verify_predictions(Path(q['folder']))
    stamp=OUT/'evaluation.json'
    if stamp.exists():
        saved=read(stamp)
        assert saved['seal']==sha(p)
        official=saved['official']
    else:
        official=evaluate_many(tasks,max_workers=20,use_cache=False)
        write(stamp,dict(official=official,seal=sha(p)))
    with ProcessPoolExecutor(12) as pool:
        evaluations=list(pool.map(diagnose,units))
    metrics,paired,signals,errors,edits={},{},{},{},{}
    baseline=read(PUBLIC/(prior.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        selected=[u for _,u in units if u['tasks']['BASE']['pair']==d]
        by_video=defaultdict(dict)
        scores={}
        for arm in ('BASE',*MODES):
            scores[arm],data,error=result([q['tasks'][arm] for q in selected])
            assert error==0
            for v,a in data.items():
                k=archive.recording(v) if target=='SportsMOT' else v
                by_video[k][arm]=by_video[k].get(arm,0.)+a
        assert abs(scores['BASE']['HOTA']-baseline['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=scores
        comparisons=[(a,'BASE') for a in MODES]+[('RECURSIVE','POINT'),('RECURSIVE','SIGNED'),('SIGNED','LOCAL')]
        paired[d]={f'{a}-{b}':archive.intervals(by_video,a,b,target=='KITTI-V2') for a,b in comparisons}
        group=[(s,e,m) for k,_,s,e,m in evaluations if k==d]
        counts=Counter()
        for s,_,_ in group:
            counts.update(s)
        signals[d]=dict(counts)
        errors[d]=np.sum([e for _,e,_ in group],axis=0).tolist()
        edits[d]={a:np.sum([m[a] for _,_,m in group],axis=0).tolist() for a in MODES}
    receipts={}
    for t in tasks:
        folder=Path(t['folder'])
        path=folder/'official_completion.json'
        r=read(path)
        assert r['status']=='PASS' and not r['official_episode_reuse']['cached']
        assert r['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert r['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        receipts[str(path)]=sha(path)
    write(OUT/'official_receipts.json',dict(source=sha(p),evaluation=sha(stamp),receipts=receipts))
    macro={a:mean(m[a]['HOTA'] for m in metrics.values()) for a in ('BASE',*MODES)}
    gates=dict(macro=macro['RECURSIVE']-macro['BASE']>=.30,
               positive=sum(m['RECURSIVE']['HOTA']>m['BASE']['HOTA'] for m in metrics.values())>=4,
               same_cost=macro['RECURSIVE']-macro['POINT']>=.10)
    report(dict(metrics=metrics,macro=macro,paired=paired,signals=signals,errors=errors,edits=edits,
                gates=gates,passed=all(gates.values()),official=official,source=sha(p),
                official_sha=sha(OUT/'official_receipts.json'),totals=frozen['totals'],
                generation_seconds=frozen['seconds'],GT_open_attempts=0,exact_recompute_max_error=0.,
                new_calls=0,GPU_hours=0))


def report(data):
    macro=data['macro']
    columns=('pairs','supported','true_preference','wrong_preference','both_true','neither',
             'current_boundary','current_helpful','harmful_when_swapped')
    fields=('HOTA','DetA','AssA','IDF1','TP50','FP50','FN50','rows')
    blocks=[
        '# 原账本强肯否对与同人数边界校正',
        '全六方向、148 单元、3,506 表达。共享账本内的 419 对同帧且同视图的真实答复，不改变旧预算。'
        f'递归边界六向宏 HOTA {macro["RECURSIVE"]:.6f}，较 BASE {macro["RECURSIVE"]-macro["BASE"]:+.6f}，'
        f'相对同成本点对照 {macro["RECURSIVE"]-macro["POINT"]:+.6f}。晋级状态为 {data["passed"]}。',
        table(['方案','宏 HOTA','相对 BASE'],[[arm,h,h-macro['BASE']] for arm,h in macro.items()]),
        table(['方向','方案',*fields],[[d,a,*[h[k] for k in fields]] for d,r in data['metrics'].items() for a,h in r.items()]),
        '## 旧视觉账本提供的配对信号',
        table(['方向','总对数','有严格留折历史','教师方向正确','教师方向反向','都真','都不匹配',
               '肯定候选在外、否定候选在内','真实有益的换位','真实有害的换位'],
              [[d,*[r.get(k,0) for k in columns]] for d,r in data['signals'].items()]),
        table(['方向','监督','相等分数',*MODES],
              [[d,t,*[format(x/max(1,data['signals'][d]['pairs']),'.6f') for x in row]]
                for d,r in data['errors'].items() for t,row in zip(('冻结教师差','真值差'),r,strict=True)]),
        '真值只在封存之后读取。选对时使用真实教师的强肯否，误差统计属于固定主动回执的条件分布。',
        table(['方向','方案','新加入匹配','新加入错误','丢失匹配','删去误选'],
              [[d,a,*v] for d,r in data['edits'].items() for a,v in r.items()]),
        table(['方向','比较','HOTA差','95%区间'],
              [[d,k,v['delta'],v['ci95']] for d,r in data['paired'].items() for k,v in r.items()]),
        'Dance/SportsMOT 以原视频成对聚类 2,000 次，种子 0。KITTI 只报点估计。',
        f'CPU 生成封存 {data["generation_seconds"]:.3f} 秒；'
        f'独立官方评测 {data["official"].get("total_wall_seconds",0):.3f} 秒。'
        '相同的 14,038 笔答复、2,422,554 个视觉 token，新增 GPU 和 VLM 为 0。'
        '四个实验臂没有变更原人数，全部前缀一致。生成 GT 打开 0，官方复算误差 0.0。'
        '全部为 DEV，CPU 回放时间不等于原图端到端。',
        table(['预登记条件','通过'],list(data['gates'].items())),
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ]
    write(PUBLIC/(NAME+'.json'),data)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
    print('MACRO',macro,'GATES',data['gates'],flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','prepare','evaluate'))
    globals()[p.parse_args().phase]()
