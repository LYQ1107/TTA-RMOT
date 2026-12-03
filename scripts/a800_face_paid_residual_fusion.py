"""Causal, leave-ID-out visual residual calibration for sealed teacher pairs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_residual_paid_support as clock
from scripts import a800_face_residual_paid_witness as witness
from scripts import a800_face_residual_retrieval as retrieval
from scripts.a800_face_visual_credit_validation import recording
from scripts.a800_face_measurement_tables import table

NAME = 'face_paid_residual_fusion_20261203'
OUT = witness.OUT.with_name(NAME)
gaze,read,sha,write = clock.gaze,clock.read,clock.sha,clock.write
ARMS = ('TEACHER', 'PRIOR', 'FIXED', 'LOCAL', 'PAST')
BOOKS = ('prior_count', 'residual_count')


def route(row):
    return '/'.join(clock.route(row))


def terms(b, v, y):
    residual = v - b
    return np.array([1., residual*(y-b), residual**2])


def coefficient(moment):
    return float(np.clip((.5+moment[1])/(1+moment[2]),0,1))


def corrected(teacher, source, visual, weight):
    a,b,c = logit(np.clip([teacher,source,visual],1e-5,1-1e-5))
    return float(expit(a+weight*np.clip(c-b,-2.,2.)))


def replay_subset(obs, base, margin, visual, paid, probes, cutoff):
    frames = {row[0] for row in paid if row[0]<=cutoff}
    frames.update(row[1] for row in probes if row[1]<=cutoff)
    positions = np.flatnonzero(np.isin(obs[:,0],list(frames)))
    if not len(positions):
        return []
    parts = retrieval.replay(obs[positions],base[:,positions],margin[:,positions],
                             lambda i: visual(positions[i]),paid,probes,768)[1]
    return [[i,q,int(positions[j]),*fields] for i,q,j,*fields in parts]


def extract(item):
    file,pin,answer_pin,support = item
    guard=gaze.generation_guard()
    file=Path(file)
    assert sha(file)==pin
    unit=read(file)
    assert not unit['GT_open_attempts']
    task=unit['prior']['task']
    d,v=task['pair'],task['video']
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    qidx={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    indices={tuple(row):i for i,row in enumerate(obs)}
    support_path,h=support
    support_path=Path(support_path)
    assert sha(support_path)==h
    clock_data=read(support_path)
    source=Path(clock_data['clock'])
    assert sha(source)==clock_data['sealed_plan'][str(source)]
    book=read(source)
    original=Path(unit['paid_path'])
    assert sha(original)==unit['paid_sha']
    plan=read(original)
    assert not plan['GT_open_attempts'] and not clock_data['GT_open_attempts']
    paid=plan['paid']
    archived=file.with_name('forecasts.json')
    assert sha(archived)==unit['files']['forecasts.json']
    history=[p for p in read(archived) if p[0]==-1]
    prior_vis={(q,pos):row for _,q,pos,*fields in history for row in [fields]}
    assert len(book)==len(paid)==len(history)==len(prior_vis)
    events=[]
    for a,(f,q,t,_,score) in zip(book,paid,strict=True):
        assert [a['frame_id'],qidx[a['query_id']],a['track_id']]==[f,q,t]
        assert max(a['causal_frames'])<=f
        first,valid,p=prior_vis[q,indices[f,t]]
        events.append(dict(frame=f,query=q,track=t,route=route(a),target=score,valid=all(valid),
                           source=p[0],visual=p[3]))
    answers=[]
    new_predictions={}
    source_pins={str(file):pin,str(support_path):h,str(archived):sha(archived)}
    if answer_pin is not None:
        p,h=answer_pin
        p=Path(p)
        assert sha(p)==h
        ans=read(p)
        payload=p.with_name('answers.json')
        assert not ans['GT_open_attempts'] and sha(payload)==ans['answers']
        answers=read(payload)
        source_pins[str(p)]=h
        d_,v_,model,target_,meta,original_obs,base,margin=retrieval.host.archive.bank(plan['unit'])
        assert (d_,v_,target_)==(d,v,target)
        assert [q['expression_id'] for q in meta['episodes']]==list(qidx)
        np.testing.assert_array_equal(original_obs,obs)
        features,pcd_path,pcd_pin = retrieval.load_pcd(target,model,v,meta,obs)
        assert pcd_path==unit['features'] and pcd_pin==unit['feature_sha']
        requests=[]
        for j,a in enumerate(answers):
            assert a['frame']<=int(obs[-1,0])
            for k,tr in enumerate(a['candidate_ids']):
                requests.append((2*j+k,a['frame'],qidx[a['query']['query_id']],tr))
        parts=replay_subset(obs,base,margin,features,paid,requests,int(obs[-1,0]))
        assert [row for row in parts if row[0]==-1] == history
        novel=[row for row in parts if row[0]>=0]
        assert len(novel)==2*len(answers) and all(a[3] and any(a[4]) for a in novel)
        new_predictions={i:(fields[-1][0],fields[-1][3]) for i,*fields in novel}
        cutoff=int(unit['cut'])
        early=replay_subset(obs,base,margin,features,paid,requests,cutoff)
        assert early==[z for z in parts if obs[z[2],0]<=cutoff]
    assert not guard
    result=OUT/'extract'/d/(v+'.json')
    write(result,dict(direction=d, video=v,target=target,events=events,answers=answers,visual=new_predictions,
                      sources=source_pins,GT_open_attempts=0))
    return str(result),sha(result)


def apply(history, responses, partial_scores, shared):
    pending=defaultdict(list)
    for row in history:
        pending[row['frame']].append(row)
    queries=defaultdict(list)
    for i,row in enumerate(responses):
        queries[row['frame']].append((i,row))
    memory=defaultdict(lambda:np.zeros(3))
    own={}
    trace=[]
    fit=Counter()
    for t in sorted(pending.keys()|queries.keys()):
        for i,row in queries[t]:
            key=route(row['query'])
            scores=defaultdict(list)
            weights=[]
            for j,(tr,teacher) in enumerate(zip(row['candidate_ids'],row['probability'],strict=True)):
                b,v=partial_scores[str(2*i+j)]
                m=memory[key]-own.get((key,tr),0)
                old=shared.get(key,np.zeros(3))
                local=coefficient(m)
                past=coefficient(m+old)
                weights.append([local,past,int(m[0]),int(old[0])])
                for name,p in zip(ARMS,(teacher,v,corrected(teacher,b,v,.5),
                                        corrected(teacher,b,v,local),corrected(teacher,b,v,past)),strict=True):
                    scores[name].append(p)
            trace.append(dict(frame=t,query=row['query']['query_id'],track=row['candidate_ids'],
                              route=key,prob=dict(scores),weights=weights))
        batch={}
        for r in pending[t]:
            key,tr=r['route'],r['track']
            address=(key,tr)
            if not r['valid'] or address in own or address in batch:
                continue
            b,v,p=(r[k] for k in ('source','visual','target'))
            m=memory[key]
            w1,w2=coefficient(m),coefficient(m+shared.get(key,np.zeros(3)))
            for name,w in zip(('FIXED','LOCAL','PAST'),(.5,w1,w2),strict=True):
                fit[name]+=(b+w*(v-b)-p)**2
            fit['PRIOR']+=(v-p)**2
            fit['SOURCE']+=(b-p)**2
            fit['n']+=1
            batch[address]=terms(b,v,p)
        for (key,tr),s in batch.items():
            own[key,tr]=s
            memory[key]+=s
    return trace,dict(memory),dict(fit)


def contract():
    check=coefficient(terms(.1,.9,1))
    assert .5<check<1
    assert corrected(.8,.3,.7,.5)>.8
    assert np.isclose(corrected(.6,.4,.4,.5),.6)
    row=dict(frame=1,query_id='x',query_text='shirt',view='CROP',candidate_ids=[1,2],probability=[.8,.8])
    group=route(row)
    row['query']={a:row[a] for a in ('query_id','query_text','view')}
    synthetic=[dict(frame=0,query=0,track=1,source=.1,visual=.9,target=1,valid=True,route=group)]
    repeated=dict(synthetic[0],frame=1,track=2)
    probabilities={'0':(.1,.9),'1':(.1,.9)}
    trace,_,stats=apply(synthetic+[repeated],[row],probabilities,{})
    trace_without_same_frame,_,_=apply(synthetic,[row],probabilities,{})
    assert trace==trace_without_same_frame and stats['n']==2
    assert trace[0]['weights'][0][0]==.5 and np.isclose(trace[0]['weights'][1][0],check)
    print('PASS neutral odds, proper fit, leave-track-out, and deferred same-frame updates',flush=True)


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    contract()
    rp=retrieval.OUT/'before_GT.json'
    cp=clock.OUT/'before_GT.json'
    wp=witness.OUT/'before_GT.json'
    r,c,w=map(read,(rp,cp,wp))
    assert not (r['GT_open_attempts'] or c['GT_open_attempts'] or w['GT_open_attempts'])
    assert w['plan']==sha(cp)
    support={tuple(Path(f).parts[-2:]):(f,h) for f,h in c['units'].items()}
    answers={tuple(Path(f).parts[-3:-1]):(f,h) for f,h in w['units'].items()}
    jobs=[]
    for f,h in r['units'].items():
        d,v=Path(f).parts[-3:-1]
        jobs.append((f,h,answers.get((d,v)),support[d,v+'.json']))
    with ProcessPoolExecutor(12) as pool:
        collected=dict(pool.map(extract,jobs))
    observations=defaultdict(lambda:defaultdict(list))
    for f,h in collected.items():
        assert sha(Path(f))==h
        a=read(Path(f))
        group=recording(a['video']) if a['target']=='SportsMOT' else a['video']
        observations[a['direction']][group].append((f,h,a))
    output={}
    total=0
    for d,groups in observations.items():
        earlier=defaultdict(lambda:np.zeros(3))
        for rec,units in sorted(groups.items()):
            additions=defaultdict(lambda:np.zeros(3))
            for f,h,u in sorted(units,key=lambda row:row[2]['video']):
                predictions,used,loss=apply(u['events'],u['answers'],u['visual'],earlier)
                assert len(predictions)==len(u['answers'])
                for key,stats in used.items():
                    additions[key]+=stats
                cut=max((p['frame'] for p in predictions),default=-1)//2
                sp,_u,_s=apply([p for p in u['events'] if p['frame']<=cut],
                                [p for p in u['answers'] if p['frame']<=cut],u['visual'],earlier)
                assert sp==[p for p in predictions if p['frame']<=cut]
                score=OUT/d/(u['video']+'.json')
                write(score,dict(direction=d,video=u['video'],source={f:h},recording=rec,
                                 predictions=predictions,proxy=loss,GT_open_attempts=0))
                output[str(score)]=sha(score)
                total+=len(predictions)
            for key,n in additions.items():
                earlier[key]+=n
    assert total==532 and len(output)==148 and not guard
    write(OUT/'before_GT.json',dict(units=output,inputs={str(p):sha(p) for p in (rp,cp,wp)},extract=collected,
                                   pairs=total,seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(output),total,flush=True)


def outcome(fh):
    from scripts.a800_face_proxy_risk import truth

    f,h=fh
    source=Path(f)
    assert sha(source)==h
    u=read(source)
    assert not u['GT_open_attempts']
    d,v=u['direction'],u['video']
    selected=u['predictions']
    if not selected:
        return d,v,u['recording'],None,u['proxy']
    target=gaze.PAIRS[d][1]
    meta=gaze.subset_metadata(target,v)
    y=truth(meta,target,v)
    obs={tuple(o):i for i,o in enumerate(meta['videos'][v]['observations'])}
    qid={e['expression_id']:i for i,e in enumerate(meta['episodes'])}
    measured=np.array([[p['prob'][arm] for p in selected] for arm in ARMS])
    gt=np.array([[y[qid[p['query']],obs[p['frame'],tr]] for tr in p['track']] for p in selected])
    scores={}
    threshold_scores={}
    n=(measured[0]>=.8).sum(0)
    measured_keys=[(p['frame'],p['query'],p['track']) for p in selected]
    for arm,p in zip(ARMS,measured,strict=True):
        ranked={}
        for t,k in zip(BOOKS,n,strict=True):
            matched=[]
            for col in (0,1):
                indices=sorted(range(len(gt)),key=lambda j:(-p[j,col],*measured_keys[j][:2],measured_keys[j][2][col]))
                matched.append(int(gt[indices[:k],col].sum()))
            ranked[t]=[int(k),*matched]
        scores[arm]=ranked
        hit=p>=.8
        threshold_scores[arm]=[int(z.sum()) for z in (hit,hit&gt,hit&~gt)]
    return d,v,u['recording'],dict(scores=scores,threshold=threshold_scores,pairs=len(selected)),u['proxy']


def evaluate():
    p=OUT/'before_GT.json'
    pin=read(p)
    assert not pin['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in (pin['inputs']|pin['extract']).items())
    with ProcessPoolExecutor(8) as pool:
        records=list(pool.map(outcome,pin['units'].items()))
    sets=defaultdict(lambda:defaultdict(list))
    proxies=defaultdict(Counter)
    raw={}
    for d,v,record,result,proxy in records:
        proxies[d].update(proxy)
        if result is not None:
            sets[d][record].append(result)
            raw[f'{d}/{v}']=result
    output={}
    quota=read(retrieval.PUBLIC/(witness.NAME+'_QUOTA.json'))['shared_video_counts']
    comparisons=(('PAST','FIXED',1,1),('PAST','TEACHER',1,1),('PAST','TEACHER',1,0),
                 ('LOCAL','FIXED',1,1),('FIXED','TEACHER',1,1))
    for d,group in sets.items():
        trials={}
        intervals={}
        for tag in BOOKS:
            per_cluster=np.array([sum(np.array([r['scores'][a][tag] for a in ARMS]) for r in rset)
                                  for rset in group.values()])
            totals=per_cluster.sum(0)
            trials[tag]=dict(zip(ARMS,totals.tolist(),strict=True))
            base=quota[d][tag]
            assert trials[tag]['TEACHER']==[base[k] for k in ('shared_count','prior_TP','residual_TP')]
            tags={}
            for a,b,za,zb in comparisons:
                pa,pb=ARMS.index(a),ARMS.index(b)
                change=totals[pa,1+za]-totals[pb,1+zb]
                iv=None
                if gaze.PAIRS[d][1]!='KITTI-V2':
                    n=len(per_cluster)
                    draws=np.random.RandomState(0).randint(n,size=(2000,n))
                    sample=per_cluster[draws].sum(1)
                    delta=(sample[:,pa,1+za]-sample[:,pb,1+zb])/np.maximum(1,sample[:,pa,0])
                    iv=np.quantile(delta,[.025,.975]).tolist()
                tags[f'{a}_{za}-{b}_{zb}']=dict(tp_delta=int(change),ci95=iv)
            intervals[tag]=tags
        flat=[r for s in group.values() for r in s]
        threshold={a:np.sum([r['threshold'][a] for r in flat],axis=0).tolist() for a in ARMS}
        output[d]=dict(quotas=trials,bootstrap=intervals,threshold=threshold,clusters=len(group),
                       pairs=sum(r['pairs'] for r in flat),proxy=proxies[d])
    gate={d:dict(reference=output[d]['bootstrap']['prior_count']['PAST_1-TEACHER_0']['tp_delta']>0,
                    adaptive=output[d]['bootstrap']['prior_count']['PAST_1-FIXED_1']['ci95'][0]>=0)
          for d in ('C3','C4')}
    passed=all(all(x.values()) for x in gate.values())
    rows=[[d,k,a,*r] for d,z in sorted(output.items()) for k,pairs in z['quotas'].items() for a,r in pairs.items()]
    intervals=[[d,k,a,r['tp_delta'],r['ci95']]
               for d,z in sorted(output.items()) for k,c in z['bootstrap'].items() for a,r in c.items()]
    proxy=[[d,int(z['n']),*[z[a]/z['n'] if z['n'] else None for a in ('SOURCE','PRIOR','FIXED','LOCAL','PAST')]]
           for d,z in sorted(proxies.items())]
    report=['# 同槽答复的留身份视觉残差校正',
            f'准入 {passed}。复用全部 532 个已封存配对及 148 单元因果历史，新增教师调用零。',
            table(['方向','固定名额来源','方案','名额','原榜外候选真确认','检索候选真确认'],rows),
            table(['方向','固定名额来源','比较','真确认差','95% 录像区间'],intervals),
            table(['方向','独立已付费身份／视路','源 Brier','融合 Brier','固定 Brier','本视频 Brier','跨录像 Brier'],proxy),
            f"CPU 生成与复核 {pin['seconds']:.2f} 秒。先封存预测分数，再以官方过滤匹配独立计数。",
            f'[事前规程]({NAME}_PROTOCOL.md) · [逐录像结果与完整门槛]({NAME}.json)']
    write(retrieval.PUBLIC/(NAME+'.json'),dict(source=sha(p),metrics=output,gate=gate,passed=passed,raw=raw,
                                              GT_open_attempts=0,new_calls=0))
    (retrieval.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('RESULT',gate,{d:z['quotas']['prior_count'] for d,z in output.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
