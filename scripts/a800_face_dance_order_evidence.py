"""Apply the same validated temporal ordering to both sides of count-swapped controls."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_factored_fair as fair
from scripts.a800_face_measurement_tables import ci, table

NAME='face_dance_order_evidence_20261203'
OUT=fair.OUT.with_name(NAME)
PROTOCOL=NAME+'_PROTOCOL.md'
HALF_LIFE=0.
dual,gaze,read,sha,write=fair.dual,fair.gaze,fair.read,fair.sha,fair.write
SOURCES=('P',*fair.WITH_SIDE)


def reorder(obs,old,events,half_life=0.,*,return_soft=False):
    memory=dual.BrierMemory()
    state={}
    actual={}
    last=None
    previous=set()
    result=np.empty_like(old)
    soft=np.empty(old.shape,dtype=float) if return_soft else None
    n_queries=len(old)
    smoothed={}
    decay=np.exp(-np.log(2.)/(20*half_life)) if half_life else 0.
    for frame,ix in gaze.by_frame(obs).items():
        tracks=obs[ix,1]
        current=set(tracks)
        resident=current&previous if last==frame-1 else set()
        state={i:p for i,p in state.items() if i in resident}
        actual={(a,i):p for (a,i),p in actual.items() if i in resident}
        ranks=np.argsort(np.argsort(-old[:,ix],axis=1,kind='stable'),axis=1,kind='stable')
        native=(len(ix)-ranks-.5)/len(ix)
        current_reviews=events.get(frame,[])
        place={tr:j for j,tr in enumerate(tracks)}
        fit=[]
        for a,tr,y,prob in current_reviews:
            if tr in state:
                fit.append((a,tr,float(native[a,place[tr]]),float(state[tr][a]),y))
            actual[a,tr]=y
        for a,tr,y,prob in current_reviews:
            if prob is not None:
                state[tr]=prob
        mixed=native.copy()
        if state:
            weights=memory.weight(tracks)[0]
            for tr,values in state.items():
                j=place[tr]
                mixed[:,j]+=weights[j]*(values-mixed[:,j])
        for (a,tr),y in actual.items():
            assert 0<=a<n_queries
            mixed[a,place[tr]]=y
        if half_life:
            stable=mixed.copy()
            for tr in resident:
                j=place[tr]
                stable[:,j]+=decay*(smoothed[tr]-stable[:,j])
            smoothed={tr:stable[:,j].copy() for tr,j in place.items()}
        else:
            stable=mixed
        result[:,ix]=-np.argsort(np.lexsort((ranks,-mixed,-stable),axis=1),axis=1)
        if return_soft:
            soft[:,ix]=stable
        for a,tr,raw,side,y in fit:
            memory.observe(a,tr,0,raw,side,y)
        last,previous=frame,current
    return (result,soft) if return_soft else result


def contract():
    obs=np.array([[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    src=np.array([[1.,2.,1.,2.,1.,2.],[1.,2.,1.,2.,1.,2.]])
    calls={1:[(0,1,.9,np.array([.7,.9]))],
           2:[(1,2,.8,None)],4:[(0,2,.05,None)]}
    new=reorder(obs,src,calls)
    assert new[0,0]>new[0,1] and new[0,2]>new[0,3]
    assert new[1,4]<new[1,5] and new[1,2]<new[1,3]
    part=reorder(obs[:4],src[:,:4],{f:r for f,r in calls.items() if f<=2})
    np.testing.assert_array_equal(new[:,:4],part)
    for h in (.25,.5,1.):
        full=reorder(obs,src,calls,h)
        early=reorder(obs[:4],src[:,:4],{f:r for f,r in calls.items() if f<=2},h)
        np.testing.assert_array_equal(full[:,:4],early)
        np.testing.assert_array_equal(full[:,4:],new[:,4:])
    print('PASS current direct evidence, precise tie handling and causal identity expiry',flush=True)


def references(root):
    f=root/'before_GT.json'
    z=read(f)
    e=read(root/'official_receipts.json')
    assert not z['GT_open_attempts'] and e['source']==sha(f)
    assert all(sha(Path(p))==h for p,h in e['receipts'].items())
    return f,z


def generate_one(item):
    guard=gaze.generation_guard()
    path,h,old_file,oh=item
    p=Path(path)
    old_path=Path(old_file)
    assert sha(p)==h and sha(old_path)==oh
    control,primary=read(p),read(old_path)
    assert not control['GT_open_attempts'] and not primary['GT_open_attempts']
    assert all(sha(p.parent/k)==v for k,v in control['files'].items())
    assert all(sha(old_path.parent/k)==v for k,v in primary['files'].items())
    t=next(r for r in primary['tasks'] if r['method']=='RSI_ANY')
    d,v=t['pair'],t['video']
    folder=OUT/d/v
    record=folder/'sealed.json'
    if record.exists():
        x=read(record)
        assert x['control']==h and x['primary']==oh and not x['GT_open_attempts']
        return str(record),sha(record)
    meta=gaze.subset_metadata('Dance',v)
    obs=np.asarray(meta['videos'][v]['observations'])
    refs={'P':dict(t,method='P'),**{r['method']:r for r in control['tasks']}}
    values={k:gaze.mask_from_seal(Path(refs[k]['folder']),meta) for k in SOURCES}
    qids={r['expression_id']:i for i,r in enumerate(meta['episodes'])}
    actions=read(old_path.parent/'dual_actions.json')
    batches=read(old_path.parent/'dual_batches.json')
    act=read(p.parent/'answers.json')
    uniform=[dict(a['request'],probability=a['answer']['yes_probability'],key=a['answer']['request_id'],
                  causal_frames=a['causal_frames'],cache_hit=False) for a in act]
    events={k:dual.evidence(*( (actions,batches) if k=='P' else (uniform,read(p.parent/'batches.json'))),qids)
            for k in SOURCES}
    new={}
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    keep=obs[:,0]<=cut
    with np.load(p.parent/'sorting.npz') as order:
        for a in SOURCES:
            x=reorder(obs,order[a],events[a],HALF_LIFE)
            new[a]=fair.order_at_own_count(x,values[a],obs)
            shorter=reorder(obs[keep],order[a][:,keep],{f:r for f,r in events[a].items() if f<=cut},HALF_LIFE)
            np.testing.assert_array_equal(new[a][:,keep],fair.order_at_own_count(shorter,values[a][:,keep],obs[keep]))
    tests=[(a,b) for k in SOURCES[1:] for a,b in (('P',k),(k,'P'))]
    tasks={}
    receipts={}
    for a,b in tests:
        mode=f'{a}_AT_{b}'
        x=fair.project_framewise(new[a],values[b],obs)
        pred=folder/mode
        gaze.seal_mask(pred,meta,x.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=mode,GT_open_attempts=0)
        tasks[mode]=dict(pair=d,video=v,method=mode,folder=str(pred))
        receipts[mode]=sha(pred/'predictions_seal.json')
    np.savez_compressed(folder/'rank.npz',**new)
    assert not guard
    write(record,dict(tasks=tasks,receipts=receipts,old=refs,control=h,primary=oh,source=[path,old_file],
                      data=sha(folder/'rank.npz'),GT_open_attempts=0))
    return str(record),sha(record)


def generate():
    guard=gaze.generation_guard()
    contract()
    p,master=references(fair.OUT/'F25')
    old,original=references(dual.OUT)
    lookup={(Path(f).parent.parent.name,Path(f).parent.name):(f,h)
            for f,h in original['units'].items() if Path(f).name=='dual_sealed.json'}
    assert len(lookup)==50
    tasks=[(f,h,*lookup[Path(f).parent.parent.name,Path(f).parent.name]) for f,h in master['units'].items()]
    start=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units=dict(pool.map(generate_one,tasks))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(input={str(p):sha(p),str(old):sha(old)},units=units,
                                  sec=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    before=OUT/'before_GT.json'
    lock=read(before)
    assert not lock['GT_open_attempts'] and len(lock['units'])==50
    assert all(sha(Path(p))==h for p,h in (lock['units']|lock['input']).items())
    by={}
    for p in lock['units']:
        file=Path(p)
        z=read(file)
        assert not z['GT_open_attempts'] and sha(file.parent/'rank.npz')==z['data']
        assert [sha(Path(q)) for q in z['source']]==[z['control'],z['primary']]
        for a,t in z['tasks'].items():
            dest=Path(t['folder'])
            assert sha(dest/'predictions_seal.json')==z['receipts'][a]
            gaze.verify_predictions(dest)
        t=z['old']['P']
        by[t['pair'],t['video']]=z
    tasks=[t for z in by.values() for t in z['tasks'].values()]
    assert len(tasks)==200
    receipts=evaluate_many(tasks,max_workers=16,use_cache=False)
    official={}
    for r in tasks:
        dest=Path(r['folder'])
        path=dest/'official_completion.json'
        x=read(path)
        assert x['status']=='PASS' and x['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert x['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        official[str(path)]=sha(path)
    write(OUT/'official_receipts.json',dict(source=sha(before),receipts=official))
    stats,paired,passed={}, {}, {}
    for d in dual.parent.DIRECTIONS:
        group=[z for (dd,v),z in by.items() if dd==d]
        assert len(group)==25
        by_video=defaultdict(dict)
        stats[d],paired[d]={},{}
        tests={}
        for a in fair.WITH_SIDE:
            ab=f'P_AT_{a}'
            ba=f'{a}_AT_P'
            tests.update({ab:[z['tasks'][ab] for z in group],
                          ba:[z['tasks'][ba] for z in group],
                          'ORIGINAL_'+ab:[z['old'][ab] for z in group],
                          'ORIGINAL_'+ba:[z['old'][ba] for z in group],
                          a:[z['old'][a] for z in group]})
        tests['P']=[z['old']['P'] for z in group]
        for key,ts in tests.items():
            stats[d][key],values,error=result(ts)
            assert error==0 and len(values)==25
            for v,x in values.items():
                by_video[v][key]=x
        gate=[]
        for a in fair.WITH_SIDE:
            ab=f'P_AT_{a}';ba=f'{a}_AT_P'
            pairs=((ab,a),('P',ba),(ab,'ORIGINAL_'+ab),(ba,'ORIGINAL_'+ba))
            evaluated={f'{x}-{y}':dual.parent.archive.intervals(by_video,x,y,False) for x,y in pairs}
            paired[d].update(evaluated)
            gate.extend(evaluated[f'{x}-{y}']['delta']>0 for x,y in pairs[:2])
        passed[d]=all(gate)
    f=dual.parts.PUBLIC/NAME
    write(f.with_suffix('.json'),dict(metrics=stats,comparisons=paired,gates=passed,GT_open_attempts=0,
                                     source=sha(before),official_sha=sha(OUT/'official_receipts.json'),official=receipts,
                                     sec=lock['sec'],half_life_seconds=HALF_LIFE))
    f.with_suffix('.md').write_text('\n\n'.join([
        '# Dance 同信息双向人数交换的因果证据重排' + (f'（半衰期 {HALF_LIFE:g} 秒）' if HALF_LIFE else ''),
        f'按方向的双向排序门槛为 {passed}。全部维持自己的原生名单原样。',
        table(['方向','读出','HOTA','DetA','AssA','DetRe','IDF1','rows'],
              [[d,a,*[x[k] for k in ('HOTA','DetA','AssA','DetRe','IDF1','rows')]]
               for d,row in stats.items() for a,x in row.items()]),
        table(['方向','比较','HOTA 差','95% 录像区间'],
              [[d,a,x['delta'],ci(x['ci95'])] for d,row in paired.items() for a,x in row.items()]),
        f'200 套新人数交换预测先封存，独立官评聚合误差 0。CPU 生成 {lock["sec"]:.2f} 秒。'
        '目标 GT 打开、GPU 和新教师均为零。置信区间按录像 2,000 次，seed 0。全部 DEV。',
        f'[预登记]({PROTOCOL})'
    ])+'\n')
    print('RESULT',passed,{d:{a:round(x['delta'],3) for a,x in row.items()} for d,row in paired.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    parser.add_argument('--half-life',type=float,choices=(.25,.5,1.),default=0.)
    args=parser.parse_args()
    HALF_LIFE=args.half_life
    if HALF_LIFE:
        PROTOCOL='face_dance_temporal_rank_20261203_PROTOCOL.md'
        NAME=f'face_dance_temporal_rank_20261203_H{round(HALF_LIFE*100):03d}'
        OUT=fair.OUT.with_name(NAME)
    globals()[args.phase]()
