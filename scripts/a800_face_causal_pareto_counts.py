"""Count-matched ranking swaps between strict causal FACE and full-feature KD."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import fcntl

import numpy as np

from scripts import a800_face_causal_pareto as main
from scripts import a800_face_causal_pareto_kd as kd
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording
from scripts.a800_face_stream25_counts import project_framewise

gaze, read, write, sha = main.gaze, main.read, main.write, main.sha
OUT=main.OUT.parent/'face_causal_pareto_counts_20261202'
INDEPENDENT=main.OUT.parent/'face_causal_f25_independent_20261202'
OPPONENTS=('SINGLE_SOFT_KD','SINGLE_POOLED','FACE_SOFT_KD','FACE_POOLED')


def operational_order(raw,mask,obs):
    scores=raw.astype(np.float32).copy()
    for ix in gaze.by_frame(obs).values():
        x=scores[:,ix]
        # Preserve the earlier continuous ranking inside both final groups.
        # A fixed-k projection at the native k must reproduce the actual decoder's roster.
        width=np.ptp(x,axis=1)[:,None]+1
        scores[:,ix]=x+width*mask[:,ix]
    return scores


def factorial(cells):
    other, primary_other_count, other_primary_count, primary = np.moveaxis(cells,-1,0)
    rank_at_other = primary_other_count-other
    rank_at_primary = primary-other_primary_count
    count_at_other = other_primary_count-other
    count_at_primary = primary-primary_other_count
    return dict(total=primary-other, rank_at_other=rank_at_other, rank_at_primary=rank_at_primary,
                count_at_other=count_at_other,count_at_primary=count_at_primary,
                rank=.5*(rank_at_other+rank_at_primary),
                count=.5*(count_at_other+count_at_primary),
                interaction=rank_at_primary-rank_at_other)


def paired_effect(point,draws,interval):
    return dict(point=float(point),ci=np.quantile(draws,[.025,.975]).tolist() if interval else None)


def contract():
    obs=np.array([[1,7],[1,9],[2,7],[2,9]])
    order=np.array([[1.,-1.,1.,-1.]],dtype=np.float32)
    output=np.array([[False,True,True,False]])
    adjusted=operational_order(order,output,obs)
    np.testing.assert_array_equal(project_framewise(adjusted,output,obs),output)
    assert adjusted[0,1]>adjusted[0,0] and adjusted[0,2]>adjusted[0,3]
    f=factorial(np.array([[8,9,11,14],[14,11,9,8]]))
    for key,expected in dict(total=[6,-6],rank=[2,-2],count=[4,-4],
                             interaction=[2,2],rank_at_other=[1,-3],rank_at_primary=[3,-1]).items():
        np.testing.assert_array_equal(f[key],expected)
    np.testing.assert_array_equal(f['rank']+f['count'],f['total'])
    print('PASS frame-local roster reconstruction and factorial exchange identities',flush=True)


def reference_order(unit,tag,pin,*,source=None,independent=False):
    c=unit['case']
    d,v=c['pair'],c['evaluated_video']
    t=c['target']
    if independent:
        assert tag=='F25' and source is None
        p=INDEPENDENT/'units'/d/v
    else:
        p=main.OUT/'units'/tag/d/v if source is None else source
    s=read(p/'sealed.json')
    assert sha(p/'sealed.json')==pin and not s['GT_open_attempts']
    if independent:
        assert s['old']==unit['parent'] and s['calls']==s['old_calls']
        book=Path(s['book'])
        assert sha(book)==s['answers_sha']
    else:
        assert s['input']==unit['parent_sha']
        book=Path(unit['book']) if tag=='F25' else p/'actions.json'
        assert sha(book)==s['book']
    actions=read(book)
    assert len(actions)==s['calls']
    learners=[]
    def factory(*args):
        a=main.BudgetGaze(*args,reader=gaze.Reader(c),dest=OUT/'replay'/tag/d/v,tag=tag,
                          mode='FEEDBACK' if t=='SportsMOT' else 'KEEP',video=v,record_order=True)
        learners.append(a)
        return a
    target=OUT/'replay'/tag/d/v
    target.mkdir(parents=True,exist_ok=True)
    states={}
    _,fresh,stats=gaze.stream(c,None,target,journal=actions,ranker_class=factory,
                             feature_root=gaze.INPUT/'student'/d,extra_readouts=states,external_budget=False)
    assert not fresh and stats['actual_calls']==s['calls']
    meta=gaze.subset_metadata(t,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    pred=main.masks(c,meta,actions,states,learners[0])
    np.testing.assert_array_equal(pred,gaze.mask_from_seal(Path(s['task']['folder']),meta))
    scores=operational_order(states['DEPLOY_ORDER'],pred,obs)
    np.testing.assert_array_equal(project_framewise(scores,pred,obs),pred)
    return meta,obs,scores,pred,s['task'],s['calls']


def unit(job):
    u,tag,pin,kd_pin,independent=job
    guard=gaze.generation_guard()
    c=u['case']
    d,v=c['pair'],c['evaluated_video']
    ctrl=kd.OUT/'units'/tag/d/v/'sealed.json'
    assert sha(ctrl)==kd_pin
    r=read(ctrl)
    assert not r['GT_open_attempts']
    source=OUT/'units'/tag/d/v
    existing=source/'sealed.json'
    if existing.exists():
        previous=read(existing)
        assert previous['pin']==pin and previous['kd_pin']==kd_pin and not previous['GT_open_attempts']
        for task in previous['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        assert not guard
        return str(source),sha(existing)
    meta,obs,scores,pred,ours,calls=reference_order(u,tag,pin,independent=independent)
    assert r['calls']==calls
    tasks=[]
    for item in r['tasks']:
        name=item['method'].removeprefix(tag+'_')
        assert name in OPPONENTS
        folder=Path(item['folder'])
        mask=gaze.mask_from_seal(folder,meta)
        z=np.load(folder/'causal_scores.npy',mmap_mode='r')
        np.testing.assert_array_equal(z>0,mask)
        for key,new in [('P_AT_'+name,project_framewise(scores,mask,obs)),
                        (name+'_AT_P',project_framewise(z,pred,obs))]:
            path=source/key
            label=tag+'_'+key
            gaze.seal_mask(path,meta,new.ravel(),target=c['target'],model=gaze.PAIRS[d][0],method=label,GT_open_attempts=len(guard))
            gaze.verify_predictions(path)
            tasks.append(dict(pair=d,video=v,method=label,folder=str(path)))
    assert len(tasks)==8 and not guard
    file=source/'sealed.json'
    write(file,dict(tasks=tasks,primary=ours,controls=r['tasks'],GT_open_attempts=0,queries=len(meta['episodes']),
                   calls=r['calls'],pin=pin,kd_pin=kd_pin))
    return str(source),sha(file)


def smoke(independent=False):
    guard=gaze.generation_guard()
    d,v=main.CASES[1] if independent else main.CASES[0]
    tag='F25'
    u=next(u for u in read(main.OUT/'plan.json')['units']
           if (u['case']['pair'],u['case']['evaluated_video'])==(d,v))
    root=OUT/'smoke'
    root.mkdir(parents=True,exist_ok=True)
    if independent:
        reference=INDEPENDENT/'units'/d/v
        ref=read(reference/'sealed.json')
        digest=read(INDEPENDENT/'before_GT.json')['units'][str(reference)]
        meta,obs,scores,pred,_,_=reference_order(u,tag,digest,independent=True)
        f=reference/'sealed.json'
    else:
        ref=main.verify_parent(u,root)
        f=root/'sealed.json'
        write(f,dict(ref,input=u['parent_sha']))
        meta,obs,scores,pred,_,_=reference_order(u,tag,sha(f),source=root)
    control=kd.OUT/'units'/tag/d/v/'sealed.json'
    r=read(control)
    assert not r['GT_open_attempts'] and r['calls']==ref['calls']
    z={}
    for item in r['tasks']:
        name=item['method']
        directory=Path(item['folder'])
        other=np.load(directory/'causal_scores.npy',mmap_mode='r')
        selected=gaze.mask_from_seal(directory,meta)
        np.testing.assert_array_equal(other>0,selected)
        p_o=project_framewise(scores,selected,obs)
        o_p=project_framewise(other,pred,obs)
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(p_o[:,cols].sum(1),selected[:,cols].sum(1))
            np.testing.assert_array_equal(o_p[:,cols].sum(1),pred[:,cols].sum(1))
        z[name]=dict(P_AT_O=int(p_o.sum()),O_AT_P=int(o_p.sum()),
                     P_AT_O_edits=int((p_o!=selected).sum()),O_AT_P_edits=int((o_p!=pred).sum()))
    assert len(z)==4 and not guard
    write(root/'projection_smoke.json',dict(pair=d,video=v,budget=tag,comparisons=z,
                                            primary=sha(f),controls=sha(control),GT_open_attempts=0))
    print('PASS four real opponent masks and eight count-matched projections',flush=True)


def generate(independent=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'generate.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        generate_locked(independent)


def generate_locked(independent):
    guard=gaze.generation_guard()
    source=INDEPENDENT if independent else main.OUT
    m=source/'before_GT.json'
    o=kd.OUT/'before_GT.json'
    a,b=read(m),read(o)
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    count=148 if independent else 740
    master=OUT/'before_GT.json'
    if master.is_file():
        known=read(master)
        assert not known['GT_open_attempts'] and known['primary']==sha(m) and known['control']==sha(o)
        assert len(known['units'])==count and len(known['tasks'])==8*count
        assert all(sha(Path(path)/'sealed.json')==h for path,h in known['units'].items()) and not guard
        return
    jobs=[]
    for u in read(main.OUT/'plan.json')['units']:
        c=u['case']
        d,v=c['pair'],c['evaluated_video']
        for tag in ('F25',) if independent else main.TAGS:
            reference=source/'units'/d/v if independent else source/'units'/tag/d/v
            jobs.append((u,tag,a['units'][str(reference)],b['units'][str(kd.OUT/'units'/tag/d/v)],independent))
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(unit,jobs))
    tasks=[t for path in units for t in read(Path(path)/'sealed.json')['tasks']]
    assert not guard and len(units)==count and len(tasks)==8*count
    write(master,dict(units=units,tasks=tasks,primary=sha(m),control=sha(o),GT_open_attempts=0))


def evaluate(independent=False):
    p=OUT/'before_GT.json'
    r=read(p)
    assert not r['GT_open_attempts']
    source=INDEPENDENT if independent else main.OUT
    assert r['primary']==sha(source/'before_GT.json') and r['control']==sha(kd.OUT/'before_GT.json')
    official=gaze.official_part(p,OUT/'official.json')['official']
    sets=defaultdict(lambda:defaultdict(list))
    for d in r['units']:
        q=read(Path(d)/'sealed.json')
        for t in [dict(q['primary'],method=Path(d).parts[-3]+'_P'),*q['controls'],*q['tasks']]:
            tag,name=t['method'].split('_',1)
            sets[tag,t['pair']][name].append(t)
    series=defaultdict(list)
    factorial_series=defaultdict(dict)
    data=defaultdict(dict)
    for (tag,d),arms in sorted(sets.items()):
        methods=tuple(sorted(arms))
        groups=defaultdict(dict)
        scores={}
        for name,tasks in arms.items():
            a,v,err=result(tasks)
            assert err<=1e-9
            scores[name]=a
            for k,x in v.items():
                key=recording(k) if gaze.PAIRS[d][1]=='SportsMOT' else k
                groups[key][name]=groups[key].get(name,0)+x
        x=np.stack([np.stack([g[m] for m in methods]) for _,g in sorted(groups.items())])
        n=len(x)
        point=hota(x.sum(0))
        np.testing.assert_allclose(point,[scores[m]['HOTA'] for m in methods],atol=1e-9,rtol=0)
        draws=(hota(x[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1)) if n>4
               else np.repeat(point[None],2000,axis=0))
        comparisons=[]
        for opponent in OPPONENTS:
            comparisons.extend([('P',opponent),('P_AT_'+opponent,opponent),('P',opponent+'_AT_P')])
        effects={}
        for left,right in comparisons:
            i,j=map(methods.index,(left,right))
            diff=draws[:,i]-draws[:,j]
            key=left+'-'+right
            effects[key]=paired_effect(point[i]-point[j],diff,n>4)
            series[tag,key].append(diff)
        decompositions={}
        for opponent in OPPONENTS:
            columns=[methods.index(key) for key in (opponent,'P_AT_'+opponent,opponent+'_AT_P','P')]
            point_effect=factorial(point[columns])
            sampled=factorial(draws[:,columns])
            np.testing.assert_allclose(sampled['rank']+sampled['count'],sampled['total'],atol=1e-10,rtol=0)
            decompositions[opponent]={key:paired_effect(v,sampled[key],n>4) for key,v in point_effect.items()}
            for key,values in sampled.items():
                factorial_series[tag,opponent,key][d]=values
        data[tag][d]=dict(metrics=scores,effects=effects,factorial=decompositions,clusters=n)
    overall=defaultdict(dict)
    for (tag,key),values in sorted(series.items()):
        overall[tag][key]=dict(point=float(np.mean([r['effects'][key]['point'] for r in data[tag].values()])),
                               ci=np.quantile(np.mean(values,axis=0),[.025,.975]).tolist())
    macro_factorial=defaultdict(lambda:defaultdict(dict))
    for (tag,opponent,key),values in sorted(factorial_series.items()):
        assert set(values)==set(gaze.PAIRS)
        points=[r['factorial'][opponent][key]['point'] for r in data[tag].values()]
        macro_factorial[tag][opponent][key]=paired_effect(np.mean(points),np.mean(list(values.values()),axis=0),True)
    write(main.PUBLIC/(OUT.name+'.json'),dict(seal=sha(p),official=official,macro=overall,directions=data,
          macro_factorial=macro_factorial,macro_interval_scope='Conditional on the fixed KITTI point estimates'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','smoke','generate','evaluate'))
    p.add_argument('--independent-f25',action='store_true')
    args=p.parse_args()
    if args.phase=='contract':
        contract()
    else:
        if args.independent_f25:
            OUT=OUT.with_name('face_causal_f25_independent_counts_20261202')
        globals()[args.phase](args.independent_f25)
        if args.phase=='evaluate' and args.independent_f25:
            from scripts import a800_face_route1_fair_report as report

            historical=OUT.with_name('face_causal_pareto_counts_20261202')
            if (main.PUBLIC/(historical.name+'.json')).is_file():
                report.full()
            else:
                print('Independent F25 official results complete. Waiting for historical projections.',flush=True)
