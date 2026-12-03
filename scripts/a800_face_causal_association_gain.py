"""Causal fixed-count assignment by the marginal TP-weighted association score."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from flex_uda.active.team_evidence import ProperMixture
from scripts import a800_face_kitti_exact_uniform as uniform
from scripts import a800_face_latest_count_identity as oracle_archive
from scripts.a800_face_signed_decision import lock_rows

NAME='face_causal_association_gain_20261203'
fair, context, tape=uniform.fair,uniform.context,uniform.tape
archive=oracle_archive.archive
OUT=uniform.OUT.with_name(NAME)
PUBLIC=fair.PUBLIC
gaze, read, write, sha=fair.gaze,fair.read,fair.write,fair.sha
compact=fair.compact
METHODS=('STAY','MARGINAL','RECURSIVE')


def marginal(p,g,s,m):
    u=g+s-m
    bad=np.divide(m*m,u*(u+1.),out=np.zeros_like(u),where=u>0.)
    return p*(2.*m+1.)/(u+1.)-(1.-p)*bad


class ProbabilityCalibration:
    """Online reliability of scores independent of the current answers."""
    def __init__(self):
        self.observations=np.zeros(5)
        self.total=np.zeros(5)

    @staticmethod
    def index(p):
        return np.minimum(4,(5*p).astype(int))

    def probability(self,p):
        i=self.index(p)
        return (8*p+self.total[i])/(8+self.observations[i])

    def observe(self,p,y):
        i=int(self.index(np.asarray(p)))
        self.observations[i]+=1
        self.total[i]+=y


def replay(obs,base,margin,lock,book,fps):
    output={n:np.empty_like(base) for n in METHODS}
    events=defaultdict(list)
    for frame,q,track,*_,p in book:
        events[frame].append((q,track,p))
    mixture=ProperMixture()
    calibrate=ProbabilityCalibration()
    labels=set()
    stats=Counter()
    g_old,running_old=None,None
    history={}
    previous_frame=-2
    qmap={}
    decay=2**(-1/fps)
    for frame,cols in gaze.by_frame(obs).items():
        cols=cols[np.argsort(obs[cols,1],kind='stable')]
        roster=base[:,cols]
        raw=margin[:,cols]
        protected=lock[:,cols]
        tm=obs[cols,1].tolist()
        prev_cols,cols_here=[],[]
        for j,tr in enumerate(tm):
            if previous_frame==frame-1 and tr in qmap:
                prev_cols.append(qmap[tr])
                cols_here.append(j)
        shape=roster.shape
        g,count,running=(np.zeros(shape) for _ in range(3))
        if cols_here:
            g[:,cols_here]=decay*g_old[:,prev_cols]
            count[:,cols_here]=decay*running_old[0][:,prev_cols]
            running[:,cols_here]=decay*running_old[1][:,prev_cols]
        src=expit(raw.astype(float))
        p_src=calibrate.probability(src)
        before=np.divide(running,count,out=p_src.copy(),where=count>0)
        confidence=np.clip(logit(p_src.clip(1e-5,1-1e-5))-logit(src.clip(1e-5,1-1e-5)),-.15,.15)
        p=expit(np.where(roster,.55,-.55)+.35*np.tanh(raw)+confidence)
        alpha_adapt=.5*mixture.weight
        free_k=(roster&~protected).sum(1)
        updated={}
        for arm in METHODS:
            s,m=np.zeros(shape),np.zeros(shape)
            previous=np.zeros(shape,bool)
            if cols_here:
                prior=history[arm]
                s[:,cols_here]=decay*prior[0][:,prev_cols]
                m[:,cols_here]=decay*prior[1][:,prev_cols]
                previous[:,cols_here]=prior[2][:,prev_cols]
            if arm=='STAY':
                score=p+np.where(count>0,.5*(previous-p),0)
            else:
                alpha=.5 if arm=='MARGINAL' else alpha_adapt
                score=p+alpha*(marginal(p,g,s,m)-p)
            priority=score+1e-9*roster
            chosen=oracle_archive.choose(priority,roster,~protected,free_k)
            output[arm][:,cols]=chosen
            stats[arm]+=int((chosen!=roster).sum())
            updated[arm]=(s+chosen,m+p*chosen,chosen)
        qmap={tr:j for j,tr in enumerate(tm)}
        for q,tr,y in events.get(frame,()):
            address=(q,tr)
            if address in labels:
                continue
            j=qmap[tr]
            if count[q,j]>0:
                x,z=p_src[q,j],before[q,j]
                stats.update(brier_seed=float((y-x)**2),brier_history=float((y-z)**2),audit=1)
                mixture.observe(x,z,y)
            calibrate.observe(src[q,j],y)
            labels.add(address)
        history=updated
        g_old=g+p
        running_old=(count+1.,running+p_src)
        previous_frame=frame
    stats['mixture']=mixture.weight
    stats['first_answers']=len(labels)
    for a,r in output.items():
        assert np.array_equal(r[lock],base[lock])
        for ids in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(r[:,ids].sum(1),base[:,ids].sum(1))
    return output,dict(stats)


def contract():
    p=np.array([.8,.1,.3,.7])
    g=np.array([4.,5.,0.,2.])
    s=np.array([3.,1.,0.,1.])
    m=np.array([2.,.9,0.,0.])
    u=g+s-m
    no=np.divide(m*m,u,out=np.zeros_like(m),where=u>0)
    yes=p*(m+1)**2/(u+1)+(1-p)*m*m/(u+1)
    no=p*m*m/(u+1)+(1-p)*no
    np.testing.assert_allclose(yes-no,marginal(p,g,s,m),atol=1e-14)
    obs=np.array([[0,1],[0,2],[1,1],[1,2],[3,1],[3,2]])
    base=np.array([[True,False,True,False,False,True]])
    margin=np.array([[.5,-.5,.1,-.1,-.2,.2]])
    lock=np.array([[False,False,False,True,False,True]])
    events=[[1,0,2,'CROP',.9],[3,0,2,'CROP',.1]]
    output,_=replay(obs,base,margin,lock,events,10)
    early,_=replay(obs[:4],base[:,:4],margin[:,:4],lock[:,:4],events,10)
    for k,x in output.items():
        np.testing.assert_array_equal(x[:,:4],early[k])
        np.testing.assert_array_equal(x[:,-2:],base[:,-2:])
    print('PASS exact marginal by enumeration, roster quotas, locks, gap reset and causal prefix',flush=True)


def variants(path,md,obs,base,margin,lock,book,fps,stem,provider,d,v,pin):
    full,stats=replay(obs,base,margin,lock,book,fps)
    cut=obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
    prefix,_=replay(obs[cut],base[:,cut],margin[:,cut],lock[:,cut],book,fps)
    tasks={}
    card={'unit':{'case':{'pair':d,'evaluated_video':v}},'baseline_sha':pin}
    for k,m in full.items():
        np.testing.assert_array_equal(m[:,cut],prefix[k])
        label=stem+k
        tasks[label]=provider if np.array_equal(m,base) else compact.save_mask(path/label,md,m.ravel(),card,label,provider)
    return tasks,stats


def stamp_for(task):
    folder=Path(task['folder'])
    p=folder/'packed.json'
    return p if p.exists() else folder/'predictions_seal.json'


def seal(path,content):
    pins={}
    for a,t in content['tasks'].items():
        compact.check_mask(Path(t['folder']))
        pins[a]=sha(stamp_for(t))
    f=path/'sealed.json'
    write(f,dict(content,pins=pins,GT_open_attempts=0))
    return str(f),sha(f)


def native(item):
    guard=gaze.generation_guard()
    file,pin=item
    f=Path(file)
    assert sha(f)==pin
    plan=read(f)
    assert not plan['GT_open_attempts']
    unit=plan['unit']
    d,v,_,target,md,obs,base,margin=archive.bank(unit)
    path=OUT/'native'/d/v
    old=unit['task']
    tasks,audit=variants(path,md,obs,base,margin,lock_rows(obs,base.shape,plan['paid']),
                         plan['paid'],archive.FPS[target],'',old,d,v,pin)
    assert not guard
    return seal(path,dict(key=f'{d}/{v}', tasks={'BASE':old,**tasks},pins_source=pin,audit=audit,
                  n_queries=len(md['episodes']),target=target,calls=unit['calls'],tokens=unit['tokens']))


def book_for(rows,ids):
    book=[]
    for r in rows:
        assert max(r['causal_frames'])<=r['frame_id']
        book.append([r['frame_id'],ids[r['query_id']],r['track_id'],r['view'],r['probability']])
    return book


def matched(item):
    guard=gaze.generation_guard()
    label,(name,pin)=item
    f=Path(name)
    assert sha(f)==pin
    u=read(f)
    assert not u['GT_open_attempts']
    d,v=u['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    obs=np.asarray(md['videos'][v]['observations'])
    m=gaze.margin_bank('KITTI-V2',gaze.PAIRS[d][0])
    eps=[x for x in gaze.metadata('KITTI-V2')['episodes'] if x['video_id']==v]
    assert [e['expression_id'] for e in eps]==[e['expression_id'] for e in md['episodes']]
    margins=np.stack([m[e['start']:e['stop']] for e in eps])
    _,old,_=uniform.context_inputs(u['key'])
    path=Path(old['retained'])/'actions.json'
    assert sha(path)==read(path.with_name('sealed.json'))['actions']
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    a_book=book_for(read(path),ids)
    b_book=a_book
    if label=='UNIFORM':
        visual=f.with_name('observation.json')
        assert sha(visual)==u['observation']
        b=f.with_name('actions.json')
        assert sha(b)==read(visual)['actions']
        b_book=book_for(read(b),ids)
    lock=lock_rows(obs,margins.shape,a_book)|lock_rows(obs,margins.shape,b_book)
    names=('MAIN','MAIN_AT_POOLED','POOLED','POOLED_AT_MAIN') if label=='TAPE' else (
           'ACTIVE_FACE','A_AT_POOLED_LOCK','UNIFORM_POOLED','POOLED_AT_A_LOCK')
    dest=OUT/label/d/v
    tasks,stats={},{}
    for group,a,book in zip(('FACE_OWN','FACE_OTHER','POOLED_OWN','POOLED_OTHER'),names,
                            (a_book,a_book,b_book,b_book),strict=True):
        reference=u['tasks'][a]
        pins=u['seals'] if label=='TAPE' else u['pins']
        mask=fair.source_mask(reference,pins[a],md)
        tasks[group]=reference
        res,probes=variants(dest,md,obs,mask,margins,lock,book,archive.FPS['KITTI-V2'],
                           group+'_',reference,d,v,pin)
        stats[group]=probes
        tasks.update(res)
    assert not guard
    return seal(dest,dict(key=u['key'],group=label,tasks=tasks,audit=stats,pins_source=pin,source=name))


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    contract()
    phase={'native':archive.OUT/'before_GT.json','TAPE':tape.OUT/'before_GT.json',
           'UNIFORM':uniform.OUT/'before_GT.json'}
    paths={k:read(p) for k,p in phase.items()}
    assert all(not r['GT_open_attempts'] for r in paths.values())
    margins=paths['native']['margin_hashes']
    assert all(sha(Path(v))==h for v,h in margins.items())
    with ProcessPoolExecutor(12) as pool:
        base=dict(pool.map(native,paths['native']['plans'].items()))
        spatial=dict(pool.map(matched,[(k,item) for k in ('TAPE','UNIFORM') for item in paths[k]['receipts'].items()]))
    totals=Counter()
    for file,pin in base.items():
        u=read(Path(file))
        assert sha(Path(file))==pin and not u['GT_open_attempts']
        totals.update(n_queries=u['n_queries'],calls=u['calls'],tokens=u['tokens'])
    assert len(base)==148 and len(spatial)==16
    assert totals==dict(n_queries=3506,calls=14038,tokens=2422554) and not guard
    write(OUT/'before_GT.json',dict(units={**base,**spatial},
           sources={str(v):sha(v) for v in phase.values()},seconds=perf_counter()-start,
           totals=dict(totals),margins=margins,GT_open_attempts=0))
    print('SEALED',len(base),len(spatial),dict(totals),flush=True)


def row_edits(u, methods=METHODS):
    from scripts.a800_face_proxy_risk import truth

    d,v=u['key'].split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    groups=('BASE',) if 'group' not in u else ('FACE_OWN','FACE_OTHER','POOLED_OWN','POOLED_OTHER')
    lookup={}
    for name,t in u['tasks'].items():
        if t['folder'] not in lookup:
            lookup[t['folder']]=fair.source_mask(t,u['pins'][name],md)
    r={}
    for g in groups:
        old=lookup[u['tasks'][g]['folder']]
        for a in methods:
            name=a if g=='BASE' else g+'_'+a
            new=lookup[u['tasks'][name]['folder']]
            add,remove=new&~old,old&~new
            r[name]=[int(x.sum()) for x in (add&y,remove&y,add&~y,remove&~y)]
    return r


def evaluate(out=OUT, methods=METHODS, expected_units=164, slice_report=context.slices, comparisons=None,
             diagnostic=None, *, aggregate_existing=False, unit_order=None):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_visual_credit_validation import cluster
    t0=perf_counter()
    p=out/'before_GT.json'
    master=read(p)
    assert not master['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in master['sources'].items())
    receipt=out/'official_receipts.json'
    if aggregate_existing:
        previous_metrics=read(receipt)
        assert previous_metrics['predictions']==sha(p) and previous_metrics['exact_recompute_error']==0.
    raw={}
    for f,h in master['units'].items():
        path=Path(f)
        assert sha(path)==h
        z=read(path)
        assert not z['GT_open_attempts']
        raw[z.get('group','native'),z['key']]=z
    assert len(raw)==expected_units
    if unit_order is not None:
        assert set(unit_order)=={key for _,key in raw}
        positions={key:i for i,key in enumerate(unit_order)}
        raw=dict(sorted(raw.items(),key=lambda entry:positions[entry[0][1]]))
    with TemporaryDirectory(prefix='tta-causal-association-',dir='/dev/shm') as temp:
        tasks,pending,local={}, {}, {}
        for address,u in raw.items():
            for method,task in u['tasks'].items():
                folder=Path(task['folder'])
                stamp=stamp_for(task)
                assert sha(stamp)==u['pins'][method]
                if folder not in tasks:
                    # Methods from distinct sealed runs can share the same name.
                    scratch=Path(temp)/address[0]/sha(stamp)[:16]
                    if aggregate_existing and stamp.name=='packed.json':
                        packed=compact.check_mask(folder)
                        scratch.mkdir(parents=True,exist_ok=True)
                        write(scratch/'predictions_seal.json',dict(prediction_rows=sum(e['rows'] for e in packed['episodes']),
                                                                   packed_seal_sha256=sha(stamp)))
                        entry=dict(task,folder=str(scratch))
                    else:
                        entry=compact.rehydrate(task,scratch)
                    tasks[folder]=entry
                    if stamp.name=='packed.json':
                        if context.balance.restore_official(task,entry):
                            if folder.is_relative_to(out):
                                f=folder/'official_metrics.json'
                                local[str(f)]=sha(f)
                        else:
                            assert folder.is_relative_to(out) and not aggregate_existing
                            pending[folder]=entry
        run=evaluate_many(list(pending.values()),max_workers=24,use_cache=False) if pending else {}
        for folder,task in pending.items():
            compact.compact_official(task,dict(folder=str(folder)))
            f=folder/'official_metrics.json'
            local[str(f)]=sha(f)
        sections={}
        intervals={}
        diagnostics={}
        category=read(fair.CATEGORY)['mapping']
        for g in ('native','TAPE','UNIFORM'):
            sections[g]={}
            for d,(_,target) in gaze.PAIRS.items():
                chosen=[u for (scope,key),u in raw.items() if scope==g and key.startswith(d+'/')]
                if not chosen:
                    continue
                weights={}
                metrics={}
                queries={}
                if target=='KITTI-V2':
                    for u in chosen:
                        v=u['key'].split('/')[1]
                        row=context.group_queries(gaze.subset_metadata(target,v))
                        for query,tags in row.items():
                            tags.append(category[v+'+'+query])
                        queries[v]=row
                for method in chosen[0]['tasks']:
                    t=[tasks[Path(u['tasks'][method]['folder'])] for u in chosen]
                    score,weights[method],err=fair.result(t)
                    assert err==0.
                    if queries:
                        score['slices']=slice_report(t,queries)
                    metrics[method]=score
                sections[g][d]=metrics
                if g=='native' and diagnostic is not None:
                    diagnostics[d]=diagnostic(weights,metrics)
                if g=='native' and target!='KITTI-V2':
                    pairs=comparisons or [(a,'BASE') for a in methods]+[('RECURSIVE',methods[0])]
                    intervals[d]=cluster(weights,metrics,pairs)
    with ProcessPoolExecutor(8) as pool:
        rows={f'{g}/{key}':row for (g,key),row in zip(raw,pool.map(partial(row_edits,methods=methods),raw.values()),strict=True)}
    if aggregate_existing:
        assert local==previous_metrics['files']
        run=dict(reused_completed_metrics=True,new_evaluations=0,verified_local_tasks=len(local))
    else:
        write(receipt,dict(predictions=sha(p),files=local,exact_recompute_error=0.))
    r=dict(metrics=sections,intervals=intervals,official=run,source=sha(p),
           receipt=sha(receipt),generated_seconds=master['seconds'],eval_seconds=perf_counter()-t0,
           scope=master['totals'],GT_open_attempts=0,teacher_new_calls=0,fixed_match_edits=rows,
           audits={f'{g}/{key}':u['audit'] for (g,key),u in raw.items()})
    if diagnostic is not None:
        r['posthoc_diagnostic']=diagnostics
    return r


def report(r):
    native=r['metrics']['native']
    headlines=('HOTA','DetA','AssA','IDF1')
    arms=('BASE',*METHODS)
    macro={a:{k:mean(row[a][k] for row in native.values()) for k in headlines} for a in arms}
    comparisons=[]
    for view in ('TAPE','UNIFORM'):
        for d,m in r['metrics'][view].items():
            h=lambda k:m[k]['HOTA']
            for method,tag in (('BASE',''),*((a,'_'+a) for a in METHODS)):
                comparisons.append([d,view,method,h('FACE_OTHER'+tag)-h('POOLED_OWN'+tag),
                                    h('FACE_OWN'+tag)-h('POOLED_OTHER'+tag)])
    gate=(macro['RECURSIVE']['HOTA']>max(macro[a]['HOTA'] for a in ('BASE','STAY')) and
          macro['RECURSIVE']['AssA']>max(macro[a]['AssA'] for a in ('BASE','STAY')) and
          sum(m['RECURSIVE']['HOTA']>m['BASE']['HOTA'] for m in native.values())>=4 and
          all(min(row[3:])>0 for row in comparisons if row[2]=='RECURSIVE'))
    r.update(macro=macro,matched=comparisons,gate=gate)
    write(PUBLIC/(NAME+'.json'),r)
    doc=['# 固定人数的因果关联边际',
         f'晋级门槛 {gate}。正式六向 148 个方向–视频、3,506 条表达。新增视觉调用为 0，生成 GT 打开为 0。'
         '所有名单半视频前缀一致，完整封存后独立官评。精确 HOTA 复算误差 0.0。',
         fair.table(['方法',*headlines],[[a,*macro[a].values()] for a in arms]),
         fair.table(['方向','方法',*headlines],[[d,a,*[v[a][k] for k in headlines]] for d,v in native.items() for a in arms]),
         fair.table(['方向','证据条件','排序方法','固定池化人数的主差','固定主人数的主差'],comparisons),
         '新规则在重复对照的两个排序提供方都执行。回放沿用封存答复与特征，成本不计为原图冷启动。',
         f"CPU 生成和封存 {r['generated_seconds']:.2f} 秒，独立官评及聚合 {r['eval_seconds']:.2f} 秒。",
         f'[预登记]({NAME}_PROTOCOL.md) · [全部精度和配对区间]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('FINAL',gate,macro,comparisons,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('generate','evaluate','contract'))
    phase=cli.parse_args().phase
    if phase=='evaluate':
        report(evaluate())
    else:
        globals()[phase]()
