"""Test a causal, abstaining two-group occupancy estimate for exact bare-team queries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import numpy as np

from scripts.a800_face_generic_reassign import OUT as BASE, PAIRS, cohort, metadata, margin_bank, subset_metadata
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_scene_tracker_null import generic_metric
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_side_diagnostic import OUT as SIGNALS, atomic_json, file_sha, generation_guard, read
from scripts.a800_face_track_allocation import seal_mask, verify_predictions

NAME='face_team_occupancy_20261202'
OUT=BASE.parent/NAME
ARMS=('RANK_ONLY','COUNTS_ONLY','TWO_GROUP')


def side_groups(points):
    """Assign only confident locations to an inferred left or right cluster."""
    n=len(points)
    if n<2:
        return np.zeros(n,int)
    s=np.sort(points)
    sum1=np.cumsum(s)[:-1]
    sum2=s.sum()-sum1
    n1=np.arange(1,n)
    n2=n-n1
    loss=np.maximum(0,np.sum(s*s)-sum1**2/n1-sum2**2/n2)
    j=int(loss.argmin())
    left,right=sum1[j]/n1[j],sum2[j]/n2[j]
    variance=max(.02**2,loss[j]/n)
    if left>=0 or right<=0 or right-left<2*np.sqrt(variance):
        return np.zeros(n,int)
    odds=((points-left)**2-(points-right)**2)/(2*variance)
    return np.where(np.abs(odds)>=np.log(4),np.sign(odds),0).astype(int)


def keep_count(scores,preferred,tracks,k):
    order=np.lexsort((tracks,-scores,~preferred))
    b=np.zeros(len(scores),bool)
    b[order[:k]]=True
    return b


def predict(base,obs,frozen,signal,team_queries,paid):
    results={m:base.copy() for m in ARMS}
    known=defaultdict(set)
    use=Counter()
    for f in np.unique(obs[:,0]):
        frame=np.flatnonzero(obs[:,0]==f)
        tracks=obs[frame,1]
        tag=side_groups(signal[frame])
        for a,tr in paid.get(f,()):
            known[a].add(tr)
        for q,side in team_queries.items():
            free=np.fromiter((t not in known[q] for t in tracks),bool,count=len(tracks))
            ix=frame[free]
            v=tag[free]
            orig=base[q,ix]
            confident=v!=0
            new=np.where(confident,v==side,orig)
            use.update(frame_queries=1,free=len(ix),covered=int(confident.sum()),
                       adds=int(np.count_nonzero(new & ~orig)),drops=int(np.count_nonzero(orig & ~new)))
            results['TWO_GROUP'][q,ix]=new
            results['RANK_ONLY'][q,ix]=keep_count(side*signal[ix],np.zeros(len(ix),bool),tracks[free],int(orig.sum()))
            results['COUNTS_ONLY'][q,ix]=keep_count(frozen[q,ix],orig,tracks[free],int(new.sum()))
            full_old=base[q,frame].any()
            full_new=results['TWO_GROUP'][q,frame].any()
            use.update(old_empty=int(not full_old),new_empty=int(not full_new))
        a,b,c=(results[m][:,frame].sum(1) for m in ARMS)
        np.testing.assert_array_equal(a,base[:,frame].sum(1))
        np.testing.assert_array_equal(b,c)
    return results,use


def contract():
    np.testing.assert_array_equal(side_groups(np.array([-.3,-.2,.2,.3])),[-1,-1,1,1])
    np.testing.assert_array_equal(side_groups(np.array([.1,.2,.9])),[0,0,0])
    b=np.array([[False,False,True,True],[True,False,False,False]])
    o=np.array([[1,1],[1,2],[1,3],[1,4]])
    pred,usage=predict(b,o,np.ones_like(b,float),np.array([-.3,-.2,.2,.3]),{0:-1},{1:[(0,1)]})
    assert usage['covered']==3
    assert not pred['TWO_GROUP'][0,0] and pred['TWO_GROUP'][0,1]
    for a in pred.values():
        np.testing.assert_array_equal(a[1],b[1])


def unit(c, *, destination=OUT, phrase='SIDE_TEAM player', decoder=None, source_mode='KEEP'):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    p=BASE/source_mode/d/v
    prior=read(p/'sealed.json')
    h=file_sha(p/'sealed.json')
    assert not prior['gt'] and read(BASE/'before_GT.json')['units'][str(p)]==h
    md=subset_metadata('SportsMOT',v)
    obs=np.asarray(md['videos'][v]['observations'])
    q=SIGNALS/v/'sealed.json'
    z=read(q)
    assert not z['gt'] and read(SIGNALS/'before_GT.json')['outputs'][str(q)]==file_sha(q)
    team={int(i):(-1 if tag[0]=='left' else 1) for i,tag in z['queries'].items() if tag[2]==phrase}
    qids=[e['expression_id'] for e in md['episodes']]
    pids={q:i for i,q in enumerate(qids)}
    signal=q.with_name('signals.npz')
    assert file_sha(signal)==z['data']
    with np.load(signal) as f:
        coordinates=f['prefix']
    source=margin_bank('SportsMOT',PAIRS[d][0])
    bounds=[q for q in metadata('SportsMOT')['episodes'] if q['video_id']==v]
    assert [q['expression_id'] for q in bounds]==qids
    scores=np.stack([source[q['start']:q['stop']] for q in bounds])
    actions=p/'actions.json'
    assert file_sha(actions)==prior['files']['actions.json']
    paid=defaultdict(list)
    for x in read(actions):
        i=pids[x['query_id']]
        if i in team:
            paid[x['frame_id']].append((i,x['track_id']))
    old=mask_from_seal(p/'SCOPE',md)
    function=predict if decoder is None else decoder(c,obs)
    started=perf_counter()
    all_,usage=function(old,obs,scores,coordinates,team,paid)
    elapsed=perf_counter()-started
    cut=obs[:,0]<=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    short,_=function(old[:,cut],obs[cut],scores[:,cut],coordinates[cut],team,paid)
    root=destination/d/v
    baseline=next(t for t in prior['tasks'] if t['method']==source_mode+'_SCOPE')
    tasks=[]
    subset=np.array(list(team),int)
    for m,pred in all_.items():
        np.testing.assert_array_equal(pred[:,cut],short[m])
        assert int((pred!=old).sum())==int((pred[subset]!=old[subset]).sum())
        folder=root/m
        seal_mask(folder,md,pred.ravel(),target='SportsMOT',model=PAIRS[d][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(folder)))
    assert not guard
    fp=root/'sealed.json'
    atomic_json(fp,dict(gt=0,source=h,signals=file_sha(signal),team=[qids[i] for i in team],base=baseline,
                        tasks=tasks,usage=usage,postprocess_seconds=elapsed))
    return str(root),file_sha(fp),tasks


def generate():
    contract()
    targets=[c for c in cohort('full') if c['pair'] in ('C3','C4')]
    assert len(targets)==90
    with ProcessPoolExecutor(8) as pool:
        z=list(pool.map(unit,targets))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in z},tasks=[t for _,_,items in z for t in items]))
    print(len(z),flush=True)


def report(*, destination=OUT, name=NAME, arms=ARMS, count=30, full_method='TWO_GROUP',
           source_mode='KEEP', title='在裸球队查询中同时检验人数与排序',
           context='30 个精确裸球队表达才应用新的双组位置证据。'):
    from scripts.a800_face_proxy_risk import truth

    p=destination/'before_GT.json'
    g=read(p)
    assert not g['gt'] and read(destination/'official.json')['seal']==file_sha(p)
    tabs,effects,member_rows,detail=[],[],[],{}
    gold={}
    for d in ('C3','C4'):
        values={}
        selected={}
        costs=Counter()
        members=Counter()
        for folder,h in g['units'].items():
            root=Path(folder)
            if root.parent.name!=d:
                continue
            assert file_sha(root/'sealed.json')==h
            r=read(root/'sealed.json')
            values[root.name]={x['method']:x for x in [r['base'],*r['tasks']]}
            selected[root.name]=set(r['team'])
            costs.update(r['usage'])
            if r['team']:
                v=root.name
                if v not in gold:
                    md=subset_metadata('SportsMOT',v)
                    gold[v]=(md,truth(md,'SportsMOT',v))
                md,y=gold[v]
                ix=[j for j,q in enumerate(md['episodes']) if q['expression_id'] in selected[v]]
                old=mask_from_seal(Path(r['base']['folder']),md)[ix]
                chosen=mask_from_seal(root/full_method,md)[ix]
                y=y[ix]
                members.update(added_true=int(np.count_nonzero(chosen&~old&y)),
                               added_false=int(np.count_nonzero(chosen&~old&~y)),
                               dropped_true=int(np.count_nonzero(old&~chosen&y)),
                               dropped_false=int(np.count_nonzero(old&~chosen&~y)))
        assert sum(map(len,selected.values()))==count
        methods=(source_mode+'_SCOPE',*arms)
        vv=defaultdict(lambda:{m:np.zeros((2,19)) for m in methods})
        for video,v in values.items():
            for m in methods:
                vv[video.rsplit('_c',1)[0]][m]+=official([v[m]])
        scores={}
        for m in methods:
            items=[v[m] for v in values.values()]
            a=metrics(items)
            a['team_HOTA']=generic_metric([(t,selected[t['video']]) for t in items])
            scores[m]=a
            tabs.append([d,m,*[a[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW','team_HOTA')]])
            if m!=methods[0]:
                row=intervals(vv,m,methods[0],False)
                effects.append([d,m,row['delta'],ci(row['ci95'])])
        detail[d]=dict(metrics=scores,actions=costs,membership=members)
        member_rows.append([d,*[members[k] for k in ('added_true','added_false','dropped_true','dropped_false')]])
    atomic_json(PUBLIC/(name+'.json'),dict(data=detail,bootstrap=effects,gt=0,seal=file_sha(p)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join((
        '# '+title,
        '两个 SportsMOT 方向各 45 个剪辑。'+context+' 其他表达与已买的决定保留。新增 Qwen 调用为零。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW','目标表达 HOTA'],tabs),
        table(['方向','方法','全 HOTA 差','95%原录像区间'],effects),
        table(['方向','可变候选','条件覆盖','增加','删去','原空帧问','新空帧问'],
              [[d,*[n['actions'][k] for k in ('free','covered','adds','drops','old_empty','new_empty')]] for d,n in detail.items()]),
        table(['方向','增对','增错','删对','删错'],member_rows),
        '人数固定和排序固定均有对照。封存前生成 GT 打开数为零，全部为开发数据。',
        '[实验预登记](face_team_gaze_protocol_20261202.md)',
    ))+'\n')
    print(tabs,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('contract','generate','official','report'))
    m=p.parse_args().mode
    if m=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[m]()
