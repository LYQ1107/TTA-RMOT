"""Evaluate causal geometric vetoes and separate truth-only scope diagnostics."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_spatial_foil as source
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_kitti_spatial_scope_20261203'
OUT = source.OUT.with_name(NAME)
PUBLIC = source.PUBLIC
gaze,read,sha,write = source.gaze,source.read,source.sha,source.write
ACTIVE = ('SIDE','TYPED','PROTECTED')
ORACLE = ('COMPATIBLE_RANK','COMPATIBLE_JOINT','QUERY_JOINT')


def veto(old, opposite, wrong_type, lock):
    raw = old & ~opposite
    typed = raw & ~wrong_type
    protected = np.where(lock,old,typed)
    assert all(not (x & ~old).any() for x in (raw,typed,protected))
    assert np.array_equal(protected[lock],old[lock])
    return dict(SIDE=raw,TYPED=typed,PROTECTED=protected)


def oracle_lists(obs, old, labels, match, query_scope):
    ideal_count=old.copy()
    score=2*labels.astype(np.uint8)+old
    for ix in gaze.by_frame(obs).values():
        ix=ix[np.argsort(obs[ix,1],kind='stable')]
        part,eligible=old[:,ix],match[:,ix]
        candidate=choose(score[:,ix],part,eligible,(part & eligible).sum(1))
        np.testing.assert_array_equal(candidate.sum(1),part.sum(1))
        np.testing.assert_array_equal(candidate[~eligible],part[~eligible])
        ideal_count[:,ix]=candidate
    return dict(COMPATIBLE_RANK=ideal_count,COMPATIBLE_JOINT=np.where(match,labels,old),
                QUERY_JOINT=np.where(query_scope[:,None],labels,old))


def contract():
    obs=np.array([[0,1],[0,2],[0,3],[1,1],[1,2]])
    a=np.array([[1,1,1,0,1],[1,0,0,0,1]],bool)
    opposite=np.array([[0,1,0,0,1],[0,0,0,0,0]],bool)
    alien=np.array([[0,0,1,0,0],[0,0,0,0,0]],bool)
    protection=np.zeros_like(a)
    protection[0,1]=True
    s=veto(a,opposite,alien,protection)
    np.testing.assert_array_equal(s['SIDE'][0],[1,0,1,0,0])
    np.testing.assert_array_equal(s['TYPED'][0],[1,0,0,0,0])
    np.testing.assert_array_equal(s['PROTECTED'][0],[1,1,0,0,0])
    scope=np.array([[1,1,0,1,1],[0,0,0,0,0]],bool)
    labels=np.array([[0,0,1,1,0],[0,0,1,1,0]],bool)
    ideal=oracle_lists(obs,a,labels,scope,scope.any(1))
    np.testing.assert_array_equal(ideal['COMPATIBLE_RANK'][0],[1,1,1,1,0])
    np.testing.assert_array_equal(ideal['COMPATIBLE_JOINT'][0],[0,0,1,1,0])
    np.testing.assert_array_equal(ideal['QUERY_JOINT'][1],a[1])
    print('PASS geometric veto, preserved unknowns, protected paid tracks and exact oracle count',flush=True)


def formal(job):
    c=job['case']
    d,v=c['pair'],c['evaluated_video']
    md=gaze.subset_metadata('KITTI-V2',v)
    folder=Path(job['formal']['folder'])
    assert sha(folder/'predictions_seal.json')==job['formal_sha']
    a=gaze.mask_from_seal(folder,md)
    return d,v,md,a


def build(job):
    guard=gaze.generation_guard()
    d,v,md,old=formal(job)
    c=job['case']
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    types,_=source.typed_candidates(bank)
    xywh=np.asarray([r.split(',')[2:6] for r in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        center=im.width/2
    side=np.where(xywh[:,0]+xywh[:,2]<=center,-1,np.where(xywh[:,0]>=center,1,0))
    q=Path(c['temporal_queries'])
    assert sha(q)==c['temporal_queries_sha256']
    entries=read(q)['queries']
    qi={a['query_id']:i for i,a in enumerate(entries)}
    assert list(qi)==[e['expression_id'] for e in md['episodes']]
    text=[a['query_text'] for a in entries]
    incompatible=np.zeros_like(old)
    opposite=np.zeros_like(old)
    allowed=np.zeros_like(old)
    queries=np.zeros(len(text),bool)
    for i,(kind,desired,*_) in source.geometry.clauses(text).items():
        if source.contrast(text[i],desired):
            incompatible[i]=types!=kind
            opposite[i]=side==-desired
            allowed[i]=(types==kind) & (side==desired)
            queries[i]=True
    book=Path(job['book'])
    assert sha(book)==job['inputs'][str(book)]
    rows=read(book)
    assert len(rows)==job['calls'] and all(max(a['causal_frames'])<=a['frame_id'] for a in rows)
    ledger=[(a['frame_id'],qi[a['query_id']],a['track_id']) for a in rows]
    lock=lock_rows(obs,old.shape,ledger)
    proposed=veto(old,opposite,incompatible,lock)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    prefix=obs[:,0]<=mid
    short=lock_rows(obs[prefix],old[:,prefix].shape,[r for r in ledger if r[0]<=mid])
    for name,m in veto(old[:,prefix],opposite[:,prefix],incompatible[:,prefix],short).items():
        np.testing.assert_array_equal(proposed[name][:,prefix],m)
    root=OUT/'videos'/d/v
    root.mkdir(parents=True,exist_ok=True)
    evidence=root/'scope.npz'
    np.savez_compressed(evidence,compatible=allowed,queries=queries)
    tasks={'BASE':dict(job['formal'],method='BASE')}
    seals={'BASE':job['formal_sha']}
    for name,m in proposed.items():
        folder=root/name
        gaze.seal_mask(folder,md,m.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=name,
                       GT_open_attempts=len(guard))
        gaze.verify_predictions(folder)
        tasks[name]=dict(pair=d,video=v,method=name,folder=str(folder))
        seals[name]=sha(folder/'predictions_seal.json')
    assert not guard
    p=root/'sealed.json'
    write(p,dict(job=job,tasks=tasks,seals=seals,scope_sha=sha(evidence),expressions=len(text),
                 supported_queries=int(queries.sum()),compatible=int(allowed.sum()),calls=len(rows),GT_open_attempts=0))
    return str(p),sha(p)


def generate():
    guard=gaze.generation_guard()
    plan=source.official_parent.OUT/'comparison_plan.json'
    jobs=[r for r in read(plan)['rows'] if r['case']['pair'] in ('C2','C5')]
    assert len(jobs)==8
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        done=dict(pool.map(build,jobs))
    assert not guard
    write(OUT/'before_GT.json',dict(units=done,source=sha(plan),protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')),
                                     wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED 24 GT-free spatial readouts and 8 matching scopes',flush=True)


def apply_oracle(item):
    from scripts.a800_face_proxy_risk import truth

    path,digest=item
    observed=Path(path)
    root=observed.parent
    r=read(observed)
    assert sha(observed)==digest and not r['GT_open_attempts']
    d,v,md,old=formal(r['job'])
    obs=np.asarray(md['videos'][v]['observations'])
    b=root/'scope.npz'
    assert sha(b)==r['scope_sha']
    with np.load(b) as z:
        compatible,queries=z['compatible'],z['queries']
    y=truth(md,'KITTI-V2',v)
    masks=oracle_lists(obs,old,y,compatible,queries)
    tasks,pins={},{}
    changes={}
    for name,mask in masks.items():
        folder=root/name
        gaze.seal_mask(folder,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method='ORACLE_'+name,GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,online_source_seal=digest,
                                  source_generation_GT_open_attempts=0))
        tasks[name]=dict(pair=d,video=v,method='ORACLE_'+name,folder=str(folder))
        pins[name]=sha(folder/'predictions_seal.json')
        changes[name]=[int(m.sum()) for m in (mask & ~old & y,mask & ~old & ~y,old & ~mask & y,old & ~mask & ~y)]
    result=root/'oracle.json'
    write(result,dict(tasks=tasks,seals=pins,source=sha(observed),edits=changes,offline_oracle_uses_GT=True))
    return str(result),sha(result)


def oracle():
    p=OUT/'before_GT.json'
    live=read(p)
    assert len(live['units'])==8 and not live['GT_open_attempts']
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        records=dict(pool.map(apply_oracle,live['units'].items()))
    assert len(records)==8
    write(OUT/'oracle_before_eval.json',dict(units=records,live=sha(p),oracle=True,wall=perf_counter()-start))
    print('SEALED 24 isolated diagnostic lists from official matches',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    p=OUT/'before_GT.json'
    q=OUT/'oracle_before_eval.json'
    records,ideals=read(p),read(q)
    assert not records['GT_open_attempts'] and ideals['oracle'] and ideals['live']==sha(p)
    tasks=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(lambda:defaultdict(int))
    changes=defaultdict(lambda:defaultdict(lambda:np.zeros(4,int)))
    live,offline=[],[]
    for group,list_of_tasks in ((records,live),(ideals,offline)):
        for f,h in group['units'].items():
            path=Path(f)
            assert sha(path)==h
            u=read(path)
            for name,task in u['tasks'].items():
                d=task['pair']
                assert sha(Path(task['folder'])/'predictions_seal.json')==u['seals'][name]
                tasks[d][name].append(task)
                if name!='BASE':
                    list_of_tasks.append(task)
                elif group is records:
                    for k in ('expressions','supported_queries','compatible','calls'):
                        counts[d][k]+=u[k]
                if group is ideals:
                    changes[d][name]+=u['edits'][name]
    assert len(live)==len(offline)==24
    path=OUT/'official.json'
    if not path.exists():
        direct=evaluate_many(live,max_workers=16,use_cache=False)
        assert direct['evaluated_tasks']==24 and not direct['cache_hits']
        with ProcessPoolExecutor(10) as pool:
            files=list(pool.map(oracle_evaluate,offline))
        oracle_pins={}
        for f in files:
            folder=Path(f)
            r=folder/'official_completion.json'
            a=read(r)
            assert a['offline_oracle_uses_GT'] and a['status']=='PASS'
            assert a['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
            oracle_pins[str(r)]=sha(r)
        write(path,dict(live=sha(p),oracle=sha(q),official=direct,oracle_receipts=oracle_pins,
                        seconds=perf_counter()-start))
    done=read(path)
    assert done['live']==sha(p) and done['oracle']==sha(q) and len(done['oracle_receipts'])==24
    assert all(sha(Path(f))==h for f,h in done['oracle_receipts'].items())
    metrics,macro={},{}
    original=read(PUBLIC/(source.official_parent.NAME+'_COMPARISON.json'))
    reference=original['macro']['FORMAL']
    for d,incoming in tasks.items():
        assert counts[d]['expressions']==862 and counts[d]['calls']==5228
        assert counts[d]['supported_queries']==91 and counts[d]['compatible']==116995
        values={}
        for name in ('BASE',*ACTIVE,*ORACLE):
            assert len(incoming[name])==4
            a,_,err=result(incoming[name])
            assert err==0
            values[name]=a
        assert abs(original['metrics'][d]['FORMAL']['HOTA']-values['BASE']['HOTA'])<1e-9
        metrics[d]=values
    impacts={d:{k:z['HOTA']-m['BASE']['HOTA'] for k,z in m.items()} for d,m in metrics.items()}
    for arm in ('BASE',*ACTIVE,*ORACLE):
        macro[arm]=reference+sum(v[arm] for v in impacts.values())/6
    gate=bool(all(impacts[d]['TYPED']>=.10 and m['TYPED']['TP50']>m['BASE']['TP50']*.99 for d,m in metrics.items()))
    report=PUBLIC/NAME
    write(report.with_suffix('.json'),dict(source=sha(p),oracle_source=sha(q),counts=counts,metrics=metrics,
          changes={d:{k:v.tolist() for k,v in x.items()} for d,x in changes.items()},impacts=impacts,
          macro=macro,gate=gate,official=done))
    report.with_suffix('.md').write_text(
        '# KITTI 几何反证和离线容量官评\n\n'
        'C2/C5 的四视频、各 862 条表达均使用最新正式父名单。24 个 GT-free 名单、24 个明确标记的离线 '
        f'oracle 名单全部通过官方评测与精确聚合。在线生成 GT 打开次数为 0，TYPED 晋级 {gate}。\n\n'
        +table(['方向','臂','HOTA','DetA','AssA','IDF1','TP50','FP50','HOTA 差'],
          [[d,k,*[z[m] for m in ('HOTA','DetA','AssA','IDF1','TP50','FP50')],impacts[d][k]]
            for d,v in metrics.items() for k,z in v.items()])+'\n\n'
        +table(['臂','四个其它方向维持原结果时的六向 HOTA','增加'],
               [[k,v,v-reference] for k,v in macro.items()])+'\n\n'
        +table(['方向','Oracle','新增真行','新增误选','删除真行','删除误选'],
               [[d,k,*x.tolist()] for d,a in changes.items() for k,x in a.items()])+'\n\n'
        'Oracle 用 GT 构造诊断名单，提供本范围的完美名单对照。真实读出只用当前整框、tracker 类别、'
        '正式原名单和已到达题目。零训练及新教师调用。两方向预算各 5,228，结果为 DEV 点估计。\n\n'
        f'生成 {records["wall"]:.2f} 秒，构造 oracle {ideals["wall"]:.2f} 秒，'
        f'官方两类复评 {done["seconds"]:.2f} 秒。四个其它方向并未重跑。\n\n'
        f'[预登记]({NAME}_PROTOCOL.md) · [同图真实答复]({source.NAME}.md)\n',encoding='utf-8')
    print(macro,impacts,gate,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','generate','oracle','evaluate'))
    globals()[ap.parse_args().phase]()
