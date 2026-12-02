"""Score an offline identical-address replacement of teacher labels with truth."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_pairwise_propagation as actual
from scripts.a800_face_measurement_tables import table

NAME='face_pairwise_label_control_20261203'
OUT=actual.OUT.with_name(NAME)
PUBLIC=actual.PUBLIC
gaze,read,sha,write=actual.gaze,actual.read,actual.sha,actual.write
ARMS=('POINT_SIGNED_AT_BASE','PAIR_SIGNED_AT_BASE','PAIR_ADAPT_AT_BASE','PAIR_ADAPT_NATIVE')


def unit(job):
    from scripts.a800_face_proxy_risk import truth

    f,pin,spec=job
    path=Path(f)
    assert sha(path)==pin
    receipt=read(path)
    assert not receipt['GT_open_attempts']
    livefile=Path(receipt['live'])
    assert sha(livefile)==receipt['live_sha']
    answerfile=livefile.with_name('answers.json')
    assert sha(answerfile)==read(livefile)['files']['answers.json']
    ledger=read(answerfile)
    d,v,t=(spec['case'][k] for k in ('pair','evaluated_video','target'))
    _,model,md,obs,base,margin,queries=actual.live.inputs(spec['file'],spec['pin'],spec['case'])
    assert receipt['tasks']['BASE']['pair']==d and receipt['tasks']['BASE']['video']==v
    assert sha(Path(receipt['pcd']))==receipt['pcd_sha']
    labels=truth(md,t,v)
    refs={tuple(row):j for j,row in enumerate(obs)}
    mistakes=0.;errors=0;true=0
    for row in ledger:
        for a in row['arms'].values():
            q,j=a['query'],refs[row['frame'],a['track']]
            y=int(labels[q,j])
            x=a['answer']['yes_probability']
            mistakes+=(x-y)**2
            errors+=int((x>=.5)!=bool(y))
            true+=y
            a['answer']['yes_probability']=float(y)
    if ledger:
        frame,pcd,ident=actual.archive.load_pcd(t,model,v,md,obs)
        assert (pcd,ident)==(receipt['pcd'],receipt['pcd_sha'])
        shape=read(Path(pcd).with_name('metadata.json'))
        boxes=np.asarray([r.split(',')[2:6] for r in md['videos'][v]['lines']],float)
        order=np.argsort(obs[:,0],kind='stable')
        geom=np.empty((len(obs),6))
        geom[order]=actual.track_geometry(obs[order],boxes[order],shape['width'],shape['height'],actual.live.FPS[t])
        kq,*_=actual.build_v4_signed_query_kernel([r['query_text'] for r in queries],np.zeros(0))
        maps,_,_,_,counts,_=actual.playback(obs,base,margin,frame,geom,kq,ledger,[],v,774)
        assert counts==receipt['fold_samples']
    else:
        maps={m:base for m in ARMS}
    dest=OUT/d/v
    tasks={'BASE':receipt['tasks']['BASE']}
    pins={}
    for arm in ARMS:
        mask=maps[arm]
        if arm.endswith('_AT_BASE'):
            for cols in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(mask[:,cols].sum(1),base[:,cols].sum(1))
        if np.array_equal(mask,base):
            tasks[arm]=dict(tasks['BASE'],method=arm)
            continue
        folder=dest/arm
        gaze.seal_mask(folder,md,mask.ravel(),target=t,model=model,method='ORACLE_'+arm,
                       GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,paid_source_sha=pin))
        tasks[arm]=dict(pair=d,video=v,method='ORACLE_'+arm,folder=str(folder))
        pins[arm]=sha(folder/'predictions_seal.json')
    f=dest/'unit.json'
    write(f,dict(tasks=tasks,pins=pins,source=pin,oracle=True,
                 paired=len(ledger),teacher=[2*len(ledger),true,errors,mistakes]))
    return str(f),sha(f)


def prepare():
    start=perf_counter()
    p=actual.OUT/'before_GT.json'
    r=read(p)
    assert len(r['units'])==148 and not r['GT_open_attempts']
    assert all(sha(Path(key))==pin for key,pin in r['parents'].items())
    plan=actual.live.OUT/'plan.json'
    specs={(u['case']['pair'],u['case']['evaluated_video']):u for u in read(plan)['units']}
    jobs=[]
    for f,pin in r['units'].items():
        u=read(Path(f))['tasks']['BASE']
        jobs.append((f,pin,specs[u['pair'],u['video']]))
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(unit,jobs))
    assert sum(read(Path(f))['paired'] for f in units)==513
    write(OUT/'before_eval.json',dict(source=sha(p),units=units,oracle=True,
                                     new_calls=0,GPU_hours=0,seconds=perf_counter()-start))
    print('SEALED isolated oracle condition',flush=True)


def evaluate():
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    p=OUT/'before_eval.json'
    seal=read(p)
    assert seal['source']==sha(actual.OUT/'before_GT.json') and seal['oracle']
    tasks,units=[],[]
    for f,pin in seal['units'].items():
        path=Path(f)
        assert sha(path)==pin
        u=read(path)
        assert u['oracle']
        units.append(u)
        for a,h in u['pins'].items():
            task=u['tasks'][a]
            assert sha(Path(task['folder'])/'predictions_seal.json')==h
            tasks.append(task)
    with ProcessPoolExecutor(16) as pool:
        runs=list(pool.map(oracle_evaluate,tasks))
    receipts={};reused=0
    for d in runs:
        folder=Path(d)
        f=folder/'official_completion.json'
        o=read(f)
        assert o['status']=='PASS' and o['offline_oracle_uses_GT']
        assert o['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert o['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        receipts[str(f)]=sha(f)
        reused+=o['exact_episode_reuse']
    write(OUT/'official_receipts.json',dict(source=sha(p),oracle=True,receipts=receipts))
    prior=read(PUBLIC/(actual.NAME+'.json'))
    metrics,comp,teacher={}, {},{}
    for d,(_,target) in gaze.PAIRS.items():
        group=[r for r in units if r['tasks']['BASE']['pair']==d]
        vals,by= {},defaultdict(dict)
        for a in ('BASE',*ARMS):
            vals[a],scores,error=result([u['tasks'][a] for u in group])
            assert error==0
            for v,x in scores.items():
                k=actual.archive.host.archive.recording(v) if target=='SportsMOT' else v
                by[k][a]=by[k].get(a,0.)+x
        assert abs(vals['BASE']['HOTA']-prior['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=vals
        teacher[d]=np.sum([r['teacher'] for r in group],axis=0).tolist()
        comp[d]={a:actual.archive.host.archive.intervals(by,a,'BASE',target=='KITTI-V2') for a in ARMS}
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*ARMS)}
    report=dict(oracle=True,source=sha(p),official_receipt=sha(OUT/'official_receipts.json'),metrics=metrics,
                paired=comp,teacher=teacher,macro=macro,real_macro=prior['macro'],tasks=len(tasks),
                exact_recompute_max_error=0.,reused_identical_episodes=reused,CPU_seconds=perf_counter()-start,
                new_calls=0,GPU_hours=0)
    write(PUBLIC/(NAME+'.json'),report)
    blocks=[
        '# 同址的成对传播真值对照',
        '**ORACLE，仅诊断。** 六方向、148 个单元，相同 513 对真实提问位置。'
        '真值用于离线替换这一组教师答复，固定观察时间、核、折划分和训练支撑。',
        table(['方案','真实教师宏 HOTA','真值置换宏 HOTA','真值较真实'],
              [[a,prior['macro'][a],h,h-prior['macro'][a]] for a,h in macro.items()]),
        table(['方向','方案','真实教师 HOTA','真值置换 HOTA','真值较 BASE','95% 原视频配对区间'],
              [[d,a,prior['metrics'][d][a]['HOTA'],metrics[d][a]['HOTA'],r['delta'],r['ci95']]
               for d,g in comp.items() for a,r in g.items()]),
        table(['方向','真值替换候选','真匹配','真实教师判错 p=.5','真实教师候选 Brier'],
              [[d,int(n),int(y),int(e),x/n if n else None] for d,(n,y,e,x) in teacher.items()]),
        f'{len(tasks)} 套改动的真值对照预测先封存再独立官评，'
        '其余逐行一致的名单复用原 BASE。相同序列和预测 SHA 可复用官方缓存。HOTA 复算误差 0.0。'
        '无新增教师或 GPU。真值对照未参与在线预测、配置和目标验收。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标及封存摘要]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(blocks)+'\n',encoding='utf-8')
    print('ORACLE LABEL MACRO',macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('prepare','evaluate'))
    globals()[p.parse_args().phase]()
