"""Isolate how far the same real single-candidate answers can affect results."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_single_admission import OUT as ORIGINAL, PAIRS, PRIOR, MODES, play, source
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_track_allocation import (
    atomic_json, cohort, file_sha, generation_guard, read, seal_mask, verify_predictions,
)
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official

OUT=ORIGINAL.parent/'face_single_admission_scope_20261201'
NAME='face_single_admission_scope_20261201'


def recollect(values,actions,cut=None):
    _,obs,frames,_,base,_,_ = values
    by_frame=defaultdict(list)
    for row in actions:
        by_frame[row['measure']['request']['frame_id']].append(row)
    out={m:base.copy() for m in ('RUN','ID')}
    live={}
    cache={}
    prev=-1
    for frame,ids in frames.items():
        if cut is not None and frame>cut:
            break
        present=dict(zip(obs[ids,1],ids,strict=True))
        live={k:b for k,b in live.items() if k[1] in present and prev==frame-1}
        for a in by_frame[frame]:
            q=a['q']
            t=a['measure']['request']['track_id']
            x=float(a['measure']['answer'])
            assert present[t]==a['index'] and bool(base[q,present[t]])==a['prior']
            if a['flipped']:
                live[q,t]=cache[q,t]=x>.5
            elif x!=.5:
                live.pop((q,t),None)
                cache.pop((q,t),None)
        for (q,tr),value in live.items():
            out['RUN'][q,present[tr]]=value
        for (q,tr),value in cache.items():
            if tr in present:
                out['ID'][q,present[tr]]=value
        prev=frame
    return out


def unit(a):
    guard=generation_guard()
    c,mode,original_pin=a
    d,v=c['pair'],c['evaluated_video']
    src=ORIGINAL/mode/d/v
    r=read(src/'sealed.json')
    assert file_sha(src/'sealed.json')==original_pin
    assert not r['gt'] and file_sha(src/'actions.json')==r['actions']
    actions=read(src/'actions.json')
    values=source(c)
    md,obs,*_=values
    _,half,trace,_=play(c,values,mode,journal=actions)
    assert trace==actions
    from scripts.a800_face_roster_choice import mask_from_seal
    np.testing.assert_array_equal(half,mask_from_seal(src/'HOLD',md))
    cut=r['cutoff']
    res=recollect(values,actions)
    prefix=recollect(values,actions,cut=cut)
    folder=OUT/mode/d/v
    folder.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for name,mask in res.items():
        np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],prefix[name][:,obs[:,0]<=cut])
        method=mode+'_'+name
        dest=folder/name
        model,target=PAIRS[d]
        seal_mask(dest,md,mask.ravel(),target=target,model=model,method=method,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=method,folder=str(dest)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(gt=0,source=original_pin,tasks=tasks,actions=r['actions'],
                pins={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(folder),file_sha(folder/'sealed.json'),tasks


def seal():
    orig=ORIGINAL/'before_GT.json'
    original=read(orig)
    assert original['gt']==0
    target_cases={(x['pair'],x['evaluated_video']):x for x in cohort('full')}
    todo=[]
    for folder,pin in original['units'].items():
        p=Path(folder)
        todo.append((target_cases[p.parent.name,p.name],p.parent.parent.name,pin))
    with ProcessPoolExecutor(10) as pool:
        records=list(pool.map(unit,todo))
    assert len(records)==48
    atomic_json(OUT/'before_GT.json',dict(gt=0,source=file_sha(orig),
                units={p:h for p,h,_ in records},tasks=[t for _,_,tasks in records for t in tasks]))


def report():
    from scripts.a800_face_proxy_risk import truth, subset_metadata
    from scripts.a800_face_roster_choice import mask_from_seal

    p=OUT/'before_GT.json'
    prior=ORIGINAL/'before_GT.json'
    g=read(p)
    assert not g['gt'] and g['source']==file_sha(prior)
    assert read(OUT/'official.json')['seal']==file_sha(p)
    contrasts=defaultdict(dict)
    coverage=defaultdict(Counter)
    for old in read(prior)['tasks']:
        d,v=old['pair'],old['video']
        if old['method']=='BASE':
            contrasts[d,v]['BASE']=old
            hold=PRIOR/'live'/d/v
            contrasts[d,v]['OLD_HOLD']=next(r for r in read(hold/'sealed.json')['tasks'] if r['method']=='LAST')
        if old['method'].endswith('_HOLD'):
            contrasts[d,v][old['method']]=old
    for where,h in g['units'].items():
        folder=Path(where)
        assert file_sha(folder/'sealed.json')==h
        receipt=read(folder/'sealed.json')
        assert receipt['source']==read(prior)['units'][str(ORIGINAL/folder.relative_to(OUT))]
        for t in receipt['tasks']:
            assert file_sha(Path(t['folder'])/'predictions_seal.json')==receipt['pins'][t['method']]
            contrasts[t['pair'],t['video']][t['method']]=t
    for (d,v),u in contrasts.items():
        target=PAIRS[d][1]
        md=subset_metadata(target,v)
        y=truth(md,target,v)
        base=mask_from_seal(Path(u['BASE']['folder']),md)
        for m,t in u.items():
            if m in ('BASE','OLD_HOLD'):
                continue
            z=mask_from_seal(Path(t['folder']),md)
            coverage[d,m].update(changes=int((base!=z).sum()),correct=int(((base!=y)&(z==y)).sum()),
                                 damage=int(((base==y)&(z!=y)).sum()),rows=base.size)
    values={}
    rows=[]
    for d in sorted({p[0] for p in contrasts}):
        v={video:u for (direction,video),u in contrasts.items() if d==direction}
        by_video={q:{m:official([t]) for m,t in u.items()} for q,u in v.items()}
        names=('BASE','OLD_HOLD')+tuple(m+'_'+s for m in MODES for s in ('HOLD','RUN','ID'))
        values[d]={}
        for n in names:
            h=metrics([u[n] for u in v.values()])
            mode=n.split('_',1)[0]
            ref=mode+'_HOLD' if mode in MODES else 'BASE'
            p=intervals(by_video,n,ref,False)
            s=coverage[d,n]
            rows.append([d,n,h['HOTA'],h['DetA'],h['AssA'],p['delta'],ci(p['ci95']),
                         s['changes'],s['correct'],s['damage']])
            values[d][n]=dict(metrics=h,delta=p,coverage=s)
    atomic_json(PUBLIC/(NAME+'.json'),dict(values=values,gt_generation=0,teacher_new=0,
                                         seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 同一批真实单问答案的持续范围',
        '在原先导结果产生之后，封存并比较两个额外读出。不改变已问位置与答案。'
        'RUN 在同一 ID 首次缺帧停止，ID 延续至新回答。两个读出各自恢复半个时间前缀核查。'
        '逐行复现原 HOLD 半秒输出，复用真实 552 次回答，新增调用 0。生成与评分分进程。',
        table(['方向','方法','HOTA','DetA','AssA','较同臂半秒差','95% CI','改动行','改正确','改错误'],rows),
        'BASE、OLD_HOLD 的差参照 BASE，三个实问臂以自己半秒输出为参照。'
        '所有结果在官方 GT 评测后按视频聚类，2,000 次 seed 0。'
        '本诊断加上了过去观察的应用范围，未替换先导验收规则。',
        '[事后登记](face_single_admission_scope_note_20261201.md) · [真实先导](face_single_admission_20261201.md)',
    ))+'\n')
    print({d:{k:round(v['metrics']['HOTA'],4) for k,v in r.items()} for d,r in values.items()},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=('seal','official','report'))
    cmd=cli.parse_args().command
    if cmd=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[cmd]()
