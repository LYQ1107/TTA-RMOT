"""Distinguish count recovery from identity recovery in scene-conditioned union."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_scene_alias import OUT as ALIAS, ACTIVE, PRIOR, ARMS
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import hota, official

OUT=ALIAS.parent/'face_scene_alias_factor_20261201'
NAME='face_scene_alias_factor_20261201'
FACTORS=('HOLD_AT_UNION','UNION_AT_HOLD','SHAM_AT_UNION')


def project(ranks,hold,margins,size,fixed,obs,groups):
    out=hold.copy()
    used=np.asarray([q for g in groups for q in g],int)
    for ix in by_frame(obs).values():
        for q in used:
            free=ix[~fixed[q,ix]]
            count=int(size[q,free].sum())
            order=np.lexsort((obs[free,1],-margins[q,free],~ranks[q,free]))
            out[q,free]=False
            out[q,free[order[:count]]]=True
            assert int(out[q,ix].sum()) == int(size[q,ix].sum())
    assert np.array_equal(out[fixed],hold[fixed])
    return out


def sham(hold,fixed,groups):
    rank=hold.copy()
    for g in groups:
        x=np.asarray(g,int)
        rank[x]=np.where(fixed[x],hold[x],hold[x].any(0))
    return rank


def make(item):
    guard=generation_guard()
    tick=perf_counter()
    loc,h=item
    p=Path(loc)
    r=read(p/'sealed.json')
    assert r['gt']==0 and file_sha(p/'sealed.json')==h
    d,v=p.parent.name,p.name
    model,target=PAIRS[d]
    md=subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    keys=[t for t in r['tasks'] if t['method'] in ('LAST','UNION')]
    for k in keys:
        assert r['inputs'][k['method']]==file_sha(Path(k['folder'])/'predictions_seal.json')
    masks={x['method']:mask_from_seal(Path(x['folder']),md) for x in keys}
    base,combined=masks['LAST'],masks['UNION']
    prior=PRIOR/'live'/d/v
    assert r['hold']==file_sha(prior/'sealed.json')
    ref=prior/'coverage.npz'
    assert read(prior/'sealed.json')['coverage']==file_sha(ref)
    with np.load(ref) as f:
        fixed=f['cover']
    rows=[q for q in metadata(target)['episodes'] if q['video_id']==v]
    assert [x['expression_id'] for x in rows]==[x['expression_id'] for x in md['episodes']]
    bank=margin_bank(target,model)
    margins=np.asarray([bank[q['start']:q['stop']] for q in rows])
    groups=[[q for q,_ in g] for g in r['groups']]
    placebo=sham(base,fixed,r['shuffle'])
    inputs=((base,combined),(combined,base),(placebo,combined))
    root=OUT/'outputs'/d/v
    root.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for m,(rank,size) in zip(FACTORS,inputs,strict=True):
        u=project(rank,base,margins,size,fixed,obs,groups)
        dest=root/m
        seal_mask(dest,md,u.ravel(),target=target,model=model,method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(dest)))
    assert not guard
    atomic_json(root/'sealed.json',dict(gt=0,source=h,tasks=tasks,wall=perf_counter()-tick,
        pins={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(root),file_sha(root/'sealed.json'),tasks


def contract():
    obs=np.array([[1,1],[1,2],[1,3]])
    hold=np.array([[True,False,False],[False,True,True]])
    fixed=np.array([[True,False,False],[False,True,False]])
    union=np.ones_like(hold)
    margins=np.array([[-2,0,1],[.2,.4,1]])
    a=project(hold,hold,margins,union,fixed,obs,[[0,1]])
    np.testing.assert_array_equal(a,union)
    b=project(union,hold,margins,hold,fixed,obs,[[0,1]])
    assert b[0,0] and b[1,1] and b[1,2]
    print('protected states, identical count targets and deterministic ties: PASS',flush=True)


def seal():
    contract()
    src=ALIAS/'before_GT.json'
    results=read(src)
    assert results['gt']==0
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(make,results['units'].items()))
    assert len(units)==90
    atomic_json(OUT/'before_GT.json',dict(gt=0,alias=file_sha(src),
                units={p:h for p,h,_ in units},tasks=[t for _,_,tt in units for t in tt]))


def positive_support(d,v,s):
    from scripts.a800_face_proxy_risk import truth
    base,union=(next(t for t in s['tasks'] if t['method']==m) for m in ('LAST','UNION'))
    _,target=PAIRS[d]
    md=subset_metadata(target,v)
    y=truth(md,target,v)
    a=mask_from_seal(Path(base['folder']),md)
    b=mask_from_seal(Path(union['folder']),md)
    ref=PRIOR/'live'/d/v/'coverage.npz'
    assert read(ref.with_name('sealed.json'))['coverage']==file_sha(ref)
    totals=Counter()
    with np.load(ref) as f:
        cover=f['cover']
    for group in s['groups']:
        q=np.asarray([k for k,_ in group],int)
        extra=b[q]&~a[q]
        donor=(a[q]&cover[q]).any(0)
        direct=extra&donor
        indirect=extra&~donor
        totals.update(direct=int(direct.sum()),direct_true=int((direct&y[q]).sum()),
                      indirect=int(indirect.sum()),indirect_true=int((indirect&y[q]).sum()))
    return totals


def report():
    src=ALIAS/'before_GT.json'
    seal_path=OUT/'before_GT.json'
    direct=read(src)
    result=read(seal_path)
    assert result['gt']==direct['gt']==0 and result['alias']==file_sha(src)
    assert read(OUT/'official.json')['seal']==file_sha(seal_path)
    by_video=defaultdict(dict)
    support=defaultdict(Counter)
    for name,pin in result['units'].items():
        h=Path(name)
        assert file_sha(h/'sealed.json')==pin
        s=read(h/'sealed.json')
        original=ALIAS/h.relative_to(OUT)
        assert s['source']==direct['units'][str(original)]==file_sha(original/'sealed.json')
        d,v=h.parent.name,h.name
        truth_receipt=read(original/'sealed.json')
        support[d].update(positive_support(d,v,truth_receipt))
        for x in s['tasks']:
            assert file_sha(Path(x['folder'])/'predictions_seal.json')==s['pins'][x['method']]
        by_video[d][v]={t['method']:t for t in truth_receipt['tasks']+s['tasks']}
    results={};rows=[];bounds=[]
    for p,v in by_video.items():
        modes=('LAST',)+ARMS+FACTORS
        m={n:metrics([a[n] for a in v.values()]) for n in modes}
        clips={k:{n:official([x[n]]) for n in modes} for k,x in v.items()}
        matches={}
        for clip,a in clips.items():
            group=clip.rsplit('_c',1)[0]
            if group not in matches:
                matches[group]={n:a[n].copy() for n in modes}
            else:
                for n in modes:
                    matches[group][n]+=a[n]
        estimates={}
        tests=[(n,'LAST') for n in ARMS+FACTORS]+[('UNION','HOLD_AT_UNION'),
            ('UNION','SHAM_AT_UNION'),('CAUSAL','UNION')]
        for a,b in tests:
            full=intervals(matches,a,b,False)
            clip=intervals(clips,a,b,False)
            loo=[]
            for k in sorted(matches):
                remaining=[g for j,g in matches.items() if j!=k]
                loo.append(float(hota(np.sum([g[a] for g in remaining],axis=0))-hota(np.sum([g[b] for g in remaining],axis=0))))
            assert abs(full['delta']-clip['delta'])<1e-10
            estimates[a+'-'+b]=dict(clip=clip,recording=full,leave_one_out=[min(loo),max(loo)])
            bounds.append([p,a,b,full['delta'],ci(clip['ci95']),ci(full['ci95']),ci([min(loo),max(loo)])])
        for n,h in m.items():
            rows.append([p,n,*[h[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')],len(matches)])
        results[p]=dict(metrics=m,intervals=estimates,support=support[p],recordings=len(matches))
    atomic_json(PUBLIC/(NAME+'.json'),dict(result=results,seal=file_sha(seal_path),gt=0,new_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 名单补足与身份交换分别贡献多少',
        '本检查在主结果产出后登记，冻结相同的物理候选、全部真实问题、已问预测位，以及原有的主方法门槛。',
        '## 等人数对照',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW','原录像数'],rows),
        table(['方向','读出','参照','HOTA 差','按片段聚类','按原录像聚类','逐原录像留一范围'],bounds),
        'HOLD_AT_UNION 保持旧身份优先级，使用并集人数。UNION_AT_HOLD 反之。'
        'SHAM_AT_UNION 用随机组并集优先级，但对齐真实组人数和保护位。'
        '二值接受顺序里的并列按原冻结 margin、ID 解析。'
        '匹配人数但条件不同的单元只是已封存输出的机制对照。',
        '## 真别名并集新增位置的证据',
        table(['方向','有已问供体的新增','其中真匹配','只由未问供体提供','其中真匹配'],
              [[p,*[s[k] for k in ('direct','direct_true','indirect','indirect_true')]] for p,s in support.items()]),
        '已问供体指同组同一物理 ID 在当前或已有观测获得过直接答复。'
        '该表不把未问供体的旧输出视为独立的教师观察。所有数据仍为 DEV。'
        '2,000 次视频聚类 seed 0。录像聚类按原视频名前缀。生成 GT 打开 0，新增教师调用 0。',
        '[事后规则](face_scene_alias_factor_note_20261201.md) · [原比较](face_scene_alias_20261201.md)',
    ))+'\n')
    print({p:{n:round(h['HOTA'],4) for n,h in r['metrics'].items()} for p,r in results.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('contract','seal','official','report'))
    choice=parser.parse_args().command
    if choice=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[choice]()
