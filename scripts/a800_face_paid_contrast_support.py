"""Separate actual rank edits by the provenance of their causal training data."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_paid_contrast_boundary as parent
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_sports_generic_persistence import expressions

NAME='face_paid_contrast_support_20261203'
OUT=parent.OUT.with_name(NAME)
PUBLIC=parent.PUBLIC
gaze,read,sha,write=parent.gaze,parent.read,parent.sha,parent.write
ARMS=('SAME_QUERY','CROSS_QUERY_ONLY')


def partition(obs, base, recursive, events, kernel, video):
    current=defaultdict(list)
    for row in events:
        current[row[0]].append(row)
    id_fold={t:parent.prior.held_fold(video,t) for t in np.unique(obs[:,1])}
    history={k:np.zeros(len(base),dtype=int) for k in parent.FOLDS}
    edited=[]
    outputs={arm:base.copy() for arm in ARMS}
    for f,ix in gaze.by_frame(obs).items():
        old=base[:,ix]
        found=recursive[:,ix]
        for q in np.flatnonzero((old!=found).any(axis=1)):
            add,=np.flatnonzero(found[q]&~old[q])
            drop,=np.flatnonzero(old[q]&~found[q])
            a,b=obs[ix[[add,drop]],1]
            group=tuple(sorted((id_fold[a],id_fold[b])))
            same=int(history[group][q])
            cross=int(history[group][kernel[q]!=0.].sum())-same
            assert same>0 or cross>0
            ang=ARMS[0 if same else 1]
            outputs[ang][q,ix[add]]=True
            outputs[ang][q,ix[drop]]=False
            edited.append((f,int(q),int(a),int(b),same,cross))
        for _,q,a,b,*_ in current.get(f,()):
            for folds,bins in history.items():
                if id_fold[a] not in folds and id_fold[b] not in folds:
                    bins[q]+=1
    return outputs,edited


def raw_boundary(obs, base, margin, paired):
    c=Counter()
    loc=gaze.by_frame(obs)
    for f,q,a,b,pa,pb,*_ in paired:
        ix=loc[f]
        ids=obs[ix,1]
        positives=a if pa>pb else b
        negatives=b if pa>pb else a
        k=base[q,ix].sum()
        raw=set(ids[np.lexsort((ids,-margin[q,ix]))[:k]])
        c.update(pairs=1,raw_boundary=positives not in raw and negatives in raw)
    return dict(c)


def generate_unit(row):
    f,h=row
    p=Path(f)
    assert sha(p)==h
    unit=read(p)
    assert not unit['GT_open_attempts']
    d,v,model,target,meta,obs,base,scores=parent.archive.bank(unit['original'])
    orig=Path(unit['tasks']['RECURSIVE']['folder'])
    real=gaze.mask_from_seal(orig,meta)
    assert sha(orig/'predictions_seal.json')==unit['files']['RECURSIVE/predictions_seal.json']
    evidence=p.with_name('pair_forecasts.json')
    assert sha(evidence)==unit['files']['pair_forecasts.json']
    paired=read(evidence)
    kernel,*_=parent.prior.build_v4_signed_query_kernel([r['query_text'] for r in meta['episodes']],np.zeros(0))
    masks,edits=partition(obs,base,real,paired,kernel,v)
    cut=unit['cut']
    visible=obs[:,0]<=cut
    prefix,shorter=partition(obs[visible],base[:,visible],real[:,visible],
                             [r for r in paired if r[0]<=cut],kernel,v)
    assert shorter==[r for r in edits if r[0]<=cut]
    np.testing.assert_array_equal((base^masks[ARMS[0]])|(base^masks[ARMS[1]]),base^real)
    assert not ((base^masks[ARMS[0]])&(base^masks[ARMS[1]])).any()
    dest=OUT/d/v
    tasks={a:unit['tasks'][a] for a in ('BASE','RECURSIVE')}
    pins={}
    for arm,mask in masks.items():
        np.testing.assert_array_equal(mask[:,visible],prefix[arm])
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(mask[:,cols].sum(1),base[:,cols].sum(1))
        folder=dest/arm
        gaze.seal_mask(folder,meta,mask.ravel(),target=target,model=model,method=arm,GT_open_attempts=0)
        tasks[arm]=dict(pair=d,video=v,folder=str(folder),method=arm)
        pins[arm]=sha(folder/'predictions_seal.json')
    fname=dest/'unit.json'
    write(fname,dict(tasks=tasks,pins=pins,source=f,source_sha=h,original=unit['original'],
                     edits=edits,raw=raw_boundary(obs,base,scores,paired),GT_open_attempts=0))
    return str(fname),sha(fname)


def generate():
    start=perf_counter()
    p=parent.OUT/'before_GT.json'
    official=parent.OUT/'official_receipts.json'
    frozen=read(p)
    guard=gaze.generation_guard()
    assert not frozen['GT_open_attempts'] and read(official)['source']==sha(p)
    with ProcessPoolExecutor(12) as pool:
        results=dict(pool.map(generate_unit,frozen['units'].items()))
    assert len(results)==148 and not guard
    units=[read(Path(p)) for p in results]
    assert sum(len(u['edits']) for u in units)==5818 and sum(u['raw'].get('pairs',0) for u in units)==419
    write(OUT/'before_GT.json',dict(units=results,source=sha(p),official=sha(official),GT_open_attempts=0,
                                   new_calls=0,GPU_hours=0,seconds=perf_counter()-start))
    print('SEALED full same-query and cross-query partitions',flush=True)


def groups_for(target, descriptions, boxes, label, j, k, generic):
    if target=='KITTI-V2':
        info=descriptions[label]
        return (('person' if info['ent']<0 else 'vehicle' if info['ent']>0 else 'other'),
                ('moving' if info['mot']>0 else 'static' if info['mot']<0 else 'motion_unspecified'),
                ('side' if info['side'] else 'no_side'))
    if target=='SportsMOT':
        return ('generic_player' if label in generic else 'other_description',)
    a,b=boxes[j],boxes[k]
    overlap=np.maximum(0.,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=a[2:].prod()+b[2:].prod()-overlap
    return ('overlapping' if union>0 and overlap/union>=.25 else 'nonoverlapping',)


def diagnose(unit):
    from scripts.a800_face_proxy_risk import truth

    d,v,_,target,meta,obs,_,_=parent.archive.bank(unit['original'])
    y=truth(meta,target,v)
    ix={tuple(r):j for j,r in enumerate(obs)}
    boxes=np.asarray([r.split(',')[2:6] for r in meta['videos'][v]['lines']],float)
    text=[r['query_text'] for r in meta['episodes']]
    attrs=parse_v4_query_semantics(text) if target=='KITTI-V2' else None
    generic=set(expressions(text)[0]) if target=='SportsMOT' else set()
    costs=defaultdict(Counter)
    for f,q,a,b,same,cross in unit['edits']:
        j,k=ix[f,a],ix[f,b]
        incoming,outgoing=bool(y[q,j]),bool(y[q,k])
        term='recover' if incoming and not outgoing else 'harm' if outgoing and not incoming else 'both' if incoming else 'neither'
        arm=ARMS[0 if same else 1]
        scope=groups_for(target,attrs,boxes,q,j,k,generic)
        for group in ('all',*scope):
            costs[arm,group].update({term:1,'edits':1})
    return d,{arm:{group:dict(c) for (key,group),c in costs.items() if key==arm} for arm in ARMS}


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    p=OUT/'before_GT.json'
    sealed=read(p)
    assert not sealed['GT_open_attempts'] and sealed['source']==sha(parent.OUT/'before_GT.json')
    units=[]
    for f,h in sealed['units'].items():
        assert sha(Path(f))==h
        row=read(Path(f))
        assert sha(Path(row['source']))==row['source_sha'] and not row['GT_open_attempts']
        units.append(row)
        for name,pin in row['pins'].items():
            folder=Path(row['tasks'][name]['folder'])
            assert sha(folder/'predictions_seal.json')==pin
            gaze.verify_predictions(folder)
    tasks=[u['tasks'][a] for u in units for a in ARMS]
    receipt=evaluate_many(tasks,max_workers=20,use_cache=False)
    with ProcessPoolExecutor(12) as pool:
        records=list(pool.map(diagnose,units))
    metrics,paired,writes,raw={},{},{},{}
    old=read(PUBLIC/(parent.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        group=[u for u in units if u['tasks']['BASE']['pair']==d]
        scores,series={},defaultdict(dict)
        for k in ('BASE','RECURSIVE',*ARMS):
            scores[k],out,error=result([u['tasks'][k] for u in group])
            assert error==0
            for v,a in out.items():
                k0=parent.archive.recording(v) if target=='SportsMOT' else v
                series[k0][k]=series[k0].get(k,0.)+a
        assert all(abs(scores[k]['HOTA']-old['metrics'][d][k]['HOTA'])<1e-12 for k in ('BASE','RECURSIVE'))
        metrics[d]=scores
        pairs=[(a,'BASE') for a in ARMS]+[('SAME_QUERY','RECURSIVE'),('CROSS_QUERY_ONLY','RECURSIVE')]
        paired[d]={f'{a}-{b}':parent.archive.intervals(series,a,b,target=='KITTI-V2') for a,b in pairs}
        rows={arm:defaultdict(Counter) for arm in ARMS}
        for pair,amap in records:
            if d==pair:
                for arm,groups in amap.items():
                    for k,values in groups.items():
                        rows[arm][k].update(values)
        writes[d]={a:dict(x) for a,x in rows.items()}
        counts=Counter()
        for u in group:
            counts.update(u['raw'])
        raw[d]=dict(counts)
    pins={}
    for t in tasks:
        folder=Path(t['folder'])
        f=folder/'official_completion.json'
        o=read(f)
        assert o['status']=='PASS' and not o['official_episode_reuse']['cached']
        assert o['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert o['detailed_sha256']==sha(folder/'results'/'pedestrian_detailed.csv')
        pins[str(f)]=sha(f)
    write(OUT/'official_receipts.json',dict(source=sha(p),receipts=pins,official=receipt))
    macro={a:mean(m[a]['HOTA'] for m in metrics.values()) for a in ('BASE','RECURSIVE',*ARMS)}
    doc=dict(metrics=metrics,macro=macro,paired=paired,raw_source_boundary=raw,edits=writes,official=receipt,
             source=sha(p),official_sha=sha(OUT/'official_receipts.json'),GT_open_attempts=0,
             exact_recompute_max_error=0.,generation_seconds=sealed['seconds'],new_calls=0,GPU_hours=0)
    write(PUBLIC/(NAME+'.json'),doc)
    fields=('edits','recover','harm','both','neither')
    texts=[
        '# 原账本排序的支撑分解',
        '六方向、148 单元。把已封存的真实 5,818 个换位严格分成同表述有证据和只有跨表述证据两组。'
        '组别使用当前帧以前且在被比较两轨迹的留折外的答复。两组并集逐行复现原 RECURSIVE。',
        table(['方法','宏 HOTA','相对 BASE'],[[a,h,h-macro['BASE']] for a,h in macro.items()]),
        table(['方向','原配对','原人数与冻结排序下可换'],
              [[d,r.get('pairs',0),r.get('raw_boundary',0)] for d,r in raw.items()]),
        '同一最终人数下的冻结 margin 只用于诊断排序，不能还原原模型在提问之前的全部状态。',
        table(['方向','支撑','切面','换位','真修复','真→错','都真','都不匹配'],
              [[d,a,k,*[val.get(f,0) for f in fields]] for d,r in writes.items() for a,h in r.items() for k,val in h.items()]),
        table(['方向','比较','HOTA 差','95% 原视频配对区间'],
              [[d,a,r['delta'],r['ci95']] for d,row in paired.items() for a,r in row.items()]),
        'Dance/SportsMOT 以原视频聚类配对 2,000 次，seed 0。KITTI 报点估计。'
        f'冻结输入 CPU 生成 {sealed["seconds"]:.2f} 秒，官评 {receipt.get("total_wall_seconds",0):.2f} 秒。'
        '新增 VLM、GPU、生成 GT 都为 0。296 套新预测先封存后官评，HOTA 复算误差 0.0。'
        '切面都在封存之后计算，基准规模和原晋级条件不变。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(texts)+'\n',encoding='utf-8')
    print('SUPPORT MACRO',macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
