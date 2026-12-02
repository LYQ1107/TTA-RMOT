"""Isolated oracle diagnosis of the coverage of physically purchased queries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_retrieval_live as live
from scripts.a800_face_measurement_tables import table

NAME='face_retrieval_paid_scope_20261203'
OUT=live.OUT.with_name(NAME)
PUBLIC=live.PUBLIC
gaze,read,sha,write=live.gaze,live.read,live.sha,live.write
ARMS={
    'PRIOR_ADD_ORACLE':('PRIOR',False,False),
    'RETRIEVAL_ADD_ORACLE':('RETRIEVAL',False,False),
    'PRIOR_SWAP_ORACLE':('PRIOR',True,False),
    'RETRIEVAL_SWAP_ORACLE':('RETRIEVAL',True,False),
    'CONFIRMED_SWAP_ORACLE':('RETRIEVAL',True,True),
}


def support(obs,base,ledger,fps):
    claims={arm:{} for arm in live.POLICIES}
    events={r['frame']:r for r in ledger}
    rows={arm:[] for arm in live.POLICIES}
    for f,ix in gaze.by_frame(obs).items():
        packet=events.get(f)
        if not packet and not any(claims.values()):
            continue
        available=dict(zip(obs[ix,1],ix,strict=True))
        for arm,history in claims.items():
            if packet:
                value=packet['arms'][arm]
                history[value['query'],value['track']]=(f,value['answer']['yes_probability'],f-1)
            for (q,tr),(stamp,p,last) in list(history.items()):
                j=available.get(tr)
                if j is None or last!=f-1 or f>stamp+fps or base[q,j]:
                    del history[q,tr]
                    continue
                rows[arm].append([f,q,int(tr),stamp,p])
                history[q,tr]=(stamp,p,f)
    return rows


def scope_unit(item):
    file,pin=item
    path=Path(file)
    assert sha(path)==pin
    unit=read(path)
    ref=unit['tasks']['BASE']
    d,v=ref['pair'],ref['video']
    target=gaze.PAIRS[d][1]
    mt=gaze.subset_metadata(target,v)
    obs=np.asarray(mt['videos'][v]['observations'])
    folder=Path(ref['folder'])
    base=gaze.mask_from_seal(folder,mt)
    answer=path.with_name('answers.json')
    assert not unit['GT_open_attempts'] and sha(answer)==unit['files']['answers.json']
    ledger=read(answer)
    assert len(ledger)==unit['count']
    assert all(max(a['answer']['clip']['causal_frames']) <= r['frame']
               for r in ledger for a in r['arms'].values())
    register=support(obs,base,ledger,live.FPS[target])
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    use=obs[:,0]<=cut
    prefix=support(obs[use],base[:,use],[r for r in ledger if r['frame']<=cut],live.FPS[target])
    assert prefix=={k:[r for r in rows if r[0]<=cut] for k,rows in register.items()}
    dest=OUT/d/v/'scope.json'
    write(dest,dict(source=file,source_sha=pin,target=target,pair=d,video=v,cut=cut,rows=register,
                    actual_paid=len(ledger),base=ref,base_sha=sha(folder/'predictions_seal.json'),
                    GT_open_attempts=0))
    return str(dest),sha(dest)


def prepare():
    guard=gaze.generation_guard()
    real=live.OUT/'before_GT.json'
    done=live.OUT/'official_receipts.json'
    source=read(real)
    assert not source['GT_open_attempts'] and read(done)['seal']==sha(real)
    with ProcessPoolExecutor(12) as pool:
        rows=dict(pool.map(scope_unit,source['units'].items()))
    assert len(rows)==148 and not guard
    assert sum(read(Path(p))['actual_paid'] for p in rows)==513
    write(OUT/'before_GT.json',dict(scope=rows,online=sha(real),official=sha(done),GT_open_attempts=0,
                                   new_calls=0,GPU_hours=0))
    print('SEALED 148 real paid-address scopes',flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    f,pin=item
    path=Path(f)
    assert sha(path)==pin
    scope=read(path)
    d,v,target=(scope[k] for k in ('pair','video','target'))
    ref=scope['base']
    assert not scope['GT_open_attempts']
    assert sha(Path(ref['folder'])/'predictions_seal.json')==scope['base_sha']
    assert sha(Path(scope['source']))==scope['source_sha']
    meta=gaze.subset_metadata(target,v)
    base=gaze.mask_from_seal(Path(ref['folder']),meta)
    labels=truth(meta,target,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    position={tuple(row):j for j,row in enumerate(obs)}
    groups=gaze.by_frame(obs)
    model=gaze.PAIRS[d][0]
    score=gaze.margin_bank(target,model)
    episodes=[r for r in gaze.metadata(target)['episodes'] if r['video_id']==v]
    assert [r['expression_id'] for r in episodes]==[r['expression_id'] for r in meta['episodes']]
    supported={};candidates={}
    for arm,rows in scope['rows'].items():
        book=defaultdict(list)
        found=Counter()
        for frame,q,tr,stamp,p in rows:
            j=position[frame,tr]
            assert not base[q,j]
            is_match=bool(labels[q,j])
            found.update(rows=1,matched=int(is_match),valid_and_teacher_confirmed=int(is_match and p>=.8))
            if is_match:
                book[frame,q].append((stamp,p,-tr,j))
        supported[arm]=dict(found)
        candidates[arm]=book
    tasks={'BASE':ref}; pins={};edited={}
    for name,(arm,swap,confirmed) in ARMS.items():
        mask=base.copy()
        for (frame,q),options in candidates[arm].items():
            available=[x for x in options if not confirmed or x[1]>=.8]
            if not available:
                continue
            if swap:
                ix=groups[frame]
                wrong=ix[base[q,ix] & ~labels[q,ix]]
                if not len(wrong):
                    continue
                start=episodes[q]['start']
                outgoing=min(wrong,key=lambda j:(score[start+j],-obs[j,1]))
                mask[q,outgoing]=False
            j=max(available)[3]
            mask[q,j]=True
        added=int((mask&~base).sum())
        removed=int((base&~mask).sum())
        assert not ((mask&~base)&~labels).any() and not ((base&~mask)&labels).any()
        if swap:
            assert added==removed
        edited[name]=[added,removed]
        if not added:
            tasks[name]=dict(ref,method=name)
            continue
        folder=path.parent/name
        seal=gaze.seal_mask(folder,meta,mask.ravel(),target=target,model=model,method=name,
                   GT_open_attempts=len(meta['episodes']),status='SEALED_ORACLE_AFTER_GT',
                   extra=dict(offline_oracle_uses_GT=True,measured_scope_sha=pin))
        t=dict(pair=d,video=v,folder=str(folder),method=name)
        tasks[name]=t
        pins[name]=sha(folder/'predictions_seal.json')
        assert seal['episodes']
    result=path.parent/'oracle_unit.json'
    write(result,dict(supported=supported,edited=edited,tasks=tasks,pins=pins,scope=pin,oracle=True))
    return str(result),sha(result)


def oracle():
    p=OUT/'before_GT.json'
    sealed=read(p)
    assert not sealed['GT_open_attempts'] and sealed['online']==sha(live.OUT/'before_GT.json')
    start=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        paths=dict(pool.map(oracle_unit,sealed['scope'].items()))
    write(OUT/'before_eval.json',dict(units=paths,scope=sha(p),oracle=True,seconds=perf_counter()-start))
    print('SEALED explicit oracle outputs',flush=True)


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    p=OUT/'before_eval.json'
    sealed=read(p)
    assert sealed['oracle'] and sealed['scope']==sha(OUT/'before_GT.json')
    started=perf_counter()
    units=[];queue=[]
    for f,pin in sealed['units'].items():
        path=Path(f)
        assert sha(path)==pin
        unit=read(path)
        assert unit['oracle'] and unit['scope']==sha(path.with_name('scope.json'))
        units.append(unit)
        for name,val in unit['pins'].items():
            task=unit['tasks'][name]
            assert sha(Path(task['folder'])/'predictions_seal.json')==val
            queue.append(task)
    assert len(units)==148
    with ProcessPoolExecutor(16) as pool:
        folders=list(pool.map(oracle_evaluate,queue))
    receipts={};reuse=0
    for f in folders:
        pth=Path(f)/'official_completion.json'
        doc=read(pth)
        assert doc['status']=='PASS' and doc['offline_oracle_uses_GT']
        assert doc['detailed_sha256']==sha(Path(f)/'results'/'pedestrian_detailed.csv')
        receipts[str(pth)]=sha(pth)
        reuse+=doc['exact_episode_reuse']
    write(OUT/'official_receipts.json',dict(oracle=True,scope=sha(p),receipts=receipts))
    metrics,comp,counts,actual={}, {},{}, {}
    scores=read(PUBLIC/(live.NAME+'.json'))
    for d,(_,target) in gaze.PAIRS.items():
        group=[u for u in units if u['tasks']['BASE']['pair']==d]
        videos=defaultdict(dict)
        ratings={};changes={}
        for arm in ('BASE',*ARMS):
            ratings[arm],by_video,error=result([u['tasks'][arm] for u in group])
            assert error==0
            for v,x in by_video.items():
                k=live.archive.host.archive.recording(v) if target=='SportsMOT' else v
                videos[k][arm]=videos[k].get(arm,0.)+x
            if arm!='BASE':
                changes[arm]=np.sum([u['edited'][arm] for u in group],axis=0).tolist()
        assert abs(ratings['BASE']['HOTA']-scores['metrics'][d]['BASE']['HOTA'])<1e-12
        metrics[d]=ratings
        comp[d]={a:live.archive.host.archive.intervals(videos,a,'BASE',target=='KITTI-V2') for a in ARMS}
        book={}
        for arm in live.POLICIES:
            z=Counter()
            for u in group:
                z.update(u['supported'][arm])
            book[arm]=dict(z)
        counts[d]=dict(support=book,writes=changes)
        actual[d]=scores['edits'][d]['RETRIEVAL_SWAP']
    macro={a:mean(r[a]['HOTA'] for r in metrics.values()) for a in ('BASE',*ARMS)}
    doc=dict(metrics=metrics,macro=macro,paired=comp,counts=counts,actual_swap=actual,oracle=True,
            scope=sealed['scope'],official_seal=sha(OUT/'official_receipts.json'),new_calls=0,GPU_hours=0,
            official_exact_recompute_max_error=0.,tasks=len(queue),exact_historical_reuse=reuse,
            evaluation_seconds=perf_counter()-started,online_generation_GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),doc)
    lines=[
        '# 已付费检索提名的完美读出',
        '**ORACLE 反事实，仅诊断。** 148 个单元；两臂均为已付费的 513 对真实问题。'
        '所有支撑范围先在 GT-free 环境封存；只有独立反事实改写使用目标真值。',
        table(['方案','六向宏 HOTA','较 BASE'],[[a,h,h-macro['BASE']] for a,h in macro.items()]),
        table(['方向','方案','HOTA','较BASE','95%视频聚类区间','新增真匹配','删除旧误选'],
              [[d,a,metrics[d][a]['HOTA'],r['delta'],r['ci95'],*counts[d]['writes'][a]]
               for d,row in comp.items() for a,r in row.items()]),
        table(['方向','榜外提名','可支持候选行','实际匹配','匹配且教师确认'],
              [[d,a,*[c.get(k,0) for k in ('rows','matched','valid_and_teacher_confirmed')]]
               for d,g in counts.items() for a,c in g['support'].items()]),
        table(['方向','真实检索固定人数','新增匹配','新增错选','删除真匹配','删除误选'],
              [[d,'RETRIEVAL_SWAP',*x] for d,x in actual.items()]),
        f'本轮独立核验 {len(queue)} 套改动后的 ORACLE 名单；'
        '其余完全相同的名单复用原公开 BASE。逐设置精确复算误差 0.0。'
        '真实确认、候选及原 HOTA 未改写，新增 VLM 和 GPU 均为 0。'
        '估计只考虑该组已付费地址和连续一秒的写入，不描述允许其它地址时的容量。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器指标与封存摘要]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    print('LIMITED ORACLE MACRO',macro,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('prepare','oracle','evaluate'))
    globals()[p.parse_args().phase]()
