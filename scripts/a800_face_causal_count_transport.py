"""Measure count propagation on the entire frozen six-direction cohort."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_count_visual_factorial import OUT as PAID
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_review_report import FIELDS, compare
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_novel_live import OUT as PRIOR
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions

NAME='face_causal_count_transport_20261202'
OUT=PRIOR.parent/NAME
NEW=('NOW','CONSTANT','RESIDUAL')
MODES=('BASE',*NEW)
EFFECTS=(('NOW','BASE'),('CONSTANT','NOW'),('RESIDUAL','NOW'),('RESIDUAL','CONSTANT'))
COUNTS=('eligible_lists','eligible_rows','eligible_misses','eligible_extra','changed_lists','gain_true','loss_true','gain_false','loss_false')


def coverage(clock,tracks,lag,valid,until=None):
    """Create causal open intervals after each event until new evidence or track turnover."""
    output=[]
    frames=sorted(f for f in tracks if until is None or f<=until)
    for q,times in sorted(clock.items()):
        ordered=sorted({f for f in times if until is None or f<=until})
        for j,s in enumerate(ordered):
            if valid is not None and (q,s) not in valid:
                continue
            start=bisect_left(frames,s)
            end=min(s+lag,ordered[j+1]-1) if j+1<len(ordered) else s+lag
            anchor=tracks[s]
            for k in range(start,len(frames)):
                t=frames[k]
                if t>end:
                    break
                n=len(anchor & tracks[t])
                d=len(anchor | tracks[t])
                if 2*n<d:
                    break
                output.append([q,t,s,n,d])
    return output


def shrink(delta,n,d):
    rounded=(2*abs(delta)*n+d)//(2*d)
    return rounded if delta>=0 else -rounded


def apply(base,native,cols,obs,events,times,method):
    pred=base.copy()
    for q,t,s,intersection,union in times:
        if method=='NOW' and t!=s:
            continue
        present=cols[t]
        before=base[q,present]
        top=events[q,s]
        if method=='RESIDUAL':
            at_anchor=int(base[q,cols[s]].sum())
            top=int(before.sum())+shrink(top-at_anchor,intersection,union)
        n=max(0,min(len(present),top))
        if n!=int(before.sum()):
            order=np.lexsort((obs[present,1],-native[q,present],~before))
            pred[q,present]=False
            pred[q,present[order[:n]]]=True
    return pred


def clock_of(rows,key,valid):
    value=defaultdict(list)
    good=set() if valid else None
    for frame,q,k in rows:
        i=key[q]
        value[i].append(frame)
        if valid and k is not None:
            good.add((i,frame))
    return value,good


def counts_by_frame(observations):
    values=defaultdict(list)
    track=defaultdict(set)
    for i,(f,t) in enumerate(observations):
        values[int(f)].append(i)
        track[int(f)].add(int(t))
    return {f:np.array(ix) for f,ix in values.items()},track


def contract():
    obs=np.array([(0,1),(0,2),(1,1),(1,2),(1,3),(2,3),(2,4),(3,1),(3,2)])
    cols,tracks=counts_by_frame(obs)
    control=coverage({0:[0]},tracks,5,None)
    assert control==[[0,0,0,2,2],[0,1,0,2,3]]
    assert coverage({0:[0,1]},tracks,5,{(0,0)})==[[0,0,0,2,2]]
    assert coverage({0:[0]},tracks,5,None,0)==control[:1]
    assert [shrink(2,2,3),shrink(-3,1,2)]==[1,-2]
    base=np.array([[False,True,True,False,False,False,False,True,True]])
    m=apply(base,np.zeros_like(base,dtype=float),cols,obs,{(0,0):2},control,'RESIDUAL')
    np.testing.assert_array_equal(m,[[True,True,True,True,False,False,False,True,True]])
    print('verified expiry, invalid observation reset, rounding and original-membership ranking',flush=True)


def load_unit(d,v,parent):
    m,t=PAIRS[d]
    md=subset_metadata(t,v)
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    obs=np.asarray(md['videos'][v]['observations'],dtype=int)
    parent_path=Path(parent['folder'])
    before=mask_from_seal(parent_path,md)
    cols,tr=counts_by_frame(obs)
    return m,t,md,ids,obs,before,cols,tr


def native_scores(d,v,md):
    m,t=PAIRS[d]
    margins=margin_bank(t,m)
    group=[q for q in metadata(t)['episodes'] if q['video_id']==v]
    assert [a['expression_id'] for a in group]==[a['expression_id'] for a in md['episodes']]
    return np.stack([margins[q['start']:q['stop']] for q in group])


def unit(args):
    guard=generation_guard()
    p,pin,parent,paid=args
    root=Path(p)
    s=root/'sealed.json'
    assert file_sha(s)==pin
    old=read(s)
    assert not old['GT_open_attempts']
    d,v=root.parts[-2:]
    m,t,md,ids,obs,base,cols,tracks=load_unit(d,v,parent)
    source=Path(parent['folder'])/'predictions_seal.json'
    raw=old['changes'].get('TARGETED_LOCAL',{}).get('actions',[])
    events=[(a['frame'],a['query'],None) for a in raw]
    allowed={(f,q) for f,q,_ in events}
    assert len(paid)==len({(f,q) for f,q,_ in paid}) and all((f,q) in allowed for f,q,_ in paid)
    planned,_=clock_of(events,ids,False)
    actual,positions=clock_of(paid,ids,True)
    measurement={(ids[q],f):k for f,q,k in paid if k is not None}
    lag=round(2.4*FPS[t])
    full=coverage(planned,tracks,lag,None)
    used=coverage(actual,tracks,lag,positions)
    dest=OUT/'units'/d/v
    tasks=[dict(parent,method='BASE')]
    sizes={}
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    early=obs[:,0]<=cut
    if used:
        native=native_scores(d,v,md)
        early_cols,_=counts_by_frame(obs[early])
        short=coverage(actual,tracks,lag,positions,cut)
        assert short==[a for a in used if a[1]<=cut]
        assert coverage(planned,tracks,lag,None,cut)==[a for a in full if a[1]<=cut]
        for method in NEW:
            forecast=apply(base,native,cols,obs,measurement,used,method)
            prefix=apply(base[:,early],native[:,early],early_cols,obs[early],measurement,short,method)
            np.testing.assert_array_equal(forecast[:,early],prefix)
            added,removed=int((forecast&~base).sum()),int((base&~forecast).sum())
            folder=Path(parent['folder'])
            if added+removed:
                folder=dest/method
                seal_mask(folder,md,forecast.ravel(),target=t,model=m,method=method,GT_open_attempts=len(guard))
                verify_predictions(folder)
            sizes[method]=[added,removed]
            tasks.append(dict(pair=d,video=v,method=method,folder=str(folder)))
    else:
        tasks.extend(dict(parent,method=x) for x in NEW)
    assert len(tasks)==len(MODES) and not guard
    seal=dest/'sealed.json'
    atomic_json(seal,dict(parent=parent,parent_sha=file_sha(source),tasks=tasks,GT_open_attempts=0,
                 original_slots=len(raw),paid_anchors=len(paid),valid_anchors=len(measurement),
                 full=full,used=used,changes=sizes,episodes=len(ids)))
    return str(dest),file_sha(seal),tasks


def generate():
    guard=generation_guard()
    at=perf_counter()
    s=PAID/'before_GT.json'
    a=read(s)
    src=PAID/'plan.json'
    assert a['plan']==file_sha(src) and not a['GT_open_attempts']
    fresh=defaultdict(list)
    for row in read(src)['rows']:
        p=PAID/'outputs'/f"{row['index']:03}.json"
        assert file_sha(p)==a['files'][str(p)]
        z=read(p)
        assert not z['GT_open_attempts']
        control=z['responses']['PLAIN_SHORT']
        fresh[row['direction'],row['video']].append((row['frame'],row['query'],control['count'] if control['valid'] else None))
    p=PRIOR/'before_GT.json'
    parent=read(p)
    assert parent['episodes']==3506 and not parent['gt']
    parents=adopted()
    work=[(path,h,parents[tuple(Path(path).parts[-2:])],fresh.get(tuple(Path(path).parts[-2:]),[]))
          for path,h in parent['units'].items()]
    with ProcessPoolExecutor(10) as pool:
        results=list(pool.map(unit,work))
    assert len(results)==148 and not guard
    pins={d:h for d,h,_ in results}
    tasks=[job for _,_,jobs in results for job in jobs]
    receipts=[read(Path(d)/'sealed.json') for d in pins]
    assert sum(x['episodes'] for x in receipts)==3506
    assert sum(x['original_slots'] for x in receipts)==1171
    assert sum(x['paid_anchors'] for x in receipts)==160
    atomic_json(OUT/'before_GT.json',dict(units=pins,tasks=tasks,episodes=3506,paid=160,original_slots=1171,gt=0,
                 parent=file_sha(p),count_input=file_sha(s),wall=perf_counter()-at))
    print('sealed 148 whole videos for BASE and all three causal count policies',flush=True)


def official():
    p=OUT/'before_GT.json'
    a=read(p)
    assert not a['gt'] and a['episodes']==3506 and len(a['units'])==148
    physical={x['folder']:x for x in a['tasks'] if Path(x['folder']).is_relative_to(OUT)}
    i=OUT/'official_inputs.json'
    atomic_json(i,dict(a,tasks=list(physical.values()),all_manifest=file_sha(p)))
    official_part(i,OUT/'official.json')


def geometry_diagnostic(item):
    from scripts.a800_face_proxy_risk import truth

    d0,h=item
    root=Path(d0)
    p=root/'sealed.json'
    assert file_sha(p)==h
    pin=read(p)
    d,v=root.parts[-2:]
    m,t,md,ids,obs,base,cols,tr=load_unit(d,v,pin['parent'])
    assert pin['parent_sha']==file_sha(Path(pin['parent']['folder'])/'predictions_seal.json')
    y=truth(md,t,v)
    results={}
    if pin['full']:
        native=native_scores(d,v,md)
        for marker in ('used','full'):
            scope=pin[marker]
            relevant=np.zeros_like(base)
            reference={}
            for q,f,anchor,_,_ in scope:
                relevant[q,cols[f]]=True
                if f==anchor:
                    reference[q,anchor]=int(y[q,cols[f]].sum())
            optimum=apply(base,native,cols,obs,reference,scope,'RESIDUAL')
            add=optimum&~base
            lose=base&~optimum
            result=[len(scope),int(relevant.sum()),int((relevant&y&~base).sum()),int((relevant&~y&base).sum()),
                    sum(int(np.any((add|lose)[q,cols[f]])) for q,f,_,_,_ in scope),
                    int((add&y).sum()),int((lose&y).sum()),int((add&~y).sum()),int((lose&~y).sum())]
            results[marker]=result
    return d,v,results,int((y&~base).sum()),int((base&~y).sum()),pin['changes']


def report():
    p=OUT/'before_GT.json'
    a=read(p)
    i=OUT/'official_inputs.json'
    assert read(OUT/'official.json')['seal']==file_sha(i) and read(i)['all_manifest']==file_sha(p)
    summary,errors,effects=compare(a['tasks'],MODES,EFFECTS)
    means={m:{k:mean(x[m][k] for x in summary.values()) for k in FIELDS} for m in MODES}
    assert abs(means['BASE']['HOTA']-43.660153324208046)<1e-8
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(geometry_diagnostic,a['units'].items()))
    coverage_stats=defaultdict(lambda:np.zeros(len(COUNTS),int))
    common=defaultdict(Counter)
    for d,v,diag,miss,extra,changes in units:
        for m,x in diag.items():
            coverage_stats[d,m]+=x
            coverage_stats['总计',m]+=x
        for z in (d,'总计'):
            common[z].update(miss=miss,extra=extra)
    desc=[[d,m,*x.tolist(),x[2]/max(1,common[d]['miss']),x[3]/max(1,common[d]['extra'])]
           for (d,m),x in sorted(coverage_stats.items())]
    scope=effects
    effect_table=[]
    for d,v in sorted(scope.items()):
        for k,x in sorted(v.items()):
            ci=x['ci']
            effect_table.append([d,k,x['hota'],x['det_re'],x['improved'],x['video_groups'],
                                 '点估计' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'])
    positive=sum(g['RESIDUAL']['HOTA']>g['NOW']['HOTA'] for g in summary.values())
    delta=means['RESIDUAL']['HOTA']-means['NOW']['HOTA']
    det_delta=means['RESIDUAL']['DetRe']-means['NOW']['DetRe']
    passed=delta>=.4 and det_delta>=0 and positive>=4
    atomic_json(PUBLIC/(NAME+'.json'),dict(means=means,metrics=summary,errors=errors,effects=effects,
        coverage=desc,coverage_fields=COUNTS,source=file_sha(p),seal=str(p),no_GT_generation=not a['gt'],
        episodes=a['episodes'],rows=units,delta=delta,det_delta=det_delta,positive=positive,passed=passed))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 冻结计数证据的全量因果传递',
        f'148 个方向–视频、3,506 条表达，固定 160 个已经问过的计数，当作一次控制流。'
        f'相对立即计数，残差传递六向 HOTA {delta:+.4f}，DetRe {det_delta:+.4f}，{positive}/6 方向严格增加。'
        f'完整问答晋升条件{"达到" if passed else "未达到"}。基线及全部官评的独立复算误差 {max(errors.values()):.3g}。',
        table(['方向','模式',*FIELDS],[[d,m,*[x[k] for k in FIELDS]] for d,g in (*summary.items(),('六向均值',means)) for m,x in g.items()]),
        table(['方向','差异','ΔHOTA','ΔDetRe','上升原录像','原录像','配对 95% 区间'],effect_table),
        '## 已问和完整时钟的独立 ORACLE 诊断',
        '这部分把问答时刻的真值人数提供给同一残差读出，固定所有候选和排序，只报告候选行变动。'
        '它不是一套部署输出，也不是 HOTA 的上界。used 表示已付款有效地址，full 对应完整预定时钟。',
        table(['方向','范围','覆盖列表','覆盖候选','可触及漏选','可触及误选','理想改变列表','新增正确','失去正确',
               '新增误选','去掉误选','漏选覆盖率','误选覆盖率'],desc),
        f'生成 {a["wall"]:.2f} 秒，教师新增调用和 GT 打开次数均为零。独立短前缀逐行复现。'
        '所有新增官评结果和形式诊断都使用开发集。',
        '[预登记](face_causal_count_transport_protocol_20261202.md) · [机器表](face_causal_count_transport_20261202.json)',
    ])+'\n')
    print('HOTA', {k:v['HOTA'] for k,v in means.items()}, 'passed',passed, 'scope',[r for r in desc if r[0]=='总计'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','generate','official','report'))
    globals()[cli.parse_args().phase]()
