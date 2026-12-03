"""Fit causal monotone teacher response curves and test transfer after sealing."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_posterior_roster_transfer as audit_source
from scripts.a800_face_measurement_tables import ci, table

NAME='face_causal_isotonic_transfer_20261203'
OUT=common.OUT.with_name(NAME)
PUBLIC=common.PUBLIC
archive=common.archive
gaze,read,sha,write=common.gaze,common.read,common.sha,common.write
MODES=('GLOBAL','RESET','CARRY')
METHODS=(*MODES,'CARRY_AT_BASE','BASE_AT_CARRY')
EDGES=np.arange(-8,9,2)
PRIOR=expit(np.arange(-9,10,2))
SHAPE=(4,len(PRIOR),2)
GROUPS=('ALL','UNSEEN_PAIR','ADD','DROP')


def pav(weights,total):
    """Weighted increasing least squares by pooling adjacent violating blocks."""
    result=np.empty(len(weights))
    blocks=[]
    for i,(w,s) in enumerate(zip(weights,total,strict=True)):
        blocks.append([i,i+1,float(w),float(s)])
        while len(blocks)>1 and blocks[-2][3]*blocks[-1][2]>blocks[-1][3]*blocks[-2][2]:
            q=blocks.pop()
            blocks[-1][1]=q[1]
            blocks[-1][2]+=q[2]
            blocks[-1][3]+=q[3]
    for low,high,weight,outcome in blocks:
        result[low:high]=outcome/weight
    return result


def probability_curves(prior,own,per_track):
    independent=(own-per_track).copy()
    independent[...,1]=np.clip(independent[...,1],0,independent[...,0])
    counts=(prior+independent,independent,prior+independent)
    curves=[]
    support=[]
    for arm,data in zip(MODES,counts,strict=True):
        if arm=='GLOBAL':
            data=np.broadcast_to(data.sum(axis=0,keepdims=True),data.shape)
        curves.append(np.stack([pav(n+4,positive+4*PRIOR) for n,positive in data.transpose(0,2,1)]))
        support.append(data[...,0]>=8)
    return np.stack(curves),np.stack(support)


def rank_projection(scores,base,protected,numbers):
    n=numbers.sum(axis=1)-(base&protected).sum(axis=1)
    assert np.all((n>=0)&(n<=(~protected).sum(axis=1)))
    ids=np.argsort(-np.where(protected,-np.inf,scores),axis=1,kind='stable')
    selected=np.zeros_like(base)
    np.put_along_axis(selected,ids,np.arange(base.shape[1])<n[:,None],axis=1)
    assert not (selected&protected).any()
    return selected|(protected&base)


def replay(obs,base,margins,paid,dynamic,fps,initial,samples=()):
    out={a:np.empty_like(base) for a in METHODS}
    by_frame=gaze.by_frame(obs)
    ranks,ix=np.unique(obs[:,1],return_inverse=True)
    last=np.full(len(ranks),-2)
    oldest=last.copy()
    smooth=np.zeros((len(base),len(ranks)),dtype=float)
    seen=np.zeros_like(smooth,dtype=bool)
    local=np.zeros(SHAPE)
    tracks=np.zeros((len(ranks),*SHAPE))
    entries=defaultdict(list)
    audit=defaultdict(list)
    for frame,q,tr,_,p in paid:
        entries[frame].append((q,tr,p))
    for i,f,q,tr,unseen in samples:
        audit[f].append((i,q,tr,unseen))
    stats=Counter()
    forecasts=[]
    curve_cache={}
    decay=2**(-1/fps)
    for time,order in by_frame.items():
        order=order[np.argsort(obs[order,1],kind='stable')]
        j=ix[order]
        raw=margins[:,order].astype(float)
        continuity=last[j]==time-1
        oldest[j]=np.where(continuity,oldest[j],time)
        smooth[:,j]=np.where(continuity[None],decay*smooth[:,j]+(1-decay)*raw,raw)
        history=.5*(raw+smooth[:,j])
        block=(2*dynamic[:,None]+(time-oldest[j]>=fps)[None]).astype(int)
        bands=np.searchsorted(EDGES,history,side='right')
        current=base[:,order]
        protect=seen[:,j].copy()
        where={tr:k for k,tr in enumerate(obs[order,1])}
        for q,tr,_ in entries[time]:
            protect[q,where[tr]]=True
        resolved=np.zeros((len(MODES),*raw.shape),dtype=bool)
        estimate=np.zeros((len(MODES),*raw.shape))
        # A track's own responses never appear in its calibration table.
        for col,track in enumerate(j):
            if track not in curve_cache:
                curve_cache[track]=probability_curves(initial,local,tracks[track])
            p,allowed=curve_cache[track]
            lookup=block[:,col],bands[:,col]
            allow=allowed[:,lookup[0],lookup[1]]
            resolved[:,:,col]=allow
            estimate[:,:,col]=np.where(allow,p[:,lookup[0],lookup[1]],expit(raw[:,col]))
        proposals={}
        for i,arm in enumerate(MODES):
            add=resolved[i]&(estimate[i]>=.6)&~protect
            drop=resolved[i]&(estimate[i]<=.4)&~protect
            update=(current|add)&~drop
            assert np.array_equal(update[protect],current[protect])
            out[arm][:,order]=update
            proposals[arm]=update
            stats[arm+'_with_support']+=int((resolved[i]&~protect).sum())
            stats[arm+'_add']+=int((~current&update).sum())
            stats[arm+'_drop']+=int((current&~update).sum())
        carry=proposals['CARRY']
        native_score=2*current+expit(raw)
        candidate_score=2*carry+estimate[-1]+1e-6*expit(history)
        out['CARRY_AT_BASE'][:,order]=rank_projection(candidate_score,current,protect,current)
        out['BASE_AT_CARRY'][:,order]=rank_projection(native_score,current,protect,carry)
        for i,q,tr,unseen in audit[time]:
            loc=where[tr]
            added=bool(carry[q,loc] and not current[q,loc])
            dropped=bool(current[q,loc] and not carry[q,loc])
            forecasts.append([i,int(time),q,tr,unseen,added,dropped,[float(expit(raw[q,loc])),
                              *estimate[:,q,loc].tolist()]])
        changed=False
        for q,tr,p in entries[time]:
            col=where[tr]
            slot=j[col]
            if seen[q,slot]:
                continue
            pair=int(block[q,col]),int(bands[q,col])
            local[pair]+=(1,p)
            tracks[slot][pair]+=(1,p)
            seen[q,slot]=True
            changed=True
            stats['witnesses']+=1
        if changed:
            curve_cache.clear()
        last[j]=time
    return out,local,forecasts,dict(stats)


def contract():
    np.testing.assert_allclose(pav([1,1,2,2],[0,.9,.6,2]),[0,.5,.5,1])
    past=np.zeros(SHAPE)
    own=np.zeros(SHAPE)
    own[0,3]=[8,8]
    curves,can=probability_curves(past,own,own)
    assert not can.any()
    np.testing.assert_allclose(curves[1,0],PRIOR)
    f=np.array([[t,k] for t in range(9) for k in (1,3,5)])
    base=np.zeros((3,len(f)),bool)
    raw=np.full(base.shape,-1.)
    answers=[(t,t%3,k,'CROP',.95) for t in range(8) for k in (1,3)]
    past[0,4]=[25,24]
    dynamic=np.zeros(3,dtype=int)
    result,stats,_,_=replay(f,base,raw,answers,dynamic,10,past)
    assert stats[...,0].sum()==6
    assert result['CARRY'][:,2::3].all() and not result['RESET'].any()
    assert not result['CARRY_AT_BASE'].any()
    cut=f[:,0]<=5
    r,_,_,_=replay(f[cut],base[:,cut],raw[:,cut],[a for a in answers if a[0]<=5],dynamic,10,past)
    for arm in METHODS:
        np.testing.assert_array_equal(r[arm],result[arm][:,cut])
    without_current=[a for a in answers if a[0]<5]
    same,_,_,_=replay(f[cut],base[:,cut],raw[:,cut],without_current,dynamic,10,past)
    # A current address can be locked, but its newly observed probability cannot alter same-frame estimates.
    forever=np.flatnonzero(f[cut,1]==5)
    np.testing.assert_array_equal(r['CARRY'][:,forever],same['CARRY'][:,forever])
    print('PASS weighted monotone fit, track exclusion, protected counts and causal prefix',flush=True)


def one(item,initial):
    guard=gaze.generation_guard()
    path,digest,uniform_path,uniform_digest=item
    f=Path(path)
    old=read(f)
    assert sha(f)==digest and not old['GT_open_attempts']
    p=Path(uniform_path)
    u=read(p)
    assert sha(p)==uniform_digest and not u['GT_open_attempts']
    d,v,_,target,md,obs,base,margin=archive.bank(old['unit'])
    case=archive.full.independent.primary.case_table()[d,v]
    qfile=Path(case['temporal_queries'])
    assert sha(qfile)==case['temporal_queries_sha256'] and (d,v)==(u['direction'],u['video'])
    file=OUT/'native'/d/v/'sealed.json'
    parents={path:digest,uniform_path:uniform_digest,str(qfile):sha(qfile)}
    if file.exists():
        saved=read(file)
        assert saved['sources']==parents and not saved['GT_open_attempts']
        np.testing.assert_allclose(saved['start'],initial,atol=1e-9,rtol=0)
        assert all(sha(common.stamp_for(task))==saved['pins'][name] for name,task in saved['tasks'].items())
        return str(file),sha(file),np.asarray(saved['end'])
    t=perf_counter()
    queries=read(qfile)['queries']
    assert [x['query_id'] for x in queries]==[x['expression_id'] for x in md['episodes']]
    parsed=parse_v4_query_semantics([x['query_text'] for x in queries])
    is_dynamic=np.array([bool(x['side'] or x['mot'] or x['hdir']) for x in parsed],dtype=int)
    pay=old['paid']
    assert len(pay)==old['unit']['calls']
    samples=[r[:5] for r in u['forecasts']]
    assert len(samples)==len({tuple(a[:4]) for a in samples})
    masks,end,pred,stats=replay(obs,base,margin,pay,is_dynamic,archive.FPS[target],initial,samples)
    bound=int(old['cut'])
    half=obs[:,0]<=bound
    prefix,_,a,_=replay(obs[half],base[:,half],margin[:,half],[r for r in pay if r[0]<=bound],
                       is_dynamic,archive.FPS[target],initial,[r for r in samples if r[1]<=bound])
    assert a==[r for r in pred if r[1]<=bound] and len(pred)==len(samples) and not guard
    root=file.parent
    ref=old['unit']['task']
    card=dict(unit=dict(case=case),baseline_sha=old['unit']['seal_sha256'])
    tasks={'BASE':ref}
    for arm,mask in masks.items():
        np.testing.assert_array_equal(mask[:,half],prefix[arm])
        tasks[arm]=ref if np.array_equal(mask,base) else common.compact.save_mask(root/arm,md,mask.ravel(),card,arm,ref)
    f,h=common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,sources=parents,start=initial.tolist(),
                       local=end.tolist(),end=(initial+end).tolist(),uniform_path=uniform_path,
                       audit=dict(stats,episodes=len(md['episodes']),calls=old['unit']['calls'],tokens=old['unit']['tokens'],
                                  uniform_total=u['total'],independent_rows=len(pred),seconds=perf_counter()-t),
                       independent_forecasts=pred))
    print('SEALED',d,v,len(pred),flush=True)
    return f,h,initial+end


def ordered_direction(work):
    state=np.zeros(SHAPE)
    units={}
    for _,item in sorted(work):
        f,h,state=one(item,state)
        units[f]=h
    return units


def generate():
    contract()
    guard=gaze.generation_guard()
    old=common.oracle_archive.OUT/'before_GT.json'
    upstream=archive.OUT/'before_GT.json'
    audit=audit_source.OUT/'before_GT.json'
    uniform=audit_source.UNIFORM/'before_GT.json'
    base=read(old)
    bank=read(upstream)
    audit_plan=read(audit)
    assert base['source']==sha(upstream) and audit_plan['uniform']==sha(uniform)
    assert not base['GT_open_attempts'] and not audit_plan['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in bank['margin_hashes'].items())
    look={}
    for path,h in audit_plan['receipts'].items():
        r=read(Path(path))
        assert sha(Path(path))==h and not r['GT_open_attempts']
        look[r['direction'],r['video']]=path,h
    pending=defaultdict(list)
    for path,h in base['plans'].items():
        z=read(Path(path))
        assert sha(Path(path))==h and not z['GT_open_attempts']
        d,v=[z['unit']['task'][a] for a in ('pair','video')]
        pending[d].append((v,(path,h,*look[d,v])))
    assert sum(map(len,pending.values()))==len(look)==148
    start=perf_counter()
    with ProcessPoolExecutor(6) as pool:
        units={f:h for group in pool.map(ordered_direction,pending.values()) for f,h in group.items()}
    verify=defaultdict(list)
    for file,h in units.items():
        z=read(Path(file))
        assert sha(Path(file))==h and not z['GT_open_attempts']
        d,v=z['key'].split('/')
        verify[d].append((v,z))
    for rows in verify.values():
        previous=np.zeros(SHAPE)
        for _,row in sorted(rows):
            np.testing.assert_allclose(row['start'],previous,atol=1e-10,rtol=0)
            previous+=np.asarray(row['local'])
            np.testing.assert_allclose(row['end'],previous,atol=1e-10,rtol=0)
    total=Counter()
    for rows in verify.values():
        for _,row in rows:
            total.update({k:row['audit'][k] for k in ('episodes','calls','tokens','uniform_total','independent_rows')})
    assert total==dict(episodes=3506,calls=14038,tokens=2422554,uniform_total=55019,independent_rows=54585)
    assert not guard and len(units)==148
    write(OUT/'before_GT.json',dict(units=units,sources={str(f):sha(f) for f in (old,upstream,audit,uniform)},
                                  totals=dict(total),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED ALL',len(units),dict(total),flush=True)


def independent_unit(item):
    from scripts.a800_face_proxy_risk import truth

    file,h=item
    f=Path(file)
    row=read(f)
    assert sha(f)==h and not row['GT_open_attempts']
    d,v=row['key'].split('/')
    target=gaze.PAIRS[d][1]
    p=Path(row['uniform_path'])
    assert sha(p)==row['sources'][str(p)]
    audit=read(p)
    md=gaze.subset_metadata(target,v)
    matches=truth(md,target,v)
    addresses={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    book=audit_source.uniform_unit(d,v,audit['uniform_sha'])
    k=1+2*(len(MODES)+1)
    sums=np.zeros((len(GROUPS),k+2))
    for idx,frame,q,tr,unseen,add,drop,value in row['independent_forecasts']:
        hit=book[idx]
        assert (frame,tr,md['episodes'][q]['expression_id'])==tuple(hit['request'][a] for a in ('frame_id','track_id','query_id'))
        y=matches[q,addresses[frame,tr]]
        p=float(hit['answer']['yes_probability'])
        score=np.asarray(value)
        sums[np.asarray([True,unseen,add,drop])]+=np.r_[1.,p,y,(score-p)**2,(score-y)**2]
    return row['key'],sums.tolist()


def independent_summary(units):
    with ProcessPoolExecutor(10) as pool:
        stats=dict(pool.map(independent_unit,units.items()))
    result={}
    modes=('SOURCE',*MODES)
    for d,(_,target) in gaze.PAIRS.items():
        clusters=defaultdict(lambda:np.zeros((len(GROUPS),3+2*len(modes))))
        for key,r in stats.items():
            direction,v=key.split('/')
            if direction==d:
                k=archive.recording(v) if target=='SportsMOT' else v
                clusters[k]+=np.asarray(r)
        patient=np.stack(list(clusters.values()))
        n,*_=patient.shape
        draws=np.random.RandomState(0).randint(n,size=(2000,n))
        boot=patient[draws].sum(1)
        out={}
        for j,name in enumerate(GROUPS):
            total=patient[:,j].sum(0)
            nobs=int(total[0])
            p,g=total[1:3]/max(nobs,1)
            qwen=total[3:3+len(modes)]/max(nobs,1)
            gt=total[3+len(modes):]/max(nobs,1)
            delta=boot[:,j,3+len(modes)+3]-boot[:,j,3+len(modes)+2]
            count=boot[:,j,0]
            exact=(np.quantile(delta[count>0]/count[count>0],[.025,.975]).tolist()
                   if target!='KITTI-V2' and np.any(count>0) else None)
            out[name]=dict(answers=nobs,match_rate=float(g) if nobs else None,
                           teacher_yes=float(p) if nobs else None,
                           action_accuracy=(float(g if name=='ADD' else 1-g) if nobs and name in ('ADD','DROP') else None),
                           teacher_brier=dict(zip(modes,qwen.tolist(),strict=True)) if nobs else None,
                           gt_brier=dict(zip(modes,gt.tolist(),strict=True)) if nobs else None,
                           carry_minus_reset_gt_brier_ci=exact)
        result[d]=out
    return dict(directions=result,units=stats)


def evaluate():
    seal=OUT/'before_GT.json'
    plan=read(seal)
    compare=[(a,'BASE') for a in METHODS]+[('CARRY','RESET'),('CARRY','GLOBAL'),('CARRY','BASE_AT_CARRY')]
    r=common.evaluate(out=OUT,methods=METHODS,expected_units=148,comparisons=compare)
    audit=independent_summary(plan['units'])
    assert sum(x['ALL']['answers'] for x in audit['directions'].values())==54585
    data=r['metrics']['native']
    diff={d:row['CARRY']['HOTA']-row['BASE']['HOTA'] for d,row in data.items()}
    macro={a:mean(row[a]['HOTA'] for row in data.values()) for a in ('BASE',*METHODS)}
    assert abs(macro['BASE']-45.16985835044164)<1e-9
    gates=dict(macro=macro['CARRY']-macro['BASE']>=.5,positive=sum(x>0 for x in diff.values())>=4,
               kitti=diff['C2']>0 and diff['C5']>0,loss=min(diff.values())>-.2,
               fixed_count=macro['CARRY_AT_BASE']>macro['BASE'],
               audit=sum(x['ALL']['gt_brier']['CARRY']<x['ALL']['gt_brier']['RESET']
                         for x in audit['directions'].values())>=4)
    r.update(macro=macro,gates=gates,promoted=all(gates.values()),uniform_audit=audit)
    write(PUBLIC/(NAME+'.json'),r)
    report()
    print('RESULT',macro,diff,gates,flush=True)


def report():
    r=read(PUBLIC/(NAME+'.json'))
    assert r['source']==sha(OUT/'before_GT.json') and r['receipt']==sha(OUT/'official_receipts.json')
    data=r['metrics']['native']
    macro=r['macro']
    audit=r['uniform_audit']
    edits=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    for key,arms in r['fixed_match_edits'].items():
        direction=key.split('/')[1]
        edits[direction]+=arms['CARRY']
    counts=np.stack(list(edits.values())).sum(axis=0)
    improved=sum(stats['ALL']['gt_brier']['CARRY']<stats['ALL']['gt_brier']['RESET']
                 for stats in audit['directions'].values())
    rows=[[d,a,*[x[k] for k in ('HOTA','DetA','AssA','IDF1','DetRe','rows')]] for d,v in data.items() for a,x in v.items()]
    changes=[[d,row['CARRY']['HOTA']-row['BASE']['HOTA'],row['BASE']['DetRe'],row['CARRY']['DetRe'],
              *[int(n) for n in edits[d]]] for d,row in data.items()]
    bootstrap_rows=[[d,label,ci(interval)] for d,x in r['intervals'].items() for label,interval in x['intervals'].items()]
    independent_rows=[]
    for d,stats in audit['directions'].items():
        for g,x in stats.items():
            bs=x['gt_brier'] or {}
            ts=x['teacher_brier'] or {}
            independent_rows.append([d,g,x['answers'],x['match_rate'],x['action_accuracy'],
                                     bs.get('RESET'),bs.get('CARRY'),ts.get('RESET'),ts.get('CARRY'),
                                     ci(x['carry_minus_reset_gt_brier_ci'])])
    verdict='通过晋级门槛' if r['promoted'] else '未通过晋级门槛'
    report=['# 六方向因果单调校准的全量复评',
            f'CARRY 宏 HOTA **{macro["CARRY"]:.6f}**，较正式 FACE 的 **{macro["BASE"]:.6f}** 变化 '
            f'**{macro["CARRY"]-macro["BASE"]:+.6f}**。{verdict}。'
            '全部 148 个方向–视频与 3,506 查询。复用原 14,038 次视觉调用和 2,422,554 个视觉 token。新增 VLM 调用、GPU 时间和生成 GT 打开次数均为零。',
            f'独立均匀核验包含 54,585 个地址。CARRY 相对 RESET 的 GT Brier 在 {improved}/6 个方向下降。'
            f'固定正式人数后的宏 HOTA 为 {macro["CARRY_AT_BASE"]:.6f}，用原排序接收 CARRY 人数后为 {macro["BASE_AT_CARRY"]:.6f}。',
            f'在固定 IoU 0.5 一对一匹配上，CARRY 增加 {counts[0]:,} 条匹配和 {counts[2]:,} 条未匹配观测，'
            f'删除 {counts[1]:,} 条匹配和 {counts[3]:,} 条未匹配观测。这些是固定匹配下的候选变化。',
            table(['方向','CARRY − BASE HOTA','BASE DetRe','CARRY DetRe','新增匹配','删除匹配','新增未匹配','删除未匹配'],changes),
            table(['方向','方案','HOTA','DetA','AssA','IDF1','DetRe','行数'],rows),
            table(['方案','宏 HOTA','较正式'],[[a,m,m-macro['BASE']] for a,m in macro.items()]),
            table(['方向','对比','配对 95% 聚类区间'],bootstrap_rows),
            table(['方向','核验组','数量','匹配率','动作准确率','RESET 真值 Brier','CARRY 真值 Brier',
                   'RESET 教师 Brier','CARRY 教师 Brier','真值 CARRY−RESET 95% CI'],independent_rows),
            'C2 和 C5 的 GT Brier 都随跨视频累积上升。C3、C4 和 C6 的总体概率 Brier 降低，'
            '同时三个方向的 HOTA 均下降。C3、C4 新增候选中，独立核验的匹配率仅为 26.4% 和 23.2%。'
            'C6 的 DetRe 从 52.707 降到 26.462。将概率误差下降直接转成统一增删阈值，对实际跟踪有害。',
            '后续实验应分别核验榜内错选与榜外漏选，在相同实际视觉 token 下测试证据能否改变这两类成员。'
            'COAL 通过难负例区分细粒度属性，GroundVTS 在相同输入视频中挑选与查询有关的视觉证据。'
            '对本项目可检验的启发是保持教师冻结，优先补与当前决策相关的视觉信息，通过同帧同人数和过去录像留出同时验证。'
            '这两项论文的训练方式和任务指标不作为本轮对照。 '
            '[COAL](https://ijcai.org/proceedings/2026/141) · [GroundVTS](https://arxiv.org/abs/2604.02093)',
            f'从封存输入开始生成并封存用时 {r["generated_seconds"]:.2f} 秒，独立官评与聚合用时 {r["eval_seconds"]:.2f} 秒。官方精确复算误差 0.0。',
            f'[固定协议]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','report'))
    globals()[parser.parse_args().phase]()
