"""Register causal counterfactual entrant and incumbent addresses at fixed cost."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_action_fixation as prior
from scripts.a800_face_measurement_tables import table

NAME='face_action_exchange_20261203'
OUT=prior.OUT.with_name(NAME)
gaze,read,write,sha=prior.gaze,prior.read,prior.write,prior.sha


def schedule(obs, base, proposed, margins, paid, fps, limit):
    frames=gaze.by_frame(obs)
    ids,cols=np.unique(obs[:,1],return_inverse=True)
    selected_at=np.zeros((len(base),len(ids)),dtype=np.int32)
    offered_at=np.zeros_like(selected_at)
    last=np.full(len(ids),-2,dtype=np.int32)
    seen=set()
    old={(f,q,tr) for f,q,tr,*_ in paid}
    earliest={}
    for f,q,tr,*_ in paid:
        earliest.setdefault((q,tr),f)
    output=[]
    ready=0
    stable=int(np.ceil(fps/4))
    for f,ix in frames.items():
        tr=obs[ix,1]
        ix_cols=cols[ix]
        consecutive=last[ix_cols]==f-1
        selected, offered=base[:,ix],proposed[:,ix] & ~base[:,ix]
        selected_at[:,ix_cols]=np.where(selected,1+selected_at[:,ix_cols]*consecutive,0)
        offered_at[:,ix_cols]=np.where(offered,1+offered_at[:,ix_cols]*consecutive,0)
        last[ix_cols]=f
        if f<ready:
            continue
        proposals,incumbents=offered_at[:,ix_cols],selected_at[:,ix_cols]
        candidates=np.flatnonzero((proposals.max(1)>=stable) & (incumbents.max(1)>=stable))
        possible=[]
        for q in candidates:
            q=int(q)
            def allowed(j):
                t=int(tr[j])
                return (q,t) not in seen and (f,q,t) not in old
            add=[i for i in np.flatnonzero(proposals[q]>=stable) if allowed(i)]
            keep=[i for i in np.flatnonzero(incumbents[q]>=stable) if allowed(i)]
            if add and keep:
                a=min(add,key=lambda i:(-proposals[q,i],tr[i]))
                b=min(keep,key=lambda i:(margins[q,ix[i]],tr[i]))
                possible.append((-int(proposals[q,a]),q,int(tr[a]),int(tr[b])))
        if not possible:
            continue
        age,q,a,b=min(possible)
        assert a!=b
        output.append(dict(frame=f,q=q,add=a,base=b,age=-age,
                           old_queried=[earliest.get((q,t),f)<f for t in (a,b)]))
        seen.update(((q,a),(q,b)))
        ready=f+fps
        if len(output)==limit:
            break
    return output


def unit(job):
    c=job['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    model,_,_,obs,base,proposed,_=prior.inputs(job['path'],job['pin'],c)
    _,_,_,_,_,_,_,raw=prior.parent.archive.bank(model['prior'])
    f=prior.parent.archive.OUT/'plan'/d/(v+'.json')
    assert sha(f)==model['inputs']
    old=read(f)['paid']
    n=int(np.ceil(.04*len(old)))
    assert n>0
    fps=prior.FPS[t]
    records=schedule(obs,base,proposed,raw,old,fps,n)
    keep=obs[:,0]<=job['cut']
    prefix=schedule(obs[keep],base[:,keep],proposed[:,keep],raw[:,keep],
                    [r for r in old if r[0]<=job['cut']],fps,n)
    assert prefix==[r for r in records if r['frame']<=job['cut']]
    path=OUT/d/(v+'.json')
    write(path,dict(direction=d,video=v,addresses=records,source=job['pin'],
                    calls=len(old),budget=n,half_frame=job['cut'],GT_open_attempts=0))
    return str(path),sha(path)


def main():
    guard=gaze.generation_guard()
    source=prior.OUT/'plan.json'
    plan=read(source)
    assert not plan['GT_open_attempts'] and len(plan['rows'])==148
    assert all(sha(Path(f))==pin for f,pin in plan['parents'].items())
    with ProcessPoolExecutor(12) as pool:
        receipts=dict(pool.map(unit,plan['rows']))
    assert not guard
    counts={d:Counter() for d in gaze.PAIRS}
    for f,pin in receipts.items():
        r=read(Path(f)); n=len(r['addresses'])
        counts[r['direction']].update(pairs=n, units=bool(n), original=r['calls'], budget=r['budget'],
              original_pair_add=sum(a['old_queried'][0] for a in r['addresses']),
              original_pair_base=sum(a['old_queried'][1] for a in r['addresses']))
    n=sum(g['pairs'] for g in counts.values())
    u=sum(g['units'] for g in counts.values())
    gates=dict(pairs=n>=500,units=u>=74,directions=sum(g['pairs']>=20 for g in counts.values())>=4)
    seal=OUT/'before_GT.json'
    write(seal,dict(receipts=receipts,source=sha(source),GT_open_attempts=0))
    document=dict(counts=counts,n_pairs=n,covered_units=u,gates=gates,
                  advance=all(gates.values()),GT_open_attempts=0,seal=sha(seal))
    write(prior.PUBLIC/(NAME+'.json'),document)
    text=[
        '# 同句拟新增与已选轨迹的覆盖盘点',
        f'全 148 个评测单元，3,506 条表达。发现 {n} 个可实时配对地址，覆盖 {u} 个方向–视频。'
        '按每次两前向预算计算；此轮只生成并封存地址。',
        table(['方向','配对','覆盖单元','原调用','配对上限','新增轨迹此前已问','原选轨迹此前已问'],
              [[d,*[r[x] for x in ('pairs','units','original','budget','original_pair_add','original_pair_base')]]
               for d,r in counts.items()]),
        table(['预登记覆盖门槛','通过'],list(gates.items())),
        '0 新教师调用、0 GPU 小时和 0 GT 打开。148 单元均通过前缀核对。'
        '配对费用和真实准确度需独立验证。现有正式 HOTA 保留。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)',
    ]
    (prior.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print('SAME-QUERY ENTRANT/INCUMBENT',n,u,gates,flush=True)


def label_pairs(job):
    from scripts.a800_face_proxy_risk import truth

    key,pin=job
    path=Path(key)
    assert sha(path)==pin
    item=read(path)
    d,v=item['direction'],item['video']
    target=gaze.PAIRS[d][1]
    if not item['addresses']:
        return d,Counter()
    md=gaze.subset_metadata(target,v)
    labels=truth(md,target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    lookup={tuple(x):n for n,x in enumerate(obs)}
    counts=Counter()
    for row in item['addresses']:
        q,f,a,b=(row[k] for k in ('q','frame','add','base'))
        add=bool(labels[q,lookup[f,a]])
        base=bool(labels[q,lookup[f,b]])
        counts[('neither','current_only','candidate_only','both')[2*add+base]]+=1
        if add and not base:
            # Perfect fixed-count swap: count only contiguous opportunities
            # for both tracks after the presealed frame, limited to one second.
            counts['currently_recoverable_swaps']+=1
            for frame in range(f+1,f+prior.FPS[target]+1):
                i,j=lookup.get((frame,a)),lookup.get((frame,b))
                if i is None or j is None or not labels[q,i] or labels[q,j]:
                    break
                counts['later_correct_swaps']+=1
    return d,counts


def offline():
    path=OUT/'before_GT.json'
    sealed=read(path)
    assert not sealed['GT_open_attempts'] and sealed['source']==sha(prior.OUT/'plan.json')
    assert len(sealed['receipts'])==148
    counts={d:Counter() for d in gaze.PAIRS}
    with ProcessPoolExecutor(10) as pool:
        for d,row in pool.map(label_pairs,sealed['receipts'].items()):
            counts[d].update(row)
    prior_report=prior.PUBLIC/(NAME+'.json')
    summary=read(prior_report)
    assert sha(path)==summary['seal']
    keys=('neither','current_only','candidate_only','both','later_correct_swaps')
    for d,row in counts.items():
        assert sum(row[k] for k in keys[:4])==summary['counts'][d]['pairs']
    summary['offline_match_counts']=counts
    write(prior_report,summary)
    doc=prior.PUBLIC/(NAME+'.md')
    body=doc.read_text(encoding='utf-8')
    appendix='## 封存后的两候选真值诊断'
    body=body.split(appendix)[0].rstrip()
    doc.write_text(body+'\n\n'+appendix+'\n\n'+
        table(['方向','皆不匹配','仅原选匹配','仅拟新增匹配','两者匹配','随后一秒仍连续正确的换位帧'],
              [[d,*[row[k] for k in keys]] for d,row in counts.items()])+
        '\n\n仅拟新增匹配意味着保持原人数的换位可能恢复一个固定候选真匹配。'
        '随后帧只按两轨迹连续可见和逐帧仍正确统计，未约束后续原名单；仅用于衡量诊断范围。'
        '这里使用封存后的官方候选匹配，未写预测，也未用于结构门槛。\n',encoding='utf-8')
    print('POST-SEAL pair matching cases', {d:dict(r) for d,r in counts.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('main','offline'),nargs='?',default='main')
    globals()[parser.parse_args().phase]()
