"""Freeze a causal novel-query clock and independently count reachable errors."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.a800_face_local_review import BUY, SLOT_OUT, local_mask
from scripts.a800_face_local_review_buy import OUT as PRIOR
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_novel_disagreement_20261202'
OUT=PRIOR.parent/NAME
ARMS=('TARGETED','UNIFORM')


def pick(video,frame,native,prev,available,ids,seen,preferred,arm,slot):
    flags=np.where(native==0,0,(native>0).astype(np.int8)-prev)
    novel=np.ones_like(flags,dtype=bool)
    for q,tracks in seen.items():
        novel[q] &= ~np.isin(available,list(tracks))
    allowed=(flags==preferred)&novel
    if not allowed.any():
        allowed=(flags==-preferred)&novel
    q,j=np.nonzero(allowed)
    if not len(q):
        return None
    # sigmoid(abs(margin)) is monotone, so ranking by abs(margin) preserves the ranking.
    best=sorted(range(len(q)),key=lambda i:(ids[q[i]],int(available[j[i]])))
    if arm=='TARGETED':
        choice=min(best,key=lambda i:(-abs(native[q[i],j[i]]),ids[q[i]],int(available[j[i]])))
    else:
        rnd=int(sha256(f'0/{video}/{frame}/{slot}'.encode()).hexdigest()[:16],16)
        choice=best[rnd%len(best)]
    x,y=int(q[choice]),int(j[choice])
    return dict(query=ids[x],track=int(available[y]),frame=frame,direction=int(flags[x,y]),
                margin=float(native[x,y]),pool=len(best),q=x)


def schedule(video,obs,native,baseline,actions,appointments,ids,arm,cutoff=None):
    lookup={name:i for i,name in enumerate(ids)}
    rows=defaultdict(list)
    for i,(f,k) in enumerate(obs):
        if cutoff is None or f<=cutoff:
            rows[int(f)].append((int(k),i))
    seen=defaultdict(set)
    last={}
    actions_at=defaultdict(list)
    for a in actions:
        if cutoff is None or a['frame_id']<=cutoff:
            actions_at[a['frame_id']].append((lookup[a['query_id']],a['track_id']))
    reviews=defaultdict(list)
    for z in appointments:
        if cutoff is None or z['last_frame']<=cutoff:
            reviews[z['last_frame']].append(z['donor'])
    out=[]
    for f,group in sorted(rows.items()):
        for q,tr in actions_at[f]:
            seen[q].add(tr)
        slots=reviews[f]
        if slots:
            eligible=[(tr,index,last[tr][1]) for tr,index in group if tr in last and f-last[tr][0]<=2]
            if eligible:
                tracks,cols,recent=np.asarray(eligible).T
            for slot in sorted(slots):
                s=pick(video,f,native[:,cols],baseline[:,recent],tracks,ids,seen,1 if slot%2==0 else -1,
                       arm,slot) if eligible else None
                if s:
                    seen[s['q']].add(s['track'])
                    out.append(dict(s,slot=slot,reference=last[s['track']][0]))
        for tr,index in group:
            last[tr]=(f,index)
    return out


def contract():
    obs=np.array([[1,1],[1,2],[2,1],[2,2],[3,1],[3,2],[4,1],[4,2]])
    native=np.array([[1,2,1,1,3,2,5,5],[-1,-1,-2,-3,-2,-1,-2,-1]])
    old=np.array([[0,0,0,0,0,0,1,1],[1,1,1,1,1,1,0,0]],dtype=bool)
    plans=[dict(last_frame=3,donor=2),dict(last_frame=4,donor=4)]
    args=('v',obs,native,old,[],plans,['b','z'],'TARGETED')
    x=schedule(*args)
    assert [(r['frame'],r['query'],r['track']) for r in x]==[(3,'b',1),(4,'b',2)]
    assert schedule(*args,cutoff=3)==x[:1]
    print('novel-question contract: signed disagreement, no repeat, prefix identity',flush=True)


def inputs(path,h):
    leaf=Path(path)/'sealed.json'
    assert file_sha(leaf)==h
    receipt=read(leaf)
    assert not receipt['GT_open_attempts']
    d,v=leaf.parent.parts[-2:]
    control=next(r for r in receipt['tasks'] if r['method']=='DROP')
    p=BUY/'plan'/d/(v+'.json')
    config=read(p)
    assert config['pair']==d and config['video']==v and not config['GT_open_attempts']
    original=Path(config['source'])
    assert file_sha(original)==config['source_sha']
    t=config['target']
    md=subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'],int)
    baseline=mask_from_seal(Path(control['folder']),md)
    return d,v,t,config,read(original),obs,baseline,md


def make(parameter):
    guard=generation_guard()
    path,h=parameter
    d,v,t,config,old,obs,baseline,md=inputs(path,h)
    ids=[q['expression_id'] for q in md['episodes']]
    master=margin_bank(t,PAIRS[d][0])
    used=[q for q in metadata(t)['episodes'] if q['video_id']==v]
    assert [q['expression_id'] for q in used]==ids
    native=np.stack([master[q['start']:q['stop']] for q in used])
    appointment=config['appointments']
    result={}
    cut=(int(obs[:,0].max())+int(obs[:,0].min()))//2
    for arm in ARMS:
        args=(v,obs,native,baseline,old,appointment,ids,arm)
        z=schedule(*args)
        assert schedule(*args,cutoff=cut)==[r for r in z if r['frame']<=cut]
        assert all(r['reference']<r['frame'] for r in z)
        result[arm]=z
    assert not guard
    dst=OUT/'plans'/d/(v+'.json')
    atomic_json(dst,dict(parent=path,parent_sha=h,plan=result,cut=cut,GT_open_attempts=0))
    return str(dst),file_sha(dst)


def generate():
    contract()
    guard=generation_guard()
    p=PRIOR/'before_GT.json'
    r=read(p)
    assert not r['gt'] and r['episodes']==3506 and r['baseline']==file_sha(SLOT_OUT/'tracking_before_GT.json')
    with ProcessPoolExecutor(12) as pool:
        result=dict(pool.map(make,r['units'].items()))
    assert len(result)==148 and not guard
    atomic_json(OUT/'before_GT.json',dict(parent=file_sha(p),units=result,GT_open_attempts=0))
    print('sealed 148 novel schedules before error matching',flush=True)


def score(item):
    from scripts.a800_face_proxy_risk import truth

    p,h=item
    assert file_sha(Path(p))==h
    z=read(Path(p))
    assert not z['GT_open_attempts']
    d,v,t,c,old,obs,baseline,md=inputs(z['parent'],z['parent_sha'])
    plans=c['appointments']
    if not plans:
        return d,v,0,{}
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    gt=truth(md,t,v)
    slots=len(plans)
    output={}
    for arm,plan in {'REVIEW':[dict(a['review'],frame=a['last_frame'],query=a['review']['query_id'],
                                     track=a['review']['track_id'],slot=a['donor']) for a in plans],
                     **z['plan']}.items():
        taken={x['slot'] for x in plan}
        normal=[q for i,q in enumerate(old) if i not in taken]
        _,footprint=local_mask(baseline,None,obs,normal,[dict(x,p=.5) for x in plan],ids,c['lag'],True)
        output[arm]=dict(addresses=len(plan),fallback=slots-len(plan),rows=int(footprint.sum()),
                         missed=int((~baseline&gt&footprint).sum()),false=int((baseline&~gt&footprint).sum()))
    return d,v,slots,output


def evaluate():
    p=OUT/'before_GT.json'
    state=read(p)
    source=PRIOR/'before_GT.json'
    assert not state['GT_open_attempts'] and state['parent']==file_sha(source) and len(state['units'])==148
    with ProcessPoolExecutor(12) as pool:
        result=list(pool.map(score,state['units'].items()))
    sizes=Counter()
    totals=defaultdict(Counter)
    for d,v,n,g in result:
        sizes[d]+=n
        for m,stats in g.items():
            totals[d,m].update(stats)
            totals['all',m].update(stats)
    assert sum(sizes.values())==1171
    fields=('addresses','fallback','rows','missed','false')
    rows=[[d,m,*[p[k] for k in fields]] for (d,m),p in sorted(totals.items())]
    assert totals['all','REVIEW']['missed']==432 and totals['all','REVIEW']['false']==1658
    improved=sum(totals[d,'TARGETED']['missed']>totals[d,'REVIEW']['missed'] for d in sizes)
    directed=totals['all','TARGETED']['missed']
    random=totals['all','UNIFORM']['missed']
    passed=improved>=4 and directed>random
    atomic_json(PUBLIC/(NAME+'.json'),dict(source=file_sha(p),rows=rows,by_video=result,
                         positive_directions=improved,targeted_missed=directed,uniform_missed=random,passed=passed))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同费预约改问未见矛盾的候选可达性',
        '全部 148 个方向–视频的初始排程从已到前缀、冻结源 margin 和过去 DROP 决策产生。'
        '逐视频半程截断一致。当前教师答案和当前 DROP 输出均不参与该配额选择。'
        '全部 1,171 槽保持预算。无候选时保留原题。无新教师调用或追踪预测。',
        '离线真值仅在全部选址封存后用于计数。行可达性用于确定下一次询问的输入范围。',
        table(['方向','分配','有效槽','保留原题','有效域行','可触及漏选','可触及误选'],rows),
        f'定向新题在 {improved}/6 方向比旧复核能触及更多漏选；六向 {directed} 对均匀 {random}。'
        f'预登记真实采购晋级{"通过" if passed else "未通过"}。可达性未测量答复质量或 HOTA。',
        '[预登记和文献依据](face_novel_disagreement_protocol_20261202.md) · [机器表](face_novel_disagreement_20261202.json)',
    ])+'\n')
    print(rows, improved, passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
