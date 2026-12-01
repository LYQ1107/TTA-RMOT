"""Locate posthoc row gains and losses in sealed causal reservation predictions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_reserve_live import OUT as BUY
from scripts.a800_face_reserve_tracking import SLOT_OUT as OUT
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

NAME='face_reserve_row_attribution_20261202'
EFFECTS=(('FIXED','DROP'),('DROP','KEEP'))
REGIONS=('at_question','same_pair_later','other_pairs')


def region_masks(obs,queries,changes):
    where={tuple(x):i for i,x in enumerate(obs)}
    exact=np.zeros((len(queries),len(obs)),bool)
    later=np.zeros_like(exact)
    column=defaultdict(list)
    for i,(f,k) in enumerate(obs):
        column[k].append(i)
    for e in changes:
        q,k,f=e['query_id'],e['track_id'],e['frame_id']
        j=queries[q]
        exact[j,where[f,k]]=True
        ix=np.asarray(column[k])
        later[j,ix[obs[ix,0]>f]]=True
    later &= ~exact
    return exact,later,~(exact|later)


def one(item):
    from scripts.a800_face_proxy_risk import truth

    (d,v),runs=item
    params=BUY/'plan'/d/(v+'.json')
    plan=read(params)
    if not plan['appointments']:
        assert len({a['folder'] for a in runs.values()})==1
        return d,v,{}
    old=Path(plan['source'])
    assert file_sha(old)==plan['source_sha']
    acts=read(old)
    x=plan['target']
    md=subset_metadata(x,v)
    obs=np.asarray(md['videos'][v]['observations'],int)
    gt=truth(md,x,v)
    queries={row['expression_id']:i for i,row in enumerate(md['episodes'])}
    masks={tag:mask_from_seal(Path(record['folder']),md) for tag,record in runs.items()}
    changes={'FIXED':[a['review'] for a in plan['appointments']],
             'DROP':[acts[a['donor']] for a in plan['appointments']]}
    start=min(r['last_frame'] for r in plan['appointments'])
    summary={}
    for a,b in EFFECTS:
        y,n=masks[a],masks[b]
        added,removed=y&~n,n&~y
        assert not ((added|removed)[:,obs[:,0]<start]).any()
        pieces=region_masks(obs,queries,changes[a])
        results={}
        for key,subset in zip(REGIONS,pieces,strict=True):
            bn,nn=added&subset,removed&subset
            results[key]=dict(new_true=int((bn&gt).sum()),new_false=int((bn&~gt).sum()),
                               lost_true=int((nn&gt).sum()),lost_false=int((nn&~gt).sum()))
        assert sum(z['new_true']+z['new_false']+z['lost_true']+z['lost_false'] for z in results.values())==int((added|removed).sum())
        summary[a+'-'+b]=results
    return d,v,summary


def main():
    src=OUT/'tracking_before_GT.json'
    receipt=read(src)
    evaluator=OUT/'trackeval.json'
    assert read(evaluator)['seal']==file_sha(OUT/'trackeval_inputs.json')
    assert receipt['schedule_scope']=='slot_only' and receipt['episodes']==10518
    jobs=defaultdict(dict)
    for item in receipt['tasks']:
        jobs[item['pair'],item['video']][item['method']]=item
    assert len(jobs)==148
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(one,jobs.items()))
    effects=defaultdict(Counter)
    for d,v,records in units:
        for arm,value in records.items():
            for label,count in value.items():
                effects[d,arm,label].update(count)
                effects['all',arm,label].update(count)
    fields=('new_true','new_false','lost_true','lost_false')
    rows=[]
    for (d,arm,region),c in sorted(effects.items()):
        rows.append([d,arm,region,*[c[key] for key in fields],
                     c['new_true']-c['lost_true'],c['new_false']-c['lost_false']])
    atomic_json(PUBLIC/(NAME+'.json'),dict(masks=file_sha(src),official=file_sha(evaluator),per_video=units,rows=rows))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 复核与被借槽造成的候选行变化',
        '官方结果公布后做事后归因。比较三个已封存掩码与已经独立匹配的候选标签。'
        '在有预约的单元，任何差异在第一次借槽之前都为零。标签在候选层面对齐，数量不同会改变 TrackEval 匹配及关联统计。',
        'FIXED 相对 DROP 隔离加入复核的影响。当前复核单元、同表达同轨后续、其余单元是互斥分组。'
        'DROP 相对 KEEP 的分组跟随被屏蔽的原题。没有预测行在 GT 之后改变。',
        table(['方向','比较','范围','加入真行','加入假行','失去真行','移除假行','真行净变化','假行净变化'],rows),
        '同表达同轨后续含可能还有普通回答的时刻；其余单元中的差异记录传播影响，不能假定来自独立新证据。',
        '[正式比较](face_reserve_slot_causal_20261202.md) · [机器表](face_reserve_row_attribution_20261202.json)',
    ])+'\n')
    print([r for r in rows if r[0]=='all'],flush=True)


if __name__=='__main__':
    main()
