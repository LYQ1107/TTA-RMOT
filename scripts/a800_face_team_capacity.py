"""Separate available identity corrections from count and paid-decision constraints."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_generic_reassign import OUT as SOURCE, cohort, subset_metadata
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_team_side_diagnostic import OUT as TEAM, atomic_json, file_sha, read

NAME='face_team_capacity_20261202'


def unit(c):
    d,v=c['pair'],c['evaluated_video']
    p=SOURCE/'KEEP'/d/v
    source=read(p/'sealed.json')
    assert not source['gt'] and read(SOURCE/'before_GT.json')['units'][str(p)]==file_sha(p/'sealed.json')
    q=TEAM/v/'sealed.json'
    assert read(TEAM/'before_GT.json')['outputs'][str(q)]==file_sha(q)
    ids={int(i) for i,record in read(q)['queries'].items() if record[1]=='team'}
    count=Counter()
    if not ids:
        return d,count
    md=subset_metadata('SportsMOT',v)
    obs=np.asarray(md['videos'][v]['observations'])
    known=defaultdict(set)
    clock=defaultdict(list)
    js=p/'actions.json'
    assert file_sha(js)==source['files']['actions.json']
    index={x['expression_id']:j for j,x in enumerate(md['episodes'])}
    for a in read(js):
        j=index[a['query_id']]
        if j in ids:
            clock[a['frame_id']].append((j,a['track_id']))
    z=mask_from_seal(p/'SCOPE',md)
    labels=truth(md,'SportsMOT',v)
    count['queries']=len(ids)
    for f in np.unique(obs[:,0]):
        for j,tr in clock[f]:
            known[j].add(tr)
        ix=np.flatnonzero(obs[:,0]==f)
        for j in ids:
            fixed=np.array([int(obs[i,1]) in known[j] for i in ix])
            b=z[j,ix]
            y=labels[j,ix]
            paid_good=int(np.count_nonzero(b & y & fixed))
            seen_neg=int(np.count_nonzero(fixed & ~b & y))
            free=y[~fixed]
            capacity=int(min(free.sum(),b[~fixed].sum()))
            original=int(np.count_nonzero(y & b))
            best=paid_good+capacity
            total=int(y.sum())
            assert original<=best<=total and total-best>=seen_neg
            count.update(observations=len(ix),target=total,selected=int(b.sum()),correct=original,
                         fixed_count_best=best,paid_missed=seen_neg,missing_count=total-best-seen_neg,
                         empty_despite_true=int(b.sum()==0 and total>0),frame_queries=1)
    return d,count


def main():
    rules=[c for c in cohort('full') if c['pair'] in ('C3','C4')]
    assert len(rules)==90
    with ProcessPoolExecutor(8) as pool:
        stats=list(pool.map(unit,rules))
    grouped=defaultdict(Counter)
    for d,x in stats:
        grouped[d].update(x)
    fields=('queries','observations','target','selected','correct','fixed_count_best','paid_missed','missing_count','empty_despite_true','frame_queries')
    rows=[]
    for d,n in sorted(grouped.items()):
        recoverable=n['fixed_count_best']-n['correct']
        assert n['target']-n['correct']==recoverable+n['paid_missed']+n['missing_count']
        rows.append([d,*[n[k] for k in fields],recoverable])
    atomic_json(PUBLIC/(NAME+'.json'),dict(summary=grouped,source=file_sha(SOURCE/'before_GT.json'),
                                          team=file_sha(TEAM/'before_GT.json'),labels='offline fixed candidate matches'))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 球队名单中只修排序还剩多少空间',
        '仅在已封存真实输出与几何数据之后，读入固定候选的一对一 GT 匹配。冻结每一帧每一表达的人数与所有已付费身份决定。'
        '将遗漏的候选真匹配分成可通过交换修复、受原人数限制、和已有否决三类，三项之和逐方向精确等于遗漏真匹配。',
        table(['方向','球队表达','候选行','有真匹配','原已选','原真匹配','同人数理想真匹配','已付款位置的遗漏',
               '剩余人数限制','有真匹配而名单全空(帧–文本)','帧–文本合计','排序最多挽回'],rows),
        '这是固定候选逐帧 IoU 匹配标签下的计数容量。不会把帧上每次可换的人直接当成 HOTA 上界，也不作为生成标签。',
        '[固定人数实测](face_team_countmatched_20261202.md)',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
