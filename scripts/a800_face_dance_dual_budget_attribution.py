"""Attribute the sealed F15 frontier gap to acquisition and post-answer decisions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_dual_pareto as curve
from scripts.a800_face_dance_scene_switch_report import label_presence
from scripts.a800_face_measurement_tables import table

NAME = curve.NAME+'_ATTRIBUTION'
ARMS = (('F15','RSI_ANY'), ('F25','TEXT'))
STATUS = ('同轨未问该句','已问无肯定','肯定后又否定','最近答复肯定')
read, sha, write, gaze = curve.read,curve.sha,curve.write,curve.gaze


def state_tape(obs, qids, actions):
    result = np.zeros((len(qids),len(obs)),dtype=np.uint8)
    clock = np.zeros(len(obs),dtype=int)
    frames = defaultdict(list)
    for a in actions:
        t = a['frame_id']
        frames[t].append((qids[a['query_id']],a['track_id'],a['probability']))
    state, first, prior = {},{},{}
    for t, ix in gaze.by_frame(obs).items():
        for row in ix:
            tr = int(obs[row,1])
            if prior.get(tr) != t-1:
                state[tr] = np.zeros(len(qids),dtype=np.uint8)
                first[tr] = t
            prior[tr] = t
        for q,tr,p in frames[t]:
            assert prior[tr]==t
            older = state[tr][q]
            state[tr][q] = 3 if p>.5 else (2 if older>=2 else 1)
        for row in ix:
            tr = int(obs[row,1])
            result[:,row] = state[tr]
            clock[row] = t-first[tr]
    return result,clock


def contract():
    obs=np.array([[1,5],[1,6],[2,5],[3,5],[3,6],[4,5]])
    qids={'x':0,'y':1}
    events=[dict(frame_id=1,track_id=5,query_id='x',probability=.9),
            dict(frame_id=2,track_id=5,query_id='x',probability=.3),
            dict(frame_id=1,track_id=6,query_id='x',probability=.2),
            dict(frame_id=3,track_id=5,query_id='y',probability=.2)]
    a,t=state_tape(obs,qids,events)
    np.testing.assert_array_equal(a,[[3,1,2,2,0,2],[0,0,0,1,0,1]])
    np.testing.assert_array_equal(t,[0,0,1,2,0,3])


def unit(job):
    direction,video,paths=job
    meta=gaze.subset_metadata('Dance',video)
    obs=np.asarray(meta['videos'][video]['observations'])
    ids={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    truth_paths={}
    for (budget,arm),(target,receipt) in zip(ARMS,paths,strict=True):
        root=Path(target['folder']).parent
        if arm=='RSI_ANY':
            p=root.parent/'dual_actions.json'
        else:
            p=root/'actions.json'
        assert sha(p)==receipt['files'][p.name]
        truth_paths[budget]=(gaze.mask_from_seal(Path(target['folder']),meta),read(p))
    low, reference=(truth_paths[k] for k in ('F15','F25'))
    present,_,truth=label_presence(meta,video)
    assert truth.shape==low[0].shape==reference[0].shape
    state, age=state_tape(obs,ids,low[1])
    yes,_=state_tape(obs,ids,reference[1])
    added, lost=low[0]&~reference[0],reference[0]&~low[0]
    lost_tp,lost_fp=lost&truth,lost&~truth
    changes={}
    for k,n in enumerate(STATUS):
        m=state==k
        changes[n]=[int((lost_tp&m).sum()),int((lost_fp&m).sum()),
                    int((lost_tp&m&(yes==3)).sum()),int((lost_tp&m&(age<20)).sum())]
    counters=dict(lost_TP=int(lost_tp.sum()),added_TP=int((added&truth).sum()),
                  removed_FP=int(lost_fp.sum()),added_FP=int((added&~truth).sum()),
                  lost_empty_FP=int(lost[~present].sum()),added_empty_FP=int(added[~present].sum()),
                  F15_addresses=len({(x['query_id'],x['track_id']) for x in low[1]}),
                  F25_addresses=len({(x['query_id'],x['track_id']) for x in reference[1]}))
    assert sum(x[0] for x in changes.values())==counters['lost_TP']
    return direction,video,dict(changes=changes,counts=counters)


def main():
    contract()
    new=curve.OUT/'before_GT.json'
    old=curve.dual.OUT/'before_GT.json'
    records={}
    for s in (new,old):
        receipt=s.with_name('official_receipts.json')
        z=read(receipt)
        assert z['source']==sha(s) and all(sha(Path(p))==h for p,h in z['receipts'].items())
        records.update(curve.collect(s))
    videos=sorted({(d,v) for _,d,v,_ in records})
    assert len(videos)==50
    args=[(d,v,[records[t,d,v,a] for t,a in ARMS]) for d,v in videos]
    by=defaultdict(dict)
    with ProcessPoolExecutor(10) as pool:
        for d,v,z in pool.map(unit,args):
            by[d][v]=z
    grouped={}
    for d,items in by.items():
        totals=Counter()
        for data in items.values():
            totals.update(data['counts'])
        statuses={k:np.sum([r['changes'][k] for r in items.values()],axis=0).tolist() for k in STATUS}
        grouped[d]=dict(counts=dict(totals),status=statuses)
    public=curve.dual.parts.PUBLIC
    write(public/(NAME+'.json'),dict(by_video=by,grouped=grouped,source={str(s):sha(s) for s in (old,new)},
                                    new_GPU_calls=0,new_predictions=0,diagnostic_GT=True))
    rows=[[d,n,*counts] for d,x in grouped.items() for n,counts in x['status'].items()]
    summaries=[[d,*x['counts'].values()] for d,x in grouped.items()]
    (public/(NAME+'.md')).write_text('\n\n'.join([
        '# Dance F15 相对 F25 的名单缺口',
        '事后 GT 诊断。仅比较已封存的 F15 双读出与 F25 TEXT 的成员差异。真匹配用固定候选 IoU 口径。'
        '问答状态在同物理轨迹的连续出现区间内更新，包含当前已答结果。轨迹断开后重新计数。',
        table(['方向','状态','少选真匹配','少选未匹配','其中 F25 最近肯定','少选中轨迹首秒'],rows),
        table(['方向','少选真匹配','增选真匹配','少选未匹配','增选未匹配','少选空句误报','增选空句误报',
               'F15 独立问址','F25 独立问址'],summaries),
        '该分解只定位成员缺口。它不推断调整问址之后的 HOTA，也不修改原预算判据。'
    ])+'\n')
    print(grouped,flush=True)


if __name__=='__main__':
    main()
