"""Count how many membership errors one two-answer swap could address at paid times."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_local_evidence import (
    FPS, OUT, PAIRS, PRIOR, atomic_json, file_sha, generation_guard, read, roster,
)
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import cohort, input_data
from scripts.a800_face_measurement_tables import PUBLIC, table

PATH = OUT/'clock_capacity'


def prepare(case):
    guard = generation_guard()
    d,v = case['pair'],case['evaluated_video']
    model,target = PAIRS[d]
    _,obs_old,_,old,_ = input_data(case)
    md,folder,mask,obs,frames,_ = roster(d,v)
    np.testing.assert_array_equal(obs,obs_old)
    site = Counter(t for events in old.values() for t,_ in events)
    assert sum(site.values())==read(folder.parent/'sealed.json')['paid']
    source = margin_bank(target,model)
    starts = np.array([r['start'] for r in metadata(target)['episodes'] if r['video_id']==v])
    assert len(starts) == len(md['episodes'])
    rows = []
    base_path = folder/'predictions_seal.json'
    for frame,total in sorted(site.items()):
        if total<2:
            continue
        ix = frames[frame]
        if len(ix)<2:
            continue
        # First sort by track ID so stable argmin and argmax use the shared tie rule.
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        choose = mask[:,ix]
        correct_shape = choose.any(1)&(~choose).any(1)
        q = np.flatnonzero(correct_shape)
        a = source[starts[q,None]+ix]
        low = np.argmin(np.where(choose[q],a,np.inf),axis=1)
        high = np.argmax(np.where(~choose[q],a,-np.inf),axis=1)
        rows.extend(zip([frame]*len(q),q,ix[low],ix[high],strict=True))
    prepared = PATH/d/v
    prepared.mkdir(parents=True,exist_ok=True)
    pos = prepared/'pairs.npy'
    np.save(pos,np.asarray(rows,dtype=np.int64).reshape(-1,4),allow_pickle=False)
    assert not guard
    s = prepared/'sealed.json'
    atomic_json(s,dict(pairs=file_sha(pos),prior=file_sha(base_path),gt=len(guard),clock=site))
    return str(prepared),file_sha(s)


def seal():
    root=PRIOR/'before_GT.json'
    with ProcessPoolExecutor(8) as pool:
        files=dict(pool.map(prepare,cohort('full')))
    assert len(files)==148
    atomic_json(PATH/'before_GT.json',dict(gt=0,units=files,prior=file_sha(root),
                scope='At the original paid frames; two slots per swap; all queries are eligible. '
                      'This ignores audit spends and overlap of half-second episodes, optimistically.'))


def score(z):
    from scripts.a800_face_proxy_risk import truth

    place,sha=z
    p = Path(place)
    r = read(p/'sealed.json')
    assert sha==file_sha(p/'sealed.json') and r['gt']==0
    d,v = p.parent.name,p.name
    target=PAIRS[d][1]
    md,fold,mask,obs,frames,_ = roster(d,v)
    assert r['prior']==file_sha(fold/'predictions_seal.json')
    y = truth(md,target,v)
    assert r['pairs']==file_sha(p/'pairs.npy')
    a=np.load(p/'pairs.npy')
    m=Counter(questions=sum(r['clock'].values()),paid_frames=len(r['clock']))
    for fr,n in r['clock'].items():
        t=int(fr)
        clock=n//2
        m['two_slots']+=clock
        if not clock:
            continue
        ix=frames[t]
        z=a[a[:,0]==t]
        q,x,b=z[:,1:].T
        assert (mask[q,x]&~mask[q,b]).all()
        hits=y[q,b].astype(np.int64)-y[q,x]
        candidates=np.flatnonzero(hits>0)
        m['boundary_choices']+=len(q)
        m['any_possible_improvements']+=int(((y[:,ix]&~mask[:,ix]).any(1)&
                                             (~y[:,ix]&mask[:,ix]).any(1)).sum())
        m['best_local_current']+=min(clock,len(candidates))
        m['best_any_current']+=min(clock,int(((y[:,ix]&~mask[:,ix]).any(1)&
                                              (~y[:,ix]&mask[:,ix]).any(1)).sum()))
        if not len(q):
            continue

        # At this anchor each adjacent pair is fixed. Score actual subsequent frames
        # until either track drops, the pair crosses the parent boundary, or TTL ends.
        aid,bid=obs[x,1],obs[b,1]
        advance=np.ones(len(q),bool)
        gains=hits.copy()
        for f in range(t+1,t+int(.5*FPS[target])+1):
            if f not in frames:
                break
            ix = frames[f]
            idx = dict(zip(obs[ix,1],ix,strict=True))
            prev=np.flatnonzero(advance)
            new_a=np.array([idx.get(aid[k],-1) for k in prev])
            new_b=np.array([idx.get(bid[k],-1) for k in prev])
            good=(new_a>=0)&(new_b>=0)
            good&=mask[q[prev],new_a]&~mask[q[prev],new_b]
            advance[prev[~good]]=False
            prev=prev[good]
            if not len(prev):
                break
            na,nb=new_a[good],new_b[good]
            gains[prev]+=y[q[prev],nb].astype(np.int64)-y[q[prev],na]
        positive=gains[gains>0]
        m['optimistic_hold_net']+=int(np.sort(positive)[-clock:].sum())
        m['useful_hold_slots']+=min(clock,len(positive))
    return d,v,dict(m)


def report():
    master = PATH/'before_GT.json'
    sealed = read(master)
    assert sealed['gt']==0 and sealed['prior']==file_sha(PRIOR/'before_GT.json')
    with ProcessPoolExecutor(8) as pool:
        result=list(pool.map(score,sealed['units'].items()))
    by_video={d+'/'+v:c for d,v,c in result}
    totals={d:sum((Counter(c) for p,_,c in result if p==d),Counter()) for d in PAIRS}
    columns=('questions','paid_frames','two_slots','boundary_choices','best_local_current',
             'best_any_current','useful_hold_slots','optimistic_hold_net')
    labels=['方向','原问题数','付费帧','双问名额','相邻边界有竞争名单','相邻当帧可纠正','任意换位当帧可纠正',
            '半秒有益名额','半秒净恢复加和']
    name='face_local_clock_capacity_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(sealed=file_sha(master),totals=totals,by_video=by_video))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join((
        '# 原付费时钟下两次核验的成员恢复容量',
        '【GT 仅诊断】固定 148 单元的 HOLD 人数、全部 3,506 条表达与原付费帧。'
        '同一帧每两个原有询问名额可换一次，可跨表达分配但不改变时钟。'
        '为了给该设计最宽松的空间，本表忽略额外审计费。颜色和遮挡答复均未用于制定上界。',
        table(labels,[[d,*[int(c.get(k,0)) for k in columns]] for d,c in totals.items()]),
        '当帧每份名单至多交换一次。相邻指固定源 margin 最弱的原在册项和最强未入选项，'
        '任意换位则允许使用同帧任何一对。半秒列直接累加各付费帧的最佳正增益，'
        '未去除多个传播段重叠的重复修正，也未计算 HOTA。这是可修正行数的宽松诊断。'
        '各方向仍需真实 GT-free 选址及等费核验才能取得跟踪收益。',
        '[数据和逐视频明细](face_local_clock_capacity_20261201.json) · [真实遮挡对照](face_local_evidence_20261201.md)',
    ))+'\n')
    print({d:[int(c.get(k,0)) for k in columns] for d,c in totals.items()},flush=True)


if __name__=='__main__':
    if sys.argv[1]=='seal':
        seal()
    elif sys.argv[1]=='report':
        report()
