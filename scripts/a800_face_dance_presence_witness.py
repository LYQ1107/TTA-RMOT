"""Check the information that is actually available for a causal Dance presence gate."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from scripts.a800_face_generic_reassign import EDGE, PAIRS
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import margin_bank
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_dance_presence_witness_20261202'
OUT = PRIOR.parent/NAME
CLOCKS = (20,60,100,None)
SCORES = ('SOURCE_MAX','TRACK_RELATIVE','TEACHER_TRACK')


def witnesses(scores, frames, track, old, start, cutoff, ids):
    ok = np.ones(len(frames),bool) if cutoff is None else frames < start+cutoff
    x = scores[:,ok].astype(np.float64)
    family = []
    for q in range(len(x)):
        other = np.delete(x,q,axis=0)
        family.append(x[q]-logsumexp(other,axis=0)+np.log(len(other)))
    _,group,amount = np.unique(track[ok],return_inverse=True,return_counts=True)
    relative = np.stack([np.bincount(group,weights=v)/amount for v in family])
    answered = defaultdict(dict)
    for a in old:
        if cutoff is None or a['frame_id'] < start+cutoff:
            answered[a['query_id']][a['track_id']] = a['probability']
    # Missing teacher slots have equal rank below every physically observed result.
    evidence = np.array([max(answered[q].values(),default=-1.) for q in ids])
    return np.stack((x.max(1),relative.max(1),evidence)), np.array([len(answered[q]) for q in ids])


def seal(c):
    guard = generation_guard()
    d,v=c['pair'],c['evaluated_video']
    md=subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    ids=[e['expression_id'] for e in md['episodes']]
    path=EDGE/'RSI'/d/v/'actions.json'
    pin=read(path.with_name('sealed.json'))
    assert file_sha(path)==pin['files']['actions.json'] and not pin['GT_open_attempts']
    actions=read(path)
    assert all(max(x['causal_frames'])<=x['frame_id'] for x in actions)
    native=margin_bank('Dance',PAIRS[d][0])
    margin=np.stack([native[e['start']:e['stop']] for e in md['episodes']])
    start=int(obs[:,0].min())
    values=[]
    for n in CLOCKS:
        s,num=witnesses(margin,obs[:,0],obs[:,1],actions,start,n,ids)
        if n is not None:
            j=obs[:,0]<start+n
            short_short=[a for a in actions if a['frame_id']<start+n]
            a,b=witnesses(margin[:,j],obs[j,0],obs[j,1],short_short,start,None,ids)
            np.testing.assert_array_equal(s,a)
            np.testing.assert_array_equal(num,b)
        values.append(dict(horizon=n,scores=s.T.tolist(),observed_tracks=num.tolist()))
    assert not guard
    f=OUT/d/(v+'.json')
    atomic_json(f,dict(queries=ids,start=start,values=values,gt=0,parent=file_sha(path)))
    return str(f),file_sha(f)


def generate():
    work=[c for c in cohort('full') if c['pair'] in ('C1','C6')]
    assert len(work)==50
    with ProcessPoolExecutor(8) as pool:
        z=dict(pool.map(seal,work))
    atomic_json(OUT/'before_GT.json',dict(gt=0,inputs=z,calls=0))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import auroc, load_eval_gt
    from scripts.diag_pf_query_information import average_precision

    f=OUT/'before_GT.json'
    proof=read(f)
    assert not proof['gt']
    stats=defaultdict(list)
    first={}
    for raw,h in proof['inputs'].items():
        p=Path(raw)
        assert file_sha(p)==h
        a=read(p)
        assert a['gt']==0
        key=p.stem
        if key not in first:
            # Dance fixed MOT/GT are one-based. Internal visual frames are zero-based.
            first[key]=[min(load_eval_gt(gt_root('Dance'),key,q),default=np.inf)-1 for q in a['queries']]
        t=np.asarray(first[key])
        for x in a['values']:
            stats[p.parent.name,x['horizon']].append((key,np.isfinite(t),t<x['horizon']+a['start']
                if x['horizon'] is not None else np.isfinite(t),np.asarray(x['scores']),np.asarray(x['observed_tracks'])))
    rows=[]
    raw={}
    for (d,n),z in stats.items():
        y=np.concatenate([x[1] for x in z])
        born=np.concatenate([x[2] for x in z])
        hits=np.concatenate([x[4] for x in z])
        flat=np.vstack([x[3] for x in z])
        assert len(y)==425 and y.sum()==40
        row=[d,n if n is not None else '整段诊断',int(born.sum()),int((hits>0).sum()),int(((hits>0)&y).sum())]
        for i,name in enumerate(SCORES):
            pairs=[auroc(s[:,i],b) for _,b,_,s,_ in z if 0<b.sum()<len(b)]
            row.extend([float(np.mean(pairs)),float(average_precision(flat[:,i],y))])
        rows.append(row)
        raw[f'{d}_{n}'] = dict(rows=row,present_with_no_sighting=int((y & ~born).sum()))
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=rows,by_direction=raw,seal=file_sha(f)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# Dance 原预算至少看见了多少有目标的句子',
        '两个方向的 425 组视频–句子均用原封存的稀疏问答。在第一份候选后 20、60、100 帧之前，只看当时已有的候选和真实回答。'
        'SOURCE_MAX 是冻结源最高 margin，TRACK_RELATIVE 将同一候选的某句相对其它句的 log-mean-exp 先沿可见轨迹取平均、再选最高，'
        'TEACHER_TRACK 取每个已问身份最后回答中的最高值。无问答的句子将该证据记为最低共同名次。'
        '按原视频内宏平均 AUROC 与合并 AUPRC 衡量整句有没有目标，不据目标 GT 选阈值。整段一行仅用于时延上限比较。',
        table(['方向','截止帧差','40个正句中目标已出现','425句中已问','40正句中已问',
               '源 AUROC','源 AUPRC','轨迹相对 AUROC','轨迹相对 AUPRC','教师 AUROC','教师 AUPRC'],rows),
        '目标到达时刻与最终存在性由独立进程在封存后读取正式标签。全部前缀独立重算一致，生成 GT 打开为 0，新模型与教师调用为 0。',
        '[六向误差容量](face_current_capacity_20261202.md)',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
