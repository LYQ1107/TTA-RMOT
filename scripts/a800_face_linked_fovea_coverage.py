"""Audit independent follow-up of frozen questions and contextual selection errors."""
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_earlier_witness import EDGE
from scripts.a800_face_linked_fovea import ARMS, FPS, OUT
from scripts.a800_face_linked_fovea_report import scores
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_linked_fovea_coverage_20261202'
HORIZONS=(1.2,2.4,4.8,9.6)
THRESHOLDS=tuple(str(x) for x in HORIZONS)+('remainder',)
TYPES=('repeat','independent','continuous_independent')


def ends(observations):
    """Final observed frame of the same contiguous MOT segment."""
    by_track=defaultdict(list)
    for frame,track in observations:
        by_track[track].append(frame)
    available={}
    for track,frames in by_track.items():
        frames=sorted(frames)
        end=frames[-1]
        for i in range(len(frames)-1,-1,-1):
            t=frames[i]
            if i+1<len(frames) and frames[i+1]-t>2:
                end=t
            available[t,track]=end
    return available


def future(actions,addresses,available,target):
    individual=defaultdict(list)
    times=defaultdict(list)
    for a in actions:
        key=(a['query_id'],a['track_id'])
        individual[key].append((a['frame_id'],min(a['causal_frames'])))
        times[key].append(a['frame_id'])
    d=Counter(addresses=len(addresses))
    for time,q,track in addresses:
        key=(q,track)
        later=individual[key][bisect_right(times[key],time):]
        near=later[0][0] if later else None
        valid=next((frame for frame,start in later if start>time),None)
        continuous=valid if valid is not None and valid<=available[time,track] else None
        for k,frame in zip(TYPES,(near,valid,continuous),strict=True):
            if frame is None:
                continue
            d[k+'/remainder']+=1
            for limit in HORIZONS:
                if frame-time<=round(limit*FPS[target]):
                    d[k+'/'+str(limit)]+=1
    return dict(d)


def unit(params):
    guard=generation_guard()
    case,pins,registered=params
    d,v,t=(case[k] for k in ('pair','evaluated_video','target'))
    root=EDGE/'RSI'/d/v
    seal=root/'sealed.json'
    assert pins[str(root)]==file_sha(seal)
    manifest=read(seal)
    source=root/'actions.json'
    assert not manifest['GT_open_attempts'] and manifest['files']['actions.json']==file_sha(source)
    actions=read(source)
    assert all(min(a['causal_frames'])<=max(a['causal_frames'])<=a['frame_id'] for a in actions)
    assert all(a['frame_id']<=b['frame_id'] for a,b in zip(actions,actions[1:]))
    md=subset_metadata(t,v)
    support=ends(md['videos'][v]['observations'])
    original=future(actions,[(a['frame_id'],a['query_id'],a['track_id']) for a in actions],support,t)
    potential={}
    path=OUT/'schedule'/d/(v+'.json')
    if str(path) in registered:
        assert file_sha(path)==registered[str(path)]
        q=read(path)
        assert q['source_sha']==file_sha(source) and not q['GT_open_attempts']
        potential=future(actions,[(a['frame'],a['query'],a['track']) for a in q['questions']],support,t)
    assert not guard
    return d,v,original,potential


def main():
    rollup=EDGE/'full_before_eval.json'
    orig=read(rollup)['units']
    reg=read(OUT/'registry.json')
    cases=cohort('full')
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(unit,[(c,orig,reg['units']) for c in cases]))
    assert len(rows)==148 and len({(d,v) for d,v,_,_ in rows})==148
    stats=defaultdict(lambda:{'full':Counter(),'fresh':Counter()})
    for d,v,original,fresh in rows:
        stats[d]['full'].update(original)
        stats[d]['fresh'].update(fresh)
    assert sum(v['fresh']['addresses'] for v in stats.values())==reg['questions']
    assert sum(v['fresh']['independent/1.2'] for v in stats.values())==0
    offline=OUT/'offline_matches.json'
    matches=read(offline)
    assert matches['registered']==file_sha(OUT/'policies_before_GT.json')
    by_resolution=defaultdict(list)
    for name,result in matches['data'].items():
        d=name.split('/')[0]
        for row in result:
            if row['first_id']==row['track']:
                band='matched'
            elif row['present']:
                band='missed'
            else:
                band='absent'
            by_resolution[d+'/'+band].append(row)
    matched={key:scores(points) for key,points in by_resolution.items()}
    counts=[]
    for d,v in sorted(stats.items()):
        for kind in ('full','fresh'):
            x=v[kind]
            if not x['addresses']:
                continue
            for code in TYPES:
                counts.append([d,kind,code,x['addresses'],*[x[code+'/'+k] for k in THRESHOLDS]])
    names=('balanced_brier','recall','fpr')
    grid=[[k,a,z['n'],z['positive'],z['negative'],*[z['arms'][a].get(n,'—') for n in names]]
          for k,z in sorted(matched.items()) for a in ARMS]
    atomic_json(PUBLIC/(NAME+'.json'),dict(source=file_sha(rollup),offline=file_sha(offline),stats=stats,
                 strata=matched,by_video={d+'/'+v:dict(full=a,fresh=b) for d,v,a,b in rows},
                 GT_free_clock_audit=True,new_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 全 148 单元的独立后继验证覆盖',
        '对同一视频、候选轨迹和表达查找未来已经付费的读取。独立要求其最早输入画面在当前问之后。'
        '连续独立还要求 MOT 观测相邻帧差至多 2。时间仅用于离线统计；没有给方法增加未来证据或拟合。'
        '本轮无新增教师调用。fresh 指 263 个新实测使用过的地址。',
        table(['方向','地址','后继约束','分母',*THRESHOLDS],counts),
        '## 新地址中，已封存后按历史对应拆解',
        'matched 指经典第一名沿用原 MOT ID，missed 指历史存在该 ID 但第一名不同，absent 指历史中无该 ID。'
        '这只是预测轨迹代理，分组比较不能拿来改本轮晋级线。',
        table(['方向/状态','臂','样本','正','负','平衡 Brier','召回','误肯定率'],grid),
        '[预登记](face_linked_fovea_coverage_protocol_20261202.md) · [机器表](face_linked_fovea_coverage_20261202.json)',
    ])+'\n')
    print({d:{t:[k['addresses'],k['independent/1.2'],k['continuous_independent/remainder']] for t,k in v.items()} for d,v in stats.items()},flush=True)

if __name__=='__main__':
    main()
