"""Replay sealed novel answers with fixed lifetimes and a causal sign stop."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_novel_disagreement import BUY, OUT as SCHEDULE, inputs
from scripts.a800_face_novel_live import OUT as LIVE
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_novel_duration_20261202'
OUT=LIVE.parent/NAME
ARMS=('DONOR_LOCAL','UNIFORM_LOCAL','TARGETED_LOCAL')
HORIZONS=(.6,1.2,2.4,4.8)
MODES=tuple(map(str,HORIZONS))+('SIGN_STOP',)
FIELDS=('visited','add_true','lost_true','add_false','removed_false','net_true','net_fixes')


def traces(obs,native,normal,paid,ids,maximum):
    tracks=defaultdict(list)
    for j,(f,tr) in enumerate(obs):
        tracks[int(tr)].append((int(f),j))
    ordinary=defaultdict(set)
    for a in normal:
        ordinary[ids[a['query_id']],a['track_id']].add(a['frame_id'])
    previous=defaultdict(dict)
    for a in paid:
        key=ids[a['query']],a['track']
        assert a['frame'] not in ordinary[key]
        previous[key][a['frame']]=a['p']
    result=[]
    for (q,tr),asked in previous.items():
        records=sorted(tracks[tr])
        interruptions=sorted(ordinary[q,tr]|asked.keys())
        for frame,p in sorted(asked.items()):
            j=bisect_left(records,(frame,0))
            assert records[j][0]==frame
            anchor=records[j][1]
            sign=native[q,anchor]>0
            next_idx=bisect_left(interruptions,frame+1)
            limit=min(frame+maximum,interruptions[next_idx]-1) if next_idx<len(interruptions) else frame+maximum
            taken=[]
            sign_at=None
            last=frame
            for k in range(j,len(records)):
                t,col=records[k]
                if t>limit or t-last>2:
                    break
                if sign_at is None and (native[q,col]>0)!=sign:
                    sign_at=t-frame
                taken.append([t-frame,col])
                last=t
            result.append(dict(q=q,frame=frame,p=p,anchor=anchor,visits=taken,sign_at=sign_at))
    return result


def intervention(trace,shape,mode,fps):
    edits=np.zeros(shape,dtype=np.int8)
    lag=round((2.4 if mode=='SIGN_STOP' else float(mode))*fps)
    for z in trace:
        q=z['q']
        expiry=lag
        if mode=='SIGN_STOP' and z['sign_at'] is not None:
            expiry=min(expiry,z['sign_at']-1)
        if z['p']!=.5:
            for age,j in z['visits']:
                if age>expiry:
                    break
                assert not edits[q,j]
                edits[q,j]=1 if z['p']>.5 else -1
    return edits


def contract():
    obs=np.array([(1,4),(2,4),(3,4),(4,4),(6,4),(8,4),(11,4),(12,4)])
    native=np.array([[1,2,-2,-1,-1,1,2,3]])
    normal=[dict(frame_id=6,query_id='a',track_id=4)]
    paid=[dict(frame=1,query='a',track=4,p=.8),dict(frame=8,query='a',track=4,p=.3)]
    path=traces(obs,native,normal,paid,{'a':0},48)
    np.testing.assert_array_equal(intervention(path,native.shape,'2.4',10),[[1,1,1,1,0,-1,0,0]])
    np.testing.assert_array_equal(intervention(path,native.shape,'SIGN_STOP',10),[[1,1,0,0,0,-1,0,0]])
    print('duration contracts passed: gap, newer answer, sign change, and exact persistence',flush=True)


def generate_unit(item):
    guard=generation_guard()
    folder,pin=item
    path=Path(folder)
    d,v=path.parts[-2:]
    old=path/'sealed.json'
    assert file_sha(old)==pin
    record=read(old)
    assert not record['GT_open_attempts']
    plan=SCHEDULE/'plans'/d/(v+'.json')
    assert file_sha(plan)==record['inputs'][0]
    design=read(plan)
    assert not design['GT_open_attempts']
    d,v,t,c,actions,obs,base,md=inputs(design['parent'],design['parent_sha'])
    result={}
    if record['changes']:
        ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
        source=margin_bank(t,PAIRS[d][0])
        group=[q for q in metadata(t)['episodes'] if q['video_id']==v]
        assert [q['expression_id'] for q in group]==list(ids)
        native=np.stack([source[q['start']:q['stop']] for q in group])
        removed={z['donor'] for z in c['appointments']}
        normal=[a for i,a in enumerate(actions) if i not in removed]
        targets={a['method']:a['folder'] for a in record['tasks']}
        fps=FPS[t]
        assert c['lag']==round(.6*fps)
        cut=design['cut']
        prefix=obs[:,0]<=cut
        assert np.all(prefix[:prefix.sum()])
        for arm in ARMS:
            purchases=record['changes'][arm]['actions']
            trace=traces(obs,native,normal,purchases,ids,round(4.8*fps))
            short=traces(obs[prefix],native[:,prefix],normal,[z for z in purchases if z['frame']<=cut],ids,round(4.8*fps))
            for mode in MODES:
                change=intervention(trace,native.shape,mode,fps)
                np.testing.assert_array_equal(change[:,prefix],intervention(short,base[:,prefix].shape,mode,fps))
                if mode=='0.6':
                    pred=np.where(change,change>0,base)
                    np.testing.assert_array_equal(pred,mask_from_seal(Path(targets[arm]),md))
            result[arm]=trace
    dest=OUT/d/(v+'.json')
    assert not guard
    atomic_json(dest,dict(direction=d,video=v,target=t,base=design['parent'],base_sha=design['parent_sha'],
                          parent=folder,parent_sha=pin,traces=result,GT_open_attempts=0))
    return str(dest),file_sha(dest)


def generate():
    guard=generation_guard()
    src=LIVE/'before_GT.json'
    meta=read(src)
    assert meta['episodes']==3506 and not meta['gt'] and len(meta['units'])==148
    at=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        items=dict(pool.map(generate_unit,meta['units'].items()))
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(input=file_sha(src),units=items,GT_open_attempts=0,
                                         wall=perf_counter()-at))
    print('all 148 sealed with exact 0.6-second and causal prefix reproduction',flush=True)


def counts(change,base,gt):
    added=(change>0)&~base
    removed=(change<0)&base
    a,b,c,d=map(int,((added&gt).sum(),(removed&gt).sum(),(added&~gt).sum(),(removed&~gt).sum()))
    return [int(np.count_nonzero(change)),a,b,c,d,a-b,a+d-b-c]


def score_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=item
    assert file_sha(Path(path))==pin
    z=read(Path(path))
    d,v,t=z['direction'],z['video'],z['target']
    result={}
    if z['traces']:
        _,_,_,_,_,_,base,md=inputs(z['base'],z['base_sha'])
        gt=truth(md,t,v)
        fps=FPS[t]
        for arm,trace in z['traces'].items():
            results={m:counts(intervention(trace,base.shape,m,fps),base,gt) for m in MODES}
            oracle=[dict(row,p=float(gt[row['q'],row['anchor']])) for row in trace]
            results['ORACLE_AT_SHOT_2.4']=counts(intervention(oracle,base.shape,'2.4',fps),base,gt)
            result[arm]=results
    return d,v,result


def evaluate():
    p=OUT/'before_GT.json'
    src=read(p)
    assert src['input']==file_sha(LIVE/'before_GT.json') and not src['GT_open_attempts'] and len(src['units'])==148
    at=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(score_unit,src['units'].items()))
    grouped=defaultdict(lambda:np.zeros(len(FIELDS),dtype=np.int64))
    for d,v,data in rows:
        for a,modes in data.items():
            for m,n in modes.items():
                grouped[d,a,m]+=n
                grouped['全部',a,m]+=n
    stats=[[d,a,m,*map(int,nums)] for (d,a,m),nums in sorted(grouped.items())]
    decisions={}
    for d in ('C1','C2','C3','C4','C5','C6','全部'):
        a='TARGETED_LOCAL'
        fix,stop,longer=(grouped[d,a,m] for m in ('0.6','SIGN_STOP','2.4'))
        decisions[d]=[int(stop[-1]-fix[-1]),int(stop[-1]-longer[-1]),int(stop[-2]-fix[-2])]
    n=sum(min(x[:2])>0 for d,x in decisions.items() if d!='全部')
    passed=n>=4 and min(decisions['全部'])>=0 and min(decisions['全部'][:2])>0
    wall=perf_counter()-at
    atomic_json(PUBLIC/(NAME+'.json'),dict(columns=FIELDS,input=str(p),sha=file_sha(p),table=stats,
            by_video=rows,decisions=decisions,passed=passed,extra_gpu_calls=0,gen_seconds=src['wall'],score_seconds=wall))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 新身份注视之后的证据有效期',
        f'正式晋升{"通过" if passed else "未通过"}。每个方向的封存候选均保持原 MOT 框与身份。'
        f'门控延长相对 0.6 秒和同长硬继承均净纠错的方向为 {n}/6。'
        '输出先封存，然后对固定 IoU 匹配正负行做离线计数。全部是开发集候选变化。',
        table(['方向','净纠错差 vs 0.6s','净纠错差 vs 2.4s','净真恢复差 vs 0.6s'],[[d,*x] for d,x in decisions.items()]),
        '最后一行中的净纠错同时计入召回恢复与误选删除，并扣除新增错误和损失的正确行。'
        'ORACLE_AT_SHOT_2.4 使用该次实际问答时刻的匹配标签替代教师概率，仅用于衡量观测噪声的影响。'
        '该列的行数不等同于 GT 轨迹实例或 HOTA。',
        table(['方向','问答来源','读出','可触及行','新增真行','损失真行','新增误选','删除误选','净真恢复','净纠错'],stats),
        f'新 GPU 和 VLM 调用 0。生成 {src["wall"]:.2f} 秒，评估 {wall:.2f} 秒。'
        '0.6 秒逐行复现旧输出，所有臂复现独立短前缀。生成 GT 打开 0 次。',
        '[登记](face_novel_duration_protocol_20261202.md) · [机器表](face_novel_duration_20261202.json)',
    ])+'\n')
    print(decisions,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
