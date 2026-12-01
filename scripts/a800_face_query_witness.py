"""Can the marginal value of the first different purchase be checked on a shared later person?"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import numpy as np
import torch
from scripts.a800_face_identity_edge import (OUT,INPUT,OrderedPair,EdgeGaze,Reader,PAIRS,cases,
    read,file_sha,atomic_json,generation_guard,subset_metadata,stream)
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table

DEST=OUT/'query_witness'
NAME='face_query_witness_20261201'


def prefix(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    d=DEST/p/v
    d.mkdir(parents=True,exist_ok=True)
    dirs=[OUT/'PARENT'/p/v,OUT/'RSI'/p/v]
    dirs[0]=Path(read(dirs[0]/'sealed.json').get('reference',dirs[0]))
    logs=[]
    for folder in dirs:
        z=read(folder/'sealed.json')
        assert file_sha(folder/'actions.json')==z['files']['actions.json']
        logs.append(read(folder/'actions.json'))
    times=[]
    for rows in logs:
        times.append({t:list(g) for t,g in groupby(rows,key=lambda r:r['frame_id'])})
    key=lambda r:(r['query_id'],r['track_id'])
    assert list(times[0])==list(times[1])
    frames=list(times[0])
    fork=None
    for i,t in enumerate(frames):
        a,b=times[0][t],times[1][t]
        if list(map(key,a))!=list(map(key,b)):
            fork=i
            break
        assert [r['key'] for r in a]==[r['key'] for r in b] and [r['probability'] for r in a]==[r['probability'] for r in b]
    data=dict(frame=None,next=None,status='same_stream',rows=[])
    if fork is not None:
        data.update(frame=frames[fork],status='last_purchase')
    if fork is not None and fork+1<len(frames):
        t=frames[fork+1]
        a,b=[{key(r):r for r in ts[t]} for ts in times]
        common=sorted(a.keys()&b.keys())
        data.update(next=t,status='no_overlap' if not common else 'overlap')
        if common:
            md=subset_metadata(c['target'],v)
            queries={e['expression_id']:i for i,e in enumerate(md['episodes'])}
            forecasts=[]
            for idx,(arm,rows) in enumerate(zip(('PARENT','RSI'),logs)):
                dest=d/arm
                dest.mkdir(exist_ok=True)
                def make(*args):
                    agent=(OrderedPair(*args,reader=Reader(c),paired=False,batches=None) if arm=='PARENT' else
                           EdgeGaze(*args,reader=Reader(c),policy='RSI',dest=dest))
                    previous=getattr(agent,'record_before_questions',None)
                    def record(f,tracks,margins,prediction):
                        if previous:
                            previous(f,tracks,margins,prediction)
                        if f==t:
                            cols={int(tr):j for j,tr in enumerate(tracks)}
                            forecast=[float(prediction[queries[q],cols[tr]]) for q,tr in common]
                            atomic_json(dest/'forecast.json',dict(frame=t,keys=common,probability=forecast))
                    agent.record_before_questions=record
                    return agent
                _,paid,_=stream(c,None,d,cutoff=t,journal=rows,ranker_class=make,external_budget=False,feature_root=INPUT/'student'/p)
                assert not paid
                forecasts.append(read(dest/'forecast.json')['probability'])
            before={key(r) for ts in times for f,rows in ts.items() if f<t for r in rows}
            for j,k in enumerate(common):
                assert a[k]['key']==b[k]['key'] and a[k]['probability']==b[k]['probability']
                data['rows'].append(dict(q=queries[k[0]],track=k[1],new=k not in before,
                                 teacher=a[k]['probability'],parent=forecasts[0][j],active=forecasts[1][j]))
    assert not guard
    atomic_json(d/'seal.json',dict(**data,GT_open_attempts=0,inputs=[file_sha(f/'actions.json') for f in dirs],
              forecasts={str(f.relative_to(d)):file_sha(f) for f in d.glob('*/forecast.json')}))
    return str(d),file_sha(d/'seal.json')


def main(mode):
    if mode=='prefix':
        with ProcessPoolExecutor(12) as pool:
            units=dict(pool.map(prefix,cases()))
        assert len(units)==148
        atomic_json(DEST/'before_eval.json',dict(units=units,new_teacher_calls=0))
        return
    from scripts.a800_face_delayed_diagnose import Truth
    master=read(DEST/'before_eval.json')
    counts=defaultdict(Counter)
    split=defaultdict(Counter)
    for path,sha in master['units'].items():
        folder=Path(path)
        p,v=folder.parts[-2:]
        s=read(folder/'seal.json')
        assert file_sha(folder/'seal.json')==sha and not s['GT_open_attempts']
        assert all(file_sha(folder/f)==h for f,h in s['forecasts'].items())
        counts[p][s['status']]+=1
        if not s['rows']:
            continue
        gt=Truth(PAIRS[p][1],v)
        for row in s['rows']:
            y=int(row['track'] in gt.matches(row['q'],s['next']))
            gains=[(row['parent']-target)**2-(row['active']-target)**2 for target in (row['teacher'],y)]
            keys=['all','unseen_pair' if row['new'] else 'seen_pair']
            for k in keys:
                d=split[p+'/'+k]
                d.update(n=1,teacher_gain=gains[0],GT_gain=gains[1],same_sign=int(gains[0]*gains[1]>0),
                         informative=int(gains[0]*gains[1]!=0),active_preferred=int(gains[0]>0),active_correct=int(gains[1]>0))
    rows=[[p,*[counts[p][k] for k in ('same_stream','last_purchase','no_overlap','overlap')]] for p in PAIRS]
    report=[]
    for p in PAIRS:
        for k in ('all','unseen_pair','seen_pair'):
            d=split[p+'/'+k]
            report.append([p,k,d['n'],*[(d[m]/d['n'] if d['n'] else '—') for m in ('teacher_gain','GT_gain')],d['same_sign'],d['informative']])
    atomic_json(PUBLIC/(NAME+'.json'),dict(counts=counts,error=split,archive=str(DEST),seal=file_sha(DEST/'before_eval.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(['# 下一次双方都会付费的观察，能否验证本次换题',
        table(['方向','全程相同','最后一批才分歧','下一批没有共同问','下一批至少一个共同问'],rows),
        table(['方向','是否已问过此句与此人','共同问数','对教师的 Brier 改善','对 GT 的 Brier 改善','改善同号','两种差均非零'],report),
        '每视频只取第一次分歧。比较发生在下一次付费之前，因此不含后来连续改变购买的影响。共同问题由两条已实现策略的交集选出，有选择偏差，不能作为未被共同观察时的策略价值。',
        '[预注册](face_query_witness_protocol_20261201.md) · [计数、平方误差和 SHA](face_query_witness_20261201.json)'])+'\n')


if __name__=='__main__':
    main(sys.argv[1])
