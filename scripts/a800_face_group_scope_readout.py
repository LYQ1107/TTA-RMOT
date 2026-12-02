"""Replay a single measured subset answer over the frozen causal F25 rosters."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_group_scope_occlusion as scope
from scripts import a800_face_causal_f25_independent as independent
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota

gaze,read,sha,write=scope.gaze,scope.read,scope.sha,scope.write
NAME='face_group_scope_readout_20261202'
OUT=scope.OUT.with_name(NAME)
ARMS=('P', *scope.ARMS)


def edited(bits, obs, query, frame, tracks, add, drop, next_frames, duration):
    """An edit ends on first loss of visibility or a newer individual response."""
    output=bits.copy()
    by=gaze.by_frame(obs)
    for f in range(frame,frame+duration+1):
        if f>frame and f in next_frames:
            break
        ix=by.get(f,[])
        locations={int(obs[i,1]):i for i in ix}
        if not all(t in locations for t in tracks):
            break
        if add is not None:
            output[query,locations[add]]=True
        for t in drop:
            output[query,locations[t]]=False
    return output


def contract():
    obs=np.array([[1,2],[1,3],[2,2],[2,3],[3,2],[4,2],[4,3]])
    bits=np.zeros((1,len(obs)),bool)
    x=edited(bits,obs,0,1,[2,3],2,(),set(),7)
    np.testing.assert_array_equal(np.flatnonzero(x[0]),[0,2])
    y=edited(bits,obs,0,1,[2,3],2,(),{2},7)
    np.testing.assert_array_equal(np.flatnonzero(y[0]),[0])
    print('PASS current-frame edits and causal stopping at missing identities and new direct answers',flush=True)


def one(args):
    row,values,pin=args
    guard=gaze.generation_guard()
    d,v,t=row['direction'],row['video'],row['target']
    model=gaze.PAIRS[d][0]
    origin=independent.OUT/'units'/d/v
    assert sha(origin/'sealed.json')==pin==row['parent_pin']
    parent=read(origin/'sealed.json')
    book=Path(parent['book'])
    assert not parent['GT_open_attempts'] and sha(book)==parent['answers_sha']
    md=gaze.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    qi={e['expression_id']:j for j,e in enumerate(md['episodes'])}[row['query']]
    base=gaze.mask_from_seal(Path(parent['task']['folder']),md)
    f=row['frame']
    ix={int(obs[i,1]):i for i in gaze.by_frame(obs)[f]}
    candidates={s:[row['tracks']['ABC'.index(c)] for c in s] for s in scope.groups.PAIRS}
    chosen=min(candidates,key=lambda s:(sum(bool(base[qi,ix[tr]]) for tr in candidates[s]),s))
    tracks=candidates[chosen]
    later={a['frame_id'] for a in read(book)
           if a['frame_id']>f and a['track_id'] in tracks and a['query_id']==row['query']}
    duration={'Dance':10,'KITTI-V2':5,'SportsMOT':12}[t]
    source=native_scores(d,v,md)[qi]
    p=[bool(base[qi,ix[tr]]) for tr in tracks]
    tasks=[dict(parent['task'],method='P')]
    reports={}
    root=OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    for arm in scope.ARMS:
        s=values[chosen]['responses'][arm]['p']
        add=max(tracks,key=lambda i:(source[ix[i]],-i)) if s>=.75 and not any(p) else None
        drop=tuple(tracks) if s<=.25 else ()
        update=edited(base,obs,qi,f,tracks,add,drop,later,duration)
        cutoff=obs[:,0]<=f+duration//2
        prefix=edited(base[:,cutoff],obs[cutoff],qi,f,tracks,add,drop,later,duration)
        np.testing.assert_array_equal(prefix,update[:,cutoff])
        dest=root/arm
        gaze.seal_mask(dest,md,update.ravel(),target=t,model=model,method=arm,GT_open_attempts=len(guard))
        gaze.verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=arm,folder=str(dest)))
        reports[arm]=dict(added=int((update&~base).sum()),removed=int((base&~update).sum()),probability=s,
                          tokens=values[chosen]['responses'][arm]['visual_tokens'])
    assert not guard
    out=root/'sealed.json'
    write(out,dict(tasks=tasks,choice=chosen,frame=f,reports=reports,GT_open_attempts=0))
    return str(root),sha(out)


def generate():
    guard=gaze.generation_guard()
    original=independent.OUT/'before_GT.json'
    master=scope.OUT/'before_GT.json'
    a,b=read(original),read(master)
    plan=scope.OUT/'plan.json'
    assert not a['GT_open_attempts'] and not b['GT_open_attempts'] and b['plan']==sha(plan)
    items=read(plan)['items']
    assert len(items)==148
    answers=defaultdict(dict)
    for key,pin in b['workers'].items():
        root=Path(key)
        assert sha(root/'sealed.json')==pin
        r=read(root/'sealed.json')
        assert not r['GT_open_attempts'] and sha(root/'answers.json')==r['answers']
        for x in read(root/'answers.json'):
            assert x['subset'] not in answers[x['index']]
            answers[x['index']][x['subset']]=x
    params=[(x,answers[i],a['units'][str(independent.OUT/'units'/x['direction']/x['video'])])
            for i,x in enumerate(items)]
    assert all(set(answers[i])==set(scope.groups.PAIRS) for i in range(148))
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,params))
    tasks=[t for path in units for t in read(Path(path)/'sealed.json')['tasks'] if t['method']!='P']
    assert len(tasks)==444 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,scope=sha(master),
          previous=sha(original),GT_open_attempts=0))
    print('SEALED',len(tasks),'candidate-set rosters',flush=True)


def evaluate():
    p=OUT/'before_GT.json'
    m=read(p)
    assert not m['GT_open_attempts'] and len(m['units'])==148
    assert m['scope']==sha(scope.OUT/'before_GT.json') and m['previous']==sha(independent.OUT/'before_GT.json')
    official=gaze.official_part(p,OUT/'official.json')['official']
    sets=defaultdict(lambda:defaultdict(list))
    totals=defaultdict(lambda:defaultdict(lambda:np.zeros(3,dtype=int)))
    for path,pin in m['units'].items():
        f=Path(path)/'sealed.json'
        assert sha(f)==pin
        z=read(f)
        d=z['tasks'][0]['pair']
        for t in z['tasks']:
            sets[d][t['method']].append(t)
        for arm,x in z['reports'].items():
            totals[d][arm]+=np.array([x[k] for k in ('added','removed','tokens')])
    summary={}
    draws=defaultdict(list)
    rows=[]
    for d,arms in sorted(sets.items()):
        metrics={}
        clusters=defaultdict(dict)
        for arm in ARMS:
            metrics[arm],per_video,err=result(arms[arm])
            assert err<=1e-9
            for video,stat in per_video.items():
                group=scope.recording(video) if gaze.PAIRS[d][1]=='SportsMOT' else video
                clusters[group][arm]=clusters[group].get(arm,0)+stat
        x=np.stack([np.stack([state[a] for a in ARMS]) for _,state in sorted(clusters.items())])
        n=len(x)
        point=hota(x.sum(axis=0))
        np.testing.assert_allclose(point,[metrics[a]['HOTA'] for a in ARMS],rtol=0,atol=1e-9)
        draws_d=hota(x[np.random.RandomState(0).randint(n,size=(2000,n))].sum(axis=1)) if n>4 else np.tile(point,(2000,1))
        results={}
        for k,arm in enumerate(ARMS):
            delta=draws_d[:,2]-draws_d[:,k]
            draws[arm].append(delta)
            results[arm]=dict(point=float(point[2]-point[k]),ci=np.quantile(delta,[.025,.975]).tolist() if n>4 else None)
        summary[d]=dict(metrics=metrics,remove_minus=results,
                        costs={k:v.tolist() for k,v in totals[d].items()})
        rows.append([d,*(metrics[a]['HOTA'] for a in ARMS),results['BASE']['point'],results['SHAM']['point'],
                     *totals[d]['REMOVE'][:2]])
    macro={}
    for arm in ('P','BASE','SHAM'):
        macro[arm]=dict(point=float(np.mean([r['remove_minus'][arm]['point'] for r in summary.values()])),
                        ci=np.quantile(np.mean(draws[arm],axis=0),[.025,.975]).tolist())
    extra={arm:sum(int(totals[d][arm][2]) for d in sets) for arm in scope.ARMS}
    assert len(set(extra.values()))==1
    write(scope.PUBLIC/(NAME+'.json'),dict(seal=sha(p),official=official,directions=summary,
          macro_remove_minus=macro,added_visual_tokens=extra,added_calls_per_arm=148,
          new_teacher_calls=0,GT_open_attempts=0))
    title='# 子集观察的固定时钟跟踪回放\n\n'
    title+='每个视频只消费一个已实测的子集答复。三臂均保留原 F25 的 14,038 次观察，额外 148 问与等量视觉 token。\n\n'
    title+=table(['方向','原 F25','BASE','REMOVE','SHAM','REMOVE−BASE','REMOVE−SHAM','加行','删行'],
                 [[x[0],*(f'{a:.5f}' for a in x[1:7]),*x[7:]] for x in rows])
    title+='\n\n'+table(['REMOVE 减去','宏差','95% 条件视频簇区间'],
                         [[k,f"{v['point']:+.6f}",f"[{v['ci'][0]:+.6f}, {v['ci'][1]:+.6f}]"] for k,v in macro.items()])
    title+='\n\n固定过去已经购买的动作，最多保持半秒。读出测试只用于该时钟和研究样本。'
    title+=' [事前登记](face_group_scope_readout_20261202_PROTOCOL.md) · [原像素实答](face_group_scope_occlusion_20261202.md)\n'
    (scope.PUBLIC/(NAME+'.md')).write_text(title,encoding='utf-8')
    print(macro,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
