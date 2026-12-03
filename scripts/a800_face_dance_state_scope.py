"""Separate same-track wardrobe witnesses from whole-query spillover after sealing."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_state_live as state
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_state_scope_20261203'
OUT = state.OUT.with_name(NAME)
ARMS = ('WITNESS_ONLY','BROAD_ONLY')
gaze, read, sha, write = state.gaze, state.read, state.sha, state.write


def direct_scope(obs, base, broad, evidence):
    tracks,columns=np.unique(obs[:,1],return_inverse=True)
    state_cache=np.zeros((len(base),len(tracks)),dtype=bool)
    previous=np.full(len(tracks),-2,dtype=int)
    direct=np.zeros_like(base)
    # The broad mask names all rows admitted through the original side gate.
    extra=broad & ~base
    for t,rows in state.parent.gaze.by_frame(obs).items():
        cols=columns[rows]
        state_cache[:,cols[previous[cols]!=t-1]]=False
        loc={int(track):i for i,track in enumerate(obs[rows,1])}
        for q,track,p in evidence.get(t,[]):
            k=cols[loc[track]]
            state_cache[:,k]=np.asarray(p)>.5
            state_cache[q,k]=False
        direct[:,rows]=extra[:,rows]&state_cache[:,cols]
        previous[cols]=t
    assert np.all(base<=broad)
    return base|direct, base|(extra & ~direct)


def contract():
    obs=np.array([[1,5],[1,6],[2,5],[2,6],[4,5],[4,6]])
    base=np.array([[True,False]*3,[False]*6])
    broad=np.array([base[0],[True,True,True,True,False,False]])
    data={1:[(0,5,[.8,.75])]}
    same,wider=direct_scope(obs,base,broad,data)
    assert same[1].tolist()==[True,False,True,False,False,False]
    assert wider[1].tolist()==[False,True,False,True,False,False]
    assert np.array_equal(same|wider,broad) and np.array_equal(same&wider,base)
    print('PASS exact reconstruction, continuous lifetime, and no overlap of extra rows',flush=True)


def one(entry):
    guard=gaze.generation_guard()
    filename,digest=entry
    file=Path(filename)
    assert sha(file)==digest
    unit=read(file)
    assert not unit['GT_open_attempts'] and all(sha(file.parent/k)==h for k,h in unit['files'].items())
    t=unit['tasks'][0]
    d,v=t['pair'],t['video']
    md=gaze.subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    references={r['method']:r for r in unit['tasks']}
    local,wide=(gaze.mask_from_seal(Path(references[k]['folder']),md) for k in ('STATE_LOCAL','STATE_SHARED'))
    qids={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    batches=read(file.parent/'state_batches.json')
    answers={x['request_id']:x for b in batches for x in b['answers']}
    evidence=defaultdict(list)
    for row in read(file.parent/'state_actions.json'):
        f=row['frame_id']
        assert row['causal_frames']==[f] and not row['cache_hit']
        reply=answers[row['key']]
        assert reply['yes_probability']==row['probability']
        if 'state_probability' in reply:
            q=qids[row['query_id']]
            evidence[f].append((q,row['track_id'],reply['state_probability']))
    same,wider=direct_scope(obs,local,wide,evidence)
    assert np.array_equal(same|wider,wide) and np.array_equal(same&wider,local)
    np.testing.assert_array_equal(state.shared_gate(obs,wide,local,evidence),wide)
    prefix=obs[:,0]<=unit['cutoff']
    partial=direct_scope(obs[prefix],local[:,prefix],wide[:,prefix],
                        {f:v for f,v in evidence.items() if f<=unit['cutoff']})
    folder=OUT/d/v
    tasks=[]
    seals={}
    for key,x,y in zip(ARMS,(same,wider),partial,strict=True):
        np.testing.assert_array_equal(x[:,prefix],y)
        out=folder/key
        gaze.seal_mask(out,md,x.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=key,GT_open_attempts=0)
        tasks.append(dict(pair=d,video=v,method=key,folder=str(out)))
        seals[key]=sha(out/'predictions_seal.json')
    assert not guard
    p=folder/'sealed.json'
    write(p,dict(tasks=tasks,base=references,source=filename,source_sha=digest,seals=seals,GT_open_attempts=0))
    return str(p),sha(p)


def generate():
    guard=gaze.generation_guard()
    contract()
    source=state.OUT/'before_GT.json'
    pin=read(source)
    assert not pin['GT_open_attempts']
    jobs=[(p,h) for p,h in pin['units'].items() if Path(p).name=='state_sealed.json']
    assert len(jobs)==50
    tick=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        outputs=dict(pool.map(one,jobs))
    assert len(outputs)==50 and not guard
    write(OUT/'before_GT.json',dict(units=outputs,source=sha(source),generation=perf_counter()-tick,GT_open_attempts=0))
    print('SEALED',len(outputs)*2,'scope predictions',flush=True)


def counts(z):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    ref=z['base']['STATE_LOCAL']
    v=ref['video']
    md=gaze.subset_metadata('Dance',v)
    present,_,truth=label_presence(md,v)
    old=gaze.mask_from_seal(Path(ref['folder']),md)
    arms={}
    for t in z['tasks']:
        a=gaze.mask_from_seal(Path(t['folder']),md) & ~old
        arms[t['method']] = [int((a&truth).sum()),int((a&~truth).sum()),int(a[~present].sum())]
    return ref['pair'],v,arms


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    master=OUT/'before_GT.json'
    stamp=read(master)
    assert not stamp['GT_open_attempts'] and stamp['source']==sha(state.OUT/'before_GT.json')
    state_eval=read(state.OUT/'official_receipts.json')
    assert state_eval['source']==stamp['source']
    assert all(sha(Path(path))==pin for path,pin in state_eval['receipts'].items())
    all_units,tasks=[],[]
    for p,digest in stamp['units'].items():
        assert sha(Path(p))==digest
        a=read(Path(p))
        assert not a['GT_open_attempts'] and sha(Path(a['source']))==a['source_sha']
        for task in a['tasks']:
            out=Path(task['folder'])
            assert sha(out/'predictions_seal.json')==a['seals'][task['method']]
            gaze.verify_predictions(out)
            tasks.append(task)
        all_units.append(a)
    text_ref={}
    live_stamp=read(state.OUT/'before_GT.json')
    for p,seal in live_stamp['units'].items():
        if Path(p).parent.name=='TEXT':
            assert sha(Path(p))==seal
            t=read(Path(p))['task']
            text_ref[t['pair'],t['video']]=t
    assert len(tasks)==100 and len(text_ref)==50
    official=evaluate_many(tasks,max_workers=16,use_cache=False)
    with ProcessPoolExecutor(10) as pool:
        detail={(d,v):r for d,v,r in pool.map(counts,all_units)}
    pins={}
    for task in tasks:
        folder=Path(task['folder'])
        end=folder/'official_completion.json'
        saved=read(end)
        assert saved['status']=='PASS' and saved['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert saved['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        pins[str(end)]=sha(end)
    write(OUT/'official_receipts.json',dict(source=sha(master),receipts=pins))
    table_scores,intervals,scope={}, {}, {}
    methods=('TEXT','STATE_LOCAL','STATE_SHARED',*ARMS)
    for d in state.parent.DIRECTIONS:
        rows=[r for r in all_units if r['base']['STATE_LOCAL']['pair']==d]
        assert len(rows)==25
        live={t['video']:r for r in rows for t in r['tasks'] if t['method']==ARMS[0]}
        run=defaultdict(dict)
        table_scores[d],scope[d]={},{}
        for a in methods:
            block=[]
            for v,r in live.items():
                task=text_ref[d,v] if a=='TEXT' else r['base'].get(a)
                if task is None:
                    task=next(t for t in r['tasks'] if t['method']==a)
                block.append(task)
            table_scores[d][a],scores,error=result(block)
            assert error==0.
            for v,z in scores.items():
                run[v][a]=z
            if a in ARMS:
                scope[d][a]=np.sum([detail[d,v][a] for v in live],axis=0).tolist()
        comparisons=[(a,b) for a in ARMS for b in ('TEXT','STATE_LOCAL','STATE_SHARED')]
        intervals[d]={f'{a}-{b}':state.parent.archive.intervals(run,a,b,False) for a,b in comparisons}
    result_json=dict(scores=table_scores,ci=intervals,scope=scope,source=sha(master),GT_open_attempts=0,
                     official=official,official_sha=sha(OUT/'official_receipts.json'),recompute_error=0.)
    write(state.parts.PUBLIC/(NAME+'.json'),result_json)
    fields=('HOTA','DetRe','DetA','AssA','IDF1','TP50','FP50','rows')
    lines=['# 共享状态的同轨与整句外溢归因',
           '两向均完整覆盖 25 个 DEV 录像、425 个表达。两个诊断臂的额外行不相交，合并逐行复原整句共享。',
           table(['方向','方案',*fields],
                 [[d,a,*[z[k] for k in fields]] for d,r in table_scores.items() for a,z in r.items()]),
           table(['方向','只含的新行','固定候选真匹配','未匹配新增','空表达新增'],
                 [[d,a,*z] for d,r in scope.items() for a,z in r.items()]),
           table(['方向','比较','HOTA 差','95% 录像区间'],
                 [[d,a,z['delta'],ci(z['ci95'])] for d,r in intervals.items() for a,z in r.items()]),
           '固定原状态答复及其动态选址，不重新训练。概率门和同轨时间规则与实时臂相同。'
           '100 套新输出逐一通过前缀校验，独立封存后做官评。精确复算差为 0，无新增 GPU、教师、未来帧及生成 GT。',
           f'输出与收据位于 `{OUT}`。']
    (state.parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('SCOPE',{d:{a:z['HOTA'] for a,z in r.items()} for d,r in table_scores.items()},scope,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
