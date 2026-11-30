"""Compare prospective query choices at the exact original clock before evaluating coverage."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json

import numpy as np
from scipy.special import expit

from scripts.a800_face_fixation_reach import OUT as ORIGINAL, FULL, PILOT, LIVE, SEEN, cases, generation_guard, subset_metadata, evaluate, read, atomic_json, file_sha, PUBLIC, table
from scripts.a800_face_conditional_transfer import PAIRS, margin_bank, metadata

OUT=FULL.parent/'face_query_coverage_20261201'
METHODS=('original','uniform','greedy','any')


def generate(c):
    guard=generation_guard()
    pair,video=c['pair'],c['evaluated_video']
    model,target=PAIRS[pair]
    journal=(PILOT if (pair,video) in SEEN else LIVE)/'active'/pair/video/'answers.jsonl'
    raw=ORIGINAL/pair/video
    evidence=read(raw/'sealed.json')
    assert file_sha(journal)==evidence['source'] and file_sha(raw/'coverage.npz')==evidence['archive']
    meta=metadata(target)
    obs=np.asarray(meta['videos'][video]['observations'])
    grid,idx=np.unique(obs[:,1],return_inverse=True)
    eps=[e for e in meta['episodes'] if e['video_id']==video]
    starts=np.array([e['start'] for e in eps])
    qids=[e['expression_id'] for e in eps]
    alphabetical=np.argsort(np.argsort(qids))
    bank=margin_bank(target,model)
    with np.load(raw/'coverage.npz') as z:
        selected=z['selected'];original=z['panorama'];shape=tuple(z['shape'])
    assert shape==(len(eps),len(obs))
    clock=Counter(json.loads(line)['frame_id'] for line in journal.read_text().splitlines())
    traces=[]
    state={a:np.zeros((len(eps),len(grid)),bool) for a in METHODS[1:3]}
    coverage={a:np.zeros(shape,bool) for a in state}
    n={a:np.zeros(len(eps),int) for a in state}
    for frame in np.unique(obs[:,0]):
        col=np.flatnonzero(obs[:,0]==frame);tracks=idx[col]
        if clock[frame]:
            sig=expit(np.asarray(bank[starts[:,None]+col],dtype=float))
            uncertainty=4*sig*(1-sig)
        for _ in range(clock[frame]):
            actions={}
            for method in state:
                gain=((~state[method][:,tracks])*uncertainty).sum(1) if method=='greedy' else np.zeros(len(eps))
                q=int(np.lexsort((alphabetical,n[method],-gain))[0])
                state[method][q,tracks]=True
                n[method][q]+=1
                actions[method]=qids[q]
            traces.append(dict(frame=int(frame),queries=actions))
        for method in state:
            coverage[method][:,col]=state[method][:,tracks]
    assert len(traces)==evidence['calls'] and not guard
    folder=OUT/pair/video;folder.mkdir(exist_ok=True,parents=True)
    archive=folder/'coverage.npz'
    np.savez_compressed(archive,shape=shape,selected=selected,original=original,**{a:np.packbits(m) for a,m in coverage.items()})
    atomic_json(folder/'actions.json',traces)
    unopened=dict(original=evidence['unasked'],**{a:int((count==0).sum()) for a,count in n.items()})
    atomic_json(folder/'sealed.json',dict(archive=file_sha(archive),actions=file_sha(folder/'actions.json'),calls=len(traces),queries=len(eps),
        unasked=evidence['unasked'],unasked_by_rule=unopened,source=file_sha(raw/'sealed.json'),GT_open_attempts=len(guard)))
    return str(folder),file_sha(folder/'sealed.json')


def main(phase):
    batch=cases();seal=OUT/'before_GT.json'
    if phase=='generate':
        with ProcessPoolExecutor(8) as pool:files=dict(pool.map(generate,batch))
        assert len(files)==148 and sum(read(Path(p)/'sealed.json')['calls'] for p in files)==14038
        atomic_json(seal,dict(files=files,GT_open_attempts=0))
        return
    meta=read(seal)
    assert not meta['GT_open_attempts'] and all(file_sha(Path(p)/'sealed.json')==h for p,h in meta['files'].items())
    totals=defaultdict(Counter);units=[]
    with ProcessPoolExecutor(10) as pool:
        for pair,v,stats in pool.map(partial(evaluate,root=OUT,fields_to_measure=METHODS,nested=False),batch):
            never=read(OUT/pair/v/'sealed.json')['unasked_by_rule']
            stats.update({k+'_unasked':a for k,a in never.items()})
            totals[pair].update(stats);units.append(dict(pair=pair,video=v,counts=stats))
    reference=read(PUBLIC/'face_fixation_reach_20261201.json')['totals']
    rows=[];coverage=[]
    for p,t in sorted(totals.items()):
        assert (t['original_gain'],t['any_gain'])==(reference[p]['panorama_gain'],reference[p]['any_gain'])
        ss=[t[k+'_gain'] for k in METHODS[:-1]]
        rows.append([p,t['calls'],*ss,ss[2]-ss[0],ss[2]-ss[1],t['any_gain'],100*ss[2]/t['any_gain']])
        coverage.append([p,*[t[k+'_unasked'] for k in METHODS[:-1]],*[100*t[k+'_eligible']/t['observations'] for k in METHODS[:-1]]])
    atomic_json(PUBLIC/'face_query_coverage_20261201.json',dict(totals=totals,units=units,seal=file_sha(seal)))
    (PUBLIC/'face_query_coverage_report_20261201.md').write_text('\n\n'.join([
        '# 在相同付费时钟上换一句观察：全 148 单元',
        '【ORACLE，仅诊断】表中为保持 VISUAL 人数时完美重排可多恢复的候选观测数。每个槽的查询和截至当前的物理身份覆盖先封存，三种排程逐视频逐帧同费。原排程的逐方向总数严格复现前一次独立诊断。',
        table(['方向','每臂调用','原排程','次数均衡','贪心新增覆盖','贪心减原排程','贪心减均衡','自由可换','贪心/自由 %'],rows),
        table(['方向','原未问句','均衡未问句','贪心未问句','原可达 %','均衡可达 %','贪心可达 %'],coverage),
        '覆盖更多身份也可能同时覆盖更多容易的名单。需通过带真实教师回答的实验检验 HOTA 和错误恢复。未使用教师概率制定任何反事实动作。[登记口径](face_query_coverage_protocol_20261201.md) · [逐视频计数](face_query_coverage_20261201.json)'])+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['generate','evaluate']);main(a.parse_args().phase)

