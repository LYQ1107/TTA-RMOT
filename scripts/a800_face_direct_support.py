"""Measure the optimistic opportunity to repair candidate membership under the original fixation clock."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
from scripts.a800_face_fixation_reach import OUT as REACH, FULL, cases, PILOT, LIVE, SEEN, generation_guard, subset_metadata, read, file_sha, atomic_json, PUBLIC, table

OUT=REACH.parent/'face_direct_support_20261201'


def generate(case):
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    parent=REACH/p/v
    s=read(parent/'sealed.json')
    assert not s['GT_open_attempts'] and file_sha(parent/'coverage.npz')==s['archive']
    raw=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v/'answers.jsonl'
    assert file_sha(raw)==s['source']
    md=subset_metadata(case['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    tr,ix=np.unique(obs[:,1],return_inverse=True)
    names={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    first=np.full((2,len(names),len(tr)),np.iinfo(np.int64).max,dtype=np.int64)
    for line in raw.read_text().splitlines():
        a=json.loads(line)
        q=names[a['query_id']]
        j=tr.searchsorted(a['track_id'])
        assert tr[j]==a['track_id'] and max(a['causal_frames'])<=a['frame_id']
        sign=int(a['probability']>=.5)
        first[sign,q,j]=min(first[sign,q,j],a['frame_id'])
    dest=OUT/p/v
    dest.mkdir(parents=True,exist_ok=True)
    with np.load(parent/'coverage.npz') as z:
        shape=tuple(z['shape'])
        direct=np.unpackbits(z['single'],count=np.prod(shape)).reshape(shape)
        masks=[first[i][:,ix]<=obs[:,0][None,:] for i in (0,1)]
        assert np.array_equal(masks[0]|masks[1],direct)
        np.savez_compressed(dest/'support.npz',no=np.packbits(masks[0]),yes=np.packbits(masks[1]),selected=z['selected'],shape=z['shape'])
    assert not guard
    atomic_json(dest/'sealed.json',dict(archive=file_sha(dest/'support.npz'),parent=file_sha(parent/'sealed.json'),calls=s['calls'],GT_open_attempts=len(guard)))
    return str(dest),file_sha(dest/'sealed.json')


def score(c):
    from scripts.a800_face_stay_switch_analysis import labels
    p,v=c['pair'],c['evaluated_video']
    d=OUT/p/v
    source=read(d/'sealed.json')
    assert not source['GT_open_attempts'] and file_sha(d/'support.npz')==source['archive']
    md=subset_metadata(c['target'],v)
    _,truth=labels(md,c['target'],v)
    with np.load(d/'support.npz') as z:
        assert truth.shape==tuple(z['shape'])
        no,yes,selected=[np.unpackbits(z[n],count=truth.size).reshape(truth.shape).astype(bool) for n in ('no','yes','selected')]
    missed=truth & ~selected
    false=~truth & selected
    any_answer=yes|no
    stats=dict(calls=source['calls'],missed=int(missed.sum()),missed_asked=int((missed&any_answer).sum()),
               missed_yes=int((missed&yes).sum()),false=int(false.sum()),false_asked=int((false&any_answer).sum()),
               false_no=int((false&no).sum()))
    return p,v,stats


def main(phase):
    data=cases();seal=OUT/'before_GT.json'
    if phase=='generate':
        with ProcessPoolExecutor(8) as pool:
            units=dict(pool.map(generate,data))
        assert len(units)==148
        atomic_json(seal,dict(files=units))
        return
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in read(seal)['files'].items())
    with ProcessPoolExecutor(10) as pool:
        result=list(pool.map(score,data))
    agg=defaultdict(Counter)
    for p,v,a in result:agg[p].update(a)
    rows=[]
    for p,a in sorted(agg.items()):
        rows.append([p,a['calls'],a['missed'],100*a['missed_asked']/a['missed'],100*a['missed_yes']/a['missed'],
                     a['false'],100*a['false_asked']/a['false'],100*a['false_no']/a['false']])
    assert sum(a['calls'] for a in agg.values())==14038
    atomic_json(PUBLIC/'face_direct_support_20261201.json',dict(full=agg,units=result,seal=file_sha(seal),root=str(OUT)))
    (PUBLIC/'face_direct_support_report_20261201.md').write_text('\n\n'.join(['# 全 148 单元的直接身份核查覆盖率',
        '【ORACLE，仅诊断】分母是原 VISUAL 输出的漏选正候选和已选错误候选。每行只计当前或过去的真实问答；即使见过相同物理人也可能给出错误或过时的答案。达到上限仍要求完美判断哪些候选需要动。',
        table(['方向','实问次数','漏选正观测','曾问同句同 ID %','曾获 Yes %','已选错误观测','曾问同句同 ID %','曾获 No %'],rows),
        '原动作在六个方向的付款时刻固定。变更主动选题后可达对象会变；本表不限制跨句、跨身份的证据泛化。这些比例是已跟踪候选内的行级覆盖率，独立于官方多阈值 HOTA。[预注册](face_direct_support_protocol_20261201.md) · [逐视频记录](face_direct_support_20261201.json)'])+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['generate','score']);main(ap.parse_args().phase)

