"""Separate causal opportunity sealing and offline membership ceilings on actual paid streams."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from scripts.a800_face_pair_visual_full import OUT as FULL, LIVE, PILOT, SEEN, cases, generation_guard, subset_metadata, mask_from_seal
from scripts.a800_face_token_attention import PUBLIC, atomic_json, file_sha, read
from scripts.a800_face_measurement_tables import table

OUT=FULL.parent/'face_fixation_reach_20261201'
FIELDS=('single','direct','panorama','any')


def opportunity(case):
    guard=generation_guard()
    pair,video=case['pair'],case['evaluated_video']
    folder=(PILOT if (pair,video) in SEEN else LIVE)/'active'/pair/video
    raw=folder/'answers.jsonl'
    receipt=read(folder/'sealed.json')
    assert file_sha(raw)==receipt['files']['answers.jsonl'] and not receipt['GT_open_attempts']
    md=subset_metadata(case['target'],video)
    mask=mask_from_seal(FULL/pair/video/'VISUAL',md)
    obs=np.asarray(md['videos'][video]['observations'])
    qindex={e['expression_id']:j for j,e in enumerate(md['episodes'])}
    trackids,inverse=np.unique(obs[:,1],return_inverse=True)
    history=np.zeros((len(mask),len(trackids)),bool)
    panoramic=history.copy()
    calls=defaultdict(list)
    for line in raw.read_text().splitlines():
        r=json.loads(line)
        calls[r['frame_id']].append((qindex[r['query_id']],r['track_id']))
    views={k:np.zeros_like(mask) for k in FIELDS[:-1]}
    clock=np.unique(obs[:,0])
    assert not set(calls)-set(clock)
    for t in clock:
        columns=np.flatnonzero(obs[:,0]==t)
        tracks=inverse[columns]
        for q,tr in calls.get(t,()):
            j=np.searchsorted(trackids,tr)
            assert j in tracks and trackids[j]==tr
            history[q,j]=True
            panoramic[q,tracks]=True
            views['direct'][q,columns]=True
        views['single'][:,columns]=history[:,tracks]
        views['panorama'][:,columns]=panoramic[:,tracks]
    assert np.all(~views['single']|views['panorama']) and np.all(~views['direct']|views['panorama'])
    d=OUT/pair/video
    d.mkdir(exist_ok=True,parents=True)
    f=d/'coverage.npz'
    np.savez_compressed(f,shape=np.asarray(mask.shape),**{k:np.packbits(a) for k,a in {**views,'selected':mask}.items()})
    assert not guard
    atomic_json(d/'sealed.json',dict(archive=file_sha(f),source=file_sha(raw),observations=len(obs),queries=len(mask),unasked=int((~panoramic.any(1)).sum()),
        calls=sum(map(len,calls.values())),GT_open_attempts=len(guard)))
    return str(d),file_sha(d/'sealed.json')


def evaluate(case, *, root=OUT, fields_to_measure=FIELDS, nested=True):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    pair,video,target=case['pair'],case['evaluated_video'],case['target']
    d=root/pair/video;receipt=read(d/'sealed.json')
    assert file_sha(d/'coverage.npz')==receipt['archive']
    bank=subset_metadata(target,video)
    raw=np.asarray([line.split(',')[:6] for line in bank['videos'][video]['lines']],float)
    box=raw[:,2:].copy();box[:,2:]+=box[:,:2]
    ids={int(t):np.flatnonzero(raw[:,0]==t) for t in np.unique(raw[:,0])}
    with np.load(d/'coverage.npz') as archive:
        shape=tuple(archive['shape']);size=int(np.prod(shape))
        def bits(key):
            return np.unpackbits(archive[key],count=size).reshape(shape).astype(bool)
        selected=bits('selected')
        fields={k:bits(k) for k in fields_to_measure[:-1]}
    counts=Counter(calls=receipt['calls'],queries=receipt['queries'],unasked=receipt['unasked'],observations=size,selected=int(selected.sum()))
    for k,eligible in fields.items():counts[k+'_eligible']=int(eligible.sum())
    counts['any_eligible']=size
    for q,ep in enumerate(bank['episodes']):
        truth=load_eval_gt(gt_root(target),video,ep['expression_id'])
        for frame,refs in truth.items():
            if frame not in ids:continue
            columns=ids[frame]
            matches=matched_pairs(overlaps(box[columns],[b for _,b in refs]),list(range(len(columns))))
            if not matches:continue
            pos=np.zeros(len(columns),bool)
            pos[list(matches)]=True
            active=selected[q,columns]
            misses=pos&~active;wrong=active&~pos
            counts['positive']+=len(matches);counts['hits']+=int((active&pos).sum())
            counts['any_gain']+=min(int(wrong.sum()),int(misses.sum()))
            for k,eligible in fields.items():
                visible=eligible[q,columns]
                counts[k+'_gain']+=min(int((wrong&visible).sum()),int((misses&visible).sum()))
    assert all(counts[k+'_gain']<=counts['any_gain'] for k in fields)
    if nested:
        assert counts['single_gain']<=counts['panorama_gain']
        assert counts['direct_gain']<=counts['panorama_gain']
    return pair,video,dict(counts)


def main(phase):
    batch=cases()
    file=OUT/'before_GT.json'
    if phase=='generate':
        with ProcessPoolExecutor(8) as pool: files=dict(pool.map(opportunity,batch))
        assert len(files)==148 and sum(read(Path(d)/'sealed.json')['calls'] for d in files)==14038
        atomic_json(file,dict(files=files,GT_open_attempts=0))
        return
    receipt=read(file)
    assert not receipt['GT_open_attempts'] and all(file_sha(Path(k)/'sealed.json')==v for k,v in receipt['files'].items())
    totals=defaultdict(Counter);units=[]
    with ProcessPoolExecutor(10) as pool:
        for pair,video,counts in pool.map(evaluate,batch):
            totals[pair].update(counts);units.append(dict(pair=pair,video=video,counts=counts))
    rows=[];coverage=[]
    for pair,c in sorted(totals.items()):
        rows.append([pair,c['calls'],c['unasked'],c['queries'],c['hits'],*[c[k+'_gain'] for k in FIELDS],
            100*c['panorama_gain']/c['any_gain']])
        coverage.append([pair,*[100*c[k+'_eligible']/c['observations'] for k in FIELDS[:-1]],c['positive']-c['hits']-c['any_gain']])
    atomic_json(PUBLIC/'face_fixation_reach_20261201.json',dict(totals=totals,units=units,before_GT=file_sha(file),physical_calls=0,GT_only_offline=True))
    (PUBLIC/'face_fixation_reach_report_20261201.md').write_text('\n\n'.join([
        '# 14,038 次真实提问可触达多少选错的身份',
        '【ORACLE，仅诊断】同一查询和当前已出现的物理 ID 才允许传播。在逐句逐帧保持人数时，把可触及对象按完美标签重排。每个数字是可增加的正确候选观测数，完整可换给出了该人数下的成员匹配上限。',
        table(['方向','付费次数','未问句数','总查询序列','当前命中','单人历史可增','仅当前全景可增','全景加历史可增','所有人可增','全景可追回比例 %'],rows),
        table(['方向','单人可达 %','本帧全景可达 %','全景加历史可达 %','即使完美排序仍漏的正候选'],coverage),
        '全景条件假设既有每次提问都可见当帧所有候选，并且以后持续知道该 ID 的正确成员性。既有教师实际使用多种视野，此上限刻意乐观。真实注意力有限、遮挡和身份漂移会降低收益；跨句传播、改变提问对象与改变输出人数在这个计算之外。HOTA 还要计关联和多个 IoU 阈值。[定义](face_fixation_reach_protocol_20261201.md) · [逐视频与输入封存](face_fixation_reach_20261201.json)'])+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['generate','evaluate'])
    main(parser.parse_args().phase)

