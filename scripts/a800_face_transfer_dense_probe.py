"""Test transport away from actively selected questions using sealed, dense independent probes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scipy.special import expit

from scripts.a800_face_conditional_transfer import (OUT,PUBLIC,ConditionalTransfer,PAIRS,RAW,cases,
    file_sha,atomic_json,read,generation_guard,margin_bank,metadata,frame_one_pcd)
from scripts.a800_face_transfer_controls import change_edges

ROOT=OUT/'dense_probe'


def runtime():
    entry=read(Path('results/search_feasibility/input_inventory.json'))['runtime']
    path=Path(entry['path'])
    assert file_sha(path)==entry['sha256']
    with path.open() as f:
        return [json.loads(l) for l in f]


def schedule():
    rows=runtime()
    ROOT.mkdir(parents=True,exist_ok=True)
    dest=ROOT/'schedule.jsonl'
    with dest.open('w') as f:
        for r in rows:
            f.write(json.dumps({k:r[k] for k in ('target','video','frame','list_id','query','track_ids')})+'\n')
    assert len(rows)==3706
    atomic_json(ROOT/'schedule_sha.json',dict(sha=file_sha(dest),lists=len(rows)))


def one(task):
    case,probes=task
    guard=generation_guard()
    pair,v=case['pair'],case['evaluated_video']
    model,target=PAIRS[pair]
    meta=metadata(target)
    bank=meta['videos'][v]
    obs=np.asarray(bank['observations'])
    official_frame=np.array([int(float(l.split(',')[0])) for l in bank['lines']])
    assert np.array_equal(obs[:,1],[int(float(l.split(',')[1])) for l in bank['lines']])
    mapping={}
    for f,t in np.unique(np.column_stack((official_frame,obs[:,0])),axis=0):
        assert f not in mapping
        mapping[f]=t
    assert len(set(mapping.values()))==len(mapping)
    queries=read(Path(case['temporal_queries']))['queries']
    assert file_sha(Path(case['temporal_queries']))==case['temporal_queries_sha256']
    eps=[e for e in meta['episodes'] if e['video_id']==v]
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in eps]
    qi={q['query_id']:i for i,q in enumerate(queries)}
    starts=np.array([e['start'] for e in eps])
    source=margin_bank(target,model)
    pcd=frame_one_pcd(target,model,v,queries,obs[obs[:,0]==obs[:,0].min()])
    texts=[q['query_text'] for q in queries]
    graph=ConditionalTransfer.from_queries(texts,pcd)
    control=change_edges(ConditionalTransfer.from_queries(texts,pcd),'UNIFORM')
    queries_at=defaultdict(list)
    base=RAW/pair/v
    seal=read(base/'sealed.json')
    assert file_sha(base/'answers.jsonl')==seal['answers_sha']
    with (base/'answers.jsonl').open() as f:
        for line in f:
            a=json.loads(line)
            assert a['target']==target and a['video_id']==v and max(a['causal_frames'])<=a['frame_id']
            queries_at[a['frame_id']].append((qi[a['query_id']],a['track_id'],a['probability']))
    probes_at=defaultdict(list)
    for r in probes:
        probes_at[mapping[r['frame']]].append(r)
    result=[]
    for t in sorted(set(queries_at)|set(probes_at)):
        idx=np.flatnonzero(obs[:,0]==t)
        tracks=obs[idx,1]
        lookup={int(track):i for i,track in enumerate(tracks)}
        margin=source[starts[:,None]+idx]
        p=expit(margin)
        bins=(margin>0).astype(int)
        if t in probes_at:
            self_prob,rel=graph.estimates(p,bins)
            _,uniform=control.estimates(p,bins)
            mixed=self_prob+graph.weight*(rel-self_prob)
            for r in probes_at[t]:
                q=qi[r['query']]
                j=[lookup[tr] for tr in r['track_ids']]
                assert len(j)==len(idx)
                item=dict(pair=pair,list_id=r['list_id'],q=q,
                    new_pair=[(q,tr) not in graph.checked for tr in r['track_ids']],
                    first_query=bool(graph.self_n[q].sum()==0),
                    supported=(graph.rel_n[q,bins[q,j]]>0).tolist())
                item.update({m:a[q,j].tolist() for m,a in
                    [('source',p),('self',self_prob),('relation',rel),('uniform',uniform),('mixed',mixed)]})
                result.append(item)
        batch=queries_at.get(t)
        if batch:
            q=np.array([i for i,_,_ in batch])
            k=np.array([lookup[tr] for _,tr,_ in batch])
            y=np.array([z for _,_,z in batch])
            for state in (graph,control):
                state.observe(t,tracks,margin,q,k,y)
    assert not guard and len(result)==len(probes)
    path=ROOT/f'{pair}_{v}.jsonl'
    with path.open('w') as f:
        for r in result:
            f.write(json.dumps(r)+'\n')
    return dict(path=str(path),sha=file_sha(path),pair=pair,video=v,count=len(result))


def generate():
    guard=generation_guard()
    path=ROOT/'schedule.jsonl'
    assert file_sha(path)==read(ROOT/'schedule_sha.json')['sha']
    by_video=defaultdict(list)
    with path.open() as f:
        for l in f:
            r=json.loads(l)
            by_video[r['target'],r['video']].append(r)
    tasks=[(c,by_video[c['target'],c['evaluated_video']]) for c in cases() if (c['target'],c['evaluated_video']) in by_video]
    with ProcessPoolExecutor(6) as pool:
        files=list(pool.map(one,tasks))
    assert len(files)==48 and sum(r['count'] for r in files)==7412 and not guard
    atomic_json(ROOT/'all_sealed_before_comparison.json',dict(files=files,GT_open_attempts=0))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs
    master=ROOT/'all_sealed_before_comparison.json'
    files=read(master)['files']
    for f in files:
        assert file_sha(Path(f['path']))==f['sha']
    reference={r['list_id']:r for r in runtime()}
    # Verify each original detector row, including the official frame convention.
    truths={}
    totals=defaultdict(lambda:np.zeros(7))
    for item in files:
        pair,v=item['pair'],item['video']
        model,target=PAIRS[pair]
        with Path(item['path']).open() as stream:
            for line in stream:
                r=json.loads(line)
                row=reference[r['list_id']]
                np.testing.assert_allclose(r['source'],expit(row['margins'][model]),rtol=2e-7,atol=1e-7)
                q=row['query']
                if (target,v,q) not in truths:
                    truths[target,v,q]=load_eval_gt(gt_root(target),v,q)
                gt=truths[target,v,q].get(row['frame'],[])
                boxes=np.asarray(row['boxes'],float)
                boxes[:,2:]+=boxes[:,:2]
                matches=matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))
                y=np.isin(np.arange(len(boxes)),list(matches)).astype(float)
                predictions=np.stack([r[m] for m in ('source','self','relation','uniform','mixed')])
                for name,keep in [('all',np.ones(len(y),bool)),('new_pair_with_transfer',np.asarray(r['new_pair'])&r['supported']),
                                  ('first_query_with_transfer',np.asarray(r['supported']) & r['first_query'])]:
                    if not keep.any():
                        continue
                    for verifier,values in dict(GT=y,**row['probabilities']).items():
                        val=np.asarray(values)[keep]
                        d=totals[pair,v,name,verifier]
                        d[0]+=len(val)
                        d[1]+=val.sum()
                        d[2:]+=((predictions[:,keep]-val)**2).sum(1)
    results={}
    for pair in PAIRS:
        vids=sorted({v for p,v,s,t in totals if p==pair})
        n=len(vids)
        weights=np.stack([np.bincount(z,minlength=n) for z in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        for subset in ['all','new_pair_with_transfer','first_query_with_transfer']:
            for verifier in ['GT','TEACHER_CROP','TEACHER_CLIP','TEACHER_FRAMEBOX']:
                z=np.stack([totals[pair,v,subset,verifier] for v in vids])
                counts=z.sum(0)
                if not counts[0]:
                    results['/'.join((pair,subset,verifier))]=dict(candidates=0)
                    continue
                ci=None
                if weights is not None:
                    s=weights@z
                    s=s[s[:,0]>0]
                    ci=np.percentile((s[:,4]-s[:,3])/s[:,0],[2.5,97.5]).tolist()
                results['/'.join((pair,subset,verifier))]=dict(candidates=int(counts[0]),mean_target=counts[1]/counts[0],
                    brier=dict(zip(('source','self','relation','uniform','mixed'),(counts[2:]/counts[0]).tolist())),
                    relation_minus_self_95=ci)
    atomic_json(PUBLIC/'face_conditional_transfer_dense_20261201.json',dict(results=results,sha=file_sha(master),
        path=str(master),lists=len(reference),new_teacher_calls=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['schedule','generate','evaluate'])
    globals()[p.parse_args().phase]()
