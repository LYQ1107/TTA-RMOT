"""Full-video decision-level test of reciprocal-rank transfer under the original paid observer."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
from flex_uda.a100.mechanism import margin_bank, metadata
from flex_uda.active.reciprocal_calibration import ReciprocalCalibration, select_people, contract
from scripts.a800_face_pair_visual_full import (OUT as VISUAL, PILOT, LIVE, SEEN, Reader, OrderedPair, FEATURES, stream,
    cases, generation_guard, subset_metadata, mask_from_seal, verify_predictions, seal_mask, file_sha, atomic_json, read,
    PAIRS, EXPECTED_WEIGHT_SHA, PUBLIC)
from scripts.a800_face_rank_calibration import OUT as PROBE

OUT = VISUAL.parent / 'face_rank_stream_20261201'
PROBABILITIES = ('SOURCE','SIGN','BOTH','HALF','RECURSIVE')
READOUTS = (*PROBABILITIES, 'NEW_RANK', 'NEW_COUNT')


def journal(pair, video):
    folder = (PILOT if (pair, video) in SEEN else LIVE) / 'active' / pair / video
    seal = read(folder/'sealed.json')
    f = folder/'answers.jsonl'
    assert not seal['GT_open_attempts'] and seal['weight']==EXPECTED_WEIGHT_SHA
    assert file_sha(f)==seal['files']['answers.jsonl']
    rows = [json.loads(l) for l in f.read_text().splitlines()]
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in rows)
    return rows,seal['files']['answers.jsonl']


def histories(pair):
    guard=generation_guard()
    state=ReciprocalCalibration()
    cert=read(PROBE/'before_GT.json')['files']
    path=PROBE/(pair+'.json')
    assert file_sha(path)==cert[str(path)]
    old=read(path)
    paid=defaultdict(list)
    for r in old['paid']:paid[r['video']].append(r)
    model,target=PAIRS[pair]
    meta=metadata(target);bank=margin_bank(target,model)
    for c in sorted((c for c in cases() if c['pair']==pair),key=lambda c:c['evaluated_video']):
        v=c['evaluated_video'];fd=OUT/pair/v
        fd.mkdir(exist_ok=True,parents=True)
        obs=np.asarray(meta['videos'][v]['observations'])
        eps=[e for e in meta['episodes'] if e['video_id']==v]
        starts=np.array([e['start'] for e in eps]);qi={e['expression_id']:i for i,e in enumerate(eps)}
        rows,jsha=journal(pair,v)
        assert old['sources'][v]==jsha and len(rows)==len(paid[v])
        initial=state.history.tolist()
        groups=defaultdict(list)
        for ref,r in zip(paid[v],rows):
            assert r['frame_id']==ref['frame'] and r['probability']==ref['y']
            groups[r['frame_id']].append((r,ref))
        for f,batch in sorted(groups.items()):
            ix=np.flatnonzero(obs[:,0]==f);j={tr:i for i,tr in enumerate(obs[ix,1])}
            typ,probs=state.forecast(bank[starts[:,None]+ix])
            qs=np.array([qi[a['query_id']] for a,_ in batch]);js=np.array([j[a['track_id']] for a,_ in batch])
            np.testing.assert_allclose(probs[2][qs,js],[r['probs'][4] for _,r in batch],rtol=0,atol=1e-12)
            state.observe(typ,probs,qs,js,np.array([a['probability'] for a,_ in batch]))
        assert not guard
        atomic_json(fd/'context.json',dict(prior=initial,after=state.history.tolist(),journal=jsha,GT_open_attempts=len(guard)))


class StreamReadout(OrderedPair):
    def __init__(self,*args,history,**kwargs):
        super().__init__(*args,**kwargs)
        self.reciprocal=ReciprocalCalibration(history)
        self.capture=[]
    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        ix,probs=self.reciprocal.forecast(margin)
        revealed=[]
        def observe(q,k):
            answer=ask(q,k)
            revealed.append((q.copy(),k.copy(),np.array(answer)))
            return answer
        visual=super().step(frame,tracks,boxes,features,valid,margin,observe)
        order=self.readouts['ORDER']
        counts=[np.floor(a.sum(1)+.5).astype(int) for a in probs]
        self.readouts={n:select_people(a,b,tracks) for n,a,b in zip(PROBABILITIES,probs,counts)}
        old_count=(visual>0).sum(1)
        new_rank=select_people(probs[-1],old_count,tracks)
        new_count=select_people(order,counts[-1],tracks)
        assert np.array_equal(select_people(order,old_count,tracks),visual>0)
        assert np.array_equal(new_rank.sum(1),old_count) and np.array_equal(new_count.sum(1),counts[-1])
        self.readouts.update(NEW_RANK=new_rank,NEW_COUNT=new_count)
        if revealed:
            q,k,y=revealed[0]
            self.capture.append(dict(frame=int(frame),before=self.reciprocal.trust,n=len(q)))
            self.reciprocal.observe(ix,probs,q,k,y)
        return visual


def one(c):
    torch.set_num_threads(1);guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];fd=OUT/p/v
    ctx=read(fd/'context.json');rows,jsha=journal(p,v);assert jsha==ctx['journal']
    if (fd/'sealed.json').exists():
        r=read(fd/'sealed.json')
        assert r['files']['context.json']==file_sha(fd/'context.json')
        for t in r['tasks']:verify_predictions(t['folder'])
        return str(fd),file_sha(fd/'sealed.json')
    rankers=[]
    def make(*args):
        ranker=StreamReadout(*args,history=ctx['prior'],reader=Reader(c),paired=False,batches=None)
        rankers.append(ranker);return ranker
    start=time.perf_counter()
    extra={}
    vis,_,cost=stream(c,None,fd,journal=rows,ranker_class=make,extra_readouts=extra,external_budget=False,feature_root=FEATURES)
    md=subset_metadata(c['target'],v)
    assert np.array_equal(mask_from_seal(VISUAL/p/v/'VISUAL',md),vis>0)
    ranker,=rankers
    assert cost['actual_calls']==len(rows)==sum(r['n'] for r in ranker.capture)
    np.testing.assert_allclose(ranker.reciprocal.history,ctx['after'],rtol=0,atol=1e-10)
    atomic_json(fd/'feedback.json',dict(batches=ranker.capture,final=ranker.reciprocal.trust))
    tasks=[]
    for n in READOUTS:
        d=fd/n;d.mkdir(exist_ok=True)
        bits=extra[n];assert np.isfinite(bits).all()
        seal_mask(d,md,bits.ravel()>0,target=c['target'],model=PAIRS[p][0],method=n,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=n,folder=str(d)))
    assert not guard
    seal=fd/'sealed.json'
    atomic_json(seal,dict(tasks=tasks,files={n:file_sha(fd/n) for n in ('feedback.json','context.json')},calls=len(rows),
                          GT_open_attempts=0,new_teacher_calls=0,seconds=time.perf_counter()-start,stream_cost=cost))
    return str(fd),file_sha(seal)


def generate():
    start=time.perf_counter()
    contract()
    with ProcessPoolExecutor(6) as pool:list(pool.map(histories,PAIRS))
    with ProcessPoolExecutor(12) as pool:units=dict(pool.map(one,sorted(cases(),key=lambda c:-c['logical_budget'])))
    tasks=[];calls=0
    for d,h in units.items():
        f=Path(d)/'sealed.json';assert file_sha(f)==h
        s=read(f);tasks+=s['tasks'];calls+=s['calls']
    assert len(units)==148 and calls==14038 and len(tasks)==148*len(READOUTS)
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=tasks,calls=calls,generation_wall_seconds=time.perf_counter()-start))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    m=read(OUT/'before_GT.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in m['units'].items())
    atomic_json(OUT/'official_eval.json',evaluate_many(m['tasks'],max_workers=16))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['contract','generate','evaluate']);globals()[ap.parse_args().phase]()

