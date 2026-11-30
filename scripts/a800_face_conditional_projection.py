"""Reciprocal equal-count ranking tests for the 25% closed-loop run versus all three matched controls."""
import argparse
from collections import defaultdict
import json
import time
from pathlib import Path

import numpy as np
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.active.schur_fixation import SchurFixation
from scripts.a800_face_conditional_transfer import (OUT,PUBLIC,PAIRS,KD,FEATURES,cases,all_units,atomic_json,
    configure_worker,file_sha,generation_guard,read,seal_mask,stream,subset_metadata,verify_predictions)
from scripts.a800_face_stream25_counts import CONTROLS,project_framewise

ROOT=OUT/'projections'


def mask_from_seal(path,md):
    rows=md['videos'][next(iter(md['videos']))]['lines']
    ids={line:i for i,line in enumerate(rows)}
    assert len(ids)==len(rows)
    eps=verify_predictions(path)['episodes']
    mask=np.zeros((len(eps),len(rows)),bool)
    for i,ep in enumerate(eps):
        assert ep['expression']==md['episodes'][i]['expression_id']
        values=Path(ep['prediction_path']).read_text().splitlines()
        idx=[ids[line] for line in values]
        assert len(set(idx))==len(values)
        mask[i,idx]=True
    return mask


def one(c,src,device):
    guard=generation_guard()
    pair,v=c['pair'],c['evaluated_video']
    model,target=PAIRS[pair]
    dest=ROOT/pair/v
    if (dest/'sealed.json').exists():
        for t in read(dest/'sealed.json')['tasks']:
            verify_predictions(Path(t['folder']))
        return
    u=read(src/'sealed.json')
    assert not u['GT_open_attempts'] and u['answers_sha']==file_sha(src/'answers.jsonl')
    md=subset_metadata(target,v)
    qid={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    obs=np.asarray(md['videos'][v]['observations'])
    journal=[json.loads(s) for s in (src/'answers.jsonl').read_text().splitlines()]
    batches=defaultdict(list)
    for r in journal:
        assert max(r['causal_frames'])<=r['frame_id']
        batches[r['frame_id']].append((qid[r['query_id']],r['track_id']))

    class FixedActions(SchurFixation):
        def __init__(self,*args):
            super().__init__(*args,device=device)

        def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
            where={t:j for j,t in enumerate(tracks)}
            chosen=batches.get(frame,[])
            assert len(chosen)<=batch
            return np.array([q for q,_ in chosen],int),np.array([where[t] for _,t in chosen],int)

        emit=PrefixRanker.emit
        check_evidence=PrefixRanker.check_evidence

    scores,_,stats=stream(c,None,src,journal=journal,external_budget=False,ranker_class=FixedActions,feature_root=FEATURES)
    assert stats['actual_calls']==u['calls']==len(journal)
    dirs={t['method']:Path(t['folder']) for t in u['tasks']}
    assert np.array_equal(scores>0,mask_from_seal(dirs['DIRECT'],md))
    chosen=mask_from_seal(dirs['VERIFIED'],md)
    assert np.array_equal(chosen,project_framewise(scores,chosen,obs))
    base=read(KD/'units'/pair/v/'sealed.json')
    assert base['calls']==len(journal)
    tasks=[]
    sources={}
    for tag,kind in CONTROLS.items():
        ctl=next(t for t in base['tasks'] if t['method']==f'FIXED4800_{kind}_MATCH25')
        path=Path(ctl['folder'])
        ref=np.load(path/'scores.npy',mmap_mode='r').reshape(scores.shape)
        assert np.array_equal(ref>0,mask_from_seal(path,md))
        sources[tag]=file_sha(path/'scores.npy')
        for name,pred in [('VERIFIED_AT_'+tag,project_framewise(scores,ref>0,obs)),(tag+'_AT_VERIFIED',project_framewise(ref,chosen,obs))]:
            folder=dest/name
            folder.mkdir(exist_ok=True,parents=True)
            seal_mask(folder,md,pred.ravel(),target=target,model=model,method=name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=pair,video=v,method=name,folder=str(folder)))
    assert not guard
    atomic_json(dest/'sealed.json',dict(tasks=tasks,journal_sha=u['answers_sha'],reference_sha=sources,GT_open_attempts=0))


def generate(shard,workers,smoke):
    configure_worker()
    units={ (p.parent.name,p.name):p for p in all_units('full')}
    jobs=[c for c in cases() if not smoke or (c['pair']=='C2' and c['evaluated_video']=='0005')]
    groups=[[] for _ in range(workers)]
    work=np.zeros(workers)
    for c in sorted(jobs,key=lambda r:-r['logical_budget']):
        j=int(np.argmin(work))
        groups[j].append(c)
        work[j]+=250+c['logical_budget']
    for c in groups[shard]:
        path=units[c['pair'],c['evaluated_video']]
        until=time.monotonic()+3600
        while not (path/'sealed.json').is_file():
            if time.monotonic()>until:
                raise TimeoutError(path)
            time.sleep(3)
        one(c,path,'cuda')


def seal():
    units=[ROOT/c['pair']/c['evaluated_video']/'sealed.json' for c in cases()]
    assert len(units)==148 and all(p.exists() for p in units)
    tasks=[t for p in units for t in read(p)['tasks']]
    for t in tasks:
        verify_predictions(Path(t['folder']))
    assert len(tasks)==888
    atomic_json(ROOT/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_stream25_report import official,hota
    master=ROOT/'all_sealed_before_GT.json'
    tasks=read(master)['tasks']
    evaluate_many(tasks,max_workers=14)
    data=defaultdict(lambda:defaultdict(dict))
    for t in tasks:
        data[t['pair']][t['method']][t['video']]=official([t])
    for src in all_units('full'):
        u=read(src/'sealed.json')
        t=next(t for t in u['tasks'] if t['method']=='VERIFIED')
        p,v=t['pair'],t['video']
        data[p]['VERIFIED'][v]=official([t])
        for t in read(KD/'units'/p/v/'sealed.json')['tasks']:
            for tag,kind in CONTROLS.items():
                if t['method']==f'FIXED4800_{kind}_MATCH25':
                    data[p][tag][v]=official([t])
    results={}
    for pair,d in sorted(data.items()):
        videos=sorted(d['VERIFIED'])
        n=len(videos)
        z={m:np.stack([mv[v] for v in videos]) for m,mv in d.items()}
        points={m:float(hota(s.sum(0))) for m,s in z.items()}
        ws=np.stack([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        sampled={m:hota(np.einsum('bv,vij->bij',ws,s)) for m,s in z.items()} if ws is not None else {}
        contrasts={}
        for tag in CONTROLS:
            for a,b in [('VERIFIED_AT_'+tag,tag),('VERIFIED',tag+'_AT_VERIFIED')]:
                contrasts[a+'-'+b]=dict(delta=points[a]-points[b],ci95=np.percentile(sampled[a]-sampled[b],[2.5,97.5]).tolist() if sampled else None)
        results[pair]=dict(HOTA=points,contrasts=contrasts)
    atomic_json(PUBLIC/'face_conditional_projections_20261201.json',dict(results=results,
        new_teacher_calls=0,seal_sha=file_sha(master),path=str(master),posthoc_count_matched=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['generate','seal','evaluate'])
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.phase=='generate':
        generate(args.shard,args.workers,args.smoke)
    else:
        globals()[args.phase]()
