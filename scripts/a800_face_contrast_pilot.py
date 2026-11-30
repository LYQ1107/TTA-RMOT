"""Registered paired-fixation pilot on the same streams as the first causal run."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,generation_guard
from flex_uda.active.contrast_fixation import ContrastFixation
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_prefix_pilot import CASES,OnlineTeacher,stream,OUT as PREVIOUS
from scripts.a800_foveated_route1_v6_primary import OUT as V6,PUBLIC

OUT=V6.parent/'face_strict_prefix_contrast2_20261130'


def generate(out=OUT, ranker_class=ContrastFixation):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.2)
    guard=generation_guard()
    plan=json.loads((V6/'registration.json').read_text())
    cases={(c['pair'],c['evaluated_video']):c for c in plan['cases']}
    teacher=OnlineTeacher(out/'teacher.sqlite')
    tasks=[]
    for pair,v in CASES:
        case=cases[pair,v]
        f=out/pair/v
        f.mkdir(parents=True,exist_ok=True)
        if (f/'receipt.json').is_file():
            tasks.extend(json.loads((f/'receipt.json').read_text())['tasks'])
            continue
        extra={}
        begin=time.perf_counter()
        scores,answers,stats=stream(case,teacher,f,ranker_class=ranker_class,extra_readouts=extra)
        wall=time.perf_counter()-begin
        md=subset_metadata(case['target'],v)
        obs=np.asarray(md['videos'][v]['observations'])
        cutoff=np.unique(obs[:,0])[len(np.unique(obs[:,0]))//2]
        replay,_,_=stream(case,None,f,cutoff=cutoff,journal=answers,ranker_class=ranker_class)
        past=obs[:,0]<=cutoff
        assert np.array_equal(replay[:,past],scores[:,past])
        trace=extra.pop('diagnostic')
        (f/'answers.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in answers))
        atomic_json(f/'prequential_pairs.json',trace)
        new=[]
        for name,mat in extra.items():
            # Check each query's output count in each frame for all readouts.
            for t in np.unique(obs[:,0]):
                ids=obs[:,0]==t
                assert np.array_equal((scores[:,ids]>0).sum(1),(mat[:,ids]>0).sum(1))
            path=f/name
            path.mkdir(exist_ok=True)
            np.save(path/'scores.npy',mat)
            seal_mask(path,md,mat.ravel()>0,target=case['target'],model=PAIRS[pair][0],method=name,GT_open_attempts=len(guard))
            new.append(dict(pair=pair,video=v,method=name,folder=str(path)))
        assert not guard
        atomic_json(f/'receipt.json',dict(**stats,stream_wall_sec=wall,cache_hits=sum(a['cache_hit'] for a in answers),
                    prefix_scores_reproduced=int(past.sum()*len(scores)), prefix_max_error=0,
                    answers_sha256=file_sha(f/'answers.jsonl'),prequential_sha256=file_sha(f/'prequential_pairs.json'),
                    tasks=new,GT_open_attempts=len(guard)))
        tasks.extend(new)
        print(pair,v,stats,flush=True)
    final=teacher.client.close() if teacher.client else None
    atomic_json(out/'sealed.json',dict(tasks=tasks,teacher_close=final,GT_open_attempts=len(guard)))


def evaluate(out=OUT,public_name='face_strict_prefix_contrast2_20261130.json'):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    tasks=json.loads((out/'sealed.json').read_text())['tasks']
    assert len(tasks)==9
    result=evaluate_many(tasks,max_workers=4)
    by_video={}
    for pair,v in CASES:
        f=out/pair/v
        trace=json.loads((f/'prequential_pairs.json').read_text())
        values={t['method']:json.loads((Path(t['folder'])/'official_completion.json').read_text())['HOTA_unrounded']
                for t in tasks if t['pair']==pair}
        previous=json.loads((PREVIOUS/pair/v/'PREFIX/official_completion.json').read_text())['HOTA_unrounded']
        rows=trace['pairs']
        by_video[pair]=dict(video=v,metrics=values,pilot1=previous,actual_calls=json.loads((f/'receipt.json').read_text())['actual_calls'],
                            pairs=len(rows),fresh_pairs=sum(r['fresh'] for r in rows),
                            opposite_sides=sum((r['p_a']>=.5)!=(r['p_b']>=.5) for r in rows),
                            mean_abs_soft_gap=float(np.mean([abs(r['p_a']-r['p_b']) for r in rows])) if rows else None,
                            changed_batches=trace['changed_batches'],pair_batches=trace['pair_batches'],
                            final_rank_weight=rows[-1]['weight_after'] if rows else .5)
        if 'action_stats' in trace:
            by_video[pair]['action_stats']=trace['action_stats']
            by_video[pair]['changed_batches']=None
            by_video[pair]['pair_batches']=None
    atomic_json(PUBLIC/public_name,dict(evaluation=result,by_video=by_video))
    print(json.dumps(by_video))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    if p.parse_args().phase=='generate':
        generate()
    else:
        evaluate()
