"""Fixed 4800-step original transductive controls at actual prefix costs and full budget."""
import argparse
from pathlib import Path

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import generation_guard
from scripts.a800_face_kitti_prefix_confirmation import OUT, PAIR, VIDEOS, PUBLIC, read
from scripts.a800_face_v6_fixed_kd import DEST as HISTORICAL, fit_case
from scripts.a800_face_prefix_pilot import V6

DEST = OUT/'fixed4800'
EXPECTED_CALLS = {'0005':473, '0011':974, '0013':796, '0019':2984}


def generate(v):
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    import torch
    guard=generation_guard()
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.15,0)
    plan=read(V6/'registration.json')
    spec=next(c for c in plan['cases'] if c['pair']==PAIR and c['evaluated_video']==v)
    if v=='0005':
        tasks=[]
        for view in ('FACE','SINGLE'):
            for budget in ('25','FULL'):
                d=read(HISTORICAL/'units'/PAIR/v/view/budget/'receipt.json')
                assert d['GT_open_attempts']==0 and d['steps']==4800
                assert d['logical_budget']==(EXPECTED_CALLS[v] if budget=='25' else spec['logical_budget'])
                tasks.extend([dict(t,method=t['method'].replace('_25','_ACTUAL25')) for t in d['tasks']])
    else:
        tasks=fit_case(spec,plan['hyperparams'],('ACTUAL25','FULL'),guard,destination=DEST,
                       extra_budgets={'ACTUAL25':EXPECTED_CALLS[v]})
    assert len(tasks)==8 and not guard
    atomic_json(DEST/(v+'_sealed.json'), dict(tasks=tasks,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    tasks=[t for v in VIDEOS for t in read(DEST/(v+'_sealed.json'))['tasks']]
    atomic_json(DEST/'all_sealed_before_GT.json',dict(tasks=tasks,GT_open_attempts=0))
    evaluate_many(tasks,max_workers=10)
    result={k.split('/',1)[1]:r['HOTA'] for k,r in pool(tasks).items()}
    videos={v:{t['method']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
               for t in tasks if t['video']==v} for v in VIDEOS}
    atomic_json(PUBLIC/'face_kitti_prefix_historical_KD_20261130.json',dict(pooled=result,videos=videos,
                protocol='original whole-video features, historical auxiliary events, 9352 dimensions, 4800 steps; transductive'))
    print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    p.add_argument('--video',choices=VIDEOS)
    a=p.parse_args()
    if a.phase=='generate':
        generate(a.video)
    else:
        evaluate()
