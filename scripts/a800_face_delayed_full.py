"""Replay all original paid actions, verify B0 output equivalence and isolate the official evaluation."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import torch

from scripts.a800_face_delayed_online import OUT,unit,cases,generation_guard,read,file_sha,atomic_json,verify_predictions


def replay(c):
    torch.set_num_threads(1)
    unit(c,'B0',None,generation_guard())
    d=OUT/'online'/'B0'/c['pair']/c['evaluated_video']
    s=read(d/'sealed.json')
    assert s['GT_open_attempts']==s['actual_calls']==0
    for t in s['tasks']:verify_predictions(Path(t['folder']))
    return str(d),file_sha(d/'sealed.json'),s['tasks'],s['original_calls']


def main():
    with ProcessPoolExecutor(8) as pool:all_rows=list(pool.map(replay,sorted(cases(),key=lambda c:-c['logical_budget'])))
    tasks=[t for d,h,ts,n in all_rows for t in ts]
    assert len(tasks)==444 and sum(n for _,_,_,n in all_rows)==14038
    atomic_json(OUT/'full_B0_before_GT.json',dict(units={d:h for d,h,_,_ in all_rows},tasks=tasks,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'full_B0_eval.json',evaluate_many(tasks,max_workers=10))


if __name__=='__main__':main()

