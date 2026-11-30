"""Measure active-selection stability after recomputing raw descriptors without later frames."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard
from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
from scripts.a800_face_frame_appearance import OUT as FEATURE_ROOT
from scripts.a800_face_stream25 import DirectSchur,cases,read,PUBLIC,stream
from scripts.a800_face_stream25_kd import FRESH
from scripts.a800_face_prefix_pilot import CASES


class DifferentQuestion(Exception):
    pass


class ExactAnswers:
    def __init__(self,rows):
        self.rows=rows
        self.matched=0
        self.difference=None
    def ask(self,spec,requests):
        result=[]
        for req in requests:
            r=self.rows[self.matched]
            if any(req[k]!=r[k] for k in req):
                self.difference=dict(at=self.matched,expected={k:r[k] for k in req},new=req)
                raise DifferentQuestion
            self.matched+=1
            result.append(dict(yes_probability=r['probability'],request_id=r['key'],cache_hit=True,
                               clip=dict(causal_frames=r['causal_frames'])))
        return result


def run():
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    guard=generation_guard()
    outputs={}
    for pair,v in CASES:
        case=next(c for c in cases() if (c['pair'],c['evaluated_video'])==(pair,v))
        p=FRESH/pair/v
        rec=read(p/'sealed.json')
        assert rec['fresh_same_frame'] and file_sha(p/'answers.jsonl')==rec['answers_sha']
        rows=[json.loads(l) for l in (p/'answers.jsonl').read_text().splitlines()]
        teacher=ExactAnswers(rows)
        old=np.load(p/'scores.npy',mmap_mode='r')
        result=dict(reextraction=read(FEATURE_ROOT/case['target']/v/'receipt.json'),full_calls=len(rows))
        try:
            scores,_,_=stream(case,teacher,p,ranker_class=DirectSchur,external_budget=False,feature_root=FEATURE_ROOT)
            assert teacher.matched==len(rows)
            result.update(max_score_error=float(np.max(np.abs(scores-old))),output_flips=int(np.count_nonzero((scores>0)!=(old>0))))
        except DifferentQuestion:
            result.update(first_different_question=teacher.difference)
        result.update(matched_prefix=teacher.matched,GT_open_attempts=len(guard))
        outputs[pair]=result
    assert not guard
    atomic_json(PUBLIC/'face_frame_appearance_replay_20261130.json',outputs)
    print(json.dumps(outputs),flush=True)


if __name__=='__main__':
    run()
