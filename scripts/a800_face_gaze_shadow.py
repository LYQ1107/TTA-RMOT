"""Replay the actual closed loop and measure when the verification bonus decided the last slot."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from scripts.a800_face_conditional_transfer import OUT,PUBLIC,VIDEO,FEATURES,PAIRS,VerifiedGaze,atomic_json,cases,read,file_sha,validate_unit,stream,generation_guard


class Shadow(VerifiedGaze):
    def __init__(self,*args):
        super().__init__(*args,device='cpu')
        self.with_without=[]

    def last_slot(self,risk,bonus):
        choice=super().last_slot(risk,bonus)
        self.with_without.append((choice,int(np.argmax(risk))))
        return choice


def one(case):
    guard=generation_guard()
    pair,v=case['pair'],case['evaluated_video']
    target=PAIRS[pair][1]
    path=OUT/'pilot'/pair/v
    unit=validate_unit(path)
    journal=[json.loads(s) for s in (path/'answers.jsonl').read_text().splitlines()]
    state=[]
    def make(*args):
        model=Shadow(*args)
        state.append(model)
        return model
    scores,_,stats=stream(case,None,path,journal=journal,ranker_class=make,external_budget=False,feature_root=FEATURES)
    assert stats['actual_calls']==unit['calls']==len(journal)
    s,=state
    assert len(s.with_without)==unit['proposals'] and s.replaced==unit['replaced']
    # Reading our own previously sealed outputs is allowed, GT remains unavailable.
    from scripts.a100_factor_rsi_primary_quality import subset_metadata
    md=subset_metadata(target,v)
    task=next(t for t in unit['tasks'] if t['method']=='VERIFIED')
    eps=read(Path(task['folder'])/'predictions_seal.json')['episodes']
    lines=md['videos'][v]['lines']
    for idx,e in enumerate(eps):
        expected=[lines[j] for j in np.flatnonzero(scores[idx]>0)]
        assert expected==Path(e['prediction_path']).read_text().splitlines()
    assert not guard
    return pair,dict(video=v,calls=len(journal),eligible_slots=len(s.with_without),actual_different_from_incumbent=s.replaced,
        risk_only_different_from_incumbent=sum(b!=0 for a,b in s.with_without),
        verification_bonus_decisive=sum(a!=b for a,b in s.with_without),prediction_rows_identical=True,GT_open_attempts=0,
        journal_sha=unit['answers_sha'])


def main():
    tasks=[c for c in cases() if c['evaluated_video']==VIDEO[c['target']]]
    with ProcessPoolExecutor(6) as pool:
        rows=dict(pool.map(one,tasks))
    assert len(rows)==6
    atomic_json(PUBLIC/'face_gaze_shadow_20261201.json',dict(results=rows,new_teacher_calls=0,
        interpretation='Conditional on the actual candidate shortlist and actual history; no counterfactual trajectory is scored.'))


if __name__=='__main__':
    main()
