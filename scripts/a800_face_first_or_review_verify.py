"""Reconstruct every output with only its purchased replies and prediction metadata."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.active.presence_review_budget import MODES, actions, apply
from scripts.a800_face_first_or_review import OUT, PAIRS, by_frame, bank, live
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_roster_choice import mask_from_seal


def verify(job):
    root, h, two = job
    guard=bank.generation_guard()
    path=Path(root)
    d,v=path.parts[-2:]
    target=PAIRS[d][1]
    assert live.sha(path/'sealed.json')==h
    receipt=bank.read(path/'sealed.json')
    choices=bank.read(path/'choices.json')
    assert live.sha(path/'choices.json')==receipt['choices']
    assert not receipt['GT_open_attempts'] and len(two)==receipt['slots']
    meta=live.subset_metadata(target,v)
    ids={r['expression_id']:i for i,r in enumerate(meta['episodes'])}
    obs=np.array(meta['videos'][v]['observations'])
    frames=by_frame(obs)
    base=mask_from_seal(Path(receipt['parent']['folder']),meta)
    source, stamp=receipt['clock']
    assert live.sha(source)==stamp
    old=bank.read(Path(source))
    assert live.sha(old['journal'])==old['journal_sha']
    assert live.sha(Path(receipt['parent']['folder'])/'predictions_seal.json')==old['parent_sha']
    fixed={}
    for item in bank.read(Path(old['journal'])):
        fixed.setdefault((ids[item['query_id']],item['track_id']), item['frame_id'])
    counts=Counter()
    for t in receipt['tasks']:
        mode=t['method']
        paid=choices[mode]
        fresh=[dict(row,answers={x['role']:row['answers'][x['role']]})
               for row,x in zip(two,paid,strict=True)]
        assert actions(fresh,mode)==paid
        generated,_,edits=apply(base,obs,frames,fixed,paid,round(2.4*FPS[target]))
        actual=mask_from_seal(Path(t['folder']),meta)
        np.testing.assert_array_equal(actual,generated)
        for f,q,i,role in edits:
            assert f==obs[i,0] and f<fixed.get((q,int(obs[i,1])),np.inf)
            assert bool(base[q,frames[f]].any())==(role=='REVIEW')
        counts['rows']+=int(generated.size)
        counts['completed_arms']+=1
        counts['verified_replies']+=len(paid)
        counts['edits']+=int((generated!=base).sum())
        if mode=='FIRST':
            for ix in frames.values():
                counts['FIRST_multiple_on_empty_parent']+=int(((~base[:,ix].any(1))&(generated[:,ix].sum(1)>1)).sum())
    assert not guard
    return d,counts


def main():
    guard=bank.generation_guard()
    plan=OUT/'plan.json'
    p=bank.read(plan)
    teacher=OUT/'measured_before_GT.json'
    m=bank.read(teacher)
    prediction=OUT/'before_GT.json'
    a=bank.read(prediction)
    assert live.sha(plan)==m['plan'] and live.sha(teacher)==a['observations']
    samples={}
    for fn,h in m['files'].items():
        assert live.sha(fn)==h
        samples.update(bank.read(Path(fn))['packets'])
    data=[]
    for j,u in enumerate(p['units']):
        c=u['case']
        path=str(OUT/'units'/c['pair']/c['evaluated_video'])
        data.append((path,a['units'][path],samples.get(str(j),[])))
    result=defaultdict(Counter)
    with ProcessPoolExecutor(8) as pool:
        for d,r in pool.map(verify,data):
            result[d].update(r)
    assert not guard and sum(r['completed_arms'] for r in result.values())==148*len(MODES)
    bank.atomic_json(OUT/'causal_validation.json',dict(prediction=live.sha(prediction),details=result,
                     GT_open_attempts=0,all_unselected_replies_removed=True))
    print('verified selected-reply-only replay for all 592 predictions',flush=True)


if __name__=='__main__':
    main()
