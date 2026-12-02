"""GT-free capacity audit of the sealed evidence-survival readouts."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from flex_uda.active.evidence_survival import HORIZON, READOUTS
from scripts import a800_face_evidence_survival as study

bank = study.bank
live = study.live


def inspect_unit(task):
    root, digest, pin = task
    guard = bank.generation_guard()
    root = Path(root)
    assert live.sha(root / 'sealed.json') == digest
    receipt = bank.read(root / 'sealed.json')
    d, v = root.parts[-2:]
    _, target = bank.PAIRS[d]
    md = live.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    p = Path(pin['journal'])
    assert live.sha(p) == receipt['journal_sha'] == pin['journal_sha']
    original = Path(receipt['parent']['folder'])
    assert live.sha(original / 'predictions_seal.json') == receipt['parent_sha']
    original = study.mask_from_seal(original,md)
    margin = np.clip(study.native_scores(d,v,md),-3.,3.)
    fps = study.FPS[target]
    by_track = defaultdict(list)
    for i,(_,t) in enumerate(obs):
        by_track[t].append(i)
    paid = defaultdict(list)
    for r in bank.read(p):
        paid[ids[r['query_id']],r['track_id']].append((r['frame_id'],r['probability']))
    expected = original.copy()
    counts = Counter()
    cut = logit(.8)
    for (q,t),events in paid.items():
        ix = np.array(sorted(by_track[t],key=lambda i:obs[i,0]))
        frame = obs[ix,0]
        episode = np.r_[0,np.cumsum(2*np.diff(frame)>fps)]
        event_pos = np.searchsorted(frame,np.array(events)[:,0])
        for j,(p0,y) in enumerate(events):
            anchor = event_pos[j]
            end = event_pos[j+1] if j+1<len(events) else len(ix)
            a = np.arange(anchor+1,end)
            a = a[(frame[a]-p0<=fps*HORIZON)&(episode[a]==episode[anchor])]
            c = ix[a]
            m = margin[q,c]
            native = m>0
            yes = y>.5
            opposite = (native!=yes)
            conflict = opposite & (original[q,c]!=yes)
            capacity = conflict & (np.abs(m)+cut<=4.)
            correction = np.clip(logit(np.clip(y,.02,.98))-margin[q,ix[anchor]],-4.,4.)
            posterior = expit(m+correction)
            chosen = conflict & ((posterior>=.8)|(posterior<=.2)) & ((posterior>.5)==yes)
            expected[q,c[chosen]] = yes
            counts.update(covered=len(c),opposite_source=int(opposite.sum()),
                          opposite_source_and_parent=int(conflict.sum()),bounded_capacity=int(capacity.sum()),
                          hold_writes=int(chosen.sum()))
    output = {}
    upper = expected != original
    for method in READOUTS:
        src = root / method
        assert live.sha(src / 'predictions_seal.json') == receipt['outputs'][method]['seal']
        actual = study.mask_from_seal(src,md)
        if method=='HOLD':
            np.testing.assert_array_equal(expected,actual)
        changed = actual!=original
        assert not (changed&~upper).any()
        output[method] = int(changed.sum())
    assert not guard
    return d,v,dict(counts),output


def main():
    guard = bank.generation_guard()
    path = study.OUT/'before_GT.json'
    sealed = bank.read(path)
    actions, clock = study.pins()
    assert not sealed['gt'] and clock == sealed['clock']
    items = [(p,h,actions[tuple(Path(p).parts[-2:])]) for p,h in sealed['units'].items()]
    with ProcessPoolExecutor(12) as pool:
        outputs = list(pool.map(inspect_unit,items))
    totals = defaultdict(Counter)
    for d,v,counts,run in outputs:
        totals[d].update(counts)
        totals[d].update({m+'_sealed_edits':n for m,n in run.items()})
    assert len(outputs)==148 and not guard
    bank.atomic_json(bank.PUBLIC/'face_evidence_survival_bound_20261202.json',dict(
        source=live.sha(path),gt=0,directions=totals,units=outputs))
    print(dict(totals),flush=True)


if __name__ == '__main__':
    main()
