"""After sealing, measure predicate overlap and direct score cancellation on fixed candidates."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.active.sibling_contrast import FAMILIES, residual, rivals
from scripts.a800_face_proxy_risk import truth
from scripts import a800_face_sibling_contrast as trial


def fixed_score_quality(task):
    stamp, case = task
    d,t,v = case['pair'],case['target'],case['evaluated_video']
    text_file = Path(case['temporal_queries'])
    assert trial.live.sha(text_file)==stamp['text']
    md = trial.live.subset_metadata(t,v)
    query_rows = trial.bank.read(text_file)['queries']
    q, peers, group = rivals([x['query_text'] for x in query_rows])
    stats = defaultdict(Counter)
    if not len(q):
        return d, {}
    observations = md['videos'][v]['observations']
    labels = truth(md,t,v)
    orig = trial.native_scores(d,v,md)
    y = labels[q]
    shared = np.stack([labels[np.concatenate(a)].any(axis=0) for a in peers])
    for j, family in enumerate(FAMILIES):
        subset = group==j
        a,b = y[subset],shared[subset]
        stats[family].update(eligible=int(a.size),positive=int(a.sum()),both=int((a&b).sum()),
                             neither=int((~a&~b).sum()),alternative_only=int((~a&b).sum()))
    for columns in trial.frame_index(np.asarray(observations)).values():
        values = orig[:,columns]
        targets = y[:,columns]
        mixed = targets.any(axis=1) & ~targets.all(axis=1)
        if not mixed.any():
            continue
        base = values[q][mixed]
        offsets = residual(values,[r for r,take in zip(peers,mixed,strict=True) if take])
        alternative = base-offsets
        eligible_targets = targets[mixed]
        wanted = eligible_targets[:,:,None]&~eligible_targets[:,None,:]
        ns = wanted.sum((1,2))
        correct = lambda x: ((np.sign(x[:,:,None]-x[:,None,:])+1)*.5*wanted).sum((1,2))/ns
        old,new = correct(base),correct(alternative)
        for j,name in enumerate(FAMILIES):
            use = group[mixed]==j
            stats[name].update(lists=int(use.sum()),source_AUC_sum=float(old[use].sum()),
                               contrasted_AUC_sum=float(new[use].sum()))
    return d, dict(stats)


def main():
    b = trial.bank
    manifest_path = trial.OUT/'before_GT.json'
    master = b.read(manifest_path)
    assert master['gt']==0 and len(master['units'])==148 and len(master['tasks'])==740
    by_key = {(c['pair'],c['evaluated_video']):c for c in trial.live.cohort('full')}
    jobs = []
    for name,h in master['units'].items():
        root = Path(name)
        receipt = root/'sealed.json'
        assert trial.live.sha(receipt)==h
        jobs.append((b.read(receipt),by_key[tuple(root.parts[-2:])]))
    totals = defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(12) as pool:
        for direction,rows in pool.map(fixed_score_quality,jobs):
            for kind,metrics in rows.items():
                totals[direction][kind].update(metrics)
    out = b.PUBLIC/(trial.NAME+'_attribution.json')
    b.atomic_json(out, dict(input_seal=trial.live.sha(manifest_path),directions=totals,offline_only=True))
    for d,x in sorted(totals.items()):
        print(d,{k:dict(v) for k,v in x.items()},flush=True)


if __name__ == '__main__':
    main()
