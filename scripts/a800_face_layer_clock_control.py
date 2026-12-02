"""Post-seal constant-shift control on the older acquisition ledger."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_layer_arbitration as study
from scripts.a800_face_proxy_risk import truth


def main():
    live,bank = study.live,study.bank
    source = study.OUT/'before_GT.json'
    seal = bank.read(source)
    planfile = study.OUT/'plan.json'
    assert live.sha(planfile)==seal['plan'] and not seal['GT_open_attempts']
    plan = bank.read(planfile)
    excluded = defaultdict(set)
    for group in plan['groups']:
        c = group['case']
        excluded[c['target'],c['evaluated_video']].update(r['frame'] for r in group['rows'])
    pins, sha = study.pins()
    assert sha==plan['clock']
    result = defaultdict(Counter)
    units, labels = {},{}
    weight = np.exp(-2.)
    for (d,v),receipt in sorted(pins.items()):
        _,target = bank.PAIRS[d]
        md = live.subset_metadata(target,v)
        if (target,v) not in labels:
            labels[target,v] = truth(md,target,v)
        y = labels[target,v]
        frame_codes = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        queries = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
        f = Path(receipt['journal'])
        assert live.sha(f)==receipt['journal_sha']
        rows = bank.read(f)
        keep = [r for r in rows if r['frame_id'] not in excluded[target,v]]
        if not keep:
            counts = Counter(excluded=len(rows))
        else:
            addresses = [(queries[r['query_id']],frame_codes[r['frame_id'],r['track_id']]) for r in keep]
            indices = np.asarray(addresses)
            label = y[indices[:,0],indices[:,1]]
            prob = np.asarray([r['probability'] for r in keep])
            shifted = (prob*weight)/(1-prob+prob*weight)
            error = np.square(prob-label)
            err = np.square(shifted-label)
            counts = Counter(n=len(keep),excluded=len(rows)-len(keep),positive=int(label.sum()),
                before_tp=int((label&(prob>.5)).sum()),after_tp=int((label&(shifted>.5)).sum()),
                before_fp=int((~label&(prob>.5)).sum()),after_fp=int((~label&(shifted>.5)).sum()),
                before_positive_error=float(error[label].sum()),after_positive_error=float(err[label].sum()),
                before_negative_error=float(error[~label].sum()),after_negative_error=float(err[~label].sum()))
        units[f'{d}/{v}'] = counts
        result[d].update(counts)
    assert sum(x['n']+x['excluded'] for x in result.values())==14038
    bank.atomic_json(bank.PUBLIC/'face_layer_clock_control_20261202.json',dict(
        study_seal=live.sha(source),clock=sha,controls=result,units=units,excluded_scope='exact target, video, frame',
        all_DEV=True,GPU_calls=0,constant_shift=-2))
    print(dict(result),flush=True)


if __name__ == '__main__':
    main()
