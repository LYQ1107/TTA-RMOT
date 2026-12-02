"""Post-seal audit of candidate ordering at individually registered depths."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts import a800_face_layer_arbitration as study
from scripts.a800_face_proxy_risk import truth


def main():
    live,bank = study.live,study.bank
    source = study.OUT/'before_GT.json'
    sealed = bank.read(source)
    measured = bank.read(bank.PUBLIC/f'{study.NAME}.json')
    assert measured['seal']==live.sha(source) and not sealed['GT_open_attempts']
    per_video = defaultdict(Counter)
    fallback = defaultdict(Counter)
    by_target = {}
    depths = None
    for filename,h in sealed['files'].items():
        path = Path(filename)
        assert live.sha(path)==h
        data = bank.read(path)
        depths = depths or data['depths'][:-1]
        assert depths==data['depths'][:-1]
        for row in data['rows']:
            d,t,v = (row[k] for k in ('direction','target','video'))
            if (t,v) not in by_target:
                md = live.subset_metadata(t,v)
                by_target[t,v] = truth(md,t,v)
            target = by_target[t,v][row['q_index'],row['columns']]
            baseline = np.asarray(row['readouts']['FINAL'])
            late = np.asarray(row['readouts']['LATE_CONTRAST'])
            shifted = baseline-2.
            raw_error = np.square(expit(baseline)-target)
            late_error = np.square(expit(late)-target)
            shift_error = np.square(expit(shifted)-target)
            fallback[d].update(n=len(target),positive=int(target.sum()),
                exact_minus_two=int((shifted==late).sum()),
                sign_difference_vs_minus_two=int(((late>0)!=(shifted>0)).sum()),
                late_rank_difference=int(np.sign(late[0]-late[1])!=np.sign(baseline[0]-baseline[1])),
                raw_positive_Brier=float(raw_error[target].sum()),raw_negative_Brier=float(raw_error[~target].sum()),
                late_positive_Brier=float(late_error[target].sum()),late_negative_Brier=float(late_error[~target].sum()),
                shift_positive_Brier=float(shift_error[target].sum()),shift_negative_Brier=float(shift_error[~target].sum()),
                negative_repair=int(((baseline>0)&(late<=0)&~target).sum()),
                positive_loss=int(((baseline>0)&(late<=0)&target).sum()),
                negative_spoil=int(((baseline<=0)&(late>0)&~target).sum()),
                positive_repair=int(((baseline<=0)&(late>0)&target).sum()))
            if int(target.sum())!=1:
                continue
            ordered = [int(np.argmax(target)),int(np.argmin(target))]
            x = np.asarray(row['layer_logits'])
            margin = x[...,0]-x[...,1]
            early = np.diff(margin[:,ordered],axis=1)[:,0]<0
            final = np.asarray(row['readouts']['FINAL'])[ordered]
            right = bool(final[0]>final[1])
            wrong = bool(final[0]<final[1])
            result = per_video[d,v]
            result.update(mixed=1,final_right=int(right),final_wrong=int(wrong),
                early_any_if_final_wrong=int(wrong and early.any()),
                early_majority_if_final_wrong=int(wrong and early.sum()>=2),
                early_any_if_final_right=int(right and early.any()),
                early_majority_wrong_if_final_right=int(right and early.sum()<2),
                reachable_if_final_wrong=int(wrong and final[1]-final[0]<2.))
            for depth,hit in zip(depths,early,strict=True):
                result[f'layer_{depth}_right'] += int(hit)
    merged = defaultdict(Counter)
    for (d,_),record in per_video.items():
        merged[d].update(record)
    bank.atomic_json(bank.PUBLIC/'face_layer_capacity_20261202.json',dict(
        prediction_seal=live.sha(source),directions=merged,
        units={f'{d}/{v}':row for (d,v),row in per_video.items()}, depths=depths,
        constant_shift_comparator=fallback,
        note='Individual-depth success and the constant logit shift are post-seal diagnostics. No outcome selects a readout.'))
    print(dict(merged),flush=True)
    print(dict(fallback),flush=True)


if __name__ == '__main__':
    main()
