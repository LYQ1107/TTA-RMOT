"""Audit available evidence and transport after the tracking masks were sealed."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import a800_face_direct_replay as r

s = r.s


def summarize(job):
    from scripts.a800_face_proxy_risk import truth
    saved = s.verify(job)
    a = saved['audit']
    key = saved['key']
    _, old, new, d, v, target, md, obs, _, base, _, _, roots, _ = r.evidence(
        key, a['design'], a['answers'], a['base'])
    gt = truth(md, target, v)
    sources = (r.events(s.verify(old['rows']), True), r.events(s.verify(new['rows']), False))
    stats = Counter(gt_rows=int(gt.sum()), base_missed=int((gt & ~base).sum()), base_bad=int((base & ~gt).sum()))
    ages = defaultdict(Counter)
    order = (('OLD', sources[0]), ('TREE', sources[1]))
    for method, tape in order:
        paid, factual = defaultdict(dict), defaultdict(dict)
        last, last_set = None, set()
        fps = s.archive.FPS[target]
        for t, cols in s.gaze.by_frame(obs).items():
            active = {int(obs[i, 1]): i for i in cols}
            if last is None or t != last + 1:
                paid.clear()
                factual.clear()
            else:
                for k in last_set - active.keys():
                    paid.pop(k, None)
                    factual.pop(k, None)
            last, last_set = t, set(active)
            for (q, k), p in tape.get(t, {}).items():
                paid[k][q] = (t, p)
                factual[k][q] = bool(gt[q, active[k]])
            for k, prior in paid.items():
                i = active[k]
                for q, (at, p) in list(prior.items()):
                    age = t - at
                    if age > fps:
                        del prior[q]
                        continue
                    if (q, k) in roots.get(t, ()):
                        continue
                    actual = bool(gt[q, i])
                    present = bool(base[q, i])
                    scope = 'point' if age == 0 else 'later'
                    status = 'strong_yes' if p >= .9 else 'strong_no' if p <= .1 else 'abstention'
                    before_gt = factual[k][q]
                    count = ages[method + '_' + scope]
                    count.update(observations=1, gt=int(actual), label_change=int(actual != before_gt),
                                 reachable_missed=int(actual and not present), reachable_bad=int(not actual and present))
                    cat = ages['_'.join((method, scope, status))]
                    cat.update(observations=1, gt=int(actual), label_change=int(actual != before_gt),
                               reachable_missed=int(actual and not present), reachable_bad=int(not actual and present))
                    if method == 'TREE' and age == 0 and (q, k) not in sources[0].get(t, {}):
                        unique = ages['TREE_new_point']
                        unique.update(observations=1, gt=int(actual),
                                      reachable_missed=int(actual and not present),
                                      reachable_bad=int(not actual and present))
                        ages['TREE_new_point_' + status].update(observations=1, gt=int(actual),
                                reachable_missed=int(actual and not present),
                                reachable_bad=int(not actual and present))
    return key, dict(counts=stats, ages=ages)


def main():
    sealed = s.OUT / 'tracking' / 'before_GT.json'
    plans = s.read(sealed)
    assert plans['totals'] == dict(videos=148, queries=3506) and not plans['GT_open_attempts']
    assert s.read(s.OUT / 'evidence.json')['passed']
    from scripts.a800_face_single_ledger import canonical_oracle
    canonical_oracle()
    with ProcessPoolExecutor(10) as pool:
        results = dict(pool.map(summarize, plans['units'].items()))
    domains = defaultdict(lambda: defaultdict(Counter))
    for key, record in results.items():
        out = domains[key.split('/')[0]]
        out['totals'].update(record['counts'])
        for name, counts in record['ages'].items():
            out[name].update(counts)
    s.write(s.OUT / 'SUPPORT.json', dict(predictions=s.pin(sealed), by_domain=domains, by_video=results))
    print('SEALED OFFLINE DIAGNOSTIC', len(results), flush=True)


if __name__ == '__main__':
    main()
