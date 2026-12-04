"""Factorial replay of paid new roots, whole phrases, and atomic answers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

import a800_face_paid_panel_transfer_eval as parent

OUT = Path('/dev/shm/face_transfer_signal_factorial_20261204')
PAID = parent.OUT
gaze, official, decoder = parent.gaze, parent.official, parent.decoder
read, write, verify, pin, sha = parent.read, parent.write, parent.verify, parent.pin, parent.sha
CELLS = tuple(''.join(map(str, setting)) for setting in product((0,1), repeat=3))
METHODS = ('DEBIT', 'RANK', *CELLS)
FACTORS = ('ROOT', 'WHOLE', 'ATOM')


def active_answers(keep, move, old_purchases, old_sub):
    purchases = {t:r for t,r in old_purchases.items() if t not in move}
    supplements = {t:r for t,r in old_sub.items() if t not in move}
    used = Counter()
    for t, record in move.items():
        new = record['RANK']
        if keep[0] == '1':
            purchases[t] = dict(t=t, k=new['k'], queries=new['root'], prob=new['root_scores'])
            used['roots'] += len(new['root'])
        if '1' in keep[1:]:
            row = dict(new)
            for idx, kind in enumerate(('whole', 'atom'), 1):
                if keep[idx] == '0':
                    row[kind], row[kind+'_scores'] = [], []
            if row['whole'] or row['atom'] or keep == '111':
                supplements[t] = row
                used['whole'] += len(row['whole'])
                used['atoms'] += len(row['atom'])
    return purchases, supplements, used


def decode(key, mask, raw, obs, kinds, types, clauses, text, roots, purchases, supplements, fps, memory):
    selected = parent.crop.replay(obs, mask, raw, purchases, roots, fps)['CROP_10']
    paid = {t: [(q, r['k'], p) for q,p in zip(r['queries'], r['prob'], strict=True)]
            for t,r in purchases.items()}
    output, stats = decoder.readout(key, obs, selected, raw, kinds, types, clauses,
                                    text, roots, paid, supplements, fps, memory)
    return output['MIXED_RSI'], stats


def test():
    old = {1:{'k':1}, 2:{'k':2}}
    r = {1:{'RANK':dict(t=1,k=3,root=[0],root_scores=[.9],whole=[1],
                        whole_scores=[.1],atom=['car'],atom_scores=[.9])}}
    a,b,_ = active_answers('000',r,old,old)
    assert set(a) == set(b) == {2}
    a,b,n = active_answers('110',r,old,old)
    assert a[1]['k'] == 3 and b[1]['atom'] == [] and n == dict(roots=1,whole=1,atoms=0)
    a,b,n = active_answers('001',r,old,old)
    assert set(a) == {2} and b[1]['whole'] == [] and b[1]['atom'] == ['car']
    print('PASS root deletion, isolated channels and exact preserved-offer fallback', flush=True)


def unit(receipt, states):
    guard = gaze.generation_guard()
    re = verify(receipt)
    assert not re['GT_open_attempts']
    key = re['key']
    d, v = key.split('/')
    tasks = {m:re['tasks'][m] for m in ('BASE','DEBIT','RANK')}
    location = OUT/'tracking'/'masks'/key
    notes = {}
    if d in ('C2','C5'):
        src = re['audit']['source']
        _, _, old, target, _, md, obs, raw, kinds, roots, _, fps, supplements = parent.scan.follow.prev.audit.inputs(src)
        assert target == 'KITTI-V2'
        low, actual, _ = parent.original_ledger(old, md)
        marker = re['audit']['answers']
        move = {}
        if marker:
            proof = verify(marker)
            assert not proof['GT_open_attempts'] and verify(proof['plan'])['source'] == src
            move = {r['frame']:r for r in verify(proof['data'])}
        text, clauses, _, types = decoder.parent.text_bank(md, target)
        crop = obs[:, 0] <= (obs[:, 0].min() + obs[:, 0].max()) // 2
        refs = {m:official.fair.source_mask(tasks[m], re['pins'][m], md) for m in ('BASE', 'DEBIT', 'RANK')}
        context = dict(unit=dict(case=dict(pair=d,evaluated_video=v)), baseline_sha=re['pins']['DEBIT'])
        for cell, memory in states.items():
            prior = deepcopy(memory)
            buy, sup, used = active_answers(cell, move, actual, supplements)
            common = (types,clauses,text,roots,buy,sup,fps)
            mask, stat = decode(key, low, raw, obs, kinds, *common, memory)
            short, _ = decode(key, low[:,crop], raw[:,crop], obs[crop], kinds[crop], *common, prior)
            np.testing.assert_array_equal(short, mask[:,crop])
            if cell in ('000','111'):
                np.testing.assert_array_equal(mask, refs['DEBIT' if cell == '000' else 'RANK'])
            ref = next((name for name,z in refs.items() if np.array_equal(mask,z)), None)
            tasks[cell] = tasks[ref] if ref else official.compact.save_mask(
                location/cell, md, mask.ravel(), context, cell, tasks['DEBIT'])
            notes[cell] = dict(consumed=used, counts=stat, edits=int((mask != refs['DEBIT']).sum()))
    else:
        tasks.update(dict.fromkeys(CELLS,tasks['BASE']))
    assert not guard
    return official.seal(location, dict(key=key, tasks=tasks, audit=dict(source=receipt, prefix=True,
                                                                        counts=notes, costs={})))


def direction(records):
    states = {m:decoder.parent.Calibration() for m in CELLS}
    return [unit(stamp, states) for _,stamp in sorted(records)]


def generate():
    start = perf_counter()
    test()
    src = PAID/'tracking'/'before_GT.json'
    p = read(src)
    assert not p['GT_open_attempts'] and len(p['units']) == 148
    assert all(sha(Path(f)) == h for f,h in p['sources'].items())
    groups = defaultdict(list)
    for receipt in p['units'].items():
        key = verify(receipt)['key']
        groups[key[:2]].append((key, receipt))
    with ProcessPoolExecutor(6) as pool:
        units = dict(r for group in pool.map(direction, groups.values()) for r in group)
    assert len(units) == 148
    write(OUT/'tracking'/'before_GT.json', dict(units=units,GT_open_attempts=0,
          totals=dict(videos=148,queries=3506),seconds=perf_counter()-start,
          sources=dict(map(pin,(src,PAID/'RESULT.json',OUT/'PROTOCOL.md')))))
    print('SEALED FACTORIAL PAYLOAD',len(units),flush=True)


def assess(stamp):
    from scripts.a800_face_proxy_risk import truth

    result = verify(stamp)
    d,v = result['key'].split('/')
    md = gaze.subset_metadata('KITTI-V2',v)
    y = truth(md,'KITTI-V2',v)
    base = official.fair.source_mask(result['tasks']['DEBIT'],result['pins']['DEBIT'],md)
    shifts = {}
    for m in CELLS:
        active = official.fair.source_mask(result['tasks'][m],result['pins'][m],md)
        gained, lost = active & ~base, base & ~active
        shifts[m] = dict(added_match=int((gained & y).sum()), removed_match=int((lost & y).sum()),
                         added_unmatched=int((gained & ~y).sum()), removed_unmatched=int((lost & ~y).sum()))
    return result['key'], dict(shifts=shifts, usage=result['audit']['counts'])


def contrasts(scores):
    values = {code: scores[code]['HOTA'] for code in CELLS}
    effect = {}
    for j, label in enumerate(FACTORS):
        effect[label] = float(np.mean([v for m,v in values.items() if m[j]=='1'])
                            - np.mean([v for m,v in values.items() if m[j]=='0']))
    for j,k in combinations(range(3), 2):
        estimate = lambda a,b: float(np.mean([v for m,v in values.items() if (m[j],m[k])==(a,b)]))
        effect[FACTORS[j]+'×'+FACTORS[k]] = estimate('1','1') - estimate('1','0') - estimate('0','1') + estimate('0','0')
    return effect


def evaluate():
    start = perf_counter()
    dst = OUT/'tracking'
    src = dst/'before_GT.json'
    p = read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f,h in p['sources'].items())
    r = official.evaluate(dst,methods=METHODS,expected_units=148,comparisons=[
          *((m,'BASE') for m in METHODS), *((m,'DEBIT') for m in CELLS)],
          aggregate_existing=(dst/'official_receipts.json').exists())
    scores = r['metrics']['native']
    means = {m:float(np.mean([a[m]['HOTA'] for a in scores.values()])) for m in ('BASE',*METHODS)}
    old = read(PAID/'RESULT.json')['means']
    assert all(abs(means[m]-old[m])<1e-10 for m in ('BASE','DEBIT','RANK'))
    assert abs(means['000']-means['DEBIT'])<1e-10 and abs(means['111']-means['RANK'])<1e-10
    stamps = [stamp for stamp in p['units'].items() if verify(stamp)['key'][:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        detail = dict(pool.map(assess,stamps))
    assert len(detail)==8
    effects = {d:contrasts(a) for d,a in scores.items()}
    average = {factor:float(np.mean([a[factor] for a in effects.values()])) for factor in effects['C2']}
    passed = [m for m in CELLS if means[m]-means['BASE']>=.10 and
              all(scores[d][m]['HOTA']>scores[d]['BASE']['HOTA'] for d in ('C2','C5'))]
    write(OUT/'RESULT.json', dict(means=means,effects=effects,macro_effects=average,passed=passed,
          official=r,detail=detail,seconds=perf_counter()-start,teacher_calls=0,gpu_calls=0,
          sources=dict(map(pin,(src,dst/'official_receipts.json',OUT/'PROTOCOL.md')))))
    print('CHANNEL FACTORIAL',means,'PASS',passed,flush=True)


if __name__ == '__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('generate','evaluate'))
    a=p.parse_args()
    globals()[a.stage]()
