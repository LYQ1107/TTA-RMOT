"""Read out paid new observations against a same-query historical anchor."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import log
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_revisit_spread as parent

OUT = parent.OUT.with_name('face_prior_anchor_20261204')
ARMS = ('RANK_ONCE','RANK_HOLD')
METHODS = ('OLD_FIXED', *ARMS)
gaze, official, ledger = parent.gaze, parent.official, parent.ledger
read, write, pin, verify = parent.read, parent.write, parent.pin, parent.verify


def logits(p):
    return logit(np.clip(p,1e-6,1-1e-6))


def forecasts(obs, base, roots, by_frame, fps):
    directions = {a:base.copy() for a in ARMS}
    swaps = {a:[] for a in ARMS}
    counts = Counter()
    memory, active, last = {}, {}, {}
    for t,cols in gaze.by_frame(obs).items():
        here = {int(obs[j,1]): j for j in cols}
        live = {k for k in here if last.get(k)==t-1}
        memory = {x:h for x,h in memory.items() if x[1] in live and t-h[0]<=fps}
        paid = by_frame.get(t,{})
        root = roots.get(t,{})
        completed = set(paid)|set(root)
        active = {k:z for k,z in active.items() if t-z[0]<fps
                  and all(i in live and (k[0],i) not in completed for i in k[1:])}
        now = []
        for (q,k), (previous_id,score) in sorted(paid.items()):
            if previous_id is None:
                continue
            counts['new_questions']+=1
            anchor = memory.get((q,previous_id))
            if anchor is None:
                continue
            counts['past_anchor'] += 1
            if (q,k) in root or (q,previous_id) in root:
                continue
            at, past = anchor
            assert at<t and previous_id in live
            gap = float(logits(score)-logits(past))
            if abs(gap)<log(2.) or max(score,past)<.5:
                continue
            counts['qualified'] += 1
            better,worse = (k,previous_id) if gap>0 else (previous_id,k)
            row = (t,q,better,worse,abs(gap),at,score,past)
            now.append(row)
            active[q,min(better,worse),max(better,worse)] = row
        for a, moves in zip(ARMS,(now,list(active.values())),strict=True):
            already = set()
            for note in sorted(moves,key=lambda z:(-z[4],z[1],z[2],z[3])):
                at,q,yes,no,*_ = note
                hi,lo = here[yes],here[no]
                if ((q,yes) in already or (q,no) in already or
                        (q,yes) in root or (q,no) in root or
                        base[q,hi] or not base[q,lo]):
                    continue
                directions[a][q,hi] = True
                directions[a][q,lo] = False
                already.update(((q,yes),(q,no)))
                swaps[a].append((t,*note))
            np.testing.assert_array_equal(directions[a][:,cols].sum(1),base[:,cols].sum(1))
        for cell,(_,score) in paid.items():
            if cell not in root:
                memory[cell] = (t,score)
        for cell,score in root.items():
            memory[cell] = (t,score)
        for k in here:
            last[k]=t
    return directions, swaps, counts


def contract():
    obs = np.array([[t,k] for t in (1,2,3,4,6) for k in (1,2)])
    base = (obs[:,1]==1)[None,:]
    tape = {2:{(0,2):(1,.9)}}
    labels = {1:{(0,1):.1},4:{(0,1):.9}}
    masks,events,info = forecasts(obs,base,labels,tape,4)
    assert [x[0] for x in events['RANK_ONCE']]==[2]
    assert [x[0] for x in events['RANK_HOLD']]==[2,3]
    assert info==dict(new_questions=1,past_anchor=1,qualified=1)
    head = obs[:,0]<=2
    short,_,_ = forecasts(obs[head],base[:,head],labels,tape,4)
    for a in ARMS:
        np.testing.assert_array_equal(short[a],masks[a][:,head])
    print('PASS old answer only, no same-frame borrowing, direct reset, prefix and fixed counts',flush=True)


def causal_tape(s, real, archive):
    fresh = {(r['t'],r['slot']):r for r in real}
    history = defaultdict(dict)
    for item in s:
        t,k = item['t'],item['k']
        q = item['queries']
        prior = None
        if item['moved']:
            r = fresh[t,item['slot']]
            assert (r['t'],r['k'],r['queries'])==(t,k,q)
            probs = expit(2*logits(r['clean'])-logits(r['foil']))
            prior = item['source_k']
        else:
            row = archive[t,k]
            assert row['queries']==q
            probs = parent.focus.scores(row)['FOCUS_VCD']
        for qry, z in zip(q,probs,strict=True):
            cell = qry,k
            assert cell not in history[t]
            history[t][cell] = prior,float(z)
    return history


def run_unit(stamp):
    guard = gaze.generation_guard()
    frozen = verify(stamp)
    ev = verify(frozen['audit']['source'])
    plan = verify(ev['plan'])
    key = frozen['key']
    assert key==plan['key'] and not ev['GT_open_attempts']
    d,v = key.split('/')
    _,md,obs,_,_,_,_,fps,books,roots,mid = parent.setup(key,plan['basis'])
    base_path = frozen['tasks']['SPREAD_FIXED']
    base_sha = frozen['pins']['SPREAD_FIXED']
    base = official.fair.source_mask(base_path,base_sha,md)
    tape = causal_tape(plan['schedules']['SPREAD'],ev['arms']['SPREAD']['answers'],books['focus'])
    head = obs[:,0]<=mid
    masks,swaps,counts = forecasts(obs,base,roots,tape,fps)
    inner,prior_swaps,_ = forecasts(obs[head],base[:,head],roots,tape,fps)
    folder = OUT/'tracking'/'masks'/key
    origin = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=base_sha)
    tasks = {'BASE':base_path,'OLD_FIXED':frozen['tasks']['OLD_FIXED']}
    for a in ARMS:
        np.testing.assert_array_equal(masks[a][:,head],inner[a])
        assert [z for z in swaps[a] if z[0]<=mid]==prior_swaps[a]
        tasks[a] = (base_path if not swaps[a] else official.compact.save_mask(
                    folder/a,md,masks[a].ravel(),origin,a,base_path))
    assert not guard
    print('SEALED',key,dict(counts),{a:len(v) for a,v in swaps.items()},flush=True)
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(source=stamp,counts=counts,
                         swaps=swaps,costs={},prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    src = parent.OUT/'tracking'/'before_GT.json'
    p = read(src)
    assert not p['GT_open_attempts'] and p['totals']==dict(videos=8,queries=1724)
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(run_unit,p['units'].items()))
    assert len(units)==8 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=p['totals'],
          sources=dict(map(pin,(src,OUT/'PROTOCOL.md'))),seconds=perf_counter()-start,GT_open_attempts=0))


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    r = official.evaluate(folder,methods=METHODS,expected_units=8,
                          comparisons=[(a,'BASE') for a in ARMS],
                          aggregate_existing=(folder/'official_receipts.json').exists())
    m = r['metrics']['native']
    gate = {a:all(x[a]['HOTA']>max(x[k]['HOTA'] for k in ('BASE','OLD_FIXED')) for x in m.values())
            for a in ARMS}
    print('OFFICIAL', {d:{a:x['HOTA'] for a,x in z.items()} for d,z in m.items()},'gate',gate,flush=True)
    write(OUT/'RESULT.json',dict(result=r, gate=gate, predictions=pin(folder/'before_GT.json')))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
