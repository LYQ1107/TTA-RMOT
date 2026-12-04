"""Remove code and displayed-object bias using completed historical permutation blocks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from scripts import a800_face_joint_roster as joint

OUT = joint.OUT.with_name('face_causal_codebook_20261204')
ARMS = ('LETTER','LETTER_VIEW')
METHODS = ('JOINT_NATIVE','JOINT_FIXED','DOUBLE_NATIVE','DOUBLE_RANK',
           *(a+b for a in ARMS for b in ('','_FIXED','_RANK')))
gaze,official,ledger = joint.gaze,joint.official,joint.ledger
read,write,pin,verify = joint.read,joint.write,joint.pin,joint.verify


def log_letters(row):
    p = np.asarray(row['p'])
    displayed = p[:,[0,2,1,3]] if row['swap'] else p
    scores = np.log(np.maximum(displayed[:,row['code']],1e-12))
    return scores-scores.mean(1,keepdims=True)


def restore_displayed(logp, code):
    out = np.zeros_like(logp)
    out[:,code] = logp
    return out


def block_bias(block):
    assert len(block)==8 and len({(r['swap'],tuple(r['code'])) for r in block})==8
    scores = [log_letters(row) for row in block]
    letters = np.concatenate(scores).mean(0)
    residual = np.concatenate([restore_displayed(s-letters, r['code'])
                               for r,s in zip(block,scores,strict=True)])
    position = float((residual[:,1]-residual[:,2]).mean())
    return letters,position


def parts(notes):
    measured = {a:[] for a in ARMS}
    frames = []
    pending = []
    used_letters = np.zeros(4)
    used_position = 0.
    count = 0
    for t,rows in groupby(notes,key=lambda z:z['t']):
        current = list(rows)
        letters = np.clip(used_letters/(count+4),-np.log(4.),np.log(4.))
        position = float(np.clip(used_position/(count+4),-np.log(4.),np.log(4.)))
        frames.append(dict(t=t,groups=count,letter=letters.tolist(),position=position))
        for row in current:
            z = restore_displayed(log_letters(row)-letters,row['code'])
            two = z+np.array([0,-position/2,position/2,0])
            for arm,scores in zip(ARMS,(z,two),strict=True):
                proposal = softmax(scores,axis=1)
                if row['swap']:
                    proposal = proposal[:,[0,2,1,3]]
                measured[arm].append(dict(row,p=proposal.tolist()))
        for row in current:
            pending.append(row)
            if len(pending)==8:
                add,angle = block_bias(pending)
                used_letters += add
                used_position += angle
                count += 1
                pending.clear()
    return measured,frames


def contract():
    rogue = np.array([.2,-.4,.1,.1])
    bias = .6
    p = np.tile(np.array([0.,bias/2,-bias/2,0.]),(8,1))
    block = []
    for i in range(8):
        flip,code = joint.assignment(i)
        v = joint.restore(softmax(p[:,code]+rogue,axis=1),flip,code)
        block.append(dict(t=i//2, p=v.tolist(),swap=flip,code=code))
    found, view = block_bias(block)
    np.testing.assert_allclose(found,rogue,atol=1e-14)
    np.testing.assert_allclose(view,bias,atol=1e-14)
    next_ = dict(block[0],t=4)
    both,axis = parts(block+[next_])
    pre,before = parts(block[:6])
    assert axis[3]['groups']==0 and axis[4]['groups']==1
    assert all(pre[a]==both[a][:6] for a in ARMS) and before==axis[:3]
    print('PASS recovered synthetic letter/view bias and prior-frame-only block updates',flush=True)


def worker(job):
    stamped,source_parent,raw_prediction = job
    guard = gaze.generation_guard()
    raw = verify(stamped)
    p = verify(raw['source'])
    committed = verify(raw_prediction)
    key = raw['key']
    assert committed['audit']['source']==stamped and not raw['GT_open_attempts']
    branch = verify(p['parent'])
    plan = verify(branch['plan'])
    tmax = plan['mid']
    fixed,old = parts(raw['notes'])
    head,prior = parts([row for row in raw['notes'] if row['t']<=tmax])
    assert all(head[a]==[r for r in fixed[a] if r['t']<=tmax] for a in ARMS)
    assert prior==[x for x in old if x['t']<=tmax]
    tasks = {a:committed['tasks'][a] for a in ('BASE','JOINT_NATIVE','JOINT_FIXED',
                                             'DOUBLE_NATIVE','DOUBLE_RANK')}
    audits = {}
    charged = {}
    for a,pred in fixed.items():
        location = OUT/a/'evidence'/key/'sealed.json'
        write(location,dict(raw,notes=pred,transformed_from=stamped,calibration=old))
        receipt = pin(location)
        with patch.object(joint,'OUT',OUT/'tracking'/'arms'/a):
            data = verify(joint.decode_unit((receipt,source_parent)))
        for name,src in zip((a,a+'_FIXED',a+'_RANK'),('JOINT_NATIVE','JOINT_FIXED','JOINT_RANK'),strict=True):
            tasks[name] = data['tasks'][src]
        audits[a] = data['audit']['counts']
        charged[a] = receipt
    # Distinct arms can produce identical compact receipts. Reuse one physical
    # task so the vendor finalizers never write the same digest's scratch CSV twice.
    canonical = {}
    for name, task in tasks.items():
        digest = joint.pair.focus.sha(official.stamp_for(task))
        tasks[name] = canonical.setdefault(digest,task)
    assert not guard
    folder = OUT/'tracking'/'masks'/key
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(costs={},counts={},
                            raw=stamped,prefix=True,support=audits,charged=charged)))


def generate():
    tick = perf_counter()
    guard = gaze.generation_guard()
    evidence = joint.OUT/'evidence.json'
    base = joint.OUT/'tracking'/'before_GT.json'
    before = joint.pair.OUT/'tracking'/'before_GT.json'
    u = read(evidence)
    raw,orig = map(ledger.sources,(base,before))
    assert not u['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(worker,[(f,orig[k],raw[k]) for k,f in u['units'].items()]))
    assert len(units)==8 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=8,queries=1724),
          sources=dict(map(pin,(evidence,base,before,OUT/'PROTOCOL.md'))),seconds=perf_counter()-tick,GT_open_attempts=0))


def inspect(item):
    from scripts.a800_face_proxy_risk import truth

    u=verify(item)
    key = u['key']
    d,v = key.split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    gold = truth(md,target,v)
    loc = {tuple(r):j for j,r in enumerate(md['videos'][v]['observations'])}
    out = defaultdict(Counter)
    for name,f in {'RAW':u['audit']['raw'], **u['audit']['charged']}.items():
        values = verify(f)['notes']
        for row in values:
            idx = row['queries']
            t,old,new = (row[k] for k in ('t','old','new'))
            y,z = (gold[idx,loc[t,k]] for k in (old,new))
            p = np.asarray(row['p'])
            a,b = joint.marginals(p)
            active = y!=z
            out[name].update(n=len(idx),brier=float(((a-y)**2+(b-z)**2).sum()/2),
                             mixed=int(active.sum()),rank=float(np.where(a[active]==b[active],.5,
                                                   (a[active]>b[active])==y[active]).sum()),
                             exact=int((p.argmax(axis=1)==y.astype(int)+2*z.astype(int)).sum()))
    calibrated = verify(u['audit']['charged']['LETTER_VIEW'])['calibration']
    tail = calibrated[-1]
    return key,dict(scores=out,tail=tail)


def evaluate():
    ledger.canonical_oracle()
    folder = OUT/'tracking'
    r = official.evaluate(folder,methods=METHODS,expected_units=8,
                          comparisons=[(a,'JOINT_NATIVE') for a in ARMS])
    native = r['metrics']['native']
    gate = {a:all(m[a]['HOTA']>max(m[x]['HOTA'] for x in ('JOINT_NATIVE','DOUBLE_NATIVE'))
                  and m[a+'_RANK']['HOTA']>max(m[x]['HOTA'] for x in ('JOINT_FIXED','DOUBLE_RANK'))
                  for m in native.values()) for a in ARMS}
    with ProcessPoolExecutor(8) as pool:
        traces=dict(pool.map(inspect,read(folder/'before_GT.json')['units'].items()))
    total = defaultdict(lambda:defaultdict(Counter))
    for key, x in traces.items():
        for a,k in x['scores'].items():
            total[key[:2]][a].update(k)
    print('OFFICIAL',{d:{a:m['HOTA'] for a,m in s.items()} for d,s in native.items()},gate,flush=True)
    print('QUALITY',dict(total),flush=True)
    write(OUT/'RESULT.json',dict(result=r,gate=gate,traces=traces,quality=total,predictions=pin(folder/'before_GT.json')))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
