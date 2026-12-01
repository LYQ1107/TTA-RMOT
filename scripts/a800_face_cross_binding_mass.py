"""Separate the size of an evidence update from its semantic/visual weighting."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from functools import partial
import sys
import numpy as np

from scripts.a800_face_cross_binding import (ROOT as OLD, SLICES, evidence, ranks, generate, score, cases, PAIRS,
                                             file_sha,read,atomic_json,PUBLIC,table)
ROOT = OLD.parent/'face_cross_binding_mass_20261201'
MODES = ('FLAT','HIGH_JOINT','LOW_FLAT','LOW_JOINT','HALF','LEARN')


def forecast(memory,q,tr,src,real,wrong,sim,w):
    available = evidence(memory,q,tr)
    if available is None:
        return np.full(len(MODES),src),False
    other,vals,imgs = available
    weights = sim[q,other[:,0]]*ranks(imgs,real)
    W = weights.sum()
    n = len(vals)
    weighted = weights@vals
    equal = np.ones(n)@vals
    avg = equal/n
    j = weighted/W if W else avg
    lo = np.clip(src+weighted/(1+W),0,1)
    flat = np.clip(src+equal/(1+n),0,1)
    matched = np.clip(src+n*j/(1+n),0,1)
    same_mass = np.clip(src+W*avg/(1+W),0,1)
    return [flat,matched,same_mass,lo,(flat+matched)/2,flat+w*(matched-flat)],len(set(other[:,0]))>=2 and len(set(other[:,1]))>=2


def prepare(c):
    key,stamp = generate(c,forecast,ROOT)
    oldpath,newpath = [root/(key+'.npz') for root in (OLD,ROOT)]
    assert file_sha(oldpath)==read(OLD/'sealed.json')[key]['sha']
    with np.load(oldpath) as a,np.load(newpath) as b:
        for field in ('flags','keys','answers'):
            np.testing.assert_array_equal(a[field],b[field])
        np.testing.assert_array_equal(a['scores'][:,[4,1]],b['scores'][:,[0,3]])
    return key,dict(stamp,reference=file_sha(oldpath))


def report():
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(partial(score,dest=ROOT),cases()))
    rows,effects = [],[]
    for p in PAIRS:
        for slice_name in SLICES:
            groups = defaultdict(list)
            for key,r in units.items():
                pair,v = key.split('/')
                if pair==p:
                    groups[v.rsplit('_c',1)[0]].append(r[slice_name])
            n = np.array([sum(r['n'] for r in g) for g in groups.values()])
            idx = np.random.RandomState(0).randint(len(n),size=(2000,len(n)))
            for label in ('teacher','gt'):
                loss = np.array([np.sum([r[label] for r in g],axis=0) for g in groups.values()])
                rows.append([p,slice_name,label,int(n.sum()),*(loss.sum(0)/n.sum())])
                for a,b in [('LOW_JOINT','LOW_FLAT'),('HIGH_JOINT','FLAT'),('LEARN','FLAT'),('LEARN','HALF')]:
                    gain = loss[:,MODES.index(b)]-loss[:,MODES.index(a)]
                    ci = None
                    if p not in ('C2','C5') and (n>0).sum()>1:
                        nn = n[idx].sum(1)
                        ci = np.percentile(gain[idx].sum(1)[nn>0]/nn[nn>0],[2.5,97.5])
                    effects.append([p,slice_name,label,a,b,int(n.sum()),gain.sum()/n.sum(),
                                    ', '.join('%.5f'%x for x in ci) if ci is not None else '—'])
    name = 'face_cross_binding_mass_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=units,rows=rows,effects=effects,sha=file_sha(ROOT/'sealed.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 等幅比较跨句、跨人证据的具体内容',
        '逐值复现 14,038 次原联合与原等权预报。LOW 使用原联合的总权重，HIGH 使用等权的总权重，LEARN/HALF 在相同的 HIGH 幅度混合两种内容。',
        table(['方向','切片','评价','问数',*MODES],rows),table(['方向','切片','评价','策略','比较','问数','Brier改善','95%区间'],effects),
        '[预登记](face_cross_binding_mass_protocol_20261201.md) · [数据及校验](%s.json)'%name])+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        with ProcessPoolExecutor(9) as pool:
            stamps = dict(pool.map(prepare,cases()))
        atomic_json(ROOT/'sealed.json',stamps)
    else:
        report()
