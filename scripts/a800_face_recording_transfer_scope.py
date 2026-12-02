"""Post-seal decomposition of which matching omissions permit a same-count repair."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import re

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_recording_transfer import CLOCK, NAME, OUT, PAIRS, PUBLIC, by_frame, live, bank
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal


def review(job):
    name,pin,clock=job
    root=Path(name)
    d,v=root.parts[-2:]
    t=PAIRS[d][1]
    u=bank.read(root/'sealed.json')
    assert live.sha(root/'sealed.json')==pin and not u['GT_open_attempts']
    p,h=clock
    assert u['original']==h and live.sha(p)==h
    former=bank.read(Path(p))
    assert live.sha(former['journal'])==former['journal_sha']
    md=live.subset_metadata(t,v)
    key={m['expression_id']:j for j,m in enumerate(md['episodes'])}
    obs=np.asarray(md['videos'][v]['observations'])
    b=mask_from_seal(Path(u['parent']['folder']),md)
    group={}
    for m in u['tasks']:
        if m['method'] in ('INTERACTION','FEEDBACK'):
            group[m['method']]=mask_from_seal(Path(m['folder']),md)
    y=truth(md,t,v)
    event=defaultdict(list)
    for x in bank.read(Path(former['journal'])):
        event[x['frame_id']].append((key[x['query_id']],x['track_id']))
    unasked=np.ones_like(b)
    first={}
    for f,arr in sorted(event.items()):
        for pair in arr:
            first.setdefault(pair,f)
    for (q,tr),start in first.items():
        unasked[q,(obs[:,1]==tr)&(obs[:,0]>=start)]=False
    no_count=np.zeros_like(b)
    no_drop=np.zeros_like(b)
    capacity=np.zeros(len(key),int)
    for ix in by_frame(obs).values():
        old=b[:,ix]
        removable=(old&~y[:,ix]&unasked[:,ix]).sum(1)
        no_count[:,ix]=(old.sum(1)==0)[:,None]
        no_drop[:,ix]=(removable==0)[:,None]
        recoverable=(~old&y[:,ix]&unasked[:,ix]).any(1)&(removable>0)
        capacity+=recoverable
    ts=next(c for c in cases()[d] if c['evaluated_video']==v)
    txt=bank.read(Path(ts['temporal_queries']))['queries']
    assert [r['query_id'] for r in txt]==list(key)
    sem=parse_v4_query_semantics([r['query_text'] for r in txt])
    roles=re.compile(r'\b(?:liberos?|goalkeepers?|keepers?|referees?|setters?|spikers?|defenders?)\b')
    classes={'all':np.ones(len(key),bool)}
    if t=='KITTI-V2':
        for m,values in [('vehicle',[p['ent']>0 for p in sem]),('pedestrian',[p['ent']<0 for p in sem]),
                         ('side',[bool(p['side'] or p['hdir']) for p in sem]),('motion',[p['mot']!=0 for p in sem])]:
            classes[m]=np.asarray(values)
    if t=='SportsMOT':
        classes['roles']=np.array([bool(roles.search(p['query_text'].lower())) for p in txt])
    if t=='Dance':
        classes['clothing']=np.array([bool(q['all_cols'] or q['bri']) for q in sem])
    counts=defaultdict(Counter)
    for m,k in classes.items():
        missing=(~b&y)[k]
        n=counts[m]
        n.update(missing=int(missing.sum()),zero_count=int((missing&no_count[k]).sum()),
                 already_paid=int((missing&~no_count[k]&~unasked[k]).sum()),
                 no_false_available=int((missing&~no_count[k]&unasked[k]&no_drop[k]).sum()),
                 recoverable=int((missing&unasked[k]&~no_drop[k]).sum()),max_one_swap_rows=int(capacity[k].sum()))
        assert sum(n[z] for z in ('zero_count','already_paid','no_false_available','recoverable'))==n['missing']
        for mode,z in group.items():
            n[mode+'_true_add']=int((z&~b&y)[k].sum())
            n[mode+'_true_lost']=int((~z&b&y)[k].sum())
    return d,counts


@lru_cache(maxsize=1)
def cases():
    data=defaultdict(list)
    for c in live.cohort('full'):
        data[c['pair']].append(c)
    return data


def main():
    p=OUT/'before_GT.json'
    receipt=bank.read(p)
    assert not receipt['GT_open_attempts'] and len(receipt['units'])==148
    assert bank.read(OUT/'official.json')['seal']==live.sha(p)
    refs={}
    for f,h in bank.read(CLOCK/'before_GT.json')['units'].items():
        u=bank.read(Path(f))
        refs[u['direction'],u['video']]=(f,h)
    inputs=[(f,h,refs[tuple(Path(f).parts[-2:])]) for f,h in receipt['units'].items()]
    agg=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(8) as pool:
        for d,tabs in pool.map(review,inputs):
            for n,a in tabs.items():
                agg[d][n].update(a)
    bank.atomic_json(PUBLIC/(NAME+'_scope.json'),dict(diagnostics=agg,oracle_GT=True,seal=live.sha(p)))


if __name__=='__main__':
    main()
