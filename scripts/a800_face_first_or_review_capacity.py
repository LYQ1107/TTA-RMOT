"""Measure where a legal corrective question was available at each acquired slot."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_first_or_review import NAME, OUT, PAIRS, PUBLIC, ROLES, by_frame, live, bank
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal


def item(job):
    u,name,digest=job
    root=Path(name)
    d,v=root.parts[-2:]
    t=PAIRS[d][1]
    s=bank.read(root/'sealed.json')
    assert live.sha(root/'sealed.json')==digest and s['slots']==len(u['questions'])
    assert not s['GT_open_attempts']
    meta=live.subset_metadata(t,v)
    y=truth(meta,t,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    frames=by_frame(obs)
    base=mask_from_seal(Path(s['parent']['folder']),meta)
    old,pin=u['clock']
    assert live.sha(old)==pin
    r=bank.read(Path(old))
    assert live.sha(r['journal'])==r['journal_sha']
    ids={row['expression_id']:i for i,row in enumerate(meta['episodes'])}
    events=defaultdict(list)
    for a in bank.read(Path(r['journal'])):
        events[a['frame_id']].append((ids[a['query_id']],a['track_id']))
    first={}
    for f,rows in sorted(events.items()):
        for q,tr in rows:
            first.setdefault((q,tr),f)
    reserved={r:set() for r in ROLES}
    stats=defaultdict(Counter)
    for slot in u['questions']:
        f=slot['frame']
        cols=frames[f]
        present=obs[cols,1].tolist()
        data=base[:,cols]
        full=data.any(1)
        possible=y[:,cols]^data
        for j,tr in enumerate(present):
            for q in range(len(ids)):
                if f>=first.get((q,tr),np.inf):
                    possible[q,j]=False
        for mode in ROLES:
            selected=slot['offers'][mode]
            q,tr=selected['q'],selected['track']
            eligible=possible.copy()
            eligible[(~full) if mode=='REVIEW' else full]=False
            for j,k in enumerate(present):
                for qq in range(len(ids)):
                    if (qq,k) in reserved[mode]:
                        eligible[qq,j]=False
            missed=eligible[q,present.index(tr)]
            stats[mode].update(slots=1, any_query_correctable=int(eligible.any()),
                               chosen_query_correctable=int(eligible[q].any()),
                               chosen_track_correctable=int(missed))
            reserved[mode].add((q,tr))
    return d,stats


def main():
    file=OUT/'plan.json'
    plan=bank.read(file)
    s=OUT/'before_GT.json'
    seal=bank.read(s)
    teacher=OUT/'measured_before_GT.json'
    assert live.sha(file)==bank.read(teacher)['plan'] and live.sha(teacher)==seal['observations']
    assert not seal['GT_open_attempts'] and bank.read(OUT/'official.json')['seal']==live.sha(s)
    jobs=[]
    for u in plan['units']:
        c=u['case']
        root=str(OUT/'units'/c['pair']/c['evaluated_video'])
        jobs.append((u,root,seal['units'][root]))
    summary=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(10) as pool:
        for d,groups in pool.map(item,jobs):
            for k,result in groups.items():
                summary[d][k].update(result)
    for d,groups in summary.items():
        for k,x in groups.items():
            assert x['chosen_track_correctable']<=x['chosen_query_correctable']<=x['any_query_correctable']<=x['slots']
        assert groups['FIRST']['slots']==groups['REVIEW']['slots']==plan['paired'][d]
    bank.atomic_json(PUBLIC/(NAME+'_capacity.json'),dict(scope=summary,oracle_GT=True,seal=live.sha(s)))


if __name__=='__main__':
    main()
