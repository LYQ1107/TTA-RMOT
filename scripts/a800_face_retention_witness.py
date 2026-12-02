"""Post-seal attribution of temporarily restored candidates to pre-existing evidence."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_proxy_risk import truth
from scripts import a800_face_bidirectional_hold as followup

original, live, bank = followup.original, followup.live, followup.bank


def strength(answer, frame, fps):
    if answer is None:
        return 'unpaid'
    time,p = answer
    if frame-time>2*fps:
        return 'older_than_2s'
    if p>=.9:
        return 'recent_strong_yes'
    if p<=.1:
        return 'recent_strong_no'
    return 'recent_other'


def inspect(job):
    case,parent_record,extension = job
    d,t,v = (case[k] for k in ('pair','target','evaluated_video'))
    md = live.subset_metadata(t,v)
    gt = truth(md,t,v)
    obs = np.asarray(md['videos'][v]['observations'])
    dirs = {x['method']:Path(x['folder']) for x in extension['tasks']+extension['reuse']}
    base = original.reference.mask_from_seal(dirs['PARENT'],md)
    plus = original.reference.mask_from_seal(dirs['RETAIN_ONLY'],md)
    added = plus&~base
    assert not (base&~plus).any()
    assert live.sha(Path(parent_record['journal']))==parent_record['journal_sha']
    queries = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    journal = defaultdict(list)
    for a in bank.read(Path(parent_record['journal'])):
        frame = a['frame_id']
        assert max(a['causal_frames'])<=frame
        journal[frame].append((queries[a['query_id']],a['track_id'],a['probability']))
    native = original.reference.native_scores(d,v,md)
    answers,rows = {},{}
    stats = defaultdict(Counter)
    fps = FPS[t]
    for f,cols in original.reference.frame_index(obs).items():
        qi,jj = np.nonzero(added[:,cols])
        for q,j in zip(qi,cols[jj],strict=True):
            track = int(obs[j,1])
            key = (int(q),track)
            before = rows[key]
            assert obs[before,0]<f and base[q,before]
            a = strength(answers.get(key),f,fps)
            concordance = 'source_yes' if native[q,j]>0 else 'source_no'
            age = 'within_1_frame' if obs[before,0]+1==f else 'later'
            for tag in ('all','answer/'+a,'source/'+concordance,'age/'+age,
                        'joint/'+a+'/'+concordance):
                stats[tag].update(n=1,tp=int(gt[q,j]),prior_tp=int(gt[q,before]),
                                  true_after_wrong=int(gt[q,j]&~gt[q,before]),
                                  wrong_after_true=int(~gt[q,j]&gt[q,before]))
        # Current answers cannot witness an edit that is already protected in this frame.
        for q,track,p in journal[f]:
            col = cols[np.flatnonzero(obs[cols,1]==track)[0]]
            assert not added[q,col]
            answers[q,track] = f,p
        for j in cols:
            track = int(obs[j,1])
            for q in np.flatnonzero(base[:,j]):
                rows[int(q),track] = int(j)
    assert stats['all']['n']==added.sum() and stats['all']['tp']==(added&gt).sum()
    return d,stats


def main():
    path = followup.OUT/'before_GT.json'
    created = bank.read(path)
    assert created['gt']==0 and len(created['units'])==148 and len(created['tasks'])==888
    prior = original.OUT/'before_GT.json'
    assert live.sha(prior)==created['original']
    assert (followup.OUT/'official.json').is_file()
    cases = {(c['pair'],c['evaluated_video']):c for c in live.cohort('full')}
    inputs, clock = original.reference.pins()
    assert clock==bank.read(prior)['clock']
    jobs = []
    for name,h in created['units'].items():
        loc = Path(name)
        source = loc/'sealed.json'
        assert live.sha(source)==h
        k = tuple(loc.parts[-2:])
        jobs.append((cases[k],inputs[k],bank.read(source)))
    rows = defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(12) as pool:
        for d,result in pool.map(inspect,jobs):
            for key,n in result.items():
                rows[d][key].update(n)
    assert sum(a['all']['n'] for a in rows.values())==97096
    assert sum(a['all']['tp'] for a in rows.values())==46015
    bank.atomic_json(bank.PUBLIC/'face_retention_witness_20261202.json',
         dict(seal=live.sha(path),original_clock=clock,offline_only=True,directions=rows))
    for d,k in sorted(rows.items()):
        print(d, {s:(v['n'],v['tp']) for s,v in k.items() if not s.startswith('joint')},flush=True)


if __name__=='__main__':
    main()
