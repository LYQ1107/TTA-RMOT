"""Prequential soft-score diagnostic on existing COIN questions, CPU only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

from flex_uda.active.stay_switch import StaySwitchGaze
from scripts.a800_face_conditional_transfer import (FEATURES, PUBLIC, atomic_json, file_sha, generation_guard,
    read, stream, subset_metadata)
from scripts.a800_face_stay_switch_trial import ROOT, sample

OUT=ROOT/'soft_probe'
DEST=PUBLIC/'face_stay_switch_soft_probe_20261201.json'


class Probe(StaySwitchGaze):
    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        if self.counter is not None:
            removed=self.without_last(margin,crosses)
            last=self.events[-1]
            inds=self.old_bits[2]
            last['next_soft']=[[int(i),int(tracks[j]),float(prediction[i,j]),float(removed[i,j])]
                               for i,j,ok in zip(q,k,inds) if ok]
        return q,k


def replay(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,vid=c['pair'],c['evaluated_video']
    base=ROOT/'COIN'/pair/vid
    s=read(base/'sealed.json')
    records=[json.loads(l) for l in (base/'answers.jsonl').read_text().splitlines()]
    assert file_sha(base/'answers.jsonl')==s['sha']['answers.jsonl'] and len(records)==s['calls']
    ran=[]
    def factory(*args):
        obj=Probe(*args,policy='COIN',key=pair+'/'+vid)
        ran.append(obj)
        return obj
    pred, fresh, stats=stream(c,None,base,journal=records,ranker_class=factory,external_budget=False,feature_root=FEATURES)
    assert not fresh and not guard and stats['actual_calls']==len(records)
    r,=ran
    original=read(base/'decisions.json')
    assert len(r.events)==len(original)
    out=[]
    for row,old in zip(r.events,original):
        values=row.pop('next_soft',[])
        assert row==old and len(values)==len(old['next_check'])
        if old['randomized']:
            for (q,track,p,p0),(q2,tr2,b,b0,y) in zip(values,old['next_check']):
                assert (q,track)==(q2,tr2)
                out.append(dict(origin=old['frame'],frame=old['next_check_frame'],q=q,track=track,p=p,p0=p0,
                    teacher=y,bit=b,bit0=b0,origin_q=old['selected'][0],group=old['group']))
    dest=OUT/pair/(vid+'.json')
    dest.parent.mkdir(exist_ok=True,parents=True)
    atomic_json(dest,dict(rows=out,original_queries=len(records),new_teacher_calls=0,GT_open_attempts=len(guard)))
    return str(dest),file_sha(dest)


def gen():
    m=read(ROOT/'all_sealed_before_GT.json')
    assert len(m['tasks'])==120
    with ProcessPoolExecutor(5) as w:
        hashes=dict(w.map(replay,sample()))
    atomic_json(OUT/'sealed_before_GT.json',dict(files=hashes,source=file_sha(ROOT/'all_sealed_before_GT.json')))
    print('Archived soft forecasts on 20 units',flush=True)


def describe(rows):
    if not rows:return dict(n=0)
    p,p0,y,g,b,b0=np.array([[r[k] for k in ('p','p0','teacher','hit','bit','bit0')] for r in rows]).T
    teacher=(p0-y)**2-(p-y)**2
    truth=(p0-g)**2-(p-g)**2
    def corr(a,b):
        if len(a)<3 or np.ptp(a)==0 or np.ptp(b)==0:return None
        return float(spearmanr(a,b).statistic)
    units={}
    for x in rows:
        units[x['video'],x['origin']]=x['window']
    keys=list(units)
    aggregate={k:[] for k in keys}
    for x,t in zip(rows,teacher):
        aggregate[(x['video'],x['origin'])].append(t)
    observed=np.abs(p-p0)>1e-12
    agreement=float(np.mean(np.sign(teacher[observed])==np.sign(truth[observed]))) if observed.any() else None
    return dict(n=len(rows),hard_changes=int((b!=b0).sum()),soft_changes=int(observed.sum()),events=len(keys),
        teacher_brier_gain=float(teacher.mean()),gt_brier_gain=float(truth.mean()),direction_agreement=agreement,
        teacher_vs_GT_spearman=corr(teacher,truth),teacher_vs_window_spearman=corr(
            [np.mean(aggregate[k]) for k in keys],[units[k] for k in keys]))


def offline():
    from scripts.a800_face_stay_switch_analysis import labels
    files=read(OUT/'sealed_before_GT.json')['files']
    assert len(files)==20 and all(file_sha(Path(p))==h for p,h in files.items())
    all_events=read(ROOT/'proximal_observations.json')
    events={(u['pair'],u['video'],e['frame']):e for u in all_events for e in u['logs']['COIN']}
    grouped={}
    for c in sample():
        pair,vid=c['pair'],c['evaluated_video']
        rec=read(OUT/pair/(vid+'.json'))
        assert rec['GT_open_attempts']==rec['new_teacher_calls']==0
        md=subset_metadata(c['target'],vid)
        obs,gt=labels(md,c['target'],vid)
        ix={tuple(o):i for i,o in enumerate(obs)}
        for row in rec['rows']:
            row.update(hit=int(gt[row['q'],ix[(row['frame'],row['track'])]]),video=vid,
                window=events[pair,vid,row['origin']]['window'])
        grouped.setdefault(pair,[]).extend(rec['rows'])
    results={}
    for p,rows in grouped.items():
        results[p]=dict(all=describe(rows),same_query=describe([x for x in rows if x['q']==x['origin_q']]),
            different_query=describe([x for x in rows if x['q']!=x['origin_q']]))
    atomic_json(DEST,dict(groups=results,source=str(OUT),master_sha=file_sha(OUT/'sealed_before_GT.json'),
        protocol='COIN only. Next independent paid identity, both forecasts before the next answers. Window is the preceding event until but excluding next payment. Descriptive conditional association.'))
    print(DEST,flush=True)


if __name__=='__main__':{'seal':gen,'offline':offline}[sys.argv[1]]()

