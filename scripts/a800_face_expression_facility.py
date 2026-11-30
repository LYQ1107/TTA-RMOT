"""Shadow last-slot nominations on real paid histories, then score first-positive coverage offline."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.special import expit
from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from scripts.a800_face_conditional_transfer import (PUBLIC,V6,PAIRS,metadata,margin_bank,frame_one_pcd,subset_metadata,
    generation_guard,read,file_sha,atomic_json)
from scripts.a800_face_identity_witness import cohort,source

ROOT=V6.parent/'face_expression_facility_20261201'
RULES=('ORIGINAL','NO_TRANSFER','FACILITY','RECURSIVE')


class Coverage:
    def __init__(self,kernel):
        self.affinity=np.maximum(0.,kernel)**2
        np.fill_diagonal(self.affinity,1.)
        self.direct=np.zeros(len(kernel))
        self.foreign=np.zeros(len(kernel))
        self.numerator=.5
        self.denominator=1.
        self.checked=set()

    @property
    def weight(self):return float(np.clip(self.numerator/self.denominator,0,1))

    def nominate(self,p,tracks,fixed):
        prob=p.copy()
        for q,k in fixed:prob[q,k]=-np.inf
        for k,tr in enumerate(tracks):
            for q in range(len(p)):
                if (q,int(tr)) in self.checked:prob[q,k]=-np.inf
        if not np.isfinite(prob).any():
            prob=p.copy()
            for q,k in fixed:prob[q,k]=-np.inf
        eligible=np.isfinite(prob).any(1)
        # A unit-cost query can reveal evidence about several descriptions.
        # Weight by visible probability mass. The best currently visible candidate supplies the fixation.
        mass=p.sum(1)
        best=np.argmax(prob,axis=1)
        hit=np.maximum(0,prob[np.arange(len(p)),best])
        choices={}
        for name,w in [('NO_TRANSFER',0.),('FACILITY',1.),('RECURSIVE',self.weight)]:
            sim=self.affinity*w
            np.fill_diagonal(sim,1.)
            covered=np.maximum(self.direct,w*self.foreign)
            gain=mass @ np.maximum(sim-covered[:,None],0.)
            rank=np.where(eligible,hit*gain,-np.inf)
            q=int(np.argmax(rank))
            choices[name]=[q,int(tracks[best[q]])]
        return choices

    def update(self,p,tracks,paid):
        w=self.weight
        updates=[]
        for q,k,y in paid:
            if (q,int(tracks[k])) in self.checked:continue
            # Forecast a new identity before the batch. Foreign witnesses only supply a lower floor.
            base=p[q,k]
            difference=max(0.,self.foreign[q]-base)
            self.numerator+=float(difference*(y-base))
            self.denominator+=float(difference**2)
            updates.append((q,int(tracks[k]),y))
        for q,tr,y in updates:
            self.checked.add((q,tr))
            self.direct[q]=max(self.direct[q],y)
            others=self.affinity[:,q]*y
            others[q]=0.
            self.foreign=np.maximum(self.foreign,others)
        return w


def generate(c):
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    model,target=PAIRS[p]
    src=source(c)
    seal=read(src/'sealed.json')
    assert seal['answers_sha']==file_sha(src/'answers.jsonl') and seal['GT_open_attempts']==0
    rows=[json.loads(s) for s in (src/'answers.jsonl').read_text().splitlines()]
    md=metadata(target)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    starts=np.array([x['start'] for x in md['episodes'] if x['video_id']==v])
    queries=read(Path(c['temporal_queries']))['queries']
    assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
    first=obs[obs[:,0]==obs[:,0].min()]
    pcd=frame_one_pcd(target,model,v,queries,first)
    kernel=build_v4_signed_query_kernel([q['query_text'] for q in queries],pcd)[0]
    state=Coverage(kernel)
    source_scores=margin_bank(target,model)
    ids={q['query_id']:j for j,q in enumerate(queries)}
    output=[]
    for frame,batch in groupby(rows,key=lambda a:a['frame_id']):
        bs=list(batch)
        at=np.flatnonzero(obs[:,0]==frame)
        tracks=obs[at,1]
        pos={int(t):i for i,t in enumerate(tracks)}
        probs=expit(source_scores[starts[:,None]+at])
        paid=[(ids[a['query_id']],pos[a['track_id']],a['probability']) for a in bs]
        fixed=[(q,k) for q,k,_ in paid[:-1]]
        choices=state.nominate(probs,tracks,fixed)
        choices['ORIGINAL']=[paid[-1][0],int(tracks[paid[-1][1]])]
        output.append(dict(frame=frame,choices=choices,weight=state.weight,
            actual=[[q,int(tracks[k])] for q,k,_ in paid],all_past=all(max(a['causal_frames'])<=frame for a in bs)))
        assert output[-1]['all_past']
        state.update(probs,tracks,paid)
    assert not guard
    path=ROOT/p/v/'nominations.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(path,dict(pair=p,video=v,rows=output,source_sha=seal['answers_sha'],GT_open_attempts=0))
    return str(path),file_sha(path)


def audit(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    path,sha=item
    assert file_sha(Path(path))==sha
    u=read(Path(path))
    p,v=u['pair'],u['video']
    target=PAIRS[p][1]
    md=subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([s.split(',')[2:6] for s in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    groups=defaultdict(list)
    for j,line in enumerate(bank['lines']):groups[int(float(line.split(',')[0]))].append(j)
    flags={}
    for q,ep in enumerate(md['episodes']):
        for frame,truth in load_eval_gt(gt_root(target),v,ep['expression_id']).items():
            ix=groups.get(frame)
            if not ix or not truth:continue
            pairs=matched_pairs(overlaps(boxes[ix],[b for _,b in truth]),list(range(len(ix))))
            for k in pairs:
                j=ix[k]
                flags[q,int(obs[j,0]),int(obs[j,1])]=True
    matched=set()
    totals=defaultdict(Counter)
    for row in u['rows']:
        f=row['frame']
        prefix={q for q,tr in row['actual'][:-1] if (q,f,tr) in flags}
        for name,(q,tr) in row['choices'].items():
            hit=(q,f,tr) in flags
            first=hit and q not in matched and q not in prefix
            totals[name].update(slots=1,matched=int(hit),first_positive_for_query=int(first),
                changed=int([q,tr]!=row['choices']['ORIGINAL']))
        matched.update(q for q,tr in row['actual'] if (q,f,tr) in flags)
    return p,v,dict(totals)


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('phase',choices=['gen','eval'])
    args=arg.parse_args()
    master=ROOT/'all_sealed_before_GT.json'
    if args.phase=='gen':
        with ProcessPoolExecutor(6) as pool: files=dict(pool.map(generate,cohort()))
        assert len(files)==12
        atomic_json(master,dict(files=files,GT_open_attempts=0))
    else:
        sums=defaultdict(lambda:defaultdict(Counter))
        videos={}
        with ProcessPoolExecutor(6) as pool:
            for p,v,table in pool.map(audit,read(master)['files'].items()):
                videos[p+'/'+v]=table
                for name,row in table.items():sums[p][name].update(row)
        atomic_json(PUBLIC/'face_expression_facility_shadow_20261201.json',dict(results=sums,videos=videos,seal_sha=file_sha(master),
            meaning='first GT matched candidate ever asked for the query given actual previous batches and the unchanged current slots; hypothetical last slots are not fed back',new_calls=0))
        print(json.dumps(sums))

