"""Prospective polarity branches for each proposed fixation, evaluated on a fixed paid stream."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import copy
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax

from flex_uda.active.fast_balanced_gaze import FastBalancedGaze
from scripts.a800_face_balanced_gaze import OUT,PUBLIC,FEATURES,cohort,read,file_sha,atomic_json,generation_guard,stream
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_current_evidence_effect import DEST as ACTUAL

DEST=OUT.parent/'face_prospective_influence_20261201'


class Branches(FastBalancedGaze):
    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        original=self.emit(margin,prediction)>0
        choices=[]
        for pos,(qi,ki) in enumerate(zip(q,k)):
            h=[]
            for s,K,x in zip(self.streams,crosses,descriptors):
                ids=s.ids(tracks)
                xx=s.tensor(x)
                cov=s.kernel[:,qi,None]*s.track_kernel(ids,xx,ids[ki:ki+1],xx[ki:ki+1],xx[ki:ki+1].square().sum(1)).T
                if s.query.numel():
                    b=s.kernel[qi,s.query]*K[ki]
                    cov-=(s.kernel[:,s.query]*(s.precision@b)) @ K.T
                denom=cov[qi,ki].item()+s.regularization
                assert denom>0
                h.append(cov.cpu().numpy()/denom)
            gain=np.stack(h)
            outcomes=[]
            for answer in (0.,1.):
                hypothetical=copy.copy(self)
                for attr in ('band_yes','band_mass','query_mass','query_yes','sign_mass','sign_yes','forecast_loss'):
                    setattr(hypothetical,attr,getattr(self,attr).copy())
                hypothetical.verified_pairs=self.verified_pairs.copy()
                hypothetical.journal=[]
                hypothetical.batch=[self.batch[pos]]
                hypothetical.check_evidence(frame,tracks,q[pos:pos+1],k[pos:pos+1],margin,prediction,np.array([answer]))
                at=logits[:,qi,ki]
                weights=softmax(-self.loss-np.logaddexp(0,at)+at*answer)
                new_logits=logits+gain*((12*answer-6)-at)[:,None,None]
                branch=np.einsum('s,sqt->qt',weights,expit(new_logits))
                mask=hypothetical.emit(margin,branch)>0
                outcomes.append(int((mask!=original).sum()))
            a=prediction[qi,ki]
            choices.append(dict(query=int(qi),track=int(tracks[ki]),prior_yes=float(a),if_no=outcomes[0],if_yes=outcomes[1],
                                expected_flips=float((1-a)*outcomes[0]+a*outcomes[1])))
        self.branches.append(dict(frame=int(frame),choices=choices))
        return q,k


def generate_one(case):
    import torch
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,v=case['pair'],case['evaluated_video']
    old=OUT/'FOCUS'/pair/v
    saved=journal(old)
    assert file_sha(old/'answers.jsonl')==read(old/'sealed.json')['sha256']['answers']
    states=[]
    def factory(*args):
        s=Branches(*args,video=v,policy='FOCUS',device='cpu')
        s.branches=[]
        states.append(s)
        return s
    main,_,stats=stream(case,None,old,journal=saved,external_budget=False,feature_root=FEATURES,ranker_class=factory)
    from scripts.a800_face_balanced_gaze import subset_metadata,verify_predictions
    import hashlib
    lines=subset_metadata(case['target'],v)['videos'][v]['lines']
    for row,ep in zip(main,verify_predictions(old/'MIXED')['episodes'],strict=True):
        raw=''.join(lines[i]+'\n' for i in np.flatnonzero(row>0))
        assert hashlib.sha256(raw.encode()).hexdigest()==ep['prediction_sha256']
    s,=states
    assert sum(len(b['choices']) for b in s.branches)==stats['actual_calls']==len(saved) and not guard
    dest=DEST/pair/v
    dest.mkdir(exist_ok=True,parents=True)
    atomic_json(dest/'branches.json',dict(pair=pair,video=v,rows=s.branches,GT_open_attempts=0))
    return str(dest/'branches.json'),file_sha(dest/'branches.json')


def gen():
    with ProcessPoolExecutor(6) as pool:
        recorded=dict(pool.map(generate_one,cohort()))
    atomic_json(DEST/'all_sealed.json',dict(files=recorded,GT_open_attempts=0))


def score(item):
    from scripts.a800_face_current_evidence_effect import assess
    path,sha=item
    assert file_sha(path)==sha
    proposals=read(Path(path));p,v=proposals['pair'],proposals['video']
    actual_path=ACTUAL/p/v/'effects.json'
    actual_sha=read(ACTUAL/'all_sealed.json')['files'][str(actual_path)]
    _,_,_,truth=assess((str(actual_path),actual_sha))
    actual=read(actual_path)['rows']
    result=[]
    for prediction,base,sample in zip(proposals['rows'],actual,truth,strict=True):
        items=prediction['choices']
        assert prediction['frame']==base['frame'] and [[r['query'],r['track']] for r in items]==base['proposals']
        result.append((sum(x['expected_flips'] for x in items),*sample))
    return p,result


def evaluate():
    from scipy.stats import spearmanr
    master=DEST/'all_sealed.json'
    groups=defaultdict(list)
    with ProcessPoolExecutor(6) as pool:
        for p,rs in pool.map(score,read(master)['files'].items()):groups[p].extend(rs)
    result={}
    for p,rs in groups.items():
        vals=np.array(rs)
        def rho(i,j):
            if any(np.unique(vals[:,a]).size<2 for a in (i,j)): return None
            return float(spearmanr(vals[:,i],vals[:,j]).statistic)
        result[p]=dict(batches=len(rs),predicted_flips_vs_actual_flips=rho(0,3),
            predicted_flips_vs_net_corrected=rho(0,4),prior_uncertainty_vs_actual_flips=rho(2,3),
            prior_uncertainty_vs_net_corrected=rho(2,4),no_predicted_action_batches=int((vals[:,0]==0).sum()))
    atomic_json(PUBLIC/'face_prospective_influence_20261201.json',dict(results=result,seal=file_sha(master),
        note='One-at-a-time hard Yes/No counterfactuals, summed for the proposed batch. Actual answers are joint soft labels. Correlations descriptive within each direction of the two-video pilot.'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('phase',choices=['gen','evaluate'])
    globals()[a.parse_args().phase]()

