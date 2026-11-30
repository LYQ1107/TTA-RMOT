"""Isolate the immediate decision changes from the actual paid batch on the pilot streams."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import numpy as np
from scripts.a800_face_balanced_gaze import OUT,PUBLIC,FEATURES,PAIRS,cohort,read,file_sha,atomic_json,stream,subset_metadata,generation_guard,verify_predictions
from scripts.a800_face_gaze_replay import journal
from flex_uda.active.fast_balanced_gaze import FastBalancedGaze

DEST=OUT.parent/'face_current_evidence_effect_20261201'


class ReceiptGaze(FastBalancedGaze):
    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        before=super().emit(margin,prediction)>0
        self.pending=(frame,tracks.copy(),q.copy(),k.copy(),before,float(np.mean(np.abs(probs[0,q,k]-probs[1,q,k]))),
                      float(np.mean(4*prediction[q,k]*(1-prediction[q,k]))))
        return q,k

    def emit(self,margin,prediction):
        result=super().emit(margin,prediction)
        if getattr(self,'pending',None) is not None:
            frame,tracks,q,k,before,disagreement,uncertainty=self.pending
            after=result>0
            changed_q,changed_k=np.nonzero(after!=before)
            self.effects.append(dict(frame=int(frame),proposals=list(zip(q.tolist(),tracks[k].tolist())),
                changed=[[int(i),int(tracks[j]),bool(after[i,j])] for i,j in zip(changed_q,changed_k)],
                disagreement=disagreement,uncertainty=uncertainty))
            self.pending=None
        return result


def one(case):
    import torch
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    old=OUT/'FOCUS'/p/v
    saved=journal(old)
    seal=read(old/'sealed.json')
    assert file_sha(old/'answers.jsonl')==seal['sha256']['answers']
    states=[]
    def factory(*args):
        s=ReceiptGaze(*args,video=v,policy='FOCUS',device='cpu')
        s.effects=[]
        states.append(s)
        return s
    main,_,stat=stream(case,None,old,journal=saved,external_budget=False,feature_root=FEATURES,ranker_class=factory)
    md=subset_metadata(case['target'],v)
    lines=md['videos'][v]['lines']
    for row,ep in zip(main,verify_predictions(old/'MIXED')['episodes'],strict=True):
        text=''.join(lines[i]+'\n' for i in np.flatnonzero(row>0))
        assert hashlib.sha256(text.encode()).hexdigest()==ep['prediction_sha256']
    s,=states
    assert not guard and sum(len(x['proposals']) for x in s.effects)==stat['actual_calls']==len(saved)
    dest=DEST/p/v
    dest.mkdir(exist_ok=True,parents=True)
    atomic_json(dest/'effects.json',dict(pair=p,video=v,rows=s.effects,GT_open_attempts=0,source=file_sha(old/'sealed.json')))
    return str(dest/'effects.json'),file_sha(dest/'effects.json')


def gen():
    with ProcessPoolExecutor(6) as pool: files=dict(pool.map(one,cohort()))
    atomic_json(DEST/'all_sealed.json',dict(files=files,GT_open_attempts=0))


def assess(item):
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    from scripts.a100_mechanism_offline import gt_root
    path,sha=item
    assert file_sha(path)==sha
    u=read(Path(path));p,v=u['pair'],u['video'];target=PAIRS[p][1]
    md=subset_metadata(target,v)
    bank=md['videos'][v]
    expr=[e['expression_id'] for e in md['episodes']]
    obs=np.array(bank['observations'])
    boxes=np.array([line.split(',')[2:6] for line in bank['lines']],float)
    boxes[:,2:]+=boxes[:,:2]
    frames=np.array([int(float(line.split(',')[0])) for line in bank['lines']])
    truth={}
    totals=defaultdict(Counter);trials=[]
    for row in u['rows']:
        t=row['frame'];ix=np.flatnonzero(obs[:,0]==t)
        asked={tuple(x) for x in row['proposals']}
        yes={};net=0
        for q,k,added in row['changed']:
            if q not in truth: truth[q]=load_eval_gt(gt_root(target),v,expr[q])
            if q not in yes:
                labels=truth[q].get(frames[ix[0]],[])
                match=matched_pairs(overlaps(boxes[ix],[b for _,b in labels]),list(range(len(ix))))
                yes[q]=set(obs[ix[list(match)],1])
            correct=(k in yes[q])==added
            net+=1 if correct else -1
            label='asked_cell' if (q,k) in asked else 'other_cell'
            for key in [label,'all']:
                totals[key].update(changed=1,corrected=int(correct),damaged=int(not correct),
                    added_true=int(added and k in yes[q]),added_false=int(added and k not in yes[q]),
                    removed_true=int(not added and k in yes[q]),removed_false=int(not added and k not in yes[q]))
        trials.append([row['disagreement'],row['uncertainty'],len(row['changed']),net,len(asked)])
    return p,v,totals,trials


def evaluate():
    from scipy.stats import spearmanr
    master=DEST/'all_sealed.json'
    d=defaultdict(lambda:defaultdict(Counter));rows=defaultdict(list)
    with ProcessPoolExecutor(6) as pool:
        for p,v,totals,samples in pool.map(assess,read(master)['files'].items()):
            for k,c in totals.items(): d[p][k].update(c)
            rows[p].extend(samples)
    results={}
    for p,rs in rows.items():
        x=np.array(rs)
        def correlation(i,j):
            if np.unique(x[:,i]).size<2 or np.unique(x[:,j]).size<2: return None
            return float(spearmanr(x[:,i],x[:,j]).statistic)
        results[p]=dict(counts=d[p],paid_batches=len(rs),questions=int(x[:,4].sum()),
            batches_no_output_change=int((x[:,2]==0).sum()),net_helpful_batches=int((x[:,3]>0).sum()),
            net_damaging_batches=int((x[:,3]<0).sum()),disagreement_vs_net=correlation(0,3),uncertainty_vs_net=correlation(1,3))
    atomic_json(PUBLIC/'face_current_evidence_effect_20261201.json',dict(results=results,upstream_sha=file_sha(master),
        scope='Same-frame change in candidate decisions on the 12 pilot streams. Offline one-to-one candidate truth, not track HOTA.'))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('phase',choices=['gen','evaluate'])
    globals()[a.parse_args().phase]()

