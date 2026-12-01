"""Fixed-action test of signed within-object evidence across queries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve
from scipy.special import expit
from scipy.stats import rankdata

from scripts.a800_face_object_query import (OUT as BASE, PAIRS, PUBLIC, atomic_json, file_sha, generation_guard,
    inputs, interval, layout, observe, official, posterior_weight, read)
from flex_uda.active.object_query_design import ridge

OUT = BASE.parent / 'face_object_interaction_fixed_20261201'
METHODS = ('QUERY','SIGNED','SHUFFLE','RSI')


def signature(margin):
    rows = rankdata(margin, method='average', axis=1)
    rows -= rows.mean(axis=1, keepdims=True)
    length = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, length, out=np.zeros_like(rows), where=length>0)


def fitted(source, paid, answers, key, tests):
    nq, nt = source.shape
    features = key @ key.T
    q, t = np.divmod(paid, nt)
    def covariance(rows, cols):
        return (1. + (rows[:, None] == q) +
                (cols[:, None] == t) * features[rows[:, None], q])
    kernel = covariance(q,t)
    kernel.flat[::len(paid)+1] += 1.
    weights = solve(kernel, answers-source.ravel()[paid], assume_a='pos') if len(paid) else np.empty(0)
    return np.clip(source.ravel()[tests] + covariance(*np.divmod(tests, nt)) @ weights, 0, 1)


def check():
    margin = np.array([[1,3,2],[-1,-3,-2],[0,0,0]])
    src = expit(margin)
    key = signature(margin)
    np.testing.assert_allclose(key@key.T,[[1,-1,0],[-1,1,0],[0,0,0]],atol=1e-12)
    paid=np.array([0,4,7])
    values=np.array([.8,.9,.2])
    all_ix=np.arange(src.size)
    np.testing.assert_allclose(fitted(src,paid,values,key*0,all_ix),ridge(src,paid,values,False)[0].ravel())
    swapped = np.array([2,0,1])
    matrix=np.arange(src.size).reshape(src.shape)[:,swapped]
    new_paid=np.array([np.flatnonzero(matrix==i)[0] for i in paid])
    original=fitted(src,paid,values,key,all_ix)
    np.testing.assert_allclose(fitted(src[:,swapped],new_paid,values,signature(margin[:,swapped]),all_ix),original[matrix.ravel()])


def generate():
    check()
    started=time.monotonic()
    guard=generation_guard()
    seal=read(BASE/'before_GT.json')
    frames,bank=inputs()
    OUT.mkdir(parents=True,exist_ok=True)
    last={}
    losses=defaultdict(lambda:np.zeros(2))
    files={}
    recs=BASE/'frames.json'
    assert file_sha(recs)==seal['files'][str(recs)]
    ledger=OUT/'audit_predictions_before_reveal.jsonl'
    with ledger.open('w') as stream:
        for r in read(recs):
            if r['policy']!='ADAPT':continue
            i,pair=r['frame'],r['pair']
            f=frames[i]
            state=(pair,f['video'])
            assert f['frame']>last.get(state,-1)
            last[state]=f['frame']
            rows,tr=layout(f,bank)
            model,target=PAIRS[pair]
            assert target==f['target']
            margin=np.asarray([row['margins'][model] for row in rows])[:,tr]
            src=expit(margin)
            all_ix=np.arange(src.size)
            parent=BASE/f'{i:03}_{pair}_ADAPT.npz'
            assert file_sha(parent)==seal['files'][str(parent)]
            with np.load(parent) as z:
                paid,audit=z['paid'],z['audit']
                reference_query=z['pred'][1]
            design=paid[:-len(audit)]
            np.testing.assert_array_equal(paid[len(design):],audit)
            pre_ans=observe(rows,tr,design)
            key=signature(margin)
            pred_q=ridge(src,design,pre_ans,False)[0].ravel()[audit]
            pred_signed=fitted(src,design,pre_ans,key,audit)
            pre=np.stack([pred_q,pred_signed])
            stream.write(json.dumps(dict(frame=i,pair=pair,audit=audit.tolist(),prior=posterior_weight(losses[state]),
                                         pre=pre.tolist()))+'\n')
            stream.flush()
            actual=observe(rows,tr,audit)
            losses[state]+=((pre-actual)**2).sum(axis=1)
            w=posterior_weight(losses[state])
            ans=np.concatenate([pre_ans,actual])
            q=ridge(src,paid,ans,False)[0].ravel()
            real=fitted(src,paid,ans,key,all_ix)
            sham=fitted(src,paid,ans,np.roll(key,1,axis=0),all_ix)
            pred=np.stack([q,real,sham,(1-w)*q+w*real])
            pred[:,paid]=ans
            np.testing.assert_allclose(pred[0],reference_query.ravel(),atol=1e-12,rtol=0)
            path=OUT/f'{i:03}_{pair}.npz'
            np.savez_compressed(path,pred=pred.reshape((4,*src.shape)),paid=paid,audit=audit,pre=pre,weight=w)
            files[str(path)]=file_sha(path)
    files[str(ledger)]=file_sha(ledger)
    assert not guard and len(files)==397
    atomic_json(OUT/'before_GT.json',dict(files=files,previous_seal=file_sha(BASE/'before_GT.json'),GT_open_attempts=0,
                views=198,logical_questions=seal['cost'],new_GPU_calls=0,seconds=time.monotonic()-started))


def evaluate():
    seal=read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts']
    for path,digest in seal['files'].items():assert file_sha(Path(path))==digest
    frames,bank=inputs()
    groups=defaultdict(lambda:defaultdict(Counter))
    cache={}
    for i,f in enumerate(frames):
        rows,tr=layout(f,bank)
        y,g=official(rows,tr,cache)
        teacher=observe(rows,tr,np.arange(y.size)).reshape(y.shape)
        for pair,(_,t) in PAIRS.items():
            if t!=f['target']:continue
            with np.load(OUT/f'{i:03}_{pair}.npz') as z:
                pred,paid,weight=z['pred'],z['paid'],float(z['weight'])
            held=np.ones(y.shape,bool)
            held.flat[paid]=False
            selects=pred>.5
            denom=selects.sum(axis=2)+g
            f1=np.divide(2*(selects&y).sum(axis=2),denom,out=np.ones_like(denom,float),where=denom>0)
            for sub,subset in [('all',g>=0),('empty',g==0),('present',g>0)]:
                if not subset.any():continue
                allowed=held&subset[:,None]
                for m,method in enumerate(METHODS):
                    a=groups[pair,method,sub][f['video']]
                    a.update(lists=int(subset.sum()),cells=int(allowed.sum()), f1=float(f1[m,subset].sum()),
                             delta_f1=float((f1[m,subset]-f1[0,subset]).sum()),
                             gt=float(((pred[m,allowed]-y[allowed])**2).sum()),
                             delta_gt=float((((pred[m,allowed]-y[allowed])**2)-((pred[0,allowed]-y[allowed])**2)).sum()),
                             teacher=float(((pred[m,allowed]-teacher[allowed])**2).sum()),
                             fixed=int(np.sum(allowed & (selects[m]==y) & (selects[0]!=y))),
                             harmed=int(np.sum(allowed & (selects[m]!=y) & (selects[0]==y))),
                             weight=weight,frames=1)
    final={}
    for (pair,m,sub),vs in groups.items():
        a=Counter()
        for vals in vs.values():a.update(vals)
        r=dict(lists=a['lists'],cells=a['cells'],f1=a['f1']/a['lists'],gt=a['gt']/a['cells'],teacher=a['teacher']/a['cells'],
               delta_f1=a['delta_f1']/a['lists'],delta_gt=a['delta_gt']/a['cells'],fixed=a['fixed'],harmed=a['harmed'],
               mean_weight=a['weight']/a['frames'])
        if pair not in ('C2','C5'):
            for name,n,d in [('ci_f1','delta_f1','lists'),('ci_gt','delta_gt','cells')]:
                r[name]=interval(vs,n,d,lambda v:v)
                if pair in ('C3','C4'):r[name+'_competition']=interval(vs,n,d,lambda v:v.split('_c')[0])
        final['/'.join((pair,m,sub))]=r
    atomic_json(PUBLIC/'face_object_interaction_20261201.json',dict(results=final,root=str(OUT),
                seal=file_sha(OUT/'before_GT.json'), GT_open_attempts=0,new_GPU_calls=0,seconds=seal['seconds']))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('generate','evaluate','check'))
    {'check':check,'generate':generate,'evaluate':evaluate}[ap.parse_args().stage]()

