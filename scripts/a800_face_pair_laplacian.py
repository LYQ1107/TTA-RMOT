"""Learn track-order corrections from real simultaneous fixations, test on a sealed dense schedule."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.special import expit,logit
from scipy.stats import rankdata
from scripts.a800_face_conditional_transfer import OUT,PUBLIC,PAIRS,RAW,cases,read,file_sha,atomic_json,generation_guard,margin_bank,metadata
from scripts.a800_face_transfer_dense_probe import ROOT as DENSE,runtime

ROOT=OUT/'pair_laplacian'


class PairGraph:
    def __init__(self):
        self.edges=defaultdict(lambda:np.zeros(2))
        self.effect={}

    def update(self,rows):
        for a,b,weight,residual in rows:
            if a>b:
                a,b,residual=b,a,-residual
            self.edges[a,b]+=[weight,weight*residual]
        nodes=sorted({n for edge in self.edges for n in edge})
        lookup={n:i for i,n in enumerate(nodes)}
        laplacian=np.eye(len(nodes))
        rhs=np.zeros(len(nodes))
        for (a,b),(w,z) in self.edges.items():
            i,j=lookup[a],lookup[b]
            laplacian[i,i]+=w
            laplacian[j,j]+=w
            laplacian[i,j]-=w
            laplacian[j,i]-=w
            rhs[i]+=z
            rhs[j]-=z
        self.effect=dict(zip(nodes,np.linalg.solve(laplacian,rhs)))


def contract():
    g=PairGraph()
    g.update([(1,2,1.,2.)])
    assert np.allclose([g.effect[1],g.effect[2]],[2/3,-2/3])
    h=PairGraph()
    h.update([(2,1,1.,-2.),(3,4,1.,0.)])
    assert h.effect[1]==g.effect[1] and h.effect[3]==0


def predict(task):
    c,probes=task
    guard=generation_guard()
    pair,v=c['pair'],c['evaluated_video']
    model,target=PAIRS[pair]
    src=RAW/pair/v
    seal=read(src/'sealed.json')
    assert file_sha(src/'scores.npy')==seal['scores_sha'] and file_sha(src/'answers.jsonl')==seal['answers_sha']
    direct=np.load(src/'scores.npy',mmap_mode='r')
    meta=metadata(target)
    bank=meta['videos'][v]
    observations=np.asarray(bank['observations'])
    entries=[q for q in meta['episodes'] if q['video_id']==v]
    queries={e['expression_id']:i for i,e in enumerate(entries)}
    native=margin_bank(target,model)
    starts=np.array([e['start'] for e in entries])
    official=np.array([int(float(l.split(',')[0])) for l in bank['lines']])
    frames=dict(np.unique(np.column_stack((official,observations[:,0])),axis=0))
    events=defaultdict(lambda:defaultdict(list))
    for line in (src/'answers.jsonl').read_text().splitlines():
        r=json.loads(line)
        assert max(r['causal_frames'])<=r['frame_id'] and r['video_id']==v
        events[r['frame_id']][queries[r['query_id']]].append((r['track_id'],r['probability']))
    probes_at=defaultdict(list)
    for p in probes:
        probes_at[frames[p['frame']]].append(p)
    graphs=defaultdict(PairGraph)
    seen=set()
    precision,cov=1.,0.
    n_edges,checked=0,0
    brier=np.zeros(2)
    output=[]
    for frame in sorted(set(probes_at)|set(events)):
        idx=np.flatnonzero(observations[:,0]==frame)
        where={tr:i for i,tr in enumerate(observations[idx,1])}
        src_margin=native[starts[:,None]+idx].astype(float)
        weight=float(np.clip(cov/precision,0,1))
        if frame not in events:
            for p in probes_at[frame]:
                q=queries[p['query']]
                tr=p['track_ids']
                cols=[where[t] for t in tr]
                base=src_margin[q,cols]
                effects=np.array([graphs[q].effect.get(t,0.) for t in tr])
                current=direct[q,idx[cols]]
                run=dict(id=p['list_id'],any_support=any(t in graphs[q].effect for t in tr),
                    k=int((current>0).sum()),target_count=len(tr),weight=weight)
                # Store the selected track indices; preserve original tracker ordering on exact ties.
                for m,z in [('source',base),('graph',base+effects),('recursive',base+weight*effects),('direct',current)]:
                    run[m]=np.lexsort((cols,-z)).tolist()
                    run[m+'_ties']=np.unique(z,return_inverse=True)[1].tolist()
                output.append(run)
        else:
            for q,rows in events[frame].items():
                if len(rows)<2:
                    continue
                assert len({t for t,y in rows})==len(rows)
                batch=[]
                g=graphs[q]
                for (a,y),(b,z) in combinations(rows,2):
                    delta=src_margin[q,where[a]]-src_margin[q,where[b]]
                    teacher_gap=logit(np.clip(y,expit(-6),expit(6)))-logit(np.clip(z,expit(-6),expit(6)))
                    target=float(expit(teacher_gap))
                    edge=(q,min(a,b),max(a,b))
                    if edge not in seen and (a in g.effect or b in g.effect):
                        s=float(expit(delta))
                        new=float(expit(delta+g.effect.get(a,0.)-g.effect.get(b,0.)))
                        error=target-s
                        changed=new-s
                        precision+=changed**2
                        cov+=changed*error
                        brier+=np.square([error,target-new])
                        checked+=1
                    seen.add(edge)
                    batch.append((a,b,1/(len(rows)-1),np.clip(teacher_gap-delta,-2.,2.)))
                n_edges+=len(batch)
                g.update(batch)
    path=ROOT/f'{pair}_{v}.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in output))
    assert not guard
    return dict(path=str(path),sha=file_sha(path),pair=pair,video=v,retained=len(output),edges=n_edges,
        distinct=len(seen),verified=checked,squared_error=brier.tolist(),final_weight=float(np.clip(cov/precision,0,1)))


def generate():
    contract()
    guard=generation_guard()
    path=DENSE/'schedule.jsonl'
    assert file_sha(path)==read(DENSE/'schedule_sha.json')['sha']
    by=defaultdict(list)
    for line in path.read_text().splitlines():
        r=json.loads(line)
        by[r['target'],r['video']].append(r)
    ROOT.mkdir(exist_ok=True)
    tasks=[(c,by[c['target'],c['evaluated_video']]) for c in cases() if (c['target'],c['evaluated_video']) in by]
    with ProcessPoolExecutor(6) as pool:
        rows=list(pool.map(predict,tasks))
    assert len(rows)==48 and not guard
    atomic_json(ROOT/'sealed.json',dict(units=rows,GT_open_attempts=0,schedule_sha=file_sha(path)))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    master=ROOT/'sealed.json'
    units=read(master)['units']
    original={r['list_id']:r for r in runtime()}
    truth={}
    results={}
    methods=('source','graph','recursive','direct')
    for pair,(_,target) in PAIRS.items():
        selected=[u for u in units if u['pair']==pair]
        bins=np.zeros((len(selected),len(methods),8))
        budgets=np.zeros(4)
        errors=np.zeros(2)
        for n,u in enumerate(selected):
            v=u['video']
            budgets+=[u['edges'],u['distinct'],u['verified'],u['retained']]
            errors+=u['squared_error']
            fp=Path(u['path'])
            assert file_sha(fp)==u['sha']
            for line in fp.read_text().splitlines():
                r=json.loads(line)
                row=original[r['id']]
                key=target,v,row['query']
                if key not in truth:
                    truth[key]=load_eval_gt(gt_root(target),v,row['query'])
                boxes=np.array(row['boxes'],float)
                boxes[:,2:]+=boxes[:,:2]
                gt=truth[key].get(row['frame'],[])
                matched=matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))
                y=np.isin(np.arange(len(boxes)),list(matched))
                pos=y.sum()
                neg=len(y)-pos
                base_selection=set(r['source'][:r['k']])
                for j,m in enumerate(methods):
                    selection=set(r[m][:r['k']])
                    recovered=sum(bool(y[i]) for i in selection-base_selection)
                    lost=sum(bool(y[i]) for i in base_selection-selection)
                    hit=int(y[r[m][:r['k']]].sum()) if r['k'] else 0
                    auc=0.
                    if pos and neg:
                        ranks=rankdata(r[m+'_ties'])
                        auc=(ranks[y].sum()-pos*(pos+1)/2)/(pos*neg)
                    bins[n,j]+=[hit,auc,int(pos*neg>0),int(r['any_support']),int(r['any_support'] and 0<r['k']<len(y)),r['k'],recovered,lost]
        values=bins.sum(0)
        result={m:dict(true_positive=int(t[0]),mixed_lists=int(t[2]),avg_within_list_auc=float(t[1]/t[2]),
            support_lists=int(t[3]),support_and_boundary=int(t[4]),predictions=int(t[5]),recovered_vs_source=int(t[6]),lost_vs_source=int(t[7])) for m,t in zip(methods,values)}
        result['support']=dict(comparisons=int(budgets[0]),distinct_pairs=int(budgets[1]),verified_new_pairs=int(budgets[2]),
            lists=int(budgets[3]),teacher_brier=(errors/budgets[2]).tolist() if budgets[2] else None)
        results[pair]=result
    atomic_json(PUBLIC/'face_pair_laplacian_20261201.json',dict(results=results,seal_sha=file_sha(master),
        new_teacher_calls=0,offline_GT_only=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['generate','evaluate'])
    globals()[parser.parse_args().phase]()
