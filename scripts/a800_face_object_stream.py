"""Check availability and prospective cross-query evidence on the real causal stream."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from scipy.special import expit
from flex_uda.a100.mechanism import metadata, margin_bank
from scripts.a800_face_rank_stream import journal
from scripts.a800_face_focal_crowding import OUT as CROWD
from scripts.a800_face_pair_decision import cases, generation_guard, read, file_sha, atomic_json, PAIRS, PUBLIC
from scripts.a800_face_object_interaction import signature, posterior_weight
from scripts.a800_face_object_query import interval

OUT=CROWD.parent/'face_object_stream_20261201'
NAMES=('QUERY','COMMON','SIGNED','SHUFFLE','RSI')


def replay(case):
    guard=generation_guard()
    p,v=case['pair'],case['evaluated_video']
    model,target=PAIRS[p]
    md=metadata(target)
    eps=[e for e in md['episodes'] if e['video_id']==v]
    ix={e['expression_id']:i for i,e in enumerate(eps)}
    starts=np.array([e['start'] for e in eps]);nq=len(ix)
    obs=np.asarray(md['videos'][v]['observations'])
    source=margin_bank(target,model)
    rows,digest=journal(p,v)
    ev=defaultdict(list)
    for j,r in enumerate(rows):ev[r['frame_id']].append((j,r))
    order=np.argsort([e['expression_id'] for e in eps])
    wrong=np.empty(nq,int);wrong[order]=np.roll(order,1)
    sums=np.zeros(nq);counts=np.ones(nq)
    seen=defaultdict(set)
    memory=defaultdict(lambda:(np.zeros((3,nq)),np.ones((3,nq))))
    losses=np.zeros(2)
    c=Counter(cells=len(obs)*nq,calls=len(rows),videos=1)
    output=[None]*len(rows)
    idx=np.argsort(obs[:,0],kind='stable')
    blocks=np.split(idx,np.flatnonzero(np.diff(obs[idx,0]))+1)
    for block in blocks:
        f=int(obs[block[0],0]);ids=obs[block,1]
        c['earlier_cross_reach']+=sum(nq-len(seen[t]) for t in ids if t in seen)
        batch=ev.get(f)
        if not batch:continue
        current=defaultdict(set)
        for _,r in batch:current[r['track_id']].add(ix[r['query_id']])
        c['concurrent_other_query']+=sum(nq-len(s) for s in current.values())
        loc={t:i for i,t in enumerate(ids)}
        margin=source[starts[:,None]+block]
        native=expit(margin.astype(float))
        key=signature(margin)
        corr=key@key.T
        prior=posterior_weight(losses)
        records=[]
        for j,r in batch:
            q,t=ix[r['query_id']],r['track_id']
            k=loc[t]
            base=float(np.clip(native[q,k]+sums[q]/counts[q],0,1))
            num,den=memory[t]
            common,signed,sham=np.clip(base+num[:,q]/den[:,q],0,1)
            cross=bool(seen.get(t)) and q not in seen[t]
            output[j]=dict(frame=f,track=t,query=r['query_id'],fresh_cross=cross,
                           prob=[base,common,signed,sham,(1-prior)*base+prior*signed])
            records.append((j,r,q,t,k,base))
        # No answer is used for any forecast from this same timestamp.
        for j,r,q,t,k,base in records:
            answer=r['probability'];delta=answer-base
            sums[q]+=answer-native[q,k];counts[q]+=1
            h=np.stack((np.ones(nq),corr[:,q],corr[wrong,wrong[q]]))
            h[:,q]=0
            num,den=memory[t]
            num+=h*delta;den+=h**2
            if output[j]['fresh_cross']:
                losses+=(np.asarray(output[j]['prob'])[[0,2]]-answer)**2
            seen[t].add(q)
    assert not guard and all(r is not None for r in output)
    dest=OUT/p/(v+'.json')
    dest.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(dest,dict(rows=output,cost=c,pair=p,video=v,source_sha=digest,GT_open_attempts=0))
    return str(dest),file_sha(dest),c


def generate():
    started=time.monotonic()
    with ProcessPoolExecutor(6) as pool:files=list(pool.map(replay,cases()))
    assert len(files)==148 and sum(c['calls'] for _,_,c in files)==14038
    atomic_json(OUT/'before_GT.json',dict(files={f:h for f,h,_ in files},GT_open_attempts=0,
                seconds=time.monotonic()-started,new_GPU_calls=0))


def official_labels(target, video, requests):
    """Use tracker file frame numbers for TrackEval and image indices for generation."""
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, overlaps, matched_pairs
    bank=metadata(target)['videos'][video]
    frames=defaultdict(list)
    for (image_time, track),line in zip(bank['observations'],bank['lines'],strict=True):
        values=line.split(',')
        assert track==int(float(values[1]))
        frames[image_time].append((int(float(values[0])),int(track),list(map(float,values[2:6]))))
    cache, matches = {}, {}
    result=[]
    for time,query,track in requests:
        if (time,query) not in matches:
            observations=frames[time]
            f=observations[0][0]
            assert all(t==f for t,_,_ in observations)
            if query not in cache:cache[query]=load_eval_gt(gt_root(target),video,query)
            ids=[i for _,i,_ in observations]
            boxes=np.array([b for _,_,b in observations]);boxes[:,2:]+=boxes[:,:2]
            def matched(frame):
                gt=[b for _,b in cache[query].get(frame,[])]
                return {ids[j] for j in matched_pairs(overlaps(boxes,gt),list(range(len(ids))))}
            correct=matched(f)
            matches[time,query]=(correct,correct if f==time else matched(time),f-time)
        correct,legacy,offset=matches[time,query]
        result.append((int(track in correct),int(track in legacy),offset))
    return result


def offline(args):
    name,h,prior,prior_sha=args
    assert file_sha(Path(name))==h and file_sha(Path(prior))==prior_sha
    d=read(Path(name));old=read(Path(prior));p,v=d['pair'],d['video'];truth=old['rows']
    labels=official_labels(old['target'],v,[(r['frame'],r['query'],r['track']) for r in truth])
    for r,(y,legacy,offset) in zip(truth,labels,strict=True):
        r['y']=y
        d['cost']['labels_changed_from_image_index']=d['cost'].get('labels_changed_from_image_index',0)+int(y!=legacy)
        d['cost']['offset_nonzero_calls']=d['cost'].get('offset_nonzero_calls',0)+int(offset!=0)
    assert (d['pair'],d['video'])==(p,v) and len(d['rows'])==len(truth)
    assert read(Path(prior))['source_sha']==d['source_sha']
    acc=defaultdict(Counter)
    decomposition=defaultdict(Counter)
    for pred,row in zip(d['rows'],truth):
        assert all(pred[k]==row[k] for k in ('frame','track','query'))
        y,teacher=row['y'],row['p']
        baseline=pred['prob'][0]
        for m,prob in zip(NAMES,pred['prob']):
            if pred['fresh_cross']:
                step=prob-baseline
                err=2*step*(teacher-y)
                strata=['all', 'teacher_right' if (teacher>.5)==y else 'teacher_wrong']
                if teacher<=.2 or teacher>=.8:
                    strata.append('confident_right' if (teacher>.5)==y else 'confident_wrong')
                for stratum in strata:
                    decomposition[m,stratum].update(n=1,displacement=step**2,alignment=2*step*(baseline-teacher),
                        mismatch=err,gt=(prob-y)**2-(baseline-y)**2,teacher=(prob-teacher)**2-(baseline-teacher)**2,
                        rewarded_harm=int((prob-teacher)**2<(baseline-teacher)**2 and (prob-y)**2>(baseline-y)**2))
            for sub in (['all','fresh_cross'] if pred['fresh_cross'] else ['all']):
                acc[m,sub].update(n=1,gt=(prob-y)**2,teacher=(prob-teacher)**2,
                    delta_gt=(prob-y)**2-(baseline-y)**2,delta_teacher=(prob-teacher)**2-(baseline-teacher)**2,
                    fixed=int(((prob>.5)==y) and ((baseline>.5)!=y)),harmed=int(((prob>.5)!=y) and ((baseline>.5)==y)))
    return p,v,acc,d['cost'],decomposition


def evaluate():
    seal=read(OUT/'before_GT.json');crowd=read(CROWD/'before_GT.json')
    tasks=[]
    for path,sha in seal['files'].items():
        q=CROWD/Path(path).relative_to(OUT)
        tasks.append((path,sha,str(q),crowd['files'][str(q)]))
    data=defaultdict(dict);cost=defaultdict(Counter);decomp=defaultdict(Counter)
    with ProcessPoolExecutor(6) as pool:
        for p,v,acc,values,dec in pool.map(offline,tasks):
            for (m,group),a in dec.items():decomp['/'.join((p,m,group))].update(a)
            cost[p].update(values)
            for k,a in acc.items():data[(p,*k)][v]=a
    results={}
    for (p,m,sub),vs in sorted(data.items()):
        a=Counter()
        for vals in vs.values():a.update(vals)
        r={k:a[k]/a['n'] for k in ('gt','teacher','delta_gt','delta_teacher')}
        r.update({k:a[k] for k in ('n','fixed','harmed')})
        if p not in ('C2','C5'):
            r['ci_gt']=interval(vs,'delta_gt','n',lambda v:v)
            if p in ('C3','C4'):r['ci_gt_competition']=interval(vs,'delta_gt','n',lambda v:v.split('_c')[0])
        results['/'.join((p,m,sub))]=r
    parts={}
    for key,a in decomp.items():
        n=a['n']
        assert abs(a['gt']-a['teacher']-a['mismatch'])<1e-8
        assert abs(a['teacher']-a['displacement']-a['alignment'])<1e-8
        parts[key]=dict(n=n,rewarded_harm=a['rewarded_harm'],**{k:a[k]/n for k in ('displacement','alignment','mismatch','gt','teacher')})
    atomic_json(PUBLIC/'face_object_stream_20261201.json',dict(results=results,cost=cost,posthoc_decomposition=parts,root=str(OUT),
                seal=file_sha(OUT/'before_GT.json'),GT_open_attempts=0,new_GPU_calls=0,seconds=seal['seconds']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('generate','evaluate'))
    {'generate':generate,'evaluate':evaluate}[ap.parse_args().stage]()

