"""Test whether causal co-moving overlaps indicate redundant SportsMOT candidates."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import csv

import numpy as np

from scripts import a800_face_entry_budget as archive
from scripts import a800_face_sports_generic_persistence as generic
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import ci, table

NAME='face_sports_overlap_precision_20261203'
OUT=archive.OUT.with_name(NAME)
PUBLIC=archive.full.run.PUBLIC
gaze,read,sha,write=archive.gaze,archive.read,archive.sha,archive.write
DIRECTIONS=('C3','C4')
ARMS=('FRAME','COHERENT','SCORE_K')


def pair_limits(boxes):
    left,right=np.triu_indices(len(boxes),1)
    a,b=boxes[left],boxes[right]
    scale=np.maximum((a[:,2:]+b[:,2:])/2,1e-9)
    delta=(a[:,:2]+a[:,2:]/2)-(b[:,:2]+b[:,2:]/2)
    hi=np.minimum(a[:,:2]+a[:,2:],b[:,:2]+b[:,2:])
    lo=np.maximum(a[:,:2],b[:,:2])
    inter=np.maximum(0,hi-lo).prod(1)
    union=a[:,2:].prod(1)+b[:,2:].prod(1)-inter
    close=(inter>=.85*union)&(abs(delta)<=.10*scale).all(1)
    return left[close],right[close],delta[close],scale[close]


def selection(old, protected, ages, scores, ids, edges):
    order=np.lexsort((ids,-scores,-ages,~protected))
    active=set()
    out=old.copy()
    removed=[]
    for j in order[old[order]]:
        keeper=edges.get(j,set())&active
        if keeper and not protected[j]:
            out[j]=False
            retained=next(i for i in order if i in keeper)
            removed.append((int(j),int(retained)))
        else:
            active.add(j)
    return out,removed


def decode(obs,boxes,base,scores,paid):
    book=defaultdict(list)
    for f,q,k,_,p in paid:
        book[f].append((q,k,p))
    output={a:base.copy() for a in ARMS}
    recent={}
    ages={}
    pairs={}
    prev=None
    counts=Counter()
    trace={a:[] for a in ARMS[:2]}
    for frame,ix in gaze.by_frame(obs).items():
        ids=obs[ix,1]
        now=set(ids)
        ages={i:1+ages.get(i,0) if prev==frame-1 else 1 for i in ids}
        recent={k:p for k,p in recent.items() if prev==frame-1 and k[1] in now}
        for q,k,p in book[frame]:
            recent[q,k]=p
        instantaneous,sustained=defaultdict(set),defaultdict(set)
        newer={}
        for l,r,delta,scale in zip(*pair_limits(boxes[ix]),strict=True):
            address=tuple(sorted((ids[l],ids[r])))
            delta=delta if ids[l]<ids[r] else -delta
            history=pairs.get(address) if prev==frame-1 else None
            run=1
            if history is not None and (abs(delta-history[1])<=.10*scale).all():
                run=history[0]+1
            newer[address]=(run,delta)
            instantaneous[l].add(r)
            instantaneous[r].add(l)
            if run>=3:
                sustained[l].add(r)
                sustained[r].add(l)
            counts.update(overlap_pairs=1,coherent_pairs=int(run>=3))
        pairs,prev=newer,frame
        if not instantaneous:
            continue
        age=np.array([ages[t] for t in ids])
        kept_protected=np.zeros((len(base),len(ids)),dtype=bool)
        local={t:j for j,t in enumerate(ids)}
        for (q,t),p in recent.items():
            if p>.5:
                kept_protected[q,local[t]]=True
        for q,old in enumerate(base[:,ix]):
            protected=kept_protected[q]
            for a,edges in zip(ARMS,(instantaneous,sustained)):
                if not edges:
                    continue
                kept,drops=selection(old,protected,age,scores[q,ix],ids,edges)
                if drops:
                    assert np.array_equal(kept[protected],old[protected])
                    output[a][q,ix]=kept
                    trace[a].extend([[q,int(ix[x]),int(ix[y])] for x,y in drops])
            need=int(output['COHERENT'][q,ix].sum()-(old&protected).sum())
            eligible=np.flatnonzero(old&~protected)
            order=np.lexsort((ids[eligible],-scores[q,ix[eligible]]))
            if need<len(eligible):
                bounded=old&protected
                bounded[eligible[order[:need]]]=True
                output['SCORE_K'][q,ix]=bounded
        np.testing.assert_array_equal(output['COHERENT'][:,ix].sum(1),output['SCORE_K'][:,ix].sum(1))
    assert all(not np.any(x&~base) for x in output.values())
    return output,dict(counts),trace


def contract():
    obs=np.array([(f,t) for f in (1,2,3,5) for t in (1,2,3)])
    by=np.tile([[0.,0.,10.,20.],[0.,0.,10.,20.],[0.,30.,10.,20.]],(4,1))
    base=np.ones((2,len(obs)),bool)
    scores=np.tile([0.,1.,2.],(2,4))
    paid=[(2,1,1,'CROP',.7),(2,1,2,'CROP',.9)]
    now,counts,trace=decode(obs,by,base,scores,paid)
    assert counts==dict(overlap_pairs=4,coherent_pairs=1)
    assert trace['COHERENT']==[[0,6,7]]
    assert now['COHERENT'][0,6:9].tolist()==[False,True,True]
    assert now['SCORE_K'][0,6:9].tolist()==[False,True,True]
    assert now['COHERENT'][1].all() and now['COHERENT'][0,9:].all()
    preview,_,_=decode(obs[:9],by[:9],base[:,:9],scores[:,:9],paid)
    for a in ARMS:
        np.testing.assert_array_equal(now[a][:,:9],preview[a])
    print('PASS simultaneous distinct hypotheses, paid protection, pair resets and prefix counts',flush=True)


def sources():
    p=archive.OUT/'before_GT.json'
    master=read(p)
    assert len(master['plans'])==148 and not master['GT_open_attempts']
    units={p:h for p,h in master['plans'].items() if Path(p).parent.name in DIRECTIONS}
    assert len(units)==90
    return p,units


def generate_one(item):
    guard=gaze.generation_guard()
    path,expected=item
    assert sha(Path(path))==expected
    plan=read(Path(path))
    assert not plan['GT_open_attempts']
    d,v,model,target,md,obs,base,scores=archive.bank(plan['unit'])
    root=OUT/d/v
    file=root/'sealed.json'
    if file.exists():
        old=read(file)
        assert old['parent']==expected and not old['GT_open_attempts']
        return str(file),sha(file)
    assert target=='SportsMOT' and len(plan['paid'])==plan['unit']['calls']
    boxes=np.asarray([r.split(',')[2:6] for r in md['videos'][v]['lines']],dtype=float)
    out,counts,trace=decode(obs,boxes,base,scores,plan['paid'])
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    show=obs[:,0]<=cut
    preview,_,short_trace=decode(obs[show],boxes[show],base[:,show],scores[:,show],
                                [r for r in plan['paid'] if r[0]<=cut])
    parent=plan['unit']['task']
    tasks={'BASE':dict(parent,method='BASE')}
    receipts={'BASE':plan['unit']['seal_sha256']}
    names=[]
    for a,x in out.items():
        np.testing.assert_array_equal(x[:,show],preview[a])
        if a in trace:
            assert short_trace[a]==[[q,p,k] for q,p,k in trace[a] if show[p]]
        if np.array_equal(base,x):
            tasks[a]=dict(parent,method=a)
            receipts[a]=receipts['BASE']
        else:
            dest=root/a
            gaze.seal_mask(dest,md,x.ravel(),method=a,model=model,target=target,GT_open_attempts=0)
            tasks[a]=dict(pair=d,video=v,method=a,folder=str(dest))
            receipts[a]=sha(dest/'predictions_seal.json')
            names.append(a)
    assert not guard
    detail=root/'drops.json'
    write(detail,trace)
    write(file,dict(tasks=tasks,receipts=receipts,new=names,counts=counts,trace=sha(detail),
                    parent=expected,source=path,GT_open_attempts=0,
                    calls=plan['unit']['calls'],tokens=plan['unit']['tokens'],
                    episodes=plan['unit']['episodes']))
    return str(file),sha(file)


def generate():
    contract()
    guard=gaze.generation_guard()
    p,saved=sources()
    begin=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(generate_one,saved.items()))
    assert len(units)==90 and not guard
    write(OUT/'before_GT.json',dict(units=units,source=sha(p),wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evidence(item):
    from scripts.a800_face_proxy_risk import truth

    folder,unit=item
    d,v=(unit['tasks']['BASE'][k] for k in ('pair','video'))
    md=gaze.subset_metadata('SportsMOT',v)
    y=truth(md,'SportsMOT',v)
    selects,_=generic.expressions([e['query_text'] for e in md['episodes']])
    base=gaze.mask_from_seal(Path(unit['tasks']['BASE']['folder']),md)
    notes={}
    for arm in ARMS:
        mask=gaze.mask_from_seal(Path(unit['tasks'][arm]['folder']),md)
        removed=base&~mask
        notes[arm]=dict(dropped=int(removed.sum()),matched=int((removed&y).sum()),
                        generic_drop=int(removed[selects].sum()),generic_matched=int((removed&y)[selects].sum()))
    trace=read(Path(folder)/'drops.json')
    for arm,rows in trace.items():
        notes[arm]['both_matched']=sum(bool(y[q,i] and y[q,j]) for q,i,j in rows)
    return d,v,notes,[md['episodes'][i]['expression_id'] for i in selects]


def generic_hota(block,expressions):
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    h=HOTA({'PRINT_CONFIG':False})
    groups={}
    for t in block:
        csv_path=Path(t['folder'])/'results/pedestrian_detailed.csv'
        relevant=set(expressions[t['video']])
        if not relevant:
            continue
        with csv_path.open() as f:
            for row in csv.DictReader(f):
                name=row['seq']
                if name.split('+',1)[-1] in relevant:
                    groups[name]=unpack(row,h)
    assert len(groups)==105
    m=h.combine_sequences(groups)
    return {k:float(m[k].mean()*100) for k in ('HOTA','AssA','DetA','DetRe')}


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    source=OUT/'before_GT.json'
    master=read(source)
    old,saved=sources()
    assert master['source']==sha(old) and not master['GT_open_attempts']
    inspected=[]
    for path,h in master['units'].items():
        file=Path(path)
        assert sha(file)==h
        z=read(file)
        assert not z['GT_open_attempts'] and z['parent']==saved[z['source']]
        assert z['parent']==sha(Path(z['source'])) and z['trace']==sha(file.parent/'drops.json')
        for a,t in z['tasks'].items():
            folder=Path(t['folder'])
            assert sha(folder/'predictions_seal.json')==z['receipts'][a]
            gaze.verify_predictions(folder)
        inspected.append((str(file.parent),z))
    tasks=[z['tasks'][a] for _,z in inspected for a in z['new']]
    official=evaluate_many(tasks,max_workers=16,use_cache=False) if tasks else dict(evaluated=0)
    pins={}
    for t in tasks:
        path=Path(t['folder'])
        proof=path/'official_completion.json'
        done=read(proof)
        assert done['status']=='PASS' and done['prediction_seal_sha256']==sha(path/'predictions_seal.json')
        assert done['detailed_sha256']==sha(path/'results/pedestrian_detailed.csv')
        pins[str(proof)]=sha(proof)
    write(OUT/'official_receipts.json',dict(source=sha(source),receipts=pins))
    with ProcessPoolExecutor(12) as pool:
        results=list(pool.map(evidence,inspected))
    scores,slice_,comparison,errors,exposure,gates={}, {}, {}, {}, {}, {}
    for d in DIRECTIONS:
        units=[z for _,z in inspected if z['tasks']['BASE']['pair']==d]
        assert len(units)==45 and len({u['tasks']['BASE']['video'] for u in units})==45
        assert sum(u['episodes'] for u in units)==466 and sum(u['calls'] for u in units)==908
        expressions={v:exp for c,v,_,exp in results if c==d}
        by=defaultdict(dict)
        scores[d],slice_[d],errors[d]={},{},{a:Counter() for a in ARMS}
        exposure[d]=Counter()
        for z in units:
            exposure[d].update(z['counts'])
        for a in ('BASE',*ARMS):
            block=[z['tasks'][a] for z in units]
            scores[d][a],eval_,delta=result(block)
            assert delta==0.
            slice_[d][a]=generic_hota(block,expressions)
            for v,value in eval_.items():
                by[v][a]=value
        for c,v,r,_ in results:
            if c==d:
                for a,n in r.items():
                    errors[d][a].update(n)
        pairs=[(a,'BASE') for a in ARMS]+[('COHERENT','SCORE_K')]
        comparison[d]={f'{a}-{b}':intervals(by,a,b,False) for a,b in pairs}
        p,q,ref=(scores[d][a] for a in ('COHERENT','SCORE_K','BASE'))
        gates[d]=dict(over_base=p['HOTA']>ref['HOTA'],over_score=p['HOTA']>q['HOTA'],
                      recall=p['DetRe']>=ref['DetRe']-.5)
    final=dict(scores=scores,generic=slice_,comparisons=comparison,drops=errors,exposure=exposure,
               gates=gates,passed=all(all(x.values()) for x in gates.values()),official=official,
               source=sha(source),official_pin=sha(OUT/'official_receipts.json'),GT_open_attempts=0,
               predictions=len(tasks),wall=master['wall'])
    p=PUBLIC/NAME
    write(p.with_suffix('.json'),final)
    metrics=('HOTA','DetA','AssA','DetRe','IDF1','TP50','FP50','rows')
    fields=('dropped','matched','generic_drop','generic_matched','both_matched')
    p.with_suffix('.md').write_text('\n\n'.join([
        '# SportsMOT 持续重叠候选的在线保留',
        f'完整 90 个方向–视频和 932 个表达。两向门槛是否通过为 {final["passed"]}。',
        table(['方向','读出',*metrics],[[d,a,*[x[k] for k in metrics]] for d,r in scores.items() for a,x in r.items()]),
        table(['方向','读出','泛称 HOTA','泛称 DetA','泛称 AssA','泛称 DetRe'],
              [[d,a,*[x[k] for k in ('HOTA','DetA','AssA','DetRe')]] for d,r in slice_.items() for a,x in r.items()]),
        table(['方向','比较','HOTA 差','95% 录像区间'],
              [[d,a,x['delta'],ci(x['ci95'])] for d,r in comparison.items() for a,x in r.items()]),
        table(['方向','读出','删行','其中真行','泛称删行','泛称真行','重叠两框均匹配'],
              [[d,a,*[x.get(k,'—') for k in fields]] for d,r in errors.items() for a,x in r.items()]),
        table(['方向','重叠对观测','连续贴合对观测','超过原方法','超过同人数源分','保召回'],
              [[d,*[exposure[d].get(k,0) for k in ('overlap_pairs','coherent_pairs')],
                *['通过' if x else '未过' for x in gates[d].values()]] for d in DIRECTIONS]),
        (f'实际变化的 {len(tasks)} 套预测先封存再官评，未变化者复用原预测收据。' if tasks
         else '固定候选中没有符合预设阈值的重叠对。全部输出与原方法逐行一致，复用已核验的正式官评。'),
        f'前缀逐行相同，生成 GT 打开、未来帧、GPU 和新问答均为 0。CPU 生成用时 {master["wall"]:.2f} 秒。'
        'GT 事后诊断只用封存的匹配候选。45 个视频成对重采样 2,000 次，seed 0。全部 DEV。',
        f'[预登记]({NAME}_PROTOCOL.md)'
    ])+'\n')
    print('RESULT',final['passed'],exposure,errors,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
