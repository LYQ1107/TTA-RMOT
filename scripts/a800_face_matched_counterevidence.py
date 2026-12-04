"""Separate signed revisits and check candidate dependence with a natural visual foil."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

from scripts import a800_face_census_named_counterevidence as evidence
from scripts import a800_face_colour_constancy as colour
from scripts import a800_face_kitti_clause_witness as witness

import a800_face_uncertain_followup as old

OUT=Path('/dev/shm/face_matched_counterevidence_20261204')
gaze,native,official=old.gaze,old.native,old.official
read,write,pin,verify,sha=old.read,old.write,old.pin,old.verify,old.sha
METHODS=('POSITIVE','NEGATIVE','PHYSICAL','STABLE','BOTH','BOTH_AT_BASE','BASE_AT_BOTH')
ARMS=('FULL','SHAM','SWAP')


def matching_donor(j,indices,xy,kind,shape,ids=None):
    ww,hh=shape
    b=np.asarray(xy[j])
    opts=[]
    if not kind[j] or np.any(b[2:]<8):
        return None
    for k in indices:
        c=xy[k]
        if j==k or kind[k]!=kind[j] or np.any(c[2:]<8):
            continue
        if any(np.any(x[:2]<0) or np.any(x[:2]+x[2:]>[ww,hh]) for x in (b,c)):
            continue
        if np.all(np.minimum(b[:2]+b[2:],c[:2]+c[2:])>np.maximum(b[:2],c[:2])):
            continue
        ratio=np.prod(c[2:]/b[2:])
        if not .45<=ratio<=2.2:
            continue
        opts.append((abs(np.log(ratio))+abs(np.log(c[2]*b[3]/(c[3]*b[2]))),int(k if ids is None else ids[k]),int(k)))
    return min(opts)[2] if opts else None


def patch(frame,target,donor,arm):
    if arm=='FULL':
        return frame
    a=np.asarray(target,float)
    b=np.asarray(donor,float)
    left,top=np.floor(a[:2]).astype(int)
    right,bottom=np.ceil(a[:2]+a[2:]).astype(int)
    rectangle=left,top,right,bottom
    dst=frame.crop(rectangle)
    b_rect=tuple(np.r_[np.floor(b[:2]),np.ceil(b[:2]+b[2:])].astype(int))
    other=frame.crop(b_rect)
    support=other.size
    patch=other if arm=='SWAP' else dst.resize(support,Image.Resampling.BILINEAR)
    patch=patch.resize(dst.size,Image.Resampling.BILINEAR)
    x,y=np.indices((dst.height,dst.width))
    edge=np.minimum(np.minimum(x,dst.height-1-x), np.minimum(y,dst.width-1-y))
    blend=np.clip(edge/max(1.,.08*min(dst.size)),0,1)[...,None]
    mixed=np.rint(np.asarray(patch)*blend+np.asarray(dst)*(1.-blend)).astype(np.uint8)
    canvas=frame.copy()
    canvas.paste(Image.fromarray(mixed),(left,top))
    return canvas


def contract():
    im=Image.new('RGB',(80,50),(30,20,10))
    im.paste((200,30,10),(4,4,29,29))
    im.paste((0,200,60),(40,6,62,28))
    boxes=np.array([[4,4,25,25],[40,6,22,22]])
    j=matching_donor(0,[0,1],boxes,np.array([1,1]),im.size)
    assert j==1 and matching_donor(0,[0,1],boxes,np.array([1,2]),im.size) is None
    sham=patch(im,boxes[0],boxes[j],'SHAM')
    swap=patch(im,boxes[0],boxes[j],'SWAP')
    assert np.array_equal(np.asarray(im),np.asarray(sham))
    assert swap.getpixel((15,15))==(0,200,60) and swap.getpixel((40,10))==im.getpixel((40,10))
    a=np.asarray(swap)!=np.asarray(im)
    assert not a[:,29:].any() and not a[:4].any()
    print('PASS same-class disjoint candidate, current geometry, and local sham fidelity',flush=True)


def sensors(v,obs):
    master=evidence.flow.OUT/'before_GT.json'
    addr=evidence.flow.FIRST_ATTEMPT/'measurements'/v/'seal.json'
    meta=read(master)
    receipt=verify((str(addr),meta['sensors'][str(addr)]))
    saved=addr.with_name('flows.npz')
    assert not (meta['GT_open_attempts'] or receipt['GT_open_attempts'])
    assert sha(saved)==receipt['file']
    with np.load(saved) as f:
        np.testing.assert_array_equal(obs,f['obs'])
        measured,counts=f['per_lag'],f['counts']
    p,_,h=colour.read_features('KITTI-V2',v,obs,(obs[:,0].min()+obs[:,0].max())//2)
    return measured,counts,p[-1],dict(sensor=pin(addr),archive=pin(saved),hue=h)


def one(job):
    # Only read the generated follow-up probabilities and independent causal inputs.
    e=verify(job)
    guard=gaze.generation_guard()
    k=e['key']
    ix,_,orig,target,v,md,obs,raw,kind,roots,paid,fps,whole=old.prev.audit.inputs(e['input'])
    assert target=='KITTI-V2'
    video=md['videos'][v]
    image_dir=Path(video['image_root'])
    with Image.open(image_dir/f'{int(obs[0,0]):06d}.png') as im:
        shape=im.size
    xt=np.asarray([line.split(',')[2:6] for line in video['lines']],float)
    known={tuple(x):j for j,x in enumerate(obs)}
    frame=gaze.by_frame(obs)
    qtext=[q['query_text'] for q in md['episodes']]
    rules=[colour.parse(q)[0] for q in qtext]
    predicates=[evidence.required(q) for q in qtext]
    A,B,C,receipt=sensors(v,obs)
    previous=witness.preceding(obs)
    flags=Counter()
    proof=[]
    candidates=[]
    for row in verify(e['source']):
        j=row['index']
        t,track=tuple(obs[j])
        assert t==row['t'] and track==row['k']
        other=matching_donor(j,frame[t],xt,kind,shape,obs[:,1])
        past=[j]+[known[(x,track)] for x in (t-1,t-2) if (x,track) in known and (t-1,track) in known]
        output=[]
        for a in row['questions']:
            q,p=a['q'],a['p']
            flags['events']+=1
            if p>=.9:
                flags['positive']+=1
                cx=(xt[j,0]+xt[j,2]*.5)/shape[0]
                signal=evidence.geometry(predicates[q],j,cx,A,B)
                colour_no,_=witness.optical(j,q,previous,rules,C,np.zeros(len(obs),bool),False)
                signal['colour']=bool(colour_no)
                stable=bool(raw[q,j]>0 and (raw[q,past]>0).sum()>=2)
                flags.update({o:int(v) for o,v in signal.items()})
                flags.update(contradicted=int(any(signal.values())),stable=int(stable),donor=int(other is not None))
                output.append({**a,'sensor':signal,'stable':stable})
            else:
                output.append(a)
        proof.append(dict(t=int(t),k=int(track),questions=output))
        positive=[r for r in output if r['p']>=.9]
        if other is not None and positive:
            candidates.append(dict(t=int(t),k=int(track),index=j,donor=int(other),rows=positive,
                                   image=row['old_vis_hash']))
    cut=(obs[:,0].min()+obs[:,0].max())//2
    early=set(map(tuple,obs[obs[:,0]<=cut]))
    for row in candidates:
        if row['t']<=cut:
            assert tuple(obs[row['donor']]) in early
    assert not guard
    p=OUT/'plan'/k/'seal.json'
    write(p,dict(key=k,input=job,images=candidates,events=proof,features=receipt,counts=flags,
                 GT_open_attempts=0))
    return k,pin(p)


def prepare():
    contract()
    src=old.OUT/'answers.json'
    a=read(src)
    assert not a['GT_open_attempts'] and all(sha(Path(p))==h for p,h in a['sources'].items())
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,a['units'].values()))
    out=defaultdict(Counter)
    for k,stamp in units.items():
        v=verify(stamp)
        out[k[:2]].update(v['counts'])
    assert sum(x['events'] for x in out.values())==2190 and sum(x['positive'] for x in out.values())==158
    write(OUT/'plan.json',dict(units=units,counts=out,GT_open_attempts=0,
                              sources=dict(map(pin,(src,OUT/'PROTOCOL.md')))))
    print('SEALED SIGNED REVISIT AND FOIL PLAN',dict(out),flush=True)


def provenance():
    master=OUT/'plan.json'
    plan=read(master)
    assert not plan['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in plan['sources'].items())
    return plan


def signed_replay(obs,base,roots,paid,events,fps):
    replay=('DIRECT',*METHODS[:5])
    result={arm:base.copy() for arm in replay}
    active={arm:defaultdict(dict) for arm in replay}
    old_frame=None
    last=set()
    for t,cols in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in cols}
        live=set(now)&last if old_frame==t-1 else set()
        direct={**roots.get(t,{}),**{(q,k):m for q,k,m in paid.get(t,())}}
        for arm,bank in active.items():
            old.current.expire(bank,live,t,10*fps)
            for q,k in direct:
                bank[k].pop(q,None)
            if t in events:
                row=events[t]
                k=row['k']
                for a in row['questions']:
                    q=a['q']
                    assert a['previous']<t
                    label=old.current.parent.review.label
                    if (q,k) in direct and label(direct[q,k]):
                        continue
                    sign=label(a['p'])
                    if not sign:
                        continue
                    if (arm=='NEGATIVE' and sign>0) or (arm=='POSITIVE' and sign<0):
                        continue
                    if sign>0:
                        if arm in ('PHYSICAL','BOTH') and any(a['sensor'].values()):
                            continue
                        if arm in ('STABLE','BOTH') and not a['stable']:
                            continue
                    bank[k][q]=(t,sign)
            for k,slots in bank.items():
                for q,(_,sign) in slots.items():
                    result[arm][q,now[k]]=sign>0
        old_frame,last=t,set(now)
    return result


def sealed_cpu(job):
    guard=gaze.generation_guard()
    previous,plans=job
    unit=verify(previous)
    k=unit['key']
    d,v=k.split('/')
    base=unit['tasks']['BASE']
    tasks={'BASE':base,'DROPPED':unit['tasks']['DROPPED'],'DIRECT':unit['tasks']['DIRECT']}
    if d not in ('C2','C5'):
        tasks.update(dict.fromkeys(METHODS,base))
    else:
        assert k in plans
        p=verify(plans[k])
        e=verify(p['input'])
        _,_,_,target,_,md,obs,raw,_,roots,paid,fps,_=old.prev.audit.inputs(e['input'])
        assert target=='KITTI-V2'
        b=official.fair.source_mask(base,unit['pins']['BASE'],md)
        db=official.fair.source_mask(tasks['DROPPED'],unit['pins']['DROPPED'],md)
        direct=official.fair.source_mask(tasks['DIRECT'],unit['pins']['DIRECT'],md)
        events={r['t']:r for r in p['events']}
        masks=signed_replay(obs,db,roots,paid,events,fps)
        np.testing.assert_array_equal(masks.pop('DIRECT'),direct)
        keep=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
        early=signed_replay(obs[keep],db[:,keep],roots,paid,events,fps)
        for arm,mask in masks.items():
            np.testing.assert_array_equal(mask[:,keep],early[arm])
        masks['BOTH_AT_BASE']=b.copy()
        masks['BASE_AT_BOTH']=b.copy()
        for _,cols in gaze.by_frame(obs).items():
            x,y=b[:,cols],masks['BOTH'][:,cols]
            if np.array_equal(x,y):
                continue
            ids=np.broadcast_to(obs[cols,1],x.shape)
            diff=y.astype(np.int8)-x.astype(np.int8)
            masks['BOTH_AT_BASE'][:,cols]=old.prev.reorder(x,y,raw[:,cols],diff,ids,False)
            masks['BASE_AT_BOTH'][:,cols]=old.prev.reorder(x,y,raw[:,cols],diff,ids,True)
        ctx=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=unit['pins']['BASE'])
        for arm,y in masks.items():
            tasks[arm]=base if np.array_equal(y,b) else official.compact.save_mask(
                OUT/'tracking'/'masks'/k/arm,md,y.ravel(),ctx,arm,base)
    assert not guard
    return official.seal(OUT/'tracking'/'masks'/k,dict(key=k,tasks=tasks,
                         audit=dict(costs={},source=previous,prefix=True)))


def seal_cpu():
    start=perf_counter()
    prev=old.OUT/'tracking'/'before_GT.json'
    p=read(prev)
    plan=provenance()
    assert len(p['units'])==148 and not p['GT_open_attempts']
    args=[(x,plan['units']) for x in p['units'].items()]
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(sealed_cpu,args))
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,GT_open_attempts=0,
            totals=dict(videos=148,queries=3506),seconds=perf_counter()-start,
            sources=dict(map(pin,(prev,OUT/'plan.json',OUT/'PROTOCOL.md')))))
    print('SEALED SIGNED REVISIT TRACKING',len(units),flush=True)


def edit_rows(ptr):
    from scripts.a800_face_proxy_risk import truth
    s=verify(ptr)
    d,v=s['key'].split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    gold=truth(md,target,v)
    b=official.fair.source_mask(s['tasks']['BASE'],s['pins']['BASE'],md)
    counts={}
    for arm in ('DROPPED','DIRECT',*METHODS):
        y=official.fair.source_mask(s['tasks'][arm],s['pins'][arm],md)
        a,r=y&~b,b&~y
        counts[arm]=dict(added_match=int((a&gold).sum()),removed_match=int((r&gold).sum()),
                         added_unmatched=int((a&~gold).sum()),removed_unmatched=int((r&~gold).sum()))
    return d,counts


def evaluate_cpu():
    start=perf_counter()
    out=OUT/'tracking'
    p=read(out/'before_GT.json')
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f,h in p['sources'].items())
    report=official.evaluate(out,methods=('DROPPED','DIRECT',*METHODS),expected_units=148,
              comparisons=[*((arm,'BASE') for arm in METHODS),
                           ('POSITIVE','DROPPED'),('NEGATIVE','DROPPED'),('BOTH','BASE_AT_BOTH')],
              aggregate_existing=(out/'official_receipts.json').exists())
    result=report['metrics']['native']
    mean={arm:float(np.mean([x[arm]['HOTA'] for x in result.values()])) for arm in result['C2']}
    assert abs(mean['BASE']-48.173563384988476)<1e-10
    assert abs(mean['DIRECT']-48.155495361482686)<1e-10
    edits=defaultdict(lambda:defaultdict(Counter))
    items=[e for e in p['units'].items() if verify(e)['key'][:2] in ('C2','C5')]
    with ProcessPoolExecutor(8) as pool:
        for d,counts in pool.map(edit_rows,items):
            for arm,r in counts.items():
                edits[d][arm].update(r)
    passed=(mean['BOTH']-mean['BASE']>=.2 and mean['BOTH_AT_BASE']>=mean['BASE']
            and all(result[d]['BOTH']['HOTA']>result[d]['BASE']['HOTA'] for d in ('C2','C5')))
    write(OUT/'CPU.json',dict(result=report,means=mean,edits=edits,passed=passed,
                  wall=perf_counter()-start,sources=dict(map(pin,(out/'before_GT.json',
                                     out/'official_receipts.json',OUT/'PROTOCOL.md')))))
    print('OFFICIAL SIGNED READOUT',mean,'passed=',passed,flush=True)


def score_foil(key,stamp,teacher,guard):
    start=perf_counter()
    case=verify(stamp)
    e=verify(case['input'])
    _,_,_,target,v,md,obs,_,kind,_,_,_,_=old.prev.audit.inputs(e['input'])
    assert target=='KITTI-V2'
    video=md['videos'][v]
    image_dir=Path(video['image_root'])
    boxes=np.asarray([line.split(',')[2:6] for line in video['lines']],float)
    texts=[r['query_text'] for r in md['episodes']]
    backend=teacher.backend
    wrap=teacher.prompts['official_single']
    ids=[backend.yes_id,backend.no_id]
    results,parity=[],[]
    cost=Counter()
    for i,r in enumerate(case['images']):
        j,k,t,donor=r['index'],r['k'],r['t'],r['donor']
        assert tuple(obs[j])==(t,k) and obs[donor,0]==t and kind[donor]==kind[j]
        with Image.open(image_dir/f'{t:06d}.png') as im:
            frame=im.convert('RGB')
        inputs={a:patch(frame,boxes[j],boxes[donor],a) for a in ARMS}
        source_hash=native.images_sha([frame])
        donor_hash=native.images_sha([frame.crop(tuple(np.r_[
                    np.floor(boxes[donor,:2]),np.ceil(boxes[donor,:2]+boxes[donor,2:])].astype(int)))])
        hashes={}
        x,y,w,h=boxes[j]
        coord=f'{(x+w/2)/frame.width:.3f} {(y+h/2)/frame.height:.3f}'
        prompts=[wrap.format(coord=coord,sentence=texts[a['q']]) for a in r['rows']]
        probs={}
        order=ARMS[i%3:]+ARMS[:i%3]
        for arm in order:
            pix=backend.upstream['crop_with_margin'](inputs[arm],boxes[j],.2,None,8).resize((320,320))
            hashes[arm]=native.images_sha([pix])
            if arm=='FULL':
                assert hashes[arm]==r['image']
            tick=perf_counter()
            prep=old.share_prepare(backend,pix,prompts)
            torch.cuda.synchronize()
            cost['prepare']+=perf_counter()-tick
            tick=perf_counter()
            z,ask=old.native_rows(backend,[prep],ids)
            torch.cuda.synchronize()
            cost['forward']+=perf_counter()-tick
            assert len(z)==len(prompts) and ask['vision']==100
            prob=softmax(z.astype(float),axis=1)[:,0]
            probs[arm]=prob.tolist()
            cost.update(ask)
            cost.update(panels=1,leaves=len(z))
            if i==0:
                tick=perf_counter()
                stock=backend.forward([[pix]]*len(prompts),prompts)
                parity.extend(np.abs(np.asarray([x['yes_probability_fp32'] for x in stock])-prob).tolist())
                cost.update(stock_leaves=len(stock),stock_vision=sum(x['visual_tokens'] for x in stock),
                            stock_wall=perf_counter()-tick)
        results.append(dict(index=j,donor=donor,t=t,k=k,rows=r['rows'],prob=probs,order=order,
                            hashes=hashes,source_sha=source_hash,donor_sha=donor_hash))
        backend.check_versions()
    assert not guard and len(results)==len(case['images'])
    f=OUT/'answers'/key/'seal.json'
    saved=f.with_name('data.json')
    write(saved,results)
    write(f,dict(key=key,input=stamp,source=pin(saved),cost=cost,parity=parity,
           GT_open_attempts=0,wall=perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
    return pin(f)


def worker(dev):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    p=provenance()
    adm=read(OUT/'admission.json')
    assert adm['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                   OUT/f'worker_{dev}.sqlite',pf_mode='FACE_V6')
    results={k:score_foil(k,p['units'][k],teacher,guard) for k in adm['jobs'][dev]}
    info=teacher.close()
    assert not guard and info['backend_unmodified'] and not info['cache_hits']
    assert info['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{dev}.json',dict(units=results,model=info,GT_open_attempts=0))


def launch():
    p=provenance()
    start=perf_counter()
    todo={key:len(verify(s)['images']) for key,s in p['units'].items()}
    todo={k:n for k,n in todo.items() if n}
    assert todo
    resources=native.native.cold.snapshot()
    selected=[g for g,r in sorted(resources.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480][:len(todo)]
    assert selected
    jobs={g:[] for g in selected}
    counts=Counter()
    for k,n in sorted(todo.items(),key=lambda row:(-row[1],row[0])):
        g=min(selected,key=counts.__getitem__)
        jobs[g].append(k)
        counts[g]+=n
    write(OUT/'admission.json',dict(jobs=jobs,plan=sha(OUT/'plan.json'),resources=resources))
    print('ADMITTED NATURAL COUNTERFACTUAL PROBE',dict(counts),flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],stdout=log,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))

    with ThreadPoolExecutor(len(selected)) as pool:
        list(pool.map(call,selected))
    workers=[pin(OUT/f'worker_{g}.json') for g in selected]
    answers={k:s for stamp in workers for k,s in verify(stamp)['units'].items()}
    assert set(todo)==set(answers)
    cost=Counter()
    parity=[]
    for s in answers.values():
        x=verify(s)
        cost.update(x['cost'])
        parity.extend(x['parity'])
    assert cost['panels']==3*sum(todo.values()) and cost['vision']==100*cost['panels']
    write(OUT/'answers.json',dict(units=answers,workers=workers,cost=cost,wall=perf_counter()-start,
            stock_p99=float(np.quantile(parity,.99)),GT_open_attempts=0,
            sources=dict(map(pin,(OUT/'plan.json',OUT/'admission.json',OUT/'PROTOCOL.md')))))
    print('SEALED PHYSICAL FOIL RESPONSES',cost,flush=True)


def foil_outcome(ptr):
    from scripts.a800_face_proxy_risk import truth
    p=verify(ptr)
    d,v=p['key'].split('/')
    assert not p['GT_open_attempts']
    target='KITTI-V2'
    md=gaze.subset_metadata(target,v)
    gold=truth(md,target,v)
    rows=[]
    for r in verify(p['source']):
        for i,a in enumerate(r['rows']):
            q=a['q']
            scores={arm:r['prob'][arm][i] for arm in ARMS}
            cues=evidence.required(md['episodes'][q]['query_text'])
            rows.append(dict(key=p['key'],frame=r['t'],track=r['k'],query=q,
                             actual=bool(gold[q,r['index']]),donor=bool(gold[q,r['donor']]),
                             score=a['p'],cue=bool('side' in cues or 'motion' in cues),**scores,
                             delta=scores['SHAM']-scores['SWAP']))
    return d,rows


def summarize(rows):
    from scipy.stats import rankdata
    if not rows:
        return dict(n=0)
    truth=np.array([x['actual'] for x in rows],bool)
    donor=np.array([x['donor'] for x in rows],bool)
    margin=np.array([x['delta'] for x in rows])
    keep=margin>=.15
    pos=int(truth.sum())
    neg=len(rows)-pos
    auc=float((rankdata(margin)[truth].sum()-pos*(pos+1)/2)/(pos*neg)) if pos and neg else None
    return dict(n=len(rows),true=pos,false=neg,donor_true=int(donor.sum()),
                labels_differ=int((donor!=truth).sum()),auc=auc,removed_true=int((~keep&truth).sum()),
                removed_false=int((~keep&~truth).sum()),kept_fraction=float(keep[truth].mean()) if pos else None,
                true_mean=float(np.mean(margin[truth])) if pos else None,
                false_mean=float(np.mean(margin[~truth])) if neg else None,
                sham_deviation=float(np.mean([abs(r['FULL']-r['SHAM']) for r in rows])),
                full_original_max_deviation=float(np.max([abs(r['FULL']-r['score']) for r in rows])))


def evaluate_probe():
    a=read(OUT/'answers.json')
    assert not a['GT_open_attempts'] and all(sha(Path(f))==h for f,h in a['sources'].items())
    outcomes=defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for d,x in pool.map(foil_outcome,a['units'].values()):
            outcomes[d].extend(x)
    metrics={d:dict(all=summarize(x),motion_or_side=summarize([r for r in x if r['cue']]),
                    other=summarize([r for r in x if not r['cue']])) for d,x in sorted(outcomes.items())}
    passed=all(d in metrics and (r:=metrics[d]['all'])['n']>=30 and r['auc'] is not None
               and r['auc']>=.6 and r['removed_false']>r['removed_true']
               and r['kept_fraction']>=.85 for d in ('C2','C5'))
    write(OUT/'foil_outcomes.json',outcomes)
    write(OUT/'GPU.json',dict(metrics=metrics,passed=passed,cost=a['cost'],wall=a['wall'],
                  peak=max(verify(s)['peak'] for s in a['units'].values()),workers=len(a['workers']),
                  stock_p99=a['stock_p99'],counts=provenance()['counts'],
                  sources=dict(map(pin,(OUT/'answers.json',OUT/'foil_outcomes.json',OUT/'PROTOCOL.md')))))
    print('NATURAL FOIL',metrics,'passed=',passed,flush=True)


if __name__=='__main__':
    q=argparse.ArgumentParser()
    stages=dict(prepare=prepare,seal_cpu=seal_cpu,evaluate_cpu=evaluate_cpu,launch=launch,
                worker=worker,evaluate_probe=evaluate_probe)
    q.add_argument('stage',choices=tuple(stages))
    q.add_argument('dev',nargs='?')
    args=q.parse_args()
    if args.stage=='worker':
        worker(args.dev)
    else:
        stages[args.stage]()
