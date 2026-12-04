"""Use the same paid views to acquire later whole-query answers instead of new clauses."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit, logit, softmax
import torch

import a800_face_abstention_feedback as prev
from a800_face_complement_cardinality import share_prepare,native_rows

current=prev.audit.current
gaze,native,official=current.gaze,current.native,current.official
read,write,pin,verify,sha=current.read,current.write,current.pin,current.verify,current.sha
OUT=Path('/dev/shm/face_uncertain_followup_20261204')
METHODS=('DROPPED','DIRECT','CONSENSUS','DIRECT_AT_BASE','BASE_AT_DIRECT')


def prune(old,k):
    na=min(len(old['atom']),k)
    nw=k-na
    assert nw<=len(old['whole'])
    return {**old,'atom':old['atom'][na:],'atom_scores':old['atom_scores'][na:],
            'whole':old['whole'][nw:],'whole_scores':old['whole_scores'][nw:]}


def test():
    y=dict(atom=['car'],atom_scores=[.91],whole=[2],whole_scores=[.5])
    assert prune(y,1)==dict(atom=[],atom_scores=[],whole=[2],whole_scores=[.5])
    assert prune(y,2)==dict(atom=[],atom_scores=[],whole=[],whole_scores=[])
    assert y['atom']==['car'] and y['whole']==[2]
    b=np.array([[1,0,0]],bool)
    after=np.array([[1,0,1]],bool)
    j=np.array([[0,1,2]])
    m=np.ones_like(j,float)
    assert prev.reorder(b,after,m,after.astype(int)-b.astype(int),j,True).sum()==2
    print('PASS replacement count balance and fixed-count projection',flush=True)


def prepare():
    guard=gaze.generation_guard()
    test()
    source=prev.OUT/'feedback_budget.json'
    p=read(source)
    assert not p['GT_open_attempts'] and p['cohort']==148
    membership={k:v for k,v in p['units'].items() if v['events']}
    totals=Counter()
    for k,x in membership.items():
        assert k[:2] in ('C2','C5')
        assert all(all(at<r['frame'] for at in r['original_frames']) for r in x['events'])
        totals[k[:2]]+=sum(r['replace_slots'] for r in x['events'])
    assert totals=={'C2':1076,'C5':1114} and not guard
    write(OUT/'plan.json',dict(tasks=membership,totals=totals,GT_open_attempts=0,
                                 sources=dict(map(pin,(source,OUT/'PROTOCOL.md')))))
    print('SEALED MATCHED REVISIT PLAN',dict(totals),flush=True)


def run_case(key,plan,teacher,guard):
    f=OUT/'answers'/key/'seal.json'
    if f.exists():
        e=read(f)
        assert e['input']==plan['source'] and not e['GT_open_attempts']
        verify(e['source'])
        return pin(f)
    start=perf_counter()
    e,main,old,target,v,md,obs,_,_,roots,paid,_,answers=prev.audit.inputs(plan['source'])
    assert target=='KITTI-V2'
    frame_hash=current.parent.pixel_receipts(verify(old['evidence']),target)
    bank=md['videos'][v]
    image_dir=Path(bank['image_root'])
    boxes=np.asarray([s.split(',')[2:6] for s in bank['lines']],float)
    names=[q['query_text'] for q in md['episodes']]
    backend=teacher.backend
    wrap=teacher.prompts['official_single']
    ids=[backend.yes_id,backend.no_id]
    cost=Counter()
    checks=[]
    new=[]
    for i,a in enumerate(plan['events']):
        t,k=a['frame'],a['track']
        packet=answers[t]
        j=packet['index']
        assert (t,k)==tuple(obs[j]) and k==packet['k']
        cmd=a['queries']
        case=prune(packet,len(cmd))
        x,y,w,h=boxes[j]
        with Image.open(image_dir/f'{t:06d}.png') as im:
            frame=im.convert('RGB')
        pix=backend.upstream['crop_with_margin'](frame,boxes[j],.2,None,8).resize((320,320))
        assert native.images_sha([pix])==frame_hash[t]==packet['crop_sha']
        coord=f'{(x+w/2)/frame.width:.3f} {(y+h/2)/frame.height:.3f}'
        text=[names[q] for q in packet['root']+case['whole']]
        text.extend('the tracked object '+current.parent.PRED.atomic_text(word) for word in case['atom'])
        text.extend(names[q] for q in cmd)
        prompts=[wrap.format(coord=coord,sentence=q) for q in text]
        assert len(prompts)==len(packet['root'])+len(packet['whole'])+len(packet['atom'])
        assert len(cmd)==a['replace_slots']
        began=perf_counter()
        prep=share_prepare(backend,pix,prompts)
        torch.cuda.synchronize()
        cost['prepare']+=perf_counter()-began
        began=perf_counter()
        z,ask=native_rows(backend,[prep],ids)
        torch.cuda.synchronize()
        cost['forward']+=perf_counter()-began
        assert len(z)==len(prompts) and ask['vision']==100
        out=softmax(z.astype(float),axis=1)[:,0]
        cost.update(ask)
        cost.update(panels=1,batches=1,roots=len(packet['root']),followups=len(cmd),leaves=len(z))
        later=[]
        offset=len(z)-len(cmd)
        for q,at,p in zip(cmd,a['original_frames'],out[offset:],strict=True):
            originals={**roots.get(at,{}),**{(u,g):m for u,g,m in paid.get(at,())}}
            initial=originals[q,k]
            assert at<t and prev.uncert(initial)
            later.append(dict(q=q,previous=at,initial=initial,p=float(p)))
        new.append(dict(t=t,k=k,index=j,questions=later,old_count=len(packet['whole'])+len(packet['atom']),
                         old_vis_hash=frame_hash[t],retained=dict(atom=case['atom'],whole=case['whole'])))
        if i==0:
            begin=perf_counter()
            sample=backend.forward([[pix]]*len(prompts),prompts)
            checks.extend(np.abs(np.asarray([r['yes_probability_fp32'] for r in sample])-out).tolist())
            cost.update(audit_calls=len(prompts),audit_vision=sum(r['visual_tokens'] for r in sample),
                        audit_wall=perf_counter()-begin)
        backend.check_versions()
    assert not guard
    p=f.with_name('data.json')
    write(p,new)
    write(f,dict(key=key,input=plan['source'],source=pin(p),cost=cost,parity=checks,
               GT_open_attempts=0,wall=perf_counter()-start,peak=torch.cuda.max_memory_allocated()))
    return pin(f)


def worker(dev):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    p=read(OUT/'plan.json')
    a=read(OUT/'admission.json')
    assert a['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                   OUT/f'worker_{dev}.sqlite',pf_mode='FACE_V6')
    results={k:run_case(k,p['tasks'][k],teacher,guard) for k in a['jobs'][dev]}
    info=teacher.close()
    assert not guard and info['backend_unmodified'] and not info['cache_hits']
    assert info['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{dev}.json',dict(units=results,model=info,GT_open_attempts=0))


def launch():
    start=perf_counter()
    src=OUT/'plan.json'
    p=read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(k))==v for k,v in p['sources'].items())
    snapshot=native.native.cold.snapshot()
    selected=[g for g,r in sorted(snapshot.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
               if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    todo=p['tasks']
    selected=selected[:len(todo)]
    assert selected and todo
    loads={g:[] for g in selected}
    size=Counter()
    for k,r in sorted(todo.items(),key=lambda z:-len(z[1]['events'])):
        g=min(selected,key=size.__getitem__)
        size[g]+=len(r['events'])
        loads[g].append(k)
    write(OUT/'admission.json',dict(jobs=loads,plan=sha(src),resources=snapshot))
    print('ADMITTED BUDGET-NEUTRAL REVISIT A800',dict(size),flush=True)
    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],stdout=log,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(selected)) as pool:
        list(pool.map(call,selected))
    workers=[pin(OUT/f'worker_{g}.json') for g in selected]
    outputs={k:s for w in workers for k,s in verify(w)['units'].items()}
    assert set(outputs)==set(todo)
    cost,parity=Counter(),[]
    for s in outputs.values():
        x=verify(s)
        cost.update(x['cost'])
        parity.extend(x['parity'])
    assert cost['followups']==2190 and cost['vision']==100*cost['panels']
    write(OUT/'answers.json',dict(units=outputs,workers=workers,cost=cost,
              stock_p99=float(np.quantile(parity,.99)),wall=perf_counter()-start,GT_open_attempts=0,
              sources=dict(map(pin,(src,OUT/'admission.json',OUT/'PROTOCOL.md')))))
    print('SEALED GENUINE LATER ANSWERS',cost,flush=True)


def promote(obs,base,roots,paid,reviews,fps):
    result={'DIRECT':base.copy(),'CONSENSUS':base.copy()}
    active={a:defaultdict(dict) for a in result}
    older=None
    last=set()
    stat=Counter()
    for t,cols in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in cols}
        live=set(now)&last if older==t-1 else set()
        direct={**roots.get(t,{}),**{(q,k):score for q,k,score in paid.get(t,())}}
        for a,bank in active.items():
            current.expire(bank,live,t,10*fps)
            for q,k in direct:
                bank[k].pop(q,None)
            if t in reviews:
                row=reviews[t]
                track=row['k']
                for p in row['questions']:
                    q=p['q']
                    assert p['previous']<t
                    if (q,track) in direct and current.parent.review.label(direct[q,track]):
                        stat[a+'_protected']+=1
                        continue
                    score=p['p']
                    if a=='CONSENSUS':
                        score=float(expit(np.mean(logit(np.clip([score,p['initial']],1e-6,1-1e-6)))))
                    sign=current.parent.review.label(score)
                    if sign:
                        bank[track][q]=(t,sign)
                        stat[a+'_positive' if sign>0 else a+'_negative']+=1
            for k,x in bank.items():
                j=now[k]
                for q,(_,side) in x.items():
                    result[a][q,j]=side>0
        older,last=t,set(now)
    return result,stat


def parts(key,x,trial,meta,stock):
    guard=gaze.generation_guard()
    e,main,_,target,v,md,obs,raw,kind,roots,paid,fps,answers=prev.audit.inputs(x)
    base_task=main['tasks']['MIXED_RSI']
    base=official.fair.source_mask(base_task,main['pins']['MIXED_RSI'],md)
    name=key[:2]
    tasks={'BASE':base_task}
    stats={}
    if target=='KITTI-V2':
        rd=verify(e['parent'])
        source=verify(rd['before'])
        yd=official.fair.source_mask(source['tasks']['CROP_10'],source['pins']['CROP_10'],md)
        text,need,_,qt=current.parent.text_bank(md,target)
        original,orig_stats=current.readout(key,obs,yd,raw,kind,qt,need,text,roots,paid,answers,fps,meta)
        np.testing.assert_array_equal(original['MIXED_RSI'],base)
        new={row['t']:row for row in verify(verify(trial)['source'])} if trial else {}
        visits={t:(prune(a,len(new[t]['questions'])) if t in new else a) for t,a in answers.items()}
        fresh=deepcopy(stock)
        dropped,drop_stats=current.readout(key,obs,yd,raw,kind,qt,need,text,roots,paid,visits,fps,stock)
        shifted,stats=promote(obs,dropped['MIXED_RSI'],roots,paid,new,fps)
        fs=obs[:,0]<=(obs[:,0].min()+obs[:,0].max())//2
        sd,_=current.readout(key,obs[fs],yd[:,fs],raw[:,fs],kind[fs],qt,need,text,roots,paid,visits,fps,fresh)
        early,_=promote(obs[fs],sd['MIXED_RSI'],roots,paid,new,fps)
        for a,m in shifted.items():
            np.testing.assert_array_equal(m[:,fs],early[a])
        states={**shifted,'DROPPED':dropped['MIXED_RSI'],'DIRECT_AT_BASE':base.copy(),'BASE_AT_DIRECT':base.copy()}
        dp=states['DIRECT']
        for _,cols in gaze.by_frame(obs).items():
            b,now=base[:,cols],dp[:,cols]
            if np.array_equal(b,now):
                continue
            ids=np.broadcast_to(obs[cols,1],b.shape)
            upside=now.astype(np.int8)-b.astype(np.int8)
            bank=raw[:,cols]
            states['DIRECT_AT_BASE'][:,cols]=prev.reorder(b,now,bank,upside,ids,False)
            states['BASE_AT_DIRECT'][:,cols]=prev.reorder(b,now,bank,upside,ids,True)
        ctx=dict(unit=dict(case=dict(pair=name,evaluated_video=v)),baseline_sha=main['pins']['MIXED_RSI'])
        for a,z in states.items():
            tasks[a]=(base_task if np.array_equal(z,base) else
                      official.compact.save_mask(OUT/'tracking'/'masks'/key/a,md,z.ravel(),ctx,a,base_task))
    else:
        tasks.update(dict.fromkeys(METHODS,base_task))
    assert not guard
    return official.seal(OUT/'tracking'/'masks'/key,dict(key=key,tasks=tasks,
                         audit=dict(counts=stats,costs={},source=x,prefix=True)))


def direction(jobs):
    meta=current.parent.Calibration()
    stock=current.parent.Calibration()
    return [parts(k,s,r,meta,stock) for k,s,r in sorted(jobs)]


def generate():
    start=perf_counter()
    a=OUT/'answers.json'
    p=read(a)
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f,h in p['sources'].items())
    inputs=prev.audit.gap.OUT/'before_GT.json'
    q=read(inputs)
    assert not q['GT_open_attempts']
    items=defaultdict(list)
    for k,s in q['units'].items():
        items[k[:2]].append((k,s,p['units'].get(k)))
    with ProcessPoolExecutor(6) as pool:
        rows=dict(r for each in pool.map(direction,items.values()) for r in each)
    assert len(rows)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=rows,GT_open_attempts=0,seconds=perf_counter()-start,
              totals=dict(videos=148,queries=3506),sources=dict(map(pin,(a,inputs,OUT/'PROTOCOL.md')))))
    print('SEALED FULL SIX-DIRECTION MATCHED BUDGET REVISIT',len(rows),flush=True)


def explain(keyptr):
    from scripts.a800_face_proxy_risk import truth
    s=verify(keyptr)
    d,v=s['key'].split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=md['videos'][v]['observations']
    indices={tuple(r):j for j,r in enumerate(obs)}
    g=truth(md,target,v)
    d0=Counter()
    for r in verify(s['source']):
        for a in r['questions']:
            p,q=a['p'],a['q']
            now=g[q,r['index']]
            old=g[q,indices[a['previous'],r['k']]]
            sign=current.parent.review.label(p)
            d0.update(n=1,positive=int(now),changed=int(now!=old),confidence=int(bool(sign)),
                      correct=int(bool(sign) and (sign>0)==now),
                      wrong_positive=int(sign>0 and not now),wrong_negative=int(sign<0 and now))
    return d,d0


def measure_rows(ptr):
    from scripts.a800_face_proxy_risk import truth
    s=verify(ptr)
    d,v=s['key'].split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    gold=truth(md,target,v)
    base=official.fair.source_mask(s['tasks']['BASE'],s['pins']['BASE'],md)
    counts={}
    for arm in METHODS:
        y=official.fair.source_mask(s['tasks'][arm],s['pins'][arm],md)
        add=y&~base
        rem=base&~y
        counts[arm]=dict(added_match=int((add&gold).sum()),removed_match=int((rem&gold).sum()),
                         added_unmatched=int((add&~gold).sum()),removed_unmatched=int((rem&~gold).sum()))
    return d,counts


def evaluate():
    t=perf_counter()
    out=OUT/'tracking'
    p=read(out/'before_GT.json')
    a=read(OUT/'answers.json')
    assert not p['GT_open_attempts'] and not a['GT_open_attempts']
    report=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=[
                 *((m,'BASE') for m in METHODS),('DIRECT','DROPPED'),('DIRECT','BASE_AT_DIRECT')],
                 aggregate_existing=(out/'official_receipts.json').exists())
    native_metrics=report['metrics']['native']
    h={a:float(np.mean([r[a]['HOTA'] for r in native_metrics.values()])) for a in ('BASE',*METHODS)}
    assert abs(h['BASE']-48.173563384988476)<1e-10
    labels=defaultdict(Counter)
    states=defaultdict(Counter)
    edits=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(8) as pool:
        for d,s in pool.map(explain,a['units'].values()):
            labels[d].update(s)
        for d,r in pool.map(measure_rows,[e for e in p['units'].items() if verify(e)['key'][:2] in ('C2','C5')]):
            for arm,x in r.items():
                edits[d][arm].update(x)
    for e in p['units'].items():
        r=verify(e)
        states[r['key'][:2]].update(r['audit']['counts'])
    passes=(h['DIRECT']-h['BASE']>=.20
           and all(native_metrics[d]['DIRECT']['HOTA']>native_metrics[d]['BASE']['HOTA'] for d in ('C2','C5'))
           and h['DIRECT_AT_BASE']>=h['BASE'])
    write(OUT/'RESULT.json',dict(result=report,means=h,label_diagnostic=labels,staged=states,edits=edits,
            passed=passes,cost=a['cost'],teacher_wall=a['wall'],stock_p99=a['stock_p99'],
            workers=len(a['workers']),peak=max(verify(e)['peak'] for e in a['units'].values()),
            eval_wall=perf_counter()-t,sources=dict(map(pin,(out/'before_GT.json',out/'official_receipts.json',
                                                            OUT/'answers.json',OUT/'PROTOCOL.md')))))
    print('OFFICIAL MATCHED REVISIT',h,labels,passes,flush=True)


if __name__=='__main__':
    q=argparse.ArgumentParser()
    q.add_argument('stage',choices=('prepare','launch','worker','generate','evaluate'))
    q.add_argument('dev',nargs='?')
    a=q.parse_args()
    if a.stage=='worker':
        worker(a.dev)
    else:
        dict(prepare=prepare,launch=launch,generate=generate,evaluate=evaluate)[a.stage]()
