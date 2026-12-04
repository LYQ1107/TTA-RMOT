"""Reuse the exact paid image and budget-preserved root answers for necessary visual attributes."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

import a800_face_causal_comparison_transport as old
import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_preserved_root_attributes_20261204')
ARMS=('ROOT','WHOLE','ATOM')
METHODS=('WHOLE','ATOM','ATOM_NEG','ATOM_FIXED','RSI')
gaze,official,native,review=crop.gaze,crop.official,crop.native,old.review
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
PRED=review.atoms


def static(a):
    return (a in {'car','vehicle','person','male','female'}|PRED.TOP|PRED.BOTTOM
            or a.split(':',1)[0] in {'body','worn','all'}|PRED.TOP|PRED.BOTTOM)


def text_bank(md,target):
    text=[x['query_text'] for x in md['episodes']]
    both=[PRED.parse(x,target) for x in text]
    valid=[tuple(a for a in s if static(a)) for s in both]
    kinds=(np.asarray([crop.prior.road.intent(s)[0] for s in text]) if target=='KITTI-V2'
           else np.ones(len(text),int))
    return text,both,valid,kinds


def tickets(q,values,used_atom,used_whole,cap):
    direct=[i for i in sorted(q,key=lambda j:(-values[j],j)) if i not in used_whole]
    covered=set(used_atom)
    selected=[]
    for _ in range(min(cap,len(direct))):
        gain=defaultdict(float)
        for j,atoms in q.items():
            left=set(atoms)-covered
            for a in left:
                gain[a]+=float(values[j])/len(left)
        if not gain:
            break
        a=min(gain,key=lambda a:(-gain[a],a))
        selected.append(a)
        covered.add(a)
    return selected,direct[:len(selected)]


def allocate(obs,base,raw,kinds,qt,clauses,prior,paid,fps):
    cache={p:defaultdict(dict) for p in ('DIRECT','WHOLE','ATOM')}
    earlier={}
    prev_t=None
    plan={}
    for t,cols in gaze.by_frame(obs).items():
        now={int(obs[j,1]):int(j) for j in cols}
        live=set(now)&set(earlier) if prev_t==t-1 else set()
        for cache0 in cache.values():
            for track in list(cache0):
                if track not in live:
                    cache0.pop(track)
                else:
                    cache0[track]={s:at for s,at in cache0[track].items() if t-at<10*fps}
        for q,k in prior.get(t,{}):
            cache['DIRECT'][k][q]=t
        full=paid.get(t,())
        if full:
            k=int(full[0][1])
            j=now[k]
            assert all(x[1]==k for x in full)
            stay={a for a,_,_ in full}
            for q in stay:
                cache['DIRECT'][k][q]=t
            same=np.flatnonzero(qt==int(kinds[j]))
            q={int(i):clauses[i] for i in same if clauses[i] and i not in cache['DIRECT'][k]}
            indicator=base[:,earlier[k]] if k in live else raw[:,j]>0
            risk=.25+.75*np.abs(indicator.astype(float)-expit(np.clip(raw[:,j],-20.,20.)))
            a,w=tickets(q,risk,cache['ATOM'][k],cache['WHOLE'][k],2)
            if a:
                plan[t]=dict(k=k,index=j,root=[r[0] for r in full],atom=a,whole=w)
                cache['ATOM'][k].update(dict.fromkeys(a,t))
                cache['WHOLE'][k].update(dict.fromkeys(w,t))
        earlier=now
        prev_t=t
    return plan


def verify_case():
    clauses=[('body:red','car'),('body:red','car'),('body:black',),('body:black','car')]
    a,w=tickets(dict(enumerate(clauses)),[1.0,.7,.5,.4],{'car'},set(),2)
    assert a==['body:red','body:black'] and w==[0,1]
    obs=np.array([[0,1],[1,1],[2,1],[6,1]])
    mask=np.zeros((4,4),bool)
    bank={0:[(0,1,.7)],1:[(1,1,.7)],6:[(1,1,.7)]}
    f=allocate(obs,mask,mask.astype(float),np.ones(4,int),np.ones(4,int),clauses,{},bank,1)
    gap=allocate(obs,~mask,mask.astype(float),np.ones(4,int),np.ones(4,int),clauses,{},bank,1)
    assert f[0]==gap[0] and f[6]==gap[6]
    print('PASS clause reuse, matched slots and no same-frame root scores for scheduling',flush=True)


def sequence(job):
    guard=gaze.generation_guard()
    key,r,s=job
    md,obs,base,source,kinds,roots,paid,fps=old.inputs(r,s)
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    text,both,allowed,qt=text_bank(md,target)
    choices=allocate(obs,base,source,kinds,qt,allowed,roots,paid,fps)
    at=(int(obs[0,0])+int(obs[-1,0]))//2
    cut=obs[:,0]<=at
    truncated=allocate(obs[cut],base[:,cut],source[:,cut],kinds[cut],qt,allowed,roots,paid,fps)
    ids=np.flatnonzero(cut)
    for data in truncated.values():
        data['index']=int(ids[data['index']])
    assert truncated=={t:a for t,a in choices.items() if t<=at} and not guard
    question_count=sum(len(r['atom']) for r in choices.values())
    f=OUT/'plan'/key/'seal.json'
    write(f,dict(key=key,before=r,evidence=s,schedule=choices,counts=dict(sites=len(choices),
         extra=question_count,query_count=len(text),usable=sum(bool(x) for x in allowed),
         all_roots=sum(len(a) for a in paid.values())),GT_open_attempts=0))
    return key,pin(f)


def plan():
    t=perf_counter()
    verify_case()
    real,kit,other=map(read,(old.REAL,old.KIT,old.OTHER))
    assert not any(x['GT_open_attempts'] for x in (real,kit,other))
    jobs=[]
    for row in real['units'].items():
        key=verify(row)['key']
        e=kit if key[:2] in ('C2','C5') else other
        jobs.append((key,row,e['units'][key]))
    assert len(jobs)==148
    with ProcessPoolExecutor(16) as pool:
        rows=dict(pool.map(sequence,jobs))
    counts=defaultdict(Counter)
    for key,e in rows.items():
        counts[key[:2]].update(verify(e)['counts'])
    assert sum(x['query_count'] for x in counts.values())==3506
    write(OUT/'plan.json',dict(units=rows,counts=counts,seconds=perf_counter()-t,GT_open_attempts=0,
         sources=dict(map(pin,(old.REAL,old.KIT,old.OTHER,OUT/'PROTOCOL.md')))))
    print('SEALED EXTRA QUESTIONS',dict(counts),flush=True)


def pixel_receipts(e,target):
    if target=='KITTI-V2':
        return {r['t']:r['crop_sha'] for r in verify(e['data'])}
    return {f['t']:f['arms']['RANDOM']['image_sha'] for f in verify(e['data']) if f['arms']['RANDOM']['extra']}


def acquire(s,teacher,guard):
    m=verify(s)
    key=m['key']
    f=OUT/'evidence'/key/'seal.json'
    if f.exists():
        a=read(f)
        assert a['plan']==list(s) and not a['GT_open_attempts']
        verify(a['data'])
        return pin(f)
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    r=verify(m['evidence'])
    frames=pixel_receipts(r,target)
    md,obs,base,source,kinds,roots,paid,fps=old.inputs(m['before'],m['evidence'])
    video=md['videos'][v]
    text=[q['query_text'] for q in md['episodes']]
    xy=np.asarray([s.split(',')[2:6] for s in video['lines']],float)
    cost=Counter()
    time=perf_counter()
    adjustments=[]
    builder=teacher.backend
    ext='.jpg' if target=='SportsMOT' else '.png'
    side=320 if target=='KITTI-V2' else 256
    ref=teacher.prompts['official_single']
    for frame,record in sorted(m['schedule'].items(),key=lambda x:int(x[0])):
        tick=perf_counter()
        t,k,j=int(frame),record['k'],record['index']
        assert tuple(obs[j])==(t,k)
        with Image.open(Path(video['image_root'])/f'{t:06d}{ext}') as im:
            source_img=im.convert('RGB')
        pix=builder.upstream['crop_with_margin'](source_img,xy[j],.20,None,8)
        view=pix.resize((320,320)) if side==320 else pix.resize((256,256),Image.Resampling.LANCZOS)
        image_sha=native.images_sha([view])
        assert image_sha==frames[t],(key,frame,image_sha,frames[t])
        x,y,w,h=xy[j]
        xy0=f'{(x+w/2)/source_img.width:.3f} {(y+h/2)/source_img.height:.3f}'
        orig=[ref.format(coord=xy0,sentence=text[q]) for q in record['root']]
        merged=dict(ROOT=orig,WHOLE=orig+[ref.format(coord=xy0,sentence=text[q]) for q in record['whole']],
                 ATOM=orig+[ref.format(coord=xy0,sentence='the tracked object '+PRED.atomic_text(a))
                             for a in record['atom']])
        assert len(merged['WHOLE'])==len(merged['ATOM'])
        num=len(orig)
        known=np.asarray([p for q,k0,p in paid[t]])
        assert record['root']==[q for q,k0,p in paid[t]] and num==len(known)
        cost['render']+=perf_counter()-tick
        output={}
        order=ARMS[len(adjustments)%3:]+ARMS[:len(adjustments)%3]
        for a in order:
            tick=perf_counter()
            inputs=native.branch_data(builder,[view],merged[a])
            torch.cuda.synchronize()
            cost[a+'_prepare']+=perf_counter()-tick
            tick=perf_counter()
            p,fee=native.forward(builder,[inputs])
            torch.cuda.synchronize()
            cost[a+'_forward_sec']+=perf_counter()-tick
            assert len(p)==len(merged[a]) and fee['visual'] in (64,100)
            assert fee['visual']==(100 if side==320 else 64)
            cost.update({a+'_visual':fee['visual'],a+'_text':fee['language'],a+'_forwards':1,a+'_questions':len(p)})
            raw=np.asarray(p[:num])
            oldsign=np.array([review.label(x) for x in known])
            flip=dict(protected_sign=int(np.count_nonzero(oldsign!=[review.label(x) for x in raw])))
            output[a]=dict(root=raw.tolist(),add=p[num:],parity=np.abs(known-raw).tolist(),flips=flip)
        adjustments.append(dict(t=t,**record,crop_sha=image_sha,out=output))
        teacher.backend.check_versions()
    assert not guard
    for a in ARMS:
        assert cost[a+'_forwards']==m['counts']['sites']
    f0=f.with_name('answers.json')
    write(f0,adjustments)
    write(f,dict(key=key,plan=s,data=pin(f0),cost=cost,wall=perf_counter()-time,
                 peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(f)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    src=OUT/'plan.json'
    p=read(src)
    note=read(OUT/'admission.json')
    assert note['plan']==sha(src)
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                      OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    receipts={}
    for k in note['jobs'][gpu]:
        receipts[k]=acquire(p['units'][k],teacher,guard)
        print('SEALED ATTRIBUTE BRANCHES',k,flush=True)
    flags=teacher.close()
    assert not guard and not flags['cache_hits'] and flags['backend_unmodified']
    assert flags['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=receipts,teacher=flags,GT_open_attempts=0))


def launch():
    time=perf_counter()
    src=OUT/'plan.json'
    p=read(src)
    assert not p['GT_open_attempts'] and all(sha(Path(f))==h for f,h in p['sources'].items())
    estimate={k:verify(s)['counts']['sites'] for k,s in p['units'].items()}
    todo={k:n for k,n in estimate.items() if n}
    devices=native.native.cold.snapshot()
    eligible=[g for g,r in sorted(devices.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert eligible and todo
    assignment={g:[] for g in eligible}
    cost=Counter()
    for k,n in sorted(todo.items(),key=lambda x:-x[1]):
        g=min(eligible,key=cost.__getitem__)
        assignment[g].append(k)
        cost[g]+=n
    write(OUT/'admission.json',dict(jobs=assignment,resources=devices,plan=sha(src)))
    print('A800 ATTRIBUTES AND ROOT PRESERVATION',dict(cost),flush=True)

    def call(j):
        with (OUT/f'gpu_{j}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',j],check=True,stdout=fd,stderr=subprocess.STDOUT,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=j))
    with ThreadPoolExecutor(len(eligible)) as pool:
        list(pool.map(call,eligible))
    logs=[pin(OUT/f'worker_{j}.json') for j in eligible]
    results={k:s for r in logs for k,s in verify(r)['units'].items()}
    assert set(todo)==set(results)
    counts=Counter()
    parity=defaultdict(list)
    flips=Counter()
    grouped=defaultdict(Counter)
    for key,stamp in results.items():
        r=verify(stamp)
        assert not r['GT_open_attempts']
        grouped[key[:2]].update(r['cost'])
        counts.update(r['cost'])
        for cell in verify(r['data']):
            for a in ARMS:
                parity[a].extend(cell['out'][a]['parity'])
                flips[a]+=cell['out'][a]['flips']['protected_sign']
    assert len({counts[a+'_visual'] for a in ARMS})==1
    assert len({counts[a+'_forwards'] for a in ARMS})==1
    assert counts['ATOM_questions']==counts['WHOLE_questions']
    q={a:float(np.quantile(parity[a],.99)) for a in ARMS}
    write(OUT/'evidence.json',dict(units=results,workers=logs,cost=counts,directions=grouped,
          p99=q,root_flips=flips,root_count=len(parity['ROOT']),wall=perf_counter()-time,GT_open_attempts=0,
          parity_passed=q['ROOT']<=.075))
    print('SEALED FULL REAL ATTRIBUTES',q,counts,flush=True)


def sign_from(required,known):
    if any(known.get(a,(0,.5))[1]<=.1 for a in required):
        return -1
    return int(bool(required) and all(known.get(a,(0,.5))[1]>=.9 for a in required))


class Calibration:
    def __init__(self):
        self.bank=defaultdict(dict)
        self.used=set()

    def update(self,cls,owner,question,value):
        key=owner,question
        if key in self.used:
            return False
        self.used.add(key)
        self.bank[cls][key]=value
        return True

    def accept(self,cls,owner,question):
        vals=[(entity,hit) for (entity,q),hit in self.bank.get(cls,{}).items()
              if entity!=owner and q!=question]
        return (len(vals)>=8 and len({e for e,h in vals})>=4
                and (sum(h for e,h in vals)+1)/(len(vals)+2)>=.75)


def replay(key,obs,base,raw,kinds,qt,requirements,text,roots,prior,control,fps,reliability):
    v=key.split('/')[1]
    results={a:base.copy() for a in METHODS}
    direct={}
    asked={}
    atoms=defaultdict(dict)
    pending={}
    related=defaultdict(set)
    for i,req in enumerate(requirements):
        for a in req:
            if static(a):
                related[int(qt[i]),a].add(i)
    counts=Counter()
    previous=None
    prev=set()
    notes=[]
    for t,cols in gaze.by_frame(obs).items():
        where={int(obs[j,1]):int(j) for j in cols}
        active=set(where)&prev if previous==t-1 else set()
        for bank in (direct,asked,pending):
            for cell,(at,*_) in list(bank.items()):
                if cell[1] not in active or t-at>=10*fps:
                    del bank[cell]
        for k in list(atoms):
            if k not in active:
                del atoms[k]
            else:
                atoms[k]={a:(at,p) for a,(at,p) in atoms[k].items() if t-at<10*fps}
        authored={**roots.get(t,{}),**{(q,k):p for q,k,p in prior.get(t,())}}
        for cell,score in authored.items():
            direct[cell]=(t,score)
            asked.pop(cell,None)
        item=control.get(t)
        if item is not None:
            k=item['k']
            for q,p in zip(item['whole'],item['out']['WHOLE']['add'],strict=True):
                asked[q,k]=(t,p)
            for a,p in zip(item['atom'],item['out']['ATOM']['add'],strict=True):
                atoms[k][a]=(t,p)
        for (q,k),(_,p) in asked.items():
            if (q,k) in direct:
                continue
            sign=review.label(p)
            if sign:
                j=where[k]
                results['WHOLE'][q,j]=sign>0
                counts['whole_applies']+=1
        changes=defaultdict(dict)
        activated=[]
        for k,bank in atoms.items():
            j=where[k]
            typ=int(kinds[j])
            qm=set()
            for a in bank:
                qm.update(related[typ,a])
            for q in sorted(qm):
                if (q,k) in direct:
                    continue
                sign=sign_from(requirements[q],bank)
                if not sign:
                    continue
                results['ATOM'][q,j]=sign>0
                if sign<0:
                    results['ATOM_NEG'][q,j]=False
                changes[q][j]=sign
                counts['atom_positive' if sign>0 else 'atom_negative']+=1
                gate=reliability.accept((typ,sign),(v,k),text[q])
                if gate:
                    results['RSI'][q,j]=sign>0
                    counts['rsi_applies']+=1
                if (q,k) not in pending:
                    pending[q,k]=(t,typ,sign)
                if item is not None and item['k']==k:
                    activated.append([q,k,sign,gate])
        lock_by=defaultdict(set)
        for q,k in direct:
            lock_by[q].add(where[k])
        for q,votes in changes.items():
            locked=np.asarray([j in lock_by[q] for j in cols])
            order=np.asarray([votes.get(j,0) for j in cols])
            y=base[q,cols]
            results['ATOM_FIXED'][q,cols]=PRED.transfer_count(y,locked,order,y,raw[q,cols],obs[cols,1])
        confirmed=[]
        for (q,k),p in authored.items():
            y=review.label(p)
            if not y:
                continue
            review_at=pending.pop((q,k),None)
            if review_at is None:
                continue
            tm,typ,guess=review_at
            assert tm<t
            if reliability.update((typ,guess),(v,k),text[q],int(guess==y)):
                counts['feedback']+=1
                counts['feedback_correct']+=int(guess==y)
                confirmed.append([q,k,tm,guess,y])
        if activated or confirmed:
            notes.append(dict(t=t,decisions=activated,feedback=confirmed))
        prev=set(where)
        previous=t
    return results,counts,notes


def contract():
    assert sign_from(('car','moving'),{'car':(1,.99)})==0
    assert sign_from(('car','moving'),{'car':(1,.01)})==-1
    assert sign_from(('car','body:red'),{'car':(1,.99),'body:red':(1,.99)})==1
    box=Calibration()
    cls=(1,1)
    for i in range(8):
        assert box.update(cls,('A',i//2),str(i),1)
    assert box.accept(cls,('B',0),'out')
    assert not box.accept(cls,('A',0),'out')
    assert not box.accept(cls,('B',0),'1')
    print('PASS missing predicates cannot prove a positive, leave-identity and leave-query feedback',flush=True)


def unit(item,calibration):
    from copy import deepcopy

    guard=gaze.generation_guard()
    key,entry,e=item
    p=verify(entry)
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    before=verify(p['before'])
    origin=before['tasks']['CROP_10']
    folder=OUT/'tracking'/'masks'/key
    task=dict(BASE=origin)
    if e is None:
        task.update(dict.fromkeys(METHODS,origin))
        stats={}
        proof=None
    else:
        paid=verify(e)
        assert not paid['GT_open_attempts'] and paid['plan']==list(entry)
        md,obs,base,raw,kinds,roots,prior,fps=old.inputs(p['before'],p['evidence'])
        text,req,_,qt=text_bank(md,target)
        responses={a['t']:a for a in verify(paid['data'])}
        short=obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
        duplicate=deepcopy(calibration)
        out,stats,notes=replay(key,obs,base,raw,kinds,qt,req,text,roots,prior,responses,fps,calibration)
        head,_,seen=replay(key,obs[short],base[:,short],raw[:,short],kinds[short],qt,req,text,
                            roots,prior,responses,fps,duplicate)
        assert seen==[a for a in notes if a['t']<=obs[short,0].max()]
        doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=before['pins']['CROP_10'])
        for arm,mask in out.items():
            np.testing.assert_array_equal(mask[:,short],head[arm])
            if arm=='ATOM_FIXED':
                for col in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(mask[:,col].sum(1),base[:,col].sum(1))
            task[arm]=(origin if np.array_equal(mask,base) else official.compact.save_mask(
                                 folder/arm,md,mask.ravel(),doc,arm,origin))
        ledger=folder/'edits.json'
        write(ledger,notes)
        proof=pin(ledger)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=task,audit=dict(counts=stats,costs={},prefix=True,
                                                                evidence=e,edits=proof,source=entry)))


def run_dir(rows):
    c=Calibration()
    return [unit(card,c) for card in sorted(rows,key=lambda s:s[0])]


def generate():
    s=perf_counter()
    contract()
    p=OUT/'plan.json'
    e=OUT/'evidence.json'
    a,b=map(read,(p,e))
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    block=defaultdict(list)
    for key,r in a['units'].items():
        block[key[:2]].append((key,r,b['units'].get(key)))
    with ProcessPoolExecutor(6) as pool:
        pieces=dict(u for t in pool.map(run_dir,block.values()) for u in t)
    assert len(pieces)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=pieces,GT_open_attempts=0,seconds=perf_counter()-s,
           totals=dict(videos=148,queries=3506),sources=dict(map(pin,(p,e,OUT/'PROTOCOL.md')))))
    print('SEALED ALL PRESERVED-ROOT REAL ANSWERS',len(pieces),flush=True)



def audit_fresh(stamp):
    from scripts.a800_face_proxy_risk import truth

    doc=verify(stamp)
    name=doc['key']
    d,v=name.split('/')
    pointer=doc['audit']['edits']
    if pointer is None:
        return d,{}
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    gold=truth(md,target,v)
    obs=md['videos'][v]['observations']
    index={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    _,need,eligible,_=text_bank(md,target)
    findings=defaultdict(Counter)
    for item in verify(pointer):
        t=item['t']
        for q,k,sign,active in item['decisions']:
            chapter='all_static' if need[q]==eligible[q] else 'contains_unobserved_condition'
            y=bool(gold[q,index[t,k]])
            which='positive' if sign>0 else 'negative'
            findings[chapter][which]+=1
            findings[chapter][which+'_correct']+=y==(sign>0)
            findings[chapter]['rsi_applies']+=active
        for q,k,at,guess,got in item['feedback']:
            label_before=bool(gold[q,index[at,k]])
            label_after=bool(gold[q,index[t,k]])
            findings['feedback']['total']+=1
            findings['feedback']['stable_grounding']+=label_before==label_after
            findings['feedback']['later_teacher_correct_for_prior']+=label_before==(got>0)
            findings['feedback']['initial_atom_correct']+=label_before==(guess>0)
    return d,dict(findings)


def evaluate():
    t=perf_counter()
    out=OUT/'tracking'
    prior=read(out/'before_GT.json')
    r=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=[
               *( (m,'BASE') for m in METHODS ),('ATOM','WHOLE'),('RSI','ATOM')],
           aggregate_existing=(out/'official_receipts.json').exists())
    metrics=r['metrics']['native']
    means={a:float(np.mean([v[a]['HOTA'] for v in metrics.values()])) for a in ('BASE',*METHODS)}
    assert abs(means['BASE']-48.09818987694035)<1e-10
    a=read(OUT/'evidence.json')
    claims=defaultdict(Counter)
    for stamp in prior['units'].items():
        p=verify(stamp)
        claims[p['key'][:2]].update(p['audit']['counts'])
    observations=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(16) as pool:
        for d,table in pool.map(audit_fresh,prior['units'].items()):
            for subgroup,number in table.items():
                observations[d][subgroup].update(number)
    gain={d:v['ATOM']['HOTA']-v['BASE']['HOTA'] for d,v in metrics.items()}
    gate=(a['parity_passed'] and means['ATOM']-means['BASE']>=.20
          and min(gain['C2'],gain['C5'])>=0. and means['ATOM']>means['WHOLE']
          and means['ATOM_FIXED']>means['BASE'])
    write(OUT/'RESULT.json',dict(scores=r,means=means,feedback=claims,cost=pin(OUT/'evidence.json'),
           gate=gate,delta=gain,fresh_atoms=observations,evaluation_seconds=perf_counter()-t))
    print('ROOTS KEPT, SHARED ATTRIBUTES SCORED',means,dict(claims),gate,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('plan','launch','worker','generate','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
