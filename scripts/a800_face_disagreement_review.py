"""Measure causal corrective reviews at the already observed visual addresses."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
import torch
from scipy.special import softmax
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_dance_fused_head as dance
from scripts import a800_face_shared_predicates as atoms
from scripts import a800_face_observation_router as router
from scripts import a800_face_visual_dividend as native

MODULE='scripts.a800_face_disagreement_review'
OUT=Path('/dev/shm/face_disagreement_review_20261204')
PROTOCOL=OUT/'PROTOCOL.md'
gaze,archive,run=native.gaze,native.archive,native.run
read,write,pin,verify,sha=native.read,native.write,native.pin,native.verify,native.sha
ARMS=('ANCHOR','GUIDED','RANDOM')
VARIANTS=('TEST_GUIDE','TEST_RAND','TEST_RSI','GUIDE_FIXED','RAND_FIXED')


def indexed(record):
    return {verify(x)['key']:list(x) for x in read(record)['units'].items()}


def scope(p,source):
    d,v=p['key'].split('/')
    target=gaze.PAIRS[d][1]
    if target=='Dance':
        e=verify(source['budget'])
        anchor=verify(source['dance'])
        old=verify(source['reference'])
        pointer=dance.legacy.OUT/d/v
        book=verify((str(pointer/'dual_actions.json'),old['files']['dual_actions.json']))
        entries=verify((str(pointer/'dual_batches.json'),old['files']['dual_batches.json']))
        requests=dance.request_rows(book,entries)
        ledger={a['frame']:a for a in verify(e['data'])}
        other_task,stamp=anchor['tasks']['TEXT'],anchor['pins']['TEXT']
        choices={}
    else:
        b=verify(source['atomic'])
        original=verify(verify(b['plan'])['parent'])
        book=verify(original['book'])
        requests=atoms.event_frames(book)
        ledger={a['frame']:a for a in verify(b['data'])}
        r=verify(source['route'])
        choices={int(t):a['arm'] for t,a in r['audit']['COVER']['schedule'].items()}
        assert set(choices)==set(ledger)
        other_task,stamp=r['tasks']['BASE'],r['pins']['BASE']
    return dict(requests=requests,ledger=ledger,choices=choices,book=book,
                other=other_task,other_pin=stamp)


def subtype(text,view):
    name,a=classify_semantic_cortical_route(text,view)
    return view,name,bool(a['ent']>0) if name=='DORSAL_EGO_KINEMATIC' else None


def ordered_slots(key, obs, base, second, raw, texts, qids, types, qt, requests, elder, choices):
    schedules={}
    count=Counter()
    by_view={view:[subtype(x,view) for x in texts] for view in
             {x['view'] for ins in requests.values() for x in ins}}
    previous={}
    prevcols=np.empty(0,int)
    old_t=None
    for t,ix in gaze.by_frame(obs).items():
        now={int(obs[i,1]):int(i) for i in ix}
        if t not in elder or old_t!=t-1:
            previous,prevcols,old_t=now,ix,t
            continue
        rows=requests[t]
        distinct=defaultdict(set)
        known=defaultdict(set)
        for a in rows:
            k=int(a['track_id'])
            distinct[k].add(subtype(a['query_text'],a['view']))
            known[k].add(qids[a['query_id']])
        if choices:
            arm=choices[t]
            memory=elder[t][arm]['extra']
            mixed=any(len(distinct[k])!=1 for k,q,_,_ in memory)
            if mixed:
                count['misbound_frames']+=1
                previous,prevcols,old_t=now,ix,t
                continue
            if arm=='WHOLE':
                for k,q,_,_ in memory:
                    known[k].add(q)
        seen=[]
        for k,g in distinct.items():
            if len(g)!=1 or k not in previous:
                continue
            kind,=g
            j=previous[k]
            rank_mask=prevcols[types[prevcols]==types[j]]
            possible=[int(q) for q in np.flatnonzero(base[:,j]^second[:,j])
                      if qt[q]==types[j] and q not in known[k] and by_view[kind[0]][q]==kind]
            if not possible:
                continue
            scores=raw[possible,j]
            ranks=(.5+((raw[np.ix_(possible,rank_mask)]<scores[:,None]).sum(axis=1))) / len(rank_mask)
            benefit=np.where(second[possible,j],ranks,1-ranks)
            ii=min(range(len(possible)),key=lambda a:(-benefit[a],possible[a]))
            at=possible[ii]
            n=int(digest(f'{key}/{t}/{k}/review'.encode()).hexdigest()[:8],16)
            rnd=int(np.random.RandomState(n).randint(len(possible)))
            seen.append(dict(track=k,tag=kind,GUIDED=at,RANDOM=possible[rnd],pool=len(possible),
                             anchor=bool(base[at,j]),alt=bool(second[at,j]),priority=float(benefit[ii])))
            count.update(options=len(possible),equal=at==possible[rnd],questions=1)
        if seen:
            schedules[t]=seen
        previous,prevcols,old_t=now,ix,t
    return schedules,count


def bank(key,p,src):
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    b=p['tasks']['COVER_FIXED']
    anchor=run.official.fair.source_mask(b,p['pins']['COVER_FIXED'],md)
    u=scope(p,src)
    alt=run.official.fair.source_mask(u['other'],u['other_pin'],md)
    return target,md,anchor,alt,u


def plan_unit(data):
    key,comp,source=data
    guard=gaze.generation_guard()
    p=verify(comp)
    d,v=key.split('/')
    target,md,base,second,src=bank(key,p,source)
    obs=np.asarray(md['videos'][v]['observations'])
    texts=[q['query_text'] for q in md['episodes']]
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    kinds=native.clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    qt=np.array([native.clock.KINDS.intent(t)[0] for t in texts]) if target=='KITTI-V2' else np.ones(len(texts),int)
    scores=atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    tails=(texts,ids,kinds,qt,src['requests'],src['ledger'],src['choices'])
    shelves,counts=ordered_slots(key,obs,base,second,scores,*tails)
    split=(int(obs[0,0])+int(obs[-1,0]))//2
    head=obs[:,0]<=split
    prefix,_=ordered_slots(key,obs[head],base[:,head],second[:,head],scores[:,head],
                          texts,ids,kinds[head],qt,src['requests'],src['ledger'],src['choices'])
    assert prefix=={t:r for t,r in shelves.items() if t<=split} and not guard
    row=OUT/'plan'/key/'slots.json'
    write(row,dict(key=key,composite=comp,source=source,frames=shelves,counts=counts,
                   queries=len(texts),GT_open_attempts=0))
    return key,pin(row)


def register():
    guard=gaze.generation_guard()
    contract()
    base=router.OUT
    comp=base/'composition'/'before_GT.json'
    for gate in (comp,base/'routing'/'before_GT.json',base/'dance'/'tracking'/'before_GT.json'):
        assert not read(gate)['GT_open_attempts']
    merged=indexed(comp)
    closed=indexed(base/'dance'/'tracking'/'before_GT.json')
    opened=indexed(base/'routing'/'before_GT.json')
    tape=verify(read(base/'routing_plan.json')['evidence'])['units']
    snap=read(base/'dance'/'evidence.json')
    refs=verify(snap['plan'])['units']
    assert len(merged)==len(opened)==len(tape)==148 and snap['gate'] and len(closed)==50
    jobs=[]
    for k,x in merged.items():
        src=dict(dance=closed[k],budget=snap['units'][k],reference=refs[k]['source']) if k in closed else (
            dict(atomic=tape[k],route=opened[k]))
        jobs.append((k,x,src))
    with ProcessPoolExecutor(16) as pool:
        plan=dict(pool.map(plan_unit,jobs))
    out=defaultdict(Counter)
    for k,x in plan.items():
        row=verify(x)
        out[k[:2]].update(row['counts'])
        out[k[:2]].update(videos=1,frames=len(row['frames']),queries=row['queries'])
    assert len(plan)==148 and sum(x['queries'] for x in out.values())==3506 and not guard
    write(OUT/'plan.json',dict(units=plan,protocol=pin(PROTOCOL),source=pin(comp),summary=out,GT_open_attempts=0))
    print('SIGNED CAUSAL REVIEW PLAN',{k:dict(x) for k,x in sorted(out.items())},flush=True)


def frames_open(t,roots,new,actual,mode,teacher,meta):
    pieces=atoms.groups(roots,teacher)
    joined=defaultdict(list)
    for k,a,_,p in actual[mode]['extra']:
        joined[k].append((a,p))
    cost_tracks={v['track'] for v in new} | set(joined)
    locations=Counter(k for a in pieces for k in a['tracks'])
    if (any(locations[k]!=1 for k in cost_tracks)
        or any(len(a['tracks'])>1 and a['tracks'] & cost_tracks for a in pieces)):
        return None
    video=meta['episodes'][0]['video_id']
    sz=teacher.views.frame((roots[0]['target'],video),t)[0].size
    for a in pieces:
        original=[(roots[j]['probability'],None) for j in a['ids']]
        a['expect']=original
        a['how']=['YN']*len(original)
        if len(a['tracks'])==1:
            k=a['context']['track_id']
            info=a['context']
            s=joined.pop(k,[])
            if mode=='ATOM':
                prefix='Only consider the marked object and its close-up. '
                if 'ego_info' in info['clip']:
                    prefix+=info['clip']['ego_info']['text']+' '
                prompts=[f'{prefix}Can you verify that this object {atoms.atomic_text(x)}? Answer Yes or No.' for x,_ in s]
            else:
                prompts=[atoms.prompt_for(info,meta['episodes'][q],sz,teacher.prompts['official_single'])[1] for q,_ in s]
            a['root']+=prompts
            a['expect'].extend((p,None) for _,p in s)
            a['how'].extend(['YN']*len(s))
            for item in new:
                if k==item['track'] and subtype(info['query_text'],info['view'])==tuple(item['tag']):
                    a['review']=item
    assert not joined
    return [dict(img=a['images'],prompts=a['root'],expect=a['expect'],how=a['how'],review=a.get('review')) for a in pieces]


def frames_dance(t,roots,new,actual,teacher,md,matrix,menu,spec):
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    z=dance.commands(teacher,spec,roots,ids,menu)
    by={}
    new={r['track']:r for r in new}
    for j,p in enumerate(z):
        sig=native.images_sha(p['img'])
        group=by.setdefault(sig,dict(img=p['img'],prompts=[],expect=[],how=[],review=None))
        baseline=actual['answers'][j]
        group['prompts'].append(p['prompt'])
        group['expect'].append((baseline['yes_probability'],p['order']))
        group['how'].append('YN' if p['order'] is None else 'STYLE')
        if p['state'] is not None:
            group['prompts'].append(p['state'][0])
            group['expect'].append((baseline['side_probability'],p['state'][1]))
            group['how'].append('OUTFIT')
        code=roots[j]['track_id']
        if code in new:
            if group['review'] not in (None,new[code]):
                return None
            group['review']=new[code]
    return list(by.values())


def asked(pieces,arm,teacher,spec,t,metadata,letters,style,matrix,reviews):
    start=perf_counter()
    records=[]
    labels=[]
    for group in pieces:
        sequence=list(group['prompts'])
        labels.extend(zip(group['how'],group['expect'],strict=True))
        row=group['review']
        if arm!='ANCHOR' and row is not None:
            q=row[arm]
            ep=metadata['episodes'][q]
            request=dict(target=spec['target'],video_id=spec['video_id'],frame_id=t,track_id=row['track'],
                         query_text=ep['query_text'],query_id=ep['expression_id'],view=row['tag'][0])
            _,view,prompt,proof=teacher.prepare(request)
            assert max(proof['clip']['causal_frames'])<=t and native.images_sha(view)==native.images_sha(group['img'])
            sequence.append(prompt)
            labels.append(('REVIEW',(q,row['track'])))
        records.append(native.branch_data(teacher.backend,group['img'],sequence))
    assert sum(tag=='REVIEW' for tag,_ in labels)==(0 if arm=='ANCHOR' else len(reviews))
    torch.cuda.synchronize()
    prep=perf_counter()-start
    start=perf_counter()
    hidden,vis,lang=dance.forest_hidden(teacher.backend,records)
    backend=teacher.backend
    tok=[backend.yes_id,backend.no_id]
    chosen=list(dict.fromkeys([*tok,*letters,*style]))
    readout={x:i for i,x in enumerate(chosen)}
    weights=backend.model.lm_head.weight[chosen]
    if spec['target']!='Dance':
        weights=weights.float()
        hidden=hidden.float()
    output=torch.nn.functional.linear(hidden,weights).float().cpu().numpy()
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    err=[]
    state=[]
    ballot=[]
    original=[]
    for val,(kind,(reference,order)) in zip(output,labels,strict=True):
        if kind=='STYLE':
            local=val[[readout[k] for k in style]][np.argsort(order)]
            p=float(softmax(local)[3])
            err.append(abs(reference-p))
            original.append(p)
        elif kind=='OUTFIT':
            _,prob=dance.legacy.sensor.report_probabilities(val[[readout[k] for k in letters]],order,matrix)
            state.append(float(np.max(np.abs(prob-np.array(reference)))))
            original.extend(prob.tolist())
        else:
            p=float(softmax(val[[readout[k] for k in tok]])[0])
            if kind=='REVIEW':
                ballot.append((reference,order,p))
            else:
                err.append(abs(reference-p))
                original.append(p)
    return dict(results=ballot,err=err,state=state,original=original,
                cost=dict(pairs=1,visual=vis,language=lang,seconds=elapsed,prepare=prep))


def acquire(unit,teacher,guard):
    draft=verify(unit)
    key=draft['key']
    folder=OUT/'real'/key
    done=folder/'sealed.json'
    if done.exists():
        saved=read(done)
        assert saved['plan']==list(unit) and not saved['GT_open_attempts']
        verify(saved['data'])
        return pin(done)
    t0=perf_counter()
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    meta=gaze.subset_metadata(target,v)
    video=meta['videos'][v]
    obs=np.asarray(video['observations'])
    box=np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    setup=scope(verify(draft['composite']),draft['source'])
    queries=meta['episodes']
    if target=='Dance':
        matrix,menu=dance.legacy.sensor.descriptions([q['query_text'] for q in queries])
        letters,style=dance.token_map(teacher.backend,len(menu))
    else:
        matrix,menu,letters,style=None,None,[],[]
    history=[]
    spec=dict(target=target,video_id=v,image_root=video['image_root'],extension='.jpg' if target=='SportsMOT' else '.png',
              image_offset=0,observations=history,delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    cuts={int(t):a for t,a in draft['frames'].items()}
    last=max(cuts,default=-1)
    result=[]
    fees=Counter()
    for t,ii in gaze.by_frame(obs).items():
        if t>last:
            break
        history.extend(dict(frame_id=t,track_id=int(obs[i,1]),bbox_xywh=box[i].tolist()) for i in ii)
        if t not in cuts:
            continue
        begin=perf_counter()
        teacher.set_videos([spec])
        rooted=setup['requests'][t]
        observed=setup['ledger'][t]
        review=cuts[t]
        if target=='Dance':
            pieces=frames_dance(t,rooted,review,observed,teacher,meta,matrix,menu,spec)
            price=observed['packed']['visual']
        else:
            chosen=setup['choices'][t]
            pieces=frames_open(t,rooted,review,observed,chosen,teacher,meta)
            price=observed[chosen]['visual']
        fees['render']+=perf_counter()-begin
        if pieces is None or sum(a['review'] is not None for a in pieces)!=len(review):
            fees.update(pixel_binding_skips=1, skipped_questions=len(review))
            continue
        recorded={}
        for arm in (ARMS if len(result)%2==0 else ARMS[::-1]):
            a=asked(pieces,arm,teacher,spec,t,meta,letters,style,matrix,review)
            assert a['cost']['visual']==price
            recorded[arm]=a
            fees.update({arm+'_'+k:v for k,v in a['cost'].items()})
        for arm in ('GUIDED','RANDOM'):
            recorded[arm]['pack_gap']=np.abs(np.array(recorded[arm]['original'])-
                                          np.array(recorded['ANCHOR']['original'])).tolist()
        teacher.backend.check_versions()
        fees.update(frames=1,questions=len(review))
        result.append(dict(frame=t,rows=recorded))
    assert not guard and fees['questions']+fees['skipped_questions']==draft['counts'].get('questions',0)
    out=folder/'rows.json'
    write(out,result)
    write(done,dict(key=key,plan=unit,data=pin(out),fees=fees,elapsed=perf_counter()-t0,
                   peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(done)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    plan=read(OUT/'plan.json')
    phase=read(OUT/'admission.json')
    assert phase['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],OUT/f'gpu_{gpu}.sqlite',pf_mode='FACE_V6')
    units={k:acquire(plan['units'][k],teacher,guard) for k in phase['jobs'][gpu]}
    note=teacher.close()
    assert note['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA and note['backend_unmodified']
    assert not note['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=units,teacher=note,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    plan=read(p)
    assert not plan['GT_open_attempts'] and plan['protocol']==list(pin(PROTOCOL))
    inventory=native.native.cold.snapshot()
    cards=[g for g,r in sorted(inventory.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
           if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    weights={k:len(verify(x)['frames']) for k,x in plan['units'].items()}
    n=Counter()
    jobs={g:[] for g in cards}
    for k,weight in sorted(weights.items(),key=lambda x:-x[1]):
        g=min(cards,key=n.__getitem__)
        jobs[g].append(k)
        n[g]+=max(1,weight)
    write(OUT/'admission.json',dict(plan=sha(p),snapshot=inventory,jobs=jobs))
    print('ADMITTED',dict(n),flush=True)
    def one(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],
              stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(one,cards))
    collected={}
    gpu={g:pin(OUT/f'worker_{g}.json') for g in cards}
    results=defaultdict(list)
    fees=Counter()
    for p0 in gpu.values():
        z=verify(p0)
        assert not z['GT_open_attempts']
        collected.update(z['units'])
        for s in z['units'].values():
            t=verify(s)
            fees.update(t['fees'])
            for a in verify(t['data']):
                for arm,r in a['rows'].items():
                    for k in ('err','state','pack_gap'):
                        results[arm+'_'+k].extend(r.get(k,[]))
    assert len(collected)==148 and not guard
    parity={k:dict(n=len(a),p99=float(np.quantile(a,.99)),maximum=max(a)) for k,a in results.items() if len(a)}
    pass_gate=all(a['p99']<=(.10 if k.endswith('_state') else .075) for k,a in parity.items())
    write(OUT/'evidence.json',dict(units=collected,workers=gpu,plan=pin(p),totals=fees,
                                  parity=parity,gate=pass_gate,elapsed=perf_counter()-start,GT_open_attempts=0))
    print('SHARED ROOT AND REVIEW SEALED',fees,parity,pass_gate,flush=True)


def contract():
    qid={'red cars':0,'white cars':1}
    texts=list(qid)
    r=next(iter(qid))
    rows={1:[],2:[dict(track_id=2,query_text='cars',query_id='cars',view='CROP')]}
    obs=np.array([[1,2],[2,2]])
    ids={**qid,'cars':2}
    words=[*texts,'cars']
    start=np.array([[False,False],[True,True],[False,False]])
    a=~start
    x,_=ordered_slots('C2/unit',obs,start,a,np.zeros(start.shape),words,ids,np.ones(2,int),np.ones(3,int),
              rows,{2:{}},{})
    x0,_=ordered_slots('C2/unit',obs[:1],start[:,:1],a[:,:1],np.zeros((3,1)),words,ids,np.ones(1,int),
                      np.ones(3,int),rows,{2:{}},{})
    assert not x0 and all(v['pool']==2 for v in x[2])
    assert all(v['GUIDED']==0 for v in x[2])
    native.contract()
    print('PASS previous-frame-only nomination and stable same-view matching',flush=True)


def label(p):
    return 1 if p>=.90 else -1 if p<=.10 else 0


def original_replies(source,md):
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    events=defaultdict(dict)
    for a in source['book']:
        key=ids[a['query_id']],a['track_id']
        events[a['frame_id']][key]=a['probability']
    for t,a in source['ledger'].items():
        if source['choices'].get(t)=='WHOLE':
            for k,q,side,p in a['WHOLE']['extra']:
                assert (q,k) not in events[t]
                events[t][q,k]=p
    return events


def adjudicate(obs,base,other,margin,rows,roots,fps):
    results={m:base.copy() for m in VARIANTS}
    memory={a:{} for a in ('GUIDED','RANDOM')}
    held={a:np.zeros_like(base) for a in ('GUIDED','RANDOM')}
    prior=defaultdict(lambda:[0,0.])
    ledger=defaultdict(lambda:[0,0.])
    audited=set()
    count=Counter()
    prev={}
    previous_t=None
    for t,ix in gaze.by_frame(obs).items():
        visible={int(obs[j,1]):j for j in ix}
        continuous=set(visible)&prev.keys() if previous_t==t-1 else set()
        prev=visible
        previous_t=t
        for active in memory.values():
            for addr,(at,p,a0) in list(active.items()):
                if addr[1] not in continuous or t-at>=10*fps:
                    del active[addr]
        reviewed=[]
        for addr,y in roots.get(t,{}).items():
            old=memory['GUIDED'].pop(addr,None)
            memory['RANDOM'].pop(addr,None)
            if old is not None and addr not in audited and label(old[1]):
                at,p,anchor=old
                assert at<t
                delta=(anchor-y)**2-(p-y)**2
                reviewed.append((addr,label(p),delta))
                audited.add(addr)
        for name in ('GUIDED','RANDOM'):
            for q,k,p in rows.get(t,{}).get(name,()):
                assert k in visible and (q,k) not in roots.get(t,{})
                memory[name][q,k]=(t,p,int(base[q,visible[k]]))
                count[name+'_Yes']+=p>=.90
                count[name+'_No']+=p<=.10
                count[name+'_total']+=1
        for a,tag in (('GUIDED','GUIDE'),('RANDOM','RAND')):
            scores=np.zeros((len(base),len(ix)),np.int8)
            place={int(obs[j,1]):i for i,j in enumerate(ix)}
            for (q,k),(at,p,init) in memory[a].items():
                j=visible[k]
                if base[q,j]==other[q,j]:
                    continue
                held[a][q,j]=True
                v=label(p)
                if not v:
                    continue
                results['TEST_'+tag][q,j]=(v==1)
                scores[q,place[k]]=v
                if a=='GUIDED':
                    attempts=ledger[v][0]-prior[v,k][0]
                    effect=ledger[v][1]-prior[v,k][1]
                    if attempts>=5 and effect/(attempts+2)>0:
                        count['RSI_applied_rows']+=1
                        results['TEST_RSI'][q,j]=(v==1)
            for q in np.flatnonzero(scores.any(axis=1)):
                results[tag+'_FIXED'][q,ix]=atoms.edit_count(base[q,ix],np.zeros(len(ix),bool),
                                                             scores[q],margin[q,ix],obs[ix,1])
        for addr,v,delta in reviewed:
            prior[v,addr[1]][0]+=1
            prior[v,addr[1]][1]+=delta
            ledger[v][0]+=1
            ledger[v][1]+=delta
            count['calibration_n_'+str(v)]+=1
            count['calibration_brier_gain_'+str(v)]+=delta
    return results,held,dict(count)


def readout_contract():
    xyz=np.array([[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    base=np.tile(np.array([[True,False]]),(1,3))
    c1={1:{'GUIDED':[(0,1,.01),(0,2,.99)],'RANDOM':[(0,1,.01),(0,2,.99)]}}
    masks,coverage,details=adjudicate(xyz,base,~base,np.zeros(base.shape),c1,{2:{(0,1):.99}},20)
    assert masks['TEST_GUIDE'].tolist()==[[False,True,True,True,True,False]]
    assert masks['GUIDE_FIXED'].tolist()==[[False,True,True,False,True,False]]
    np.testing.assert_array_equal(masks['TEST_RSI'],base)
    assert not coverage['GUIDED'][:,4:].any() and details['calibration_n_-1']==1
    assert isinstance(details['GUIDED_Yes'],int)


def readout_one(trace):
    guard=gaze.generation_guard()
    data=verify(trace)
    p=verify(data['plan'])
    z=verify(p['composite'])
    key=data['key']
    d,v=key.split('/')
    target,md,base,other,inputs=bank(key,z,p['source'])
    obs=np.asarray(md['videos'][v]['observations'])
    m=atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    roots=original_replies(inputs,md)
    rows={r['frame']:{k:s['results'] for k,s in r['rows'].items() if k!='ANCHOR'} for r in verify(data['data'])}
    variants,scopes,n=adjudicate(obs,base,other,m,rows,roots,archive.FPS[target])
    split=(int(obs[0,0])+int(obs[-1,0]))//2
    keep=obs[:,0]<=split
    head,reachable,_=adjudicate(obs[keep],base[:,keep],other[:,keep],m[:,keep],
             {t:r for t,r in rows.items() if t<=split},{t:r for t,r in roots.items() if t<=split},archive.FPS[target])
    folder=OUT/'tracking'/'masks'/key
    folder.mkdir(parents=True,exist_ok=True)
    doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['pins']['COVER_FIXED'])
    task={'BASE':z['tasks']['COVER_FIXED']}
    for method,x in variants.items():
        np.testing.assert_array_equal(x[:,keep],head[method])
        task[method]=(run.official.compact.save_mask(folder/method,md,x.ravel(),doc,method,task['BASE'])
                     if not np.array_equal(x,base) else task['BASE'])
    supply=folder/'support.npz'
    for a,x in scopes.items():
        np.testing.assert_array_equal(x[:,keep],reachable[a])
    np.savez_compressed(supply,**{a:np.packbits(x.ravel()) for a,x in scopes.items()},shape=base.shape)
    assert not guard
    return run.official.seal(folder,dict(key=key,tasks=task,audit=dict(cost=data['fees'],counts=n,
                            support=pin(supply),prefix=True,trace=trace)))


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    readout_contract()
    p=OUT/'evidence.json'
    a=read(p)
    assert not a['GT_open_attempts'] and len(a['units'])==148
    with ProcessPoolExecutor(16) as pool:
        checked=dict(pool.map(readout_one,a['units'].values()))
    assert len(checked)==148 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=checked,sources=dict(map(pin,(p,PROTOCOL))),
                                              seconds=perf_counter()-start,GT_open_attempts=0,
                                              totals=dict(videos=148,queries=3506)))
    print('FULL CAUSAL REVIEW MASKS SEALED',perf_counter()-start,flush=True)


def coverage_diag(job):
    from scripts.a800_face_proxy_risk import truth

    z=verify(job)
    d,v=z['key'].split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    a=run.official.fair.source_mask(z['tasks']['BASE'],z['pins']['BASE'],md)
    x,h=z['audit']['support']
    path=Path(x)
    assert sha(path)==h and not z['GT_open_attempts']
    y=truth(md,target,v)
    span={}
    with np.load(path) as f:
        for m in ('GUIDED','RANDOM'):
            support=np.unpackbits(f[m],count=a.size).reshape(a.shape).astype(bool)
            span[m]=dict(touched_miss=int((~a&y&support).sum()),touched_false=int((a&~y&support).sum()),
                         base_missed=int((~a&y).sum()),base_false=int((a&~y).sum()),rows=int(support.sum()))
    return d,span


def evaluate():
    from scripts.a800_face_routed_composition import OUT as earlier

    destination=OUT/'tracking'
    order=[verify(p)['key'] for p in read(native.formal.previous.OUT/'before_GT.json')['units'].items()]
    pairs=[(a,'BASE') for a in VARIANTS]+[('TEST_GUIDE','TEST_RAND'),('TEST_RSI','TEST_GUIDE'),
                                          ('GUIDE_FIXED','RAND_FIXED')]
    r=run.official.evaluate(destination,methods=VARIANTS,expected_units=148,comparisons=pairs,unit_order=order,
                             aggregate_existing=(destination/'official_receipts.json').exists())
    actual=r['metrics']['native']
    macro={a:float(np.mean([i[a]['HOTA'] for i in actual.values()])) for a in ('BASE',*VARIANTS)}
    assert abs(macro['BASE']-read(earlier/'COMPOSITION.json')['macro']['COVER_FIXED'])<1e-10
    e=read(OUT/'evidence.json')
    passes={a:dict(gain=macro[a]-macro['BASE'],positive=sum(v[a]['HOTA']>v['BASE']['HOTA'] for v in actual.values()),
                   vs_random=macro[a]-macro['TEST_RAND']) for a in ('TEST_GUIDE','TEST_RSI')}
    for z in passes.values():
        z['passed']=e['gate'] and z['positive']==6 and z['gain']>=.25 and z['vs_random']>0.
    cover=defaultdict(lambda:defaultdict(Counter))
    planned=read(destination/'before_GT.json')
    with ProcessPoolExecutor(14) as pool:
        for d,z in pool.map(coverage_diag,planned['units'].items()):
            for a,row in z.items():
                cover[d][a].update(row)
    costs=defaultdict(Counter)
    feedback=defaultdict(Counter)
    for key,row in r['audits'].items():
        d=key.split('/')[1]
        costs[d].update(row['cost'])
        feedback[d].update(row['counts'])
    write(OUT/'RESULT.json',dict(macro=macro,passes=passes,cover=cover,costs=costs,feedback=feedback,
          score=r,evidence=pin(OUT/'evidence.json')))
    print('SIX DIRECTION CAUSAL REVIEW',macro,passes,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode')
    p.add_argument('gpu',nargs='?')
    args=p.parse_args()
    if args.mode=='worker':
        worker(args.gpu)
    else:
        globals()[args.mode]()
