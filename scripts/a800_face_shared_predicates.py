"""Same-observation binary predicates, matched whole questions, and causal readout."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import re
import subprocess
import sys

import numpy as np
import torch

from flex_uda.active.query_entailment import BOTTOM,TOP,describe
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts import a800_face_visual_dividend as parent
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_wide_query_live import prompt_for

MODULE='scripts.a800_face_shared_predicates'
OUT=Path('/dev/shm/face_shared_predicates_20261204')
PROTOCOL=OUT/'PROTOCOL.md'
gaze,archive,run=parent.gaze,parent.archive,parent.run
read,write,sha,pin,verify=parent.read,parent.write,parent.sha,parent.pin,parent.verify
ARMS=('WHOLE','ATOM')
METHODS=('WHOLE','WHOLE_PLUS','WHOLE_FIXED','ATOM','ATOM_PLUS','ATOM_FIXED','RSI','RSI_FIXED')
DIRECTION=re.compile(r'\b(?:(?:travel(?:ling|ing)|going|moving|driving|heading|facing) )?'
                     r'(?:in )?(?:the )?(same|opposite)[ -]+direction'
                     r'(?: (?:as|from|of) (?:ours|(?:our|the|my) (?:ego )?(?:car|vehicle|own)))?\b')
UNPARSED=re.compile(r'\b(?:than|without|not|never|neither|nor|or|between|rear of|in front of)\b')
STATE={'moving','stationary','dancing','direction:same','direction:opposite','facing:same','facing:opposite'}


def parse(text,target):
    clean=re.sub(r'\s+',' ',text.lower().strip())
    if UNPARSED.search(clean):
        return ()
    heading=list(DIRECTION.finditer(clean)) if target=='KITTI-V2' else []
    if len(heading)>1:
        return ()
    tail=DIRECTION.sub('',clean) if heading else clean
    tags=predicate(tail) if target=='KITTI-V2' else describe(tail)
    if not tags or (heading and 'vehicle' not in tags):
        return ()
    reduced=set(tags)
    if 'car' in tags:
        reduced.discard('vehicle')
    if 'tshirt' in tags:
        reduced.discard('shirt')
    for k in tags:
        if ':' not in k:
            continue
        a,b=k.split(':',1)
        if a=='tshirt':
            reduced.discard(f'shirt:{b}')
        if a in TOP|BOTTOM or a=='all':
            reduced.discard(f'worn:{b}')
            reduced.discard(a)
    if heading:
        a=heading[0]
        verb=a[0].split()[0]
        reduced.add(('facing:' if verb=='facing' else 'direction:')+a[1])
        if verb=='moving':
            reduced.add('moving')
    return tuple(sorted(reduced))


def atomic_text(atom):
    if ':' not in atom:
        nouns={'car':'a passenger car','person':'a person','vehicle':'a motor vehicle',
               'male':'male','female':'female','moving':'moving relative to the ground, accounting for camera motion',
               'stationary':'stationary relative to the ground, accounting for camera motion',
               'dancing':'dancing','player':'participating as a player in the sport',
               'goalkeeper':'the goalkeeper','libero':'the libero'}
        if atom in nouns:
            return 'is '+nouns[atom]
        if atom in TOP|BOTTOM:
            return 'is wearing '+atom
        return 'is participating as a player in '+atom
    axis,val=atom.split(':',1)
    if axis=='body':
        return f'has a predominantly {val} vehicle body'
    if axis=='worn':
        return f'is wearing {val} clothes'
    if axis=='all':
        return f'is dressed entirely in {val}'
    if axis=='team':
        return f'belongs to the {val}-side team in the scene'
    if axis=='direction':
        return f'is traveling in the {val} direction relative to the ego vehicle'
    if axis=='facing':
        return f'is facing in the {val} direction relative to the ego vehicle'
    assert axis in TOP|BOTTOM,atom
    item=('a '+axis if axis not in BOTTOM or axis=='skirt' else axis)
    return f'is wearing {item.replace(axis,val+" "+axis)}'


def available(atom,route,causal):
    if atom.startswith('position:'):
        return False
    if atom in STATE:
        return len(set(causal))>1
    if atom.startswith('team:'):
        return route!='FOVEAL_CLEAN'
    return True


def slot_cover(requirements,options,history,budget):
    remaining={q:set(req)-set(history) for q,req in requirements.items()}
    winners=[]
    options=list(options)
    for _ in range(min(budget,len(options))):
        mass=Counter()
        for q,pending in remaining.items():
            if pending:
                for atom in pending:
                    mass[atom]+=1/len(pending)
        missing=[a for a in options if a not in history]
        if missing:
            chosen=min(missing,key=lambda a:(-mass[a],a))
        else:
            chosen=min(options,key=lambda a:(history[a],-mass[a],a))
        options.remove(chosen)
        winners.append(chosen)
        for req in remaining.values():
            req.discard(chosen)
    return winners


def atom_sign(required,known,side):
    if not required:
        return 0
    all_yes=True
    for a in required:
        if a.startswith('position:'):
            wanted=-1 if a=='position:left' else 1
            p=.5 if side==0 else float(side==wanted)
        else:
            p=known.get(a,.5)
        if p<=.10:
            return -1
        all_yes &= p>=.90
    return int(all_yes)


def allowed(evidence, own):
    count,matched=np.asarray(evidence)-np.asarray(own)
    return count>=5 and (matched+1)/(count+2)>.75


def contract():
    assert parse('white cars moving in the opposite direction from our car','KITTI-V2') == (
        'body:white','car','direction:opposite','moving')
    assert parse('no cars behind the people','KITTI-V2')==()
    t=parse('dancing person with white Tshirt and black pants','Dance')
    assert t==('dancing','pants:black','person','tshirt:white')
    assert slot_cover({0:('a','b'),1:('a','c'),2:('c',)},['a','b','c'],{},2)==['c','a']
    assert atom_sign(t,dict.fromkeys(t,.95),0)==1
    assert atom_sign(t,{'tshirt:white':.05},0)==-1
    assert atom_sign(t,{'tshirt:white':.95},0)==0
    assert atom_sign(('car','position:left'),{'car':.95},1)==-1
    assert not allowed([7,7],[3,3]) and allowed([8,8],[3,3])
    view='DORSAL_EGO_KINEMATIC'
    assert same_visual_route((view,{'ent':1}),dict(route=view,entity_sign=1))
    assert not same_visual_route((view,{'ent':0}),dict(route=view,entity_sign=1))
    parent.contract()
    parent.check_hold()
    print('PASS grammar, covering atoms, UNKNOWN, signed conjunction and held-ID feedback',flush=True)


def event_frames(book):
    z=defaultdict(list)
    for a in book:
        z[a['frame_id']].append(a)
    return dict(sorted(z.items()))


def plan_unit(key_source):
    k,z=key_source
    guard=gaze.generation_guard()
    p=verify(z)
    raw=verify(p['book'])
    d,v=k.split('/')
    target=gaze.PAIRS[d][1]
    meta=gaze.subset_metadata(target,v)
    clauses=[parse(q['query_text'],target) for q in meta['episodes']]
    counts=Counter(a for s in clauses for a in s)
    assert len(raw)==p['slots'] and len(clauses)==p['queries'] and not guard
    f=OUT/'plan'/k/'unit.json'
    write(f,dict(parent=z,key=k,clauses=clauses,atoms=counts,frames=len(event_frames(raw)),
                 queries=len(clauses),parsed=sum(bool(x) for x in clauses),roots=len(raw),GT_open_attempts=0))
    return k,pin(f)


def prepare():
    guard=gaze.generation_guard()
    contract()
    pointer=parent.OUT/'plan.json'
    old=read(pointer)
    assert len(old['units'])==148 and not old['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        ready=dict(pool.map(plan_unit,old['units'].items()))
    totals=Counter()
    for file in ready.values():
        x=verify(file)
        totals.update({k:x[k] for k in ('queries','parsed','frames','roots')})
    assert not guard and totals['queries']==3506 and totals['roots']==14038
    write(OUT/'plan.json',dict(units=ready,source=pin(pointer),protocol=pin(PROTOCOL),totals=totals,GT_open_attempts=0))
    print('PREPARED',dict(totals),flush=True)


def margin_cube(target, model, md, v):
    a=[q for q in gaze.metadata(target)['episodes'] if q['video_id']==v]
    assert [e['expression_id'] for e in a]==[q['expression_id'] for q in md['episodes']]
    raw=gaze.margin_bank(target,model)
    return np.stack([raw[q['start']:q['stop']] for q in a])


def groups(requests,teacher):
    atoms={}
    for j,r in enumerate(requests):
        key,images,prompt,info=teacher.prepare(r)
        assert r['key']==key and info['clip']['causal_frames']==r['causal_frames']
        token=parent.images_sha(images)
        if token not in atoms:
            atoms[token]=dict(images=images,root=[],ids=[],tracks=set(),context=info)
        z=atoms[token]
        z['root'].append(prompt)
        z['ids'].append(j)
        z['tracks'].add(r['track_id'])
    return list(atoms.values())


def rectangle_atom(side):
    return () if side==0 else ('position:left' if side==-1 else 'position:right',)


def same_visual_route(query_route, context):
    route,tags=query_route
    return (route==context['route']
            and (route!='DORSAL_EGO_KINEMATIC' or (tags['ent']>0)==(context['entity_sign']>0)))


def ask_unit(pinfile,teacher,guard):
    p=verify(pinfile)
    d,v=p['key'].split('/')
    leaf=OUT/'evidence'/p['key']
    seal=leaf/'sealed.json'
    if seal.exists():
        result=read(seal)
        assert result['plan']==list(pinfile)
        verify(result['data'])
        return pin(seal)
    original=verify(p['parent'])
    request=event_frames(verify(original['book']))
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    raw=margin_cube(target,model,md,v)
    boxes=np.asarray([s.split(',')[2:6] for s in video['lines']],float)
    texts=[q['query_text'] for q in md['episodes']]
    ids={q['expression_id']:j for j,q in enumerate(md['episodes'])}
    fps=archive.FPS[target]
    ty=parent.clock.KINDS.typed_candidates(video)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    qtype=np.array([parent.clock.KINDS.intent(t)[0] for t in texts]) if target=='KITTI-V2' else np.ones(len(ids),int)
    routes={view:[classify_semantic_cortical_route(text,view) for text in texts]
            for view in {r['view'] for rs in request.values() for r in rs}}
    roster={k:dict() for k in np.unique(qtype)}
    for j,(kind,atoms) in enumerate(zip(qtype,p['clauses'],strict=True)):
        if atoms:
            roster[kind][j]=atoms
    history=[]
    c_track={}
    latest_a=defaultdict(dict)
    latest_q=defaultdict(dict)
    rows=[]
    h=Counter()
    start=perf_counter()
    backend=teacher.backend
    spec=dict(target=target,video_id=v,image_root=video['image_root'],observations=history,
              image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',
              delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    through=max(request)
    for t,columns in gaze.by_frame(obs).items():
        if t>through:
            break
        locations={int(obs[j,1]):int(j) for j in columns}
        last_columns=c_track
        for k,j in locations.items():
            if k not in last_columns or obs[last_columns[k],0]!=t-1:
                latest_q.pop(k,None)
                latest_a.pop(k,None)
            history.append(dict(frame_id=t,track_id=k,bbox_xywh=boxes[j].tolist()))
        c_track=locations
        if t not in request:
            continue
        begin=perf_counter()
        teacher.set_videos([spec])
        batch=request[t]
        atoms=groups(batch,teacher)
        size=teacher.views.frame((target,v),t)[0].size
        root_prob=[r['probability'] for r in batch]
        at_t=defaultdict(set)
        for r in batch:
            at_t[r['track_id']].add(ids[r['query_id']])
        proposed=[]
        used_a=defaultdict(set)
        used_q=defaultdict(set)
        used_t=Counter()
        for a in atoms:
            context=a['context']
            if len(a['tracks'])!=1:
                continue
            k=context['track_id']
            j=locations[k]
            info=context['clip']
            pool=roster.get(ty[j],{})
            route=info['route']
            compatible=[int(q) for q in np.flatnonzero(qtype==ty[j])
                        if same_visual_route(routes[context['view']][q],info)
                        and q not in at_t[k] and q not in used_q[k]]
            if not compatible or used_t[k]>=4 or sum(used_t.values())>=16:
                continue
            pending={a for q in pool.values() for a in q if available(a,route,info['causal_frames'])}-used_a[k]
            when={b:ts for b,ts in latest_a.get(k,{}).items() if t-ts<10*fps}
            x,y,w,hb=boxes[j]
            xnorm=(x+w/2)/size[0]
            side=-1 if xnorm<.4 else 1 if xnorm>.6 else 0
            preq=last_columns.get(k)
            idx=j if preq is None or obs[preq,0]!=t-1 else preq
            compatible=sorted(compatible,key=lambda q:(t-latest_q.get(k,{}).get(q,-10*fps)<10*fps,-raw[q,idx],q))
            cap=min(4-used_t[k],16-sum(used_t.values()),len(compatible),len(pending))
            if not cap:
                continue
            todo=slot_cover(pool,sorted(pending),dict(when,**dict.fromkeys(rectangle_atom(side),t)),cap)
            whole=compatible[:len(todo)]
            proposed.append((a,k,todo,whole,side))
            used_t[k]+=len(todo)
            used_a[k].update(todo)
            used_q[k].update(whole)
        if not proposed:
            continue
        params={id(a):(k,todo,whole,side) for a,k,todo,whole,side in proposed}
        torch.cuda.synchronize()
        h['render']+=perf_counter()-begin
        packed={}
        for arm in (ARMS if len(rows)%2==0 else ARMS[::-1]):
            st=perf_counter()
            records=[]
            order=[]
            tails=[]
            for a in atoms:
                prompts=a['root']
                bits=params.get(id(a))
                if bits:
                    k,todo,whole,side=bits
                    info=a['context']
                    if arm=='ATOM':
                        context='Only consider the marked object and its close-up. '
                        if 'ego_info' in info['clip']:
                            context+=info['clip']['ego_info']['text']+' '
                        suffix=[f'{context}Can you verify that this object {atomic_text(b)}? Answer Yes or No.' for b in todo]
                        tails.extend((k,b,side) for b in todo)
                    else:
                        suffix=[prompt_for(info,md['episodes'][q],size,teacher.prompts['official_single'])[1]
                                for q in whole]
                        tails.extend((k,q,side) for q in whole)
                    prompts=prompts+suffix
                    order.extend([*a['ids'],*([-1]*len(suffix))])
                else:
                    order.extend(a['ids'])
                records.append(parent.branch_data(backend,a['images'],prompts))
            torch.cuda.synchronize()
            prep=perf_counter()-st
            st=perf_counter()
            score,cost=parent.forward(backend,records)
            torch.cuda.synchronize()
            cost['seconds']=perf_counter()-st
            cost['prepare']=prep
            root_err=[abs(a-root_prob[b]) for a,b in zip(score,order,strict=True) if b!=-1]
            extra=[(k,f,side,a) for (k,f,side),a in zip(tails,[a for a,b in zip(score,order) if b==-1],strict=True)]
            assert len(root_err)==len(batch) and len(extra)==sum(used_t.values()) and len(extra)<=16
            packed[arm]=dict(extra=extra,err=root_err,**cost)
            h.update({arm+'_'+k:v for k,v in cost.items()})
        assert len(packed['ATOM']['extra'])==len(packed['WHOLE']['extra'])
        assert packed['ATOM']['visual']==packed['WHOLE']['visual']
        for k,a in used_a.items():
            latest_a[k].update(dict.fromkeys(a,t))
        for k,q in used_q.items():
            latest_q[k].update(dict.fromkeys(q,t))
        backend.check_versions()
        h.update(frames=1,root_questions=len(batch),extra=len(packed['ATOM']['extra']))
        rows.append(dict(frame=t,**packed))
    assert not guard
    z=leaf/'rows.json'
    write(z,rows)
    write(seal,dict(key=p['key'],plan=pinfile,data=pin(z),counts=h,elapsed=perf_counter()-start,
                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(seal)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    parent.packed.FP32_HEAD=True
    r=read(OUT/'plan.json')
    admission=read(OUT/'admission.json')
    assert admission['plan']==sha(OUT/'plan.json')
    st=perf_counter()
    teacher=parent.native.IncrementalTeacher(parent.native.cold.kd.ROOT,[],OUT/f'{gpu}.sqlite',pf_mode='FACE_V6')
    files={k:ask_unit(r['units'][k],teacher,guard) for k in admission['assignments'][gpu]}
    meta=teacher.close()
    assert meta['teacher_weight_sha256']==parent.EXPECTED_WEIGHT_SHA and meta['backend_unmodified']
    assert not meta['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=files,teacher=meta,seconds=perf_counter()-st,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    src=OUT/'plan.json'
    p=read(src)
    assert p['protocol']==list(pin(PROTOCOL)) and not p['GT_open_attempts']
    audit=parent.native.cold.snapshot()
    gpus=[g for g,r in sorted(audit.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    weights={k:verify(s)['frames'] for k,s in p['units'].items()}
    loads=Counter()
    assignments={g:[] for g in gpus}
    for k,n in sorted(weights.items(),key=lambda x:-x[1]):
        g=min(gpus,key=lambda j:loads[j])
        assignments[g].append(k)
        loads[g]+=max(1,n)
    write(OUT/'admission.json',dict(plan=sha(src),audit=audit,assignments=assignments))
    print('A800 SHARDS',loads,flush=True)
    def execute(g):
        with (OUT/f'{g}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    st=perf_counter()
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(execute,gpus))
    workers={g:pin(OUT/f'worker_{g}.json') for g in gpus}
    results={}
    cost=Counter()
    err=defaultdict(list)
    for ptr in workers.values():
        r=verify(ptr)
        assert not r['GT_open_attempts']
        results.update(r['units'])
        for ptr2 in r['units'].values():
            q=verify(ptr2)
            cost.update(q['counts'])
            for a in verify(q['data']):
                for arm in ARMS:
                    err[arm].extend(a[arm]['err'])
    parity={a:dict(n=len(x),p99=float(np.quantile(x,.99)),maximum=max(x)) for a,x in err.items()}
    assert cost['ATOM_visual']==cost['WHOLE_visual'] and len(results)==148 and not guard
    write(OUT/'evidence.json',dict(units=results,workers=workers,plan=pin(src),cost=cost,parity=parity,
                                  passed=all(a['p99']<=.075 for a in parity.values()),
                                  elapsed=perf_counter()-st,GT_open_attempts=0))
    print('SEALED PREDICATE AND WHOLE REPLIES',dict(cost),parity,flush=True)


def incidence(clauses,query_type):
    levels={}
    specific={}
    sizes={}
    for i,keys in enumerate(clauses):
        if not keys:
            continue
        kind=int(query_type[i])
        row=levels.setdefault(kind,defaultdict(list))
        for a in keys:
            row[a].append(i)
        specific.setdefault(kind,[]).append(i)
    for kind,values in specific.items():
        sizes[kind]=np.array([len(clauses[q]) for q in values],int)
    return ({k:{a:np.array(rows,int) for a,rows in r.items()} for k,r in levels.items()},
            {k:np.asarray(r,int) for k,r in specific.items()},sizes)


def positions(x,frame_width):
    return np.where(x/frame_width<.4,-1,np.where(x/frame_width>.6,1,0)).astype(np.int8)


def edit_count(base,locked,patch,raw,tids):
    result=base.copy()
    adds=np.flatnonzero((patch==1)&~base&~locked)
    drops=np.flatnonzero((patch==-1)&base&~locked)
    ranks=lambda a,sign:np.lexsort((tids[a],sign*raw[a]))
    n=min(len(adds),len(drops))
    result[adds[ranks(adds,-1)[:n]]]=True
    result[drops[ranks(drops,1)[:n]]]=False
    assert result.sum()==base.sum()
    return result


def transfer_count(base,locked,source_score,desired,raw,tids):
    result=base.copy()
    pool=np.flatnonzero(~locked)
    subtract=int((locked&base).sum())
    limit=int(desired.sum())-subtract
    assert 0<=limit<=len(pool)
    order=np.lexsort((tids[pool],-raw[pool],-base[pool].astype(int),-source_score[pool]))
    result[pool]=False
    result[pool[order[:limit]]]=True
    assert result.sum()==desired.sum()
    return result


def replay(obs, base, margin, clauses, classes, kinds, obs_side, answers, requests, fps):
    pure=('WHOLE','ATOM','RSI')
    hold={g:defaultdict(dict) for g in ARMS}
    locked=defaultdict(dict)
    total={1:np.zeros(2,int),-1:np.zeros(2,int)}
    owned={1:defaultdict(lambda:np.zeros(2,int)),-1:defaultdict(lambda:np.zeros(2,int))}
    combined=(*METHODS,'ATOM_AT_WHOLE','WHOLE_AT_ATOM')
    masks={k:base.copy() for k in combined}
    previous={}
    evidence={}
    last_audits=set()
    eligible,complete,lengths=incidence(clauses,classes)
    stat=Counter()
    for t,columns in gaze.by_frame(obs).items():
        indices={int(obs[j,1]):int(j) for j in columns}
        side_by_id={k:int(obs_side[j]) for k,j in indices.items()}
        active={k for k,j in previous.items() if k in indices and obs[j,0]==t-1}
        for bank in (*hold.values(),locked):
            for k in list(bank):
                if k not in active:
                    del bank[k]
                else:
                    bank[k]={a:(s,p) for a,(s,p) in bank[k].items() if t-s<10*fps}
                    if not bank[k]:
                        del bank[k]
        previous=indices
        feedback=[]
        for q,k,p in requests.get(t,()):
            if p>.90 or p<.10:
                seen=hold['ATOM'].get(k,{})
                sign=atom_sign(clauses[q],{a:p for a,(s,p) in seen.items()},side_by_id[k]) if seen else 0
                visit=(q,k,sign)
                if sign and visit not in last_audits:
                    last_audits.add(visit)
                    check=(p>.90)==(sign==1)
                    feedback.append((sign,k,np.array([1,int(check)])))
            locked[k][q]=(t,p)

        sets=answers.get(t,{})
        for arm in ARMS:
            for k,a,geometric,p in sets.get(arm,{}).get('extra',()):
                assert geometric==side_by_id[k]
                hold[arm][k][a]=(t,p)

        # Pool evidence by the same physical track and explicit predicates.
        signs={g:np.zeros((len(clauses),len(columns)),np.int8) for g in pure}
        protected=np.zeros_like(signs['ATOM'],bool)
        for j,column in enumerate(columns):
            k=int(obs[column,1])
            l=locked.get(k,{})
            if l:
                protected[list(l),j]=True
            w=hold['WHOLE'].get(k,{})
            for q,(s,p) in w.items():
                if p>=.90 or p<=.10:
                    signs['WHOLE'][q,j]=1 if p>=.90 else -1
            a=hold['ATOM'].get(k,{})
            kind=int(kinds[column])
            if not a or kind not in complete:
                continue
            relation=eligible[kind]
            confidence={b:p for b,(s,p) in a.items()}
            side=side_by_id[k]
            if side:
                confidence.update({'position:left':float(side==-1),'position:right':float(side==1)})
            y=np.zeros(len(clauses),int)
            n=np.zeros(len(clauses),bool)
            for pred,p in confidence.items():
                if pred in relation:
                    if p>=.90:
                        y[relation[pred]]+=1
                    elif p<=.10:
                        n[relation[pred]]=True
            all_q=complete[kind]
            yes=all_q[y[all_q]==lengths[kind]]
            signs['ATOM'][yes,j]=1
            signs['ATOM'][n,j]=-1
            for vote in (-1,1):
                if allowed(total[vote],owned[vote][k]):
                    signs['RSI'][signs['ATOM'][:,j]==vote,j]=vote
        for a,one in signs.items():
            one[protected]=0
            p=base[:,columns]
            yes=one==1
            no=one==-1
            stat.update({a+'_positive_rows':int(yes.sum()),a+'_negative_rows':int(no.sum())})
            masks[a][:,columns]=(p|yes)&~no
            if a+'_PLUS' in masks:
                masks[a+'_PLUS'][:,columns]=p|yes
        current_base=base[:,columns]
        for q in np.flatnonzero((signs['ATOM']|signs['WHOLE']).any(axis=1)):
            for a in pure:
                t0=(current_base[q],protected[q],signs[a][q],margin[q,columns],obs[columns,1])
                masks[a+'_FIXED'][q,columns]=edit_count(*t0)
            for verifier,counts in (('ATOM','WHOLE'),('WHOLE','ATOM')):
                tag=verifier+'_AT_'+counts
                masks[tag][q,columns]=transfer_count(current_base[q],protected[q],signs[verifier][q],
                        masks[counts][q,columns],margin[q,columns],obs[columns,1])
        for sign,k,answer in feedback:
            total[sign]+=answer
            owned[sign][k]+=answer
    for s in (-1,1):
        n,r=map(int,total[s])
        stat[f'events_{s}']=n
        stat[f'agree_{s}']=r
        stat[f'tracks_{s}']=sum(int(v[0]>0) for v in owned[s].values())
    return masks,stat


def compiled_readout_contract():
    obs=np.array([[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    base=np.tile(np.array([[False,True]]),(1,3))
    values={1:{'ATOM':dict(extra=[(1,'car',1,.96),(2,'car',-1,.04)]),
               'WHOLE':dict(extra=[(1,0,1,.97),(2,0,-1,.03)])}}
    side=np.resize(np.array([1,-1]),len(obs))
    margin=np.zeros(base.shape)
    root={}
    data=[obs,base,margin,[('car',)],np.array([1]),np.ones(6,int),side,values,root,20]
    record,diagnostics=replay(*data)
    assert all(isinstance(x,int) for x in diagnostics.values())
    # Both observations in a frame can change a count only with independent positive and negative evidence.
    check=record['ATOM_FIXED']
    assert check.tolist()==[[True,False,True,False,False,True]]
    np.testing.assert_array_equal(record['ATOM'],check)
    np.testing.assert_array_equal(record['RSI'],base)
    data[8]={1:[(0,1,.98)]}
    changed,_=replay(*data)
    assert not changed['ATOM_FIXED'][0,0] and changed['ATOM_FIXED'][0,1]


def generate_one(info):
    from PIL import Image

    fileptr,old_ptr=info
    guard=gaze.generation_guard()
    e=verify(fileptr)
    p=verify(e['plan'])
    previous=verify(p['parent'])
    formal=verify(old_ptr)
    assert e['key']==formal['key']==p['key'] and not any(x['GT_open_attempts'] for x in (e,p,formal))
    d,v=e['key'].split('/')
    model,target=gaze.PAIRS[d]
    meta=gaze.subset_metadata(target,v)
    video=meta['videos'][v]
    obs=np.asarray(video['observations'])
    src=formal['tasks']['BASE']
    base=run.official.fair.source_mask(src,formal['pins']['BASE'],meta)
    md={r['expression_id']:q for q,r in enumerate(meta['episodes'])}
    classes=np.array([parent.clock.KINDS.intent(r['query_text'])[0] for r in meta['episodes']]) if target=='KITTI-V2' else np.ones(len(md),int)
    kinds=parent.clock.KINDS.typed_candidates(video)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    margin=margin_cube(target,model,meta,v)
    assert base.shape==margin.shape and len(classes)==len(p['clauses'])
    boxes=np.asarray([a.split(',')[2:6] for a in video['lines']],float)
    ext='.jpg' if target=='SportsMOT' else '.png'
    with Image.open(Path(video['image_root'])/f'{int(obs[0,0]):06d}{ext}') as im:
        side=positions(boxes[:,0]+boxes[:,2]/2,im.width)
    queries={t:[(md[a['query_id']],a['track_id'],a['probability']) for a in rows]
             for t,rows in event_frames(verify(previous['book'])).items()}
    answers={r['frame']:r for r in verify(e['data'])}
    fps=archive.FPS[target]
    z,audit=replay(obs,base,margin,p['clauses'],classes,kinds,side,answers,queries,fps)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    keep=obs[:,0]<=cut
    tiny,_=replay(obs[keep],base[:,keep],margin[:,keep],p['clauses'],classes,kinds[keep],side[keep],
                  {t:x for t,x in answers.items() if t<=cut},{t:x for t,x in queries.items() if t<=cut},fps)
    output={'BASE':src}
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=formal['pins']['BASE'])
    leaf=OUT/'tracking'/'masks'/e['key']
    for k,mask in z.items():
        np.testing.assert_array_equal(mask[:,keep],tiny[k])
        output[k]=run.official.compact.save_mask(leaf/k,meta,mask.ravel(),card,k,src) if not np.array_equal(mask,base) else src
    assert not guard
    return run.official.seal(leaf,dict(key=e['key'],tasks=output,cost=e['counts'],audit=dict(totals=audit,prefix=True)))


def generate():
    guard=gaze.generation_guard()
    compiled_readout_contract()
    st=perf_counter()
    src=OUT/'evidence.json'
    e=read(src)
    z=verify(e['plan'])
    root=verify(z['source'])
    original=verify(root['formal'])
    paths={verify(p)['key']:p for p in original['units'].items()}
    assert len(paths)==len(e['units'])==148 and not e['GT_open_attempts']
    with ProcessPoolExecutor(18) as pool:
        p=dict(pool.map(generate_one,[(q,paths[k]) for k,q in e['units'].items()]))
    assert len(p)==148 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=p,sources=dict(map(pin,(src,PROTOCOL))),
          totals=dict(videos=148,queries=3506),seconds=perf_counter()-st,GT_open_attempts=0))
    print('REAL FULL MASKS SEALED',perf_counter()-st,flush=True)


def evaluate():
    path=OUT/'tracking'
    labels=(*METHODS,'ATOM_AT_WHOLE','WHOLE_AT_ATOM')
    refs=('ATOM','ATOM_PLUS','ATOM_FIXED','RSI','RSI_FIXED')
    diffs=[(a,'BASE') for a in labels]+[('ATOM','WHOLE'),('ATOM_PLUS','WHOLE_PLUS'),
        ('ATOM_FIXED','WHOLE_FIXED'),('RSI','ATOM'),('ATOM_AT_WHOLE','WHOLE'),('ATOM','WHOLE_AT_ATOM')]
    order=[verify(p)['key'] for p in read(parent.formal.previous.OUT/'before_GT.json')['units'].items()]
    r=run.official.evaluate(path,methods=labels,expected_units=148,unit_order=order,
                           comparisons=diffs,aggregate_existing=(path/'official_receipts.json').exists())
    actual=r['metrics']['native']
    macro={a:float(np.mean([x[a]['HOTA'] for x in actual.values()])) for a in ('BASE',*labels)}
    np.testing.assert_allclose(macro['BASE'],45.16985835044164,rtol=0,atol=1e-10)
    e=read(OUT/'evidence.json')
    gains={d:{m:row[m]['HOTA']-row['BASE']['HOTA'] for m in labels} for d,row in actual.items()}
    gates={a:dict(delta=macro[a]-macro['BASE'],wins=sum(s[a]>0 for s in gains.values()),
                  comparator=macro[a]-macro['WHOLE']) for a in refs}
    for row in gates.values():
        row['passed']=e['passed'] and row['delta']>=.25 and row['wins']==6 and row['comparator']>0.
    grouped=defaultdict(Counter)
    for k,v in r['audits'].items():
        grouped[k.split('/')[1]].update(v['totals'])
    costs=defaultdict(Counter)
    per=defaultdict(Counter)
    z=verify(e['plan'])
    for k,path in e['units'].items():
        a=k.split('/')[0]
        costs[a].update(verify(path)['counts'])
        q=verify(z['units'][k])
        per[a].update(parsed=q['parsed'],queries=q['queries'],roots=q['roots'])
    write(OUT/'RESULT.json',dict(macro=macro,gains=gains,gates=gates,coverage=per,
         readout=grouped,costs=costs,evidence=pin(OUT/'evidence.json'),official=r))
    print('TRACKING RESULTS',macro,gates,flush=True)


if __name__=='__main__':
    app=ArgumentParser()
    app.add_argument('stage')
    app.add_argument('gpu',nargs='?')
    args=app.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
