"""Buy later full-resolution confirmations with causally accumulated half-price tickets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image

import a800_face_third_object as prior

STRICT = os.environ.get('FACE_NOW_STRICT')=='1'
OUT = Path('/dev/shm')/('face_deferred_high_resolution_strict_20261204' if STRICT
                       else 'face_deferred_high_resolution_20261204')
ARMS = ('TARGETED','UNIFORM')
METHODS = ('WITHHOLD','OLD_FIXED',*ARMS,*(x+'_FIXED' for x in ARMS))
gaze, official, ledger, pair = prior.gaze, prior.official, prior.ledger, prior.pair
read, write, pin, verify = prior.read, prior.write, prior.pin, prior.verify


def retained_stream(old, measured, plan, books):
    tape=[]
    bought=defaultdict(set)
    low=defaultdict(list)
    orig={(x['t'],x['slot']):x for x in old['variants']['FOVEAL_XY']}

    def record(t,k,queries,answers, *, cheap=False):
        for q,p in zip(queries,answers,strict=True):
            assert (q,k) not in bought[t]
            bought[t].add((q,k))
            tape.append((t,q,k,float(p)))
            if cheap:
                low[t].append((q,k,float(p)))

    for e in plan['schedules']['SPREAD']:
        if e['moved']:
            continue
        t,k=e['t'],e['source_k']
        p=pair.focus.scores(books['focus'][t,k])['FOCUS_VCD']
        record(t,k,e['queries'],p)
    for e in measured['actions']:
        t,s,k,j=e['t'],e['slot'],e['old'],e['new']
        old=orig[t,s]
        if e['reason']!='NEW':
            record(t,k,old['queries'],old['p_old'])
            record(t,j,old['queries'],old['p_new'])
            continue
        keep=measured['answers'][f'{t}/{s}']['SPLIT_NEW']
        record(t,k,e['primary'],keep['primary'])
        record(t,j,e['secondary'],keep['secondary'],cheap=True)
        tape.extend((t,q,j,.5) for q in e['addition'])
    # The cancellation entries must not claim that a view was purchased.
    assert len({r[:3] for r in tape})==len(tape)
    return tape,bought,low


def reserve_tickets(actions, obs, kind, big, small):
    loc={tuple(o):i for i,o in enumerate(obs)}
    result=defaultdict(list)
    for e in actions:
        if e['reason']!='NEW':
            continue
        t,s=e['t'],e['slot']
        typ=int(kind[loc[t,e['new']]])
        kept=prior.language(big,e['primary'],128)+prior.language(small,e['secondary'],64)
        ceiling=e['language'] if STRICT else e['previous_language']
        credit=ceiling-kept
        assert credit>=prior.language(small,e['addition'],64)
        result[t].append(dict(t=t,slot=s,kind=typ,queries=e['addition'],language=credit))
    return result


def choose(key, obs, types, base, margins, roots, bought, low, released, tokenized, fps):
    queue=defaultdict(deque)
    output=[]
    cover={}
    p_low={}
    last={}
    at=None
    spent=Counter()
    for t,indices in gaze.by_frame(obs).items():
        t=int(t)
        tracks={int(obs[j,1]):int(j) for j in indices}
        continuous=set(tracks)&set(last) if at==t-1 else set()
        local_seen=set(roots.get(t,{}))|bought.get(t,set())
        for q,k in local_seen:
            assert k in tracks
            p_low.pop((q,k),None)
        p_low={x:r for x,r in p_low.items() if x[1] in continuous and t-r[0]<=fps}
        p_low.update({(q,k):(t,p) for q,k,p in low.get(t,())})
        for r in released.get(t,()):
            queue[r['kind']].append(r)
            spent['released_visual']+=64
            spent['released_language']+=r['language']
        for typ,tickets in sorted(queue.items()):
            if len(tickets)<2 or t-tickets[1]['t']<4:
                continue
            t0,t1=tickets[0],tickets[1]
            allowance=t0['language']+t1['language']
            words=list(dict.fromkeys(t0['queries']+t1['queries']))
            prefix=[]
            for q in words:
                if prior.language(tokenized,prefix+[q],128)>allowance:
                    break
                prefix.append(q)
            if not prefix:
                continue
            available=[k for k in sorted(continuous) if types[tracks[k]]==typ and
                       all((q,k) not in local_seen for q in prefix)]
            if not available:
                continue

            def value(k):
                j=tracks[k]
                current=np.asarray(base[prefix,j],dtype=float)
                p=np.asarray([p_low.get((q,k),(t,current[i]))[1] for i,q in enumerate(prefix)])
                missed=sum(t-cover.get((q,k),-10**9)>=fps*10 for q in prefix)
                entropy=float(np.exp(-np.abs(margins[prefix,j])).sum())
                return float(abs(p-current).sum())+.5*missed+.25*entropy
            a=min(available,key=lambda k:(-value(k),k))
            def pseudo_uniform(k):
                return sha256(f'{key}:{t}:{typ}:{k}'.encode()).digest(),k
            b=min(available,key=pseudo_uniform)
            invoice=prior.language(tokenized,prefix,128)
            ticket0,ticket1=tickets.popleft(),tickets.popleft()
            spent.update(visual=128,language=invoice,count=1,answers=len(prefix))
            assert spent['visual']<=spent['released_visual'] and spent['language']<=spent['released_language']
            output.append(dict(t=t,kind=typ,targets=dict(TARGETED=a,UNIFORM=b),queries=prefix,
                          language=invoice,funding=[[r['t'],r['slot']] for r in (ticket0,ticket1)],
                          pool=len(available),priority=value(a),uniform_priority=value(b),
                          oldest_age=t-ticket0['t'],newest_age=t-ticket1['t']))
        cover.update((cell,t) for cell in local_seen)
        last=tracks
        at=t
    spent['visual_left']=spent['released_visual']-spent['visual']
    spent['language_left']=spent['released_language']-spent['language']
    return output,dict(spent)


def setup(key,trial_ref):
    data=verify(trial_ref)
    p=verify(data['source'])
    old,clock,shared=prior.inputs(key,p['input'])
    same=dict(p,answers=data['results'])
    tape,bought,low=retained_stream(old,same,clock,shared[8])
    return data,p,shared,tape,bought,low


def prepare():
    guard=gaze.generation_guard()
    start=perf_counter()
    source=prior.OUT/'evidence.json'
    measured=read(source)
    proc=prior.processor()
    units={}
    summary=Counter()
    for key,ref in sorted(measured['units'].items()):
        trial,m,(_,md,obs,base,raw,attrs,_,fps,books,roots,mid),tape,bought,low=setup(key,ref)
        direction,video=key.split('/')
        types,_=prior.typed_candidates(md['videos'][video])
        txt=prior.texts(md)
        big,b=prior.tokens(proc,txt)
        small,s=prior.tokens(proc,txt,True)
        assert (b,s)==(128,64)
        credit=reserve_tickets(m['actions'],obs,types,big,small)
        live,_=pair.parent.readout(obs,base,raw,roots,attrs,fps,tape)
        keep=obs[:,0]<=mid
        shortened,_=pair.parent.readout(obs[keep],base[:,keep],raw[:,keep],roots,attrs,fps,
                                        [x for x in tape if x[0]<=mid])
        np.testing.assert_array_equal(live[:,keep],shortened)
        work,cost=choose(key,obs,types,live,raw,roots,bought,low,credit,big,fps)
        prefix,_=choose(key,obs[keep],types[keep],shortened,raw[:,keep],roots,bought,low,credit,big,fps)
        assert prefix==[z for z in work if z['t']<=mid]
        assert cost['released_visual']==64*m['counts']['NEW']
        before=OUT/'plan'/key/'sealed.json'
        write(before,dict(key=key,source=ref,actions=work,cost=cost,queries=len(md['episodes']),
                          prefix=True,GT_open_attempts=0))
        units[key]=pin(before)
        summary.update(cost)
        print('PLAN',key,cost,flush=True)
    assert len(units)==8 and not guard
    assert sum(verify(x)['queries'] for x in units.values())==1724
    write(OUT/'plan.json',dict(units=units,counts=summary,source=pin(source),protocol=pin(OUT/('STRICT_PROTOCOL.md' if STRICT else 'PROTOCOL.md')),
                              strict=STRICT,seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED PLAN',dict(summary),flush=True)


def contract():
    from unittest.mock import patch

    obs=np.asarray([(t,k) for t in range(1,10) for k in (1,2,3)])
    b=np.zeros((3,len(obs)),dtype=bool)
    raw=np.zeros_like(b,dtype=float)
    types=np.ones(len(obs),dtype=int)
    a=dict(t=1,slot=1,kind=1,queries=[0,1],language=100)
    s=dict(t=2,slot=1,kind=1,queries=[1,2],language=100)
    with patch.object(prior,'language',side_effect=lambda rows,q,v:70*len(q)):
        records,budget=choose('synthetic',obs,types,b,raw,{6:{(0,1):.2}}, {}, {},
                              {1:[a],2:[s]},None,10)
        assert len(records)==1 and records[0]['t']==6
        assert records[0]['queries']==[0,1] and budget['visual_left']==0 and budget['language_left']==60
        assert 1 not in records[0]['targets'].values()
        early=obs[:,0]<6
        empty,remaining = choose('synthetic',obs[early],types[early],b[:,early],raw[:,early],
                           {},{},{},{1:[a],2:[s]},None,10)
        assert not empty and remaining['visual_left']==128
    print('PASS chronological funds, protected roots, older prefix and real language cap',flush=True)


def read_frames(stamp, teacher):
    import torch

    start=perf_counter()
    p=verify(stamp)
    key=p['key']
    _,v=key.split('/')
    _,_,(_,md,obs,_,_,_,_,fps,_,_,mid),_,_,_=setup(key,p['source'])
    video=md['videos'][v]
    coordinates=np.array([x.split(',')[2:6] for x in video['lines']],float)
    lookup=pair.focus.lifetime.tracks(obs)
    backend=prior.backend
    text=prior.texts(md)
    costs=defaultdict(Counter)
    audit=defaultdict(list)
    receipts=[]
    for i,e in enumerate(p['actions']):
        t=e['t']
        q=e['queries']
        at=perf_counter()
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as im0:
            im=im0.convert('RGB')
        price_img=perf_counter()-at
        P=prior.prompt(text,q)
        views={}
        probability={}
        expense={}
        for a in (ARMS if not i%2 else ARMS[::-1]):
            k=e['targets'][a]
            t0=perf_counter()
            images,frames=prior.pictures(im,coordinates,obs,lookup,t,k,fps,False)
            assert max(frames)==t and min(frames)>=t-fps
            views[a]=dict(hash=backend.images_sha(images),frames=frames)
            costs[a]['render']+=perf_counter()-t0+price_img
            t0=perf_counter()
            processing=backend.branch_data(teacher.backend,images,P)
            torch.cuda.synchronize()
            costs[a]['prepare']+=perf_counter()-t0
            t0=perf_counter()
            values,invoice=backend.forward(teacher.backend,[processing])
            torch.cuda.synchronize()
            elapsed=perf_counter()-t0
            assert invoice=={'visual':128,'language':e['language']} and len(values)==len(q)
            costs[a].update(wall_forward=elapsed,visual=invoice['visual'],language=invoice['language'],
                     responses=len(q),forwards=1)
            probability[a]=values
            expense[a]=invoice
            if i<2:
                check=teacher.backend.forward([images]*len(q),P)
                audit[a].extend(abs(p-x['yes_probability_fp32']) for p,x in zip(values,check,strict=True))
                costs[a].update(audit_visual=sum(x['visual_tokens'] for x in check),
                                audit_language=sum(x['language_tokens'] for x in check),
                                audit_seconds=check[0]['batch_forward_seconds'],audit_responses=len(check))
            teacher.backend.check_versions()
        receipts.append(dict(t=t,queries=q,view=views,targets=e['targets'],probability=probability,price=expense))
    dest=OUT/'evidence'/key/'sealed.json'
    write(dest,dict(key=key,plan=stamp,rows=receipts,costs=costs,parity=audit,
                    seconds=perf_counter()-start,GT_open_attempts=0))
    return pin(dest)


def worker(gpu):
    import torch
    from scripts.a800_face_causal_pareto_kd import configure

    allocation=read(OUT/'admission.json')
    plan=verify(allocation['plan'])
    guard=gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    backend=prior.backend
    teacher=backend.native.IncrementalTeacher(backend.native.cold.kd.ROOT,[],
                         OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    backend.packed.FP32_HEAD=True
    results={k:read_frames(plan['units'][k],teacher) for k in allocation['jobs'][gpu]}
    audit=teacher.close()
    assert audit['teacher_weight_sha256']==backend.EXPECTED_WEIGHT_SHA and not audit['cache_hits']
    assert audit['backend_unmodified'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=results,teacher=audit,peak=torch.cuda.max_memory_allocated(),
                                        GT_open_attempts=0))


def live():
    start=perf_counter()
    src=OUT/'plan.json'
    old=read(src)
    status=prior.backend.native.cold.snapshot()
    valid=[g for g,v in sorted(status.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
           if 'A800' in v['name'] and int(v['memory.free'])>=20*1024]
    assert valid and old['counts']['count']>0
    work={k:len(verify(s)['actions']) for k,s in old['units'].items()}
    jobs,load=defaultdict(list),dict.fromkeys(valid,0)
    for k,v in sorted(work.items(),key=lambda x:-x[1]):
        g=min(valid,key=lambda z:(load[z],len(jobs[z])))
        jobs[g].append(k)
        load[g]+=v
    write(OUT/'admission.json',dict(jobs=jobs,load=load,resources=status,plan=pin(src),ratio=.22))
    print('ADMITTED',dict(jobs),load,flush=True)
    def execute(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',str(gpu)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(execute,jobs))
    stages=[pin(OUT/f'worker_{g}.json') for g in jobs]
    units={}
    for ref in stages:
        stage=verify(ref)
        assert not stage['GT_open_attempts']
        units.update(stage['units'])
    total=defaultdict(Counter)
    samples=defaultdict(list)
    for ref in units.values():
        stage=verify(ref)
        assert not stage['GT_open_attempts']
        for a in ARMS:
            total[a].update(stage['costs'].get(a,{}))
            samples[a].extend(stage['parity'].get(a,[]))
    p99={a:float(np.quantile(samples[a],.99)) for a in ARMS}
    assert all(p<=.075 for p in p99.values())
    assert len(units)==8
    for arm,r in total.items():
        for k,m in (('visual','visual'),('language','language'),('forwards','count'),('responses','answers')):
            assert r[k]==old['counts'][m]
    write(OUT/'evidence.json',dict(units=units,plan=pin(src),cost=total,parity=p99,
                                   workers=stages,wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',p99,{a:dict(v) for a,v in total.items()},flush=True)


def prediction(stamp):
    guard=gaze.generation_guard()
    trial=verify(stamp)
    plan=verify(trial['plan'])
    key=plan['key']
    d,v=key.split('/')
    _,_,(_,md,obs,base,raw,attrs,_,fps,books,roots,mid),tape,bought,low=setup(key,plan['source'])
    refs=verify(ledger.sources(prior.OUT/'tracking'/'before_GT.json')[key])
    names={'BASE':'SPLIT_NEW','OLD_FIXED':'SPLIT_NEW_FIXED'}
    tasks={a:refs['tasks'][b] for a,b in names.items()}
    aliases={}
    for a,b in names.items():
        z=official.fair.source_mask(tasks[a],refs['pins'][b],md)
        aliases[np.packbits(z).tobytes()]=tasks[a]
    folder=OUT/'tracking'/'masks'/key
    support=obs[:,0]<=mid
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=refs['pins']['SPLIT_NEW'])
    for a in ('WITHHOLD',*ARMS):
        extra=[]
        if a!='WITHHOLD':
            for rule,obs_item in zip(plan['actions'],trial['rows'],strict=True):
                assert [rule[name] for name in ('t','queries','targets')]==[obs_item[name] for name in ('t','queries','targets')]
                extra.extend((rule['t'],q,rule['targets'][a],float(z))
                             for q,z in zip(rule['queries'],obs_item['probability'][a],strict=True))
        # A real purchase at the same address supersedes the cancellation marker.
        keys={(t,q,k) for t,q,k,_ in extra}
        assert all((q,k) not in roots.get(t,{}) and (q,k) not in bought.get(t,set()) for t,q,k,_ in extra)
        dropped=[row for row in tape if row[:3] in keys]
        assert all(row[3]==.5 for row in dropped)
        joined=[row for row in tape if row[:3] not in keys]+extra
        assert len({row[:3] for row in joined})==len(joined)
        pred=pair.parent.readout(obs,base,raw,roots,attrs,fps,joined)
        half=pair.parent.readout(obs[support],base[:,support],raw[:,support],roots,attrs,fps,
                                  [x for x in joined if x[0]<=mid])
        for name,z,h in zip((a,a+'_FIXED'),pred,half,strict=True):
            if a=='WITHHOLD' and name.endswith('_FIXED'):
                continue
            np.testing.assert_array_equal(z[:,support],h)
            code=np.packbits(z).tobytes()
            if code not in aliases:
                aliases[code]=official.compact.save_mask(folder/name,md,z.ravel(),card,name,tasks['BASE'])
            tasks[name]=aliases[code]
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(source=stamp,preflight=trial['plan'],
          prefix=True,queries=len(md['episodes']),cost=plan['cost'])))


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    src=OUT/'evidence.json'
    r=read(src)
    assert not r['GT_open_attempts'] and all(v<=.075 for v in r['parity'].values())
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(prediction,r['units'].values()))
    assert not guard and len(units)==8 and sum(verify(u)['audit']['queries'] for u in units.items())==1724
    write(OUT/'tracking'/'before_GT.json',dict(units=units,totals=dict(videos=8,queries=1724),
          sources=dict(map(pin,(src,OUT/'plan.json',OUT/('STRICT_PROTOCOL.md' if STRICT else 'PROTOCOL.md'),prior.OUT/'tracking'/'before_GT.json'))),
          seconds=perf_counter()-start,GT_open_attempts=0))


def quality(stamp):
    from scripts.a800_face_proxy_risk import truth

    r=verify(stamp)
    d,v=r['key'].split('/')
    t=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(t,v)
    y=truth(md,t,v)
    obs=md['videos'][v]['observations']
    loc={tuple(x):i for i,x in enumerate(obs)}
    previous=official.fair.source_mask(r['tasks']['WITHHOLD'],r['pins']['WITHHOLD'],md)
    comparisons={'TARGETED':'UNIFORM','TARGETED_FIXED':'UNIFORM_FIXED',
                 'UNIFORM_FIXED':'OLD_FIXED','TARGETED_FIXED_VS_OLD':'OLD_FIXED'}
    edges={}
    for a,z in comparisons.items():
        key='TARGETED_FIXED' if a=='TARGETED_FIXED_VS_OLD' else a
        masks=[official.fair.source_mask(r['tasks'][n],r['pins'][n],md) for n in (key,z)]
        add,sub=masks[0]&~masks[1],masks[1]&~masks[0]
        if 'FIXED' in key:
            for c in gaze.by_frame(np.asarray(obs)).values():
                np.testing.assert_array_equal(masks[0][:,c].sum(1),masks[1][:,c].sum(1))
        edges[a]=[int(x.sum()) for x in (add&y,sub&y,add&~y,sub&~y)]
    exp=verify(r['audit']['source'])
    p=verify(exp['plan'])
    out={}
    for a in ARMS:
        confidence=Counter()
        total=Counter()
        ages=Counter()
        for before,c in zip(p['actions'],exp['rows'],strict=True):
            when=c['t']
            k=c['targets'][a]
            j=loc[when,k]
            ages.update(quantities=1,delay_frames=before['newest_age'],oldest_frames=before['oldest_age'])
            for q,answer in zip(c['queries'],c['probability'][a],strict=True):
                z=bool(y[q,j])
                b=bool(previous[q,j])
                total.update(queried=1,possible_recover=z and not b,possible_drop=b and not z,
                             true_match=z,brier=(answer-float(z))**2)
                confidence.update(yes=answer>=.9,no=answer<=.1,
                    affirmative_true=answer>=.9 and z,negative_true=answer<=.1 and not z,
                    recovering_yes=answer>=.9 and z and not b,correcting_no=answer<=.1 and b and not z)
        out[a]=dict(at_slot=total,threshold=confidence,delay=ages)
    return r['key'],dict(quality=out,edges=edges)


def evaluate():
    folder=OUT/'tracking'
    ledger.canonical_oracle()
    r=official.evaluate(folder,methods=METHODS,expected_units=8,
                          aggregate_existing=(folder/'official_receipts.json').exists())
    old=read(prior.OUT/'RESULT.json')['result']['metrics']['native']
    table=r['metrics']['native']
    for d,z in table.items():
        assert abs(z['BASE']['HOTA']-old[d]['SPLIT_NEW']['HOTA'])<1e-9
        assert abs(z['OLD_FIXED']['HOTA']-old[d]['SPLIT_NEW_FIXED']['HOTA'])<1e-9
    with ProcessPoolExecutor(8) as pool:
        clips=dict(pool.map(quality,read(folder/'before_GT.json')['units'].items()))
    changes={d:dict(old=z['TARGETED']['HOTA']-z['BASE']['HOTA'],
                    uniform=z['TARGETED']['HOTA']-z['UNIFORM']['HOTA'],
                    fixed=z['TARGETED_FIXED']['HOTA']-z['OLD_FIXED']['HOTA'])
             for d,z in table.items()}
    gate=all(x['old']>0 and x['uniform']>0 and x['fixed']>=0 for x in changes.values()) and any(
         x['old']>=.1 for x in changes.values())
    write(OUT/'RESULT.json',dict(result=r,diagnostics=clips,tests=changes,gate=gate,
                                predictions=pin(folder/'before_GT.json')))
    print('OFFICIAL',{d:{a:float(x['HOTA']) for a,x in r.items()} for d,r in table.items()},changes,gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','prepare','live','worker','generate','evaluate'))
    parser.add_argument('gpu',nargs='?')
    args=parser.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
