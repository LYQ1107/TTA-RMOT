"""Buy additional physical coverage by dividing one already-priced foveal view."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image

import a800_face_peripheral_sampling as precedent
from scripts.a800_face_kitti_tracker_type import typed_candidates

OUT = Path('/dev/shm/face_third_object_20261204')
pair = precedent.pair
gaze, official, ledger = precedent.gaze, precedent.official, precedent.ledger
read, write, pin, verify = precedent.read, precedent.write, precedent.pin, precedent.verify
ARMS = ('SPLIT_REPEAT','SPLIT_NEW')
METHODS = ('ORIGINAL_FIXED',*ARMS,*(a+'_FIXED' for a in ARMS))
SMALL = ((256,256),)
SHORT = 'The red-box object is enlarged below. Does it match: {sentence}? Answer Yes or No.'
backend = pair.backend_code


def texts(md):
    return [q['query_text'] for q in md['episodes']]


def prompt(text,q,small=False):
    return [(SHORT if small else pair.focus.PROMPT).format(sentence=text[i]) for i in q]


def processor():
    from transformers import AutoProcessor

    path = backend.native.cold.kd.ROOT/'assets/teacher_Qwen3-VL-2B-Instruct'
    return AutoProcessor.from_pretrained(path,local_files_only=True)


def tokens(proc,text,small=False):
    dimensions = SMALL if small else [(256,256)]*2
    images = [Image.new('RGB',s) for s in dimensions]
    sizes = [(w//32)*(h//32) for w,h in dimensions]
    rows=[]
    for i in range(len(text)):
        chat = backend.joint.ref.chat(proc,images,prompt(text,[i],small)[0])
        parts = chat.split(proc.image_token)
        assert len(parts)==len(dimensions)+1
        full = parts[0]+''.join(proc.image_token*n+s for n,s in zip(sizes,parts[1:],strict=True))
        rows.append(proc.tokenizer.encode(full,add_special_tokens=False))
    return rows,sum(sizes)


def language(rows,q,visual):
    chunk=[rows[i] for i in q]
    first=backend.joint.ref.common(chunk)
    return len(backend.trie.tree(chunk,first)[0])-visual


def select(obs, source, typ, old, paid, roots, regular, cheap, fps):
    old_slots=defaultdict(list)
    expenses={}
    for row in old:
        t,q,slot=row['t'],row['queries'],row['slot']
        assert len(q)==8 and len(set(q))==8
        a,b=q[::2],q[1::2]
        charged=2*language(regular,q,128)
        assert row['expense']=={'language':charged,'visual':256}
        price=language(regular,q,128)+language(cheap,a,64)+language(cheap,b,64)
        expenses[t,slot]=price,charged
        old_slots[t].append(row)
    last={}
    result=[]
    for t,cols in gaze.by_frame(obs).items():
        t=int(t)
        current={int(obs[c,1]):int(c) for c in cols}
        old_t=old_slots[t]
        native=paid.get(t,[])
        forbidden={k for z in old_t for k in (z['old'],z['new'])}
        forbidden.update(tr for tr,_ in native)
        fixed=roots.get(t,{})
        observed=set(fixed)
        for row in sorted(old_t,key=lambda z:z['slot']):
            a,b=row['old'],row['new']
            q=row['queries']
            q2=q[::2]
            q3=q[1::2]
            price,original=expenses[t,row['slot']]
            avail=[tr for tr,c in current.items() if tr not in forbidden and typ[c]==typ[current[b]]
                   and all((x,tr) not in fixed for x in q3)]
            def order(tr):
                unseen=sum(t-last.get((x,tr),-10**9)>=fps*10 for x in q3)
                uncertainty=float(np.exp(-np.abs(source[q3,current[tr]])).sum())
                return -unseen,-uncertainty,tr
            permit=bool(avail) and price<=original
            c=min(avail,key=order) if permit else None
            reason='NEW' if permit else ('NO_COMPATIBLE' if not avail else 'LANGUAGE_BUDGET')
            fresh=0
            if permit:
                fresh=-order(c)[0]
                forbidden.add(c)
                observed.update((x,c) for x in q3)
            else:
                observed.update((x,b) for x in q3)
            observed.update((x,a) for x in q)
            observed.update((x,b) for x in q2)
            result.append(dict(t=t,slot=row['slot'],old=a,new=b,third=c,reason=reason,
              primary=q,secondary=q2,addition=q3,language=price if permit else original,
              previous_language=original,uncovered=fresh))
        observed.update((q,tr) for tr,qs in native for q in qs)
        last.update((cell,t) for cell in observed)
    return result


def inputs(key,stamp):
    fresh=verify(stamp)
    raw=verify(fresh['source'])
    prev=verify(raw['parent'])
    plan=verify(prev['plan'])
    assert raw['key']==fresh['key']==key
    return fresh,plan,pair.parent.setup(key,plan['basis'])


def prepare():
    start=perf_counter()
    guard=gaze.generation_guard()
    src=precedent.OUT/'evidence.json'
    source=read(src)
    proc=processor()
    units={}
    total=Counter()
    for key,stamp in sorted(source['units'].items()):
        fresh,plan,(_,md,obs,_,scores,_,_,fps,_,roots,mid)=inputs(key,stamp)
        v=key.split('/')[1]
        typ,_=typed_candidates(md['videos'][v])
        all_words=texts(md)
        regular,big=tokens(proc,all_words)
        cheap,small=tokens(proc,all_words,True)
        assert (big,small)==(128,64)
        stable=defaultdict(list)
        for e in plan['schedules']['SPREAD']:
            if not e['moved']:
                stable[e['t']].append((e['source_k'],e['queries']))
        old=fresh['variants']['FOVEAL_XY']
        action=select(obs,scores,typ,old,stable,roots,regular,cheap,fps)
        keep=obs[:,0]<=mid
        prefix=select(obs[keep],scores[:,keep],typ[keep],[r for r in old if r['t']<=mid],
                      stable,roots,regular,cheap,fps)
        assert prefix==[x for x in action if x['t']<=mid]
        counter=Counter(z['reason'] for z in action)
        counter['slot_language']=sum(z['language'] for z in action)
        counter['old_language']=sum(z['previous_language'] for z in action)
        counter['uncovered']=sum(z['uncovered'] for z in action)
        total.update(counter)
        dest=OUT/'plan'/key/'sealed.json'
        write(dest,dict(key=key,input=stamp,actions=action,counts=counter,queries=len(md['episodes']),
                  prefix=True,GT_open_attempts=0))
        units[key]=pin(dest)
    assert sum(verify(a)['queries'] for a in units.values())==1724
    assert len(units)==8 and sum(total[k] for k in ('NEW','NO_COMPATIBLE','LANGUAGE_BUDGET'))==642
    assert not guard
    write(OUT/'plan.json',dict(units=units,cost=total,source=pin(src),protocol=pin(OUT/'PROTOCOL.md'),
                              GT_open_attempts=0,seconds=perf_counter()-start))
    print('PLAN',dict(total),{k:verify(v)['counts'] for k,v in units.items()},flush=True)


def contract():
    proc=processor()
    test=['the parked truck','the moving car','the blue truck','the truck on the right',
          'the left moving car','the orange car','the bus facing us','the stopped vehicle']
    a,b=tokens(proc,test)
    c,d=tokens(proc,test,True)
    assert (b,d)==(128,64)
    assert language(c,[0,2,4,6],d)+language(c,[1,3,5,7],d)<=language(a,list(range(8)),b)
    size = proc.image_processor(images=[Image.new('RGB',s) for s in SMALL],return_tensors='pt')
    assert int(size['image_grid_thw'].prod(1).sum())//proc.image_processor.merge_size**2==64
    print('PASS full and divided visual prices, independent text packing',flush=True)


def pictures(im,coord,obs,tracks,t,k,fps,small):
    clean,_,due=pair.parent.views_for(im,coord,tracks[k],t,obs,fps)
    points,box=precedent.history(coord,obs,tracks[k],due,t)
    context=precedent.peripheral(im,box,points,'FOVEAL_XY')
    views=[context,clean[1]]
    if small:
        panel=Image.new('RGB',(256,256),(127,127,127))
        panel.paste(views[0].resize((224,128),Image.Resampling.LANCZOS),(16,0))
        panel.paste(views[1].resize((120,120),Image.Resampling.LANCZOS),(68,132))
        views=[panel]
    return views,due


def measure(stamp,teacher):
    import torch

    start=perf_counter()
    z=verify(stamp)
    key=z['key']
    d,v=key.split('/')
    original,_,(_,md,obs,_,_,_,_,fps,_,_,mid)=inputs(key,z['input'])
    bank=md['videos'][v]
    text=texts(md)
    coord=np.array([l.split(',')[2:6] for l in bank['lines']],float)
    tracks=pair.focus.lifetime.tracks(obs)
    selected={(x['t'],x['slot']):x for x in original['variants']['FOVEAL_XY']}
    store={}
    costs={a:Counter() for a in ARMS}
    parity=defaultdict(list)
    anchor_diff=defaultdict(list)
    for index,rule in enumerate([a for a in z['actions'] if a['reason']=='NEW']):
        t,slot=rule['t'],rule['slot']
        old=selected[t,slot]
        at=perf_counter()
        with Image.open(Path(bank['image_root'])/f'{t:06d}.png') as cur:
            im=cur.convert('RGB')
        keys=(rule['old'],rule['new'],rule['third'])
        views = [pictures(im,coord,obs,tracks,t,k,fps,i!=0) for i,k in enumerate(keys)]
        outside=[backend.images_sha(p) for p,_ in views]
        assert outside[0]==old['hash_old'] and views[0][1]==old['at']
        assert all(max(s)==t and min(s)>=t-fps for _,s in views)
        small_time=perf_counter()-at
        qa,qb,qc=rule['primary'],rule['secondary'],rule['addition']
        prompts=[prompt(text,qs,j!=0) for j,qs in enumerate((qa,qb,qc))]
        out={}
        for arm in (ARMS if index%2==0 else ARMS[::-1]):
            at=perf_counter()
            pick=2 if arm=='SPLIT_NEW' else 1
            used=[views[0][0],views[1][0],views[pick][0]]
            groups=[backend.branch_data(teacher.backend,x,p) for x,p in zip(used,prompts,strict=True)]
            assert [v[-1] for v in groups]==[128,64,64]
            torch.cuda.synchronize()
            costs[arm]['prepare']+=perf_counter()-at
            at=perf_counter()
            p,invoice=backend.forward(teacher.backend,groups)
            torch.cuda.synchronize()
            costs[arm]['forward_seconds']+=perf_counter()-at
            assert invoice=={'visual':256,'language':rule['language']}
            assert len(p)==16 and invoice['language']<=old['expense']['language']
            anchor_diff[arm].extend(abs(x-y) for x,y in zip(p[:8],old['p_old'],strict=True))
            out[arm]=dict(primary=p[:8],secondary=p[8:12],addition=p[12:],invoice=invoice,
                           hashes=[outside[0],outside[1],outside[pick]],
                           causal_frames=[views[j][1] for j in (0,1,pick)])
            costs[arm].update(forward=1,answers=16,visual=256,language=invoice['language'],render=small_time)
            if index<2:
                check=teacher.backend.forward([x for x,p0 in zip(used,prompts,strict=True) for _ in p0],
                                              [q for sub in prompts for q in sub])
                parity[arm].extend(abs(x-y['yes_probability_fp32']) for x,y in zip(p,check,strict=True))
                costs[arm].update(audit_visual=sum(x['visual_tokens'] for x in check),
                                  audit_language=sum(x['language_tokens'] for x in check),
                                  audit_seconds=check[0]['batch_forward_seconds'],audit_answers=16)
            teacher.backend.check_versions()
        store[f'{t}/{slot}']=out
    dest=OUT/'evidence'/key/'sealed.json'
    write(dest,dict(key=key,source=stamp,results=store,costs=costs,parity=parity,anchor_diff=anchor_diff,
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
    teacher=backend.native.IncrementalTeacher(backend.native.cold.kd.ROOT,[],
                       OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    backend.packed.FP32_HEAD=True
    results={k:measure(plan['units'][k],teacher) for k in allocation['jobs'][gpu]}
    audit=teacher.close()
    assert audit['teacher_weight_sha256']==backend.EXPECTED_WEIGHT_SHA
    assert not audit['cache_hits'] and audit['backend_unmodified'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=results,teacher=audit,peak=torch.cuda.max_memory_allocated(),
                                        GT_open_attempts=0))


def launch():
    start=perf_counter()
    source=OUT/'plan.json'
    p=read(source)
    snap=backend.native.cold.snapshot()
    valid=[gpu for gpu,info in sorted(snap.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
           if 'A800' in info['name'] and int(info['memory.free'])>=20480]
    pending={k:verify(a)['counts'].get('NEW',0) for k,a in p['units'].items()}
    assert valid and sum(pending.values())>0
    jobs,loads=defaultdict(list),dict.fromkeys(valid,0)
    for k,n in sorted(pending.items(),key=lambda kv:-kv[1]):
        gpu=min(valid,key=lambda g:(loads[g],len(jobs[g])))
        jobs[gpu].append(k)
        loads[gpu]+=n
    write(OUT/'admission.json',dict(jobs=jobs,resources=snap,loads=loads,plan=pin(source),ratio=.22))
    print('ADMITTED',dict(jobs),loads,flush=True)

    def run(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',str(g)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run,jobs))
    units={}
    workers=[pin(OUT/f'worker_{g}.json') for g in jobs]
    for worker_ref in workers:
        r=verify(worker_ref)
        assert not r['GT_open_attempts']
        units.update(r['units'])
    assert len(units)==8
    sums=defaultdict(Counter)
    audit, anchor=defaultdict(list),defaultdict(list)
    for stamp in units.values():
        r=verify(stamp)
        for a in ARMS:
            sums[a].update(r['costs'][a])
            audit[a].extend(r['parity'].get(a,[]))
            anchor[a].extend(r['anchor_diff'].get(a,[]))
    count=sum(pending.values())
    p99={a:float(np.quantile(audit[a],.99)) for a in ARMS}
    stable={a:float(np.quantile(anchor[a],.99)) for a in ARMS}
    assert all(sums[a]['visual']==256*count and sums[a]['answers']==16*count for a in ARMS)
    assert sums[ARMS[0]]['language']==sums[ARMS[1]]['language']
    write(OUT/'evidence.json',dict(units=units,cost=sums,parity_p99=p99,anchor_p99=stable,
          wall=perf_counter()-start,workers=workers,plan=pin(source),GT_open_attempts=0))
    print('EVIDENCE SEALED',count,p99,stable,dict(sums),flush=True)
    assert all(x<=.075 for x in p99.values()) and all(x<=.075 for x in stable.values())


def populate_times(plan, original, measured, arm):
    previous={(p['t'],p['slot']):p for p in original}
    tape=[]
    count=Counter()
    for row in plan:
        t,slot,a,b=row['t'],row['slot'],row['old'],row['new']
        old=previous[t,slot]
        if row['reason']!='NEW':
            for k,name in ((a,'p_old'),(b,'p_new')):
                tape.extend((t,q,k,float(s)) for q,s in zip(old['queries'],old[name],strict=True))
            continue
        new=measured[f'{t}/{slot}'][arm]
        for k,q,s in ((a,row['primary'],new['primary']),(b,row['secondary'],new['secondary']),
                      (row['third'] if arm=='SPLIT_NEW' else b,row['addition'],new['addition'])):
            tape.extend((t,i,k,float(p)) for i,p in zip(q,s,strict=True))
        if arm=='SPLIT_NEW':
            tape.extend((t,q,b,.5) for q in row['addition'])
            count['cancellations']+=len(row['addition'])
    return tape,count


def generation(stamp):
    guard=gaze.generation_guard()
    r=verify(stamp)
    p=verify(r['source'])
    key=p['key']
    original,plan,(_,md,obs,base,source,attrs,_,fps,books,roots,mid)=inputs(key,p['input'])
    d,v=key.split('/')
    compare=ledger.sources(precedent.OUT/'tracking'/'before_GT.json')
    refs=verify(compare[key])
    aliases={'BASE':'FOVEAL_XY','ORIGINAL_FIXED':'FOVEAL_XY_FIXED'}
    tasks={a:refs['tasks'][b] for a,b in aliases.items()}
    seen={np.packbits(official.fair.source_mask(tasks[a],refs['pins'][old],md)).tobytes():task
          for a,old in aliases.items() for task in (tasks[a],)}
    cover={}
    base_tape=[]
    for cut in plan['schedules']['SPREAD']:
        if not cut['moved']:
            t,k=cut['t'],cut['source_k']
            p0=pair.focus.scores(books['focus'][t,k])['FOCUS_VCD']
            base_tape.extend((t,q,k,float(x)) for q,x in zip(cut['queries'],p0,strict=True))
    ix=obs[:,0]<=mid
    in_folder=OUT/'tracking'/'masks'/key
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=refs['pins']['FOVEAL_XY'])
    for arm in ARMS:
        tape, stats=populate_times(p['actions'],original['variants']['FOVEAL_XY'],r['results'],arm)
        tape.extend(base_tape)
        assert len({(t,q,k) for t,q,k,_ in tape})==len(tape)
        assert all((q,k) not in roots.get(t,{}) for t,q,k,_ in tape)
        full=pair.parent.readout(obs,base,source,roots,attrs,fps,tape)
        short=pair.parent.readout(obs[ix],base[:,ix],source[:,ix],roots,attrs,fps,
                                   [x for x in tape if x[0]<=mid])
        for a,x,y in zip((arm,arm+'_FIXED'),full,short,strict=True):
            np.testing.assert_array_equal(x[:,ix],y)
            signature=np.packbits(x).tobytes()
            if signature not in seen:
                seen[signature]=official.compact.save_mask(in_folder/a,md,x.ravel(),card,a,tasks['BASE'])
            tasks[a]=seen[signature]
        cover[arm]=stats
    assert not guard
    return official.seal(in_folder,dict(key=key,tasks=tasks,audit=dict(source=stamp,queries=len(md['episodes']),
                 counts=p['counts'],methods=cover,prefix=True)))


def generate():
    guard=gaze.generation_guard()
    start=perf_counter()
    src=OUT/'evidence.json'
    r=read(src)
    assert not r['GT_open_attempts'] and all(v<=.075 for v in r['parity_p99'].values())
    assert all(v<=.075 for v in r['anchor_p99'].values())
    with ProcessPoolExecutor(8) as pool:
        tasks=dict(pool.map(generation,r['units'].values()))
    assert not guard and len(tasks)==8
    assert sum(verify(x)['audit']['queries'] for x in tasks.items())==1724
    write(OUT/'tracking'/'before_GT.json',dict(units=tasks,totals=dict(videos=8,queries=1724),
          sources=dict(map(pin,(src,OUT/'plan.json',OUT/'PROTOCOL.md',precedent.OUT/'tracking'/'before_GT.json'))),
          seconds=perf_counter()-start,GT_open_attempts=0))


def quality(stamp):
    from scripts.a800_face_proxy_risk import truth

    r=verify(stamp)
    z=verify(r['audit']['source'])
    p=verify(z['source'])
    key=r['key']
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    obs=np.array(md['videos'][v]['observations'])
    loc={tuple(x):i for i,x in enumerate(obs)}
    y=truth(md,target,v)
    arrays={a:official.fair.source_mask(x,r['pins'][a],md) for a,x in r['tasks'].items()}
    previous=verify(p['input'])
    full={(x['t'],x['slot']):x for x in previous['variants']['FOVEAL_XY']}
    actual=Counter()
    for event in p['actions']:
        if event['reason']!='NEW':
            continue
        t,slot,a,b,c=(event[x] for x in ('t','slot','old','new','third'))
        extra=z['results'][f'{t}/{slot}']
        for arm in ARMS:
            k=c if arm=='SPLIT_NEW' else b
            j=loc[t,k]
            for q,p_yes in zip(event['addition'],extra[arm]['addition'],strict=True):
                yes=y[q,j]
                actual.update({arm+'_count':1,arm+'_relevant':int(yes),arm+'_yes':int(p_yes>=.90),
                               arm+'_true_yes':int(yes and p_yes>=.90),
                               arm+'_brier_sum':float((p_yes-int(yes))**2)})
        reference=full[t,slot]
        rep=extra['SPLIT_REPEAT']
        compressed=dict(zip(event['secondary']+event['addition'],rep['secondary']+rep['addition'],strict=True))
        j=loc[t,b]
        for q,original in zip(reference['queries'],reference['p_new'],strict=True):
            new=compressed[q]
            target=int(y[q,j])
            actual.update(pressure_n=1,pressure_true=target,
                pressure_original_brier=(original-target)**2,pressure_cheap_brier=(new-target)**2,
                pressure_true_yes_old=int(target and original>=.9),
                pressure_true_yes_new=int(target and new>=.9),
                pressure_false_yes_old=int(not target and original>=.9),
                pressure_false_yes_new=int(not target and new>=.9))
        for q in event['addition']:
            col=loc[t,c]
            actual['third_missed_by_original']+=int(y[q,col] and not arrays['BASE'][q,col])
            actual['third_recovered_current']+=int(y[q,col] and not arrays['BASE'][q,col] and arrays['SPLIT_NEW'][q,col])
    rows={}
    for a,control in (('SPLIT_NEW','BASE'),('SPLIT_REPEAT','BASE'),('SPLIT_NEW_FIXED','ORIGINAL_FIXED'),
                      ('SPLIT_REPEAT_FIXED','ORIGINAL_FIXED'),('NEW_VS_REPEAT','SPLIT_REPEAT'),
                      ('NEW_FIXED_VS_REPEAT','SPLIT_REPEAT_FIXED')):
        dest={'NEW_VS_REPEAT':'SPLIT_NEW','NEW_FIXED_VS_REPEAT':'SPLIT_NEW_FIXED'}.get(a,a)
        t,u=arrays[dest],arrays[control]
        if 'FIXED' in dest:
            for col in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(t[:,col].sum(1),u[:,col].sum(1))
        a_add,a_del=t&~u,u&~t
        rows[a]=[int(x.sum()) for x in (a_add&y,a_del&y,a_add&~y,a_del&~y)]
    return key,dict(actual=actual,rows=rows,counts=p['counts'])


def evaluate():
    folder=OUT/'tracking'
    ledger.canonical_oracle()
    r=official.evaluate(folder,methods=METHODS,expected_units=8,
                          aggregate_existing=(folder/'official_receipts.json').exists())
    prior=read(precedent.OUT/'RESULT.json')['result']['metrics']['native']
    for d,s in r['metrics']['native'].items():
        assert abs(s['BASE']['HOTA']-prior[d]['FOVEAL_XY']['HOTA'])<1e-9
        assert abs(s['ORIGINAL_FIXED']['HOTA']-prior[d]['FOVEAL_XY_FIXED']['HOTA'])<1e-9
    with ProcessPoolExecutor(8) as pool:
        diagnostics=dict(pool.map(quality,read(folder/'before_GT.json')['units'].items()))
    stats={d:dict(above=s['SPLIT_NEW']['HOTA']>max(s[x]['HOTA'] for x in ('BASE','SPLIT_REPEAT')),
                  change=s['SPLIT_NEW']['HOTA']-s['BASE']['HOTA'],
                  fixed=s['SPLIT_NEW_FIXED']['HOTA']>=s['ORIGINAL_FIXED']['HOTA'])
           for d,s in r['metrics']['native'].items()}
    gate=all(x['above'] and x['fixed'] for x in stats.values()) and any(x['change']>=.1 for x in stats.values())
    write(OUT/'RESULT.json',dict(result=r,diagnostics=diagnostics,gate=gate,checks=stats,
        predictions=pin(folder/'before_GT.json')))
    print('OFFICIAL', {d:{k:x['HOTA'] for k,x in v.items()} for d,v in r['metrics']['native'].items()},stats,gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','prepare','launch','worker','generate','evaluate'))
    parser.add_argument('gpu',nargs='?')
    a=parser.parse_args()
    if a.stage=='worker':
        worker(a.gpu)
    else:
        globals()[a.stage]()
