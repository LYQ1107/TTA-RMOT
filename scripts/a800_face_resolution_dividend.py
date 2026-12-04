"""Reinvest savings measured on original paid foveal inputs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_verified_evidence_lifetime as lifetime
from scripts import a800_face_visual_dependence as earlier

OUT=Path('/dev/shm/face_resolution_dividend_20261204')
PROTO=OUT/'PROTOCOL.md'
MODULE='scripts.a800_face_resolution_dividend'
ARMS=('ORIGINAL','LOW','ACTIVE','RANDOM')
EXTRAS=('ACTIVE','RANDOM')
METHODS=(*ARMS,'ACTIVE_FIXED','RANDOM_FIXED')
read,write,verify,pin,sha=lifetime.read,lifetime.write,lifetime.verify,lifetime.pin,lifetime.sha
gaze,review,run=lifetime.gaze,lifetime.review,lifetime.run
native=review.native
DYNAMIC=re.compile(r'\b(?:mov\w*|driv\w*|walk\w*|run\w*|standing|stationary|park\w*|stop\w*|'
                   r'left|right|turn\w*|direction|opposite|serv\w*|jump\w*|block\w*|attac\w*|'
                   r'defend\w*|kick\w*|pass\w*|throw\w*|hit\w*|keeper|libero)\b',re.I)


def dynamic(text,attr):
    return bool(attr['side'] or attr['mot'] or attr['hdir'] or DYNAMIC.search(text))


def normalize(row):
    x,y,w,h=map(float,row)
    scale=max(np.sqrt(w*h),1.)
    return np.asarray([x+w/2,y+h/2,np.log(scale)])


def select(key,t,eligible,boxes,roots,old,age,mask,margin,qs,fps):
    if not eligible or not len(qs):
        return {}
    marks=[normalize(v) for v in roots.values()]
    points={k:normalize(boxes[k][0]) for k in eligible}
    marks.extend(old.values())
    def benefit(k):
        row=points[k]
        s=np.exp(row[2])
        distant=1.0
        if marks:
            anchors=np.asarray(marks)
            mean=(s+np.exp(anchors[:,2]))/2
            rel=(anchors[:,:2]-row[:2])/mean[:,None]
            delta=np.column_stack((rel,anchors[:,2]-row[2]))
            distant=float(np.linalg.norm(delta,axis=1).min())
        return -min(distant,20.)*(1.25 if age[k]<=fps else 1.),-s,k
    new=min(eligible,key=benefit)
    choice=np.random.RandomState(int.from_bytes(sha256(f'{key}/{t}/resolution'.encode()).digest()[:4],'big'))
    other=eligible[choice.randint(len(eligible))]
    members={}
    for m,k in zip(EXTRAS,(new,other),strict=True):
        j=boxes[k][1]
        frozen=mask[qs,j]
        sc=margin[qs,j]
        kept=qs[frozen]
        absent=qs[~frozen]
        remove=kept[np.lexsort((kept,sc[frozen]))].tolist()
        add=absent[np.lexsort((absent,-sc[~frozen]))].tolist()
        q=remove[:1]+add[:2]+remove[1:]+add[2:]
        members[m]=dict(track=k,queries=q[:4])
    return members


def contract():
    assert dynamic('a player running',dict(side=0,mot=0,hdir=0))
    assert not dynamic('athlete wearing blue',dict(side=0,mot=0,hdir=0))
    boxes={4:([25,20,10,10],0),7:([80,20,10,10],1)}
    m=np.array([[True,False],[False,True]])
    z=select('test',1,[4,7],boxes,{1:[0,20,10,10]},{},{4:1,7:1},m,np.asarray([[3.,2.],[2.,1.]]),np.arange(2),20)
    assert z['ACTIVE']['track']==7 and z['ACTIVE']['queries']==[1,0]
    assert all(len(a['queries'])==2 for a in z.values())
    obs=np.array([[1,7],[1,8],[2,7],[2,8],[3,7],[3,8],[4,7],[4,8],[6,7]])
    base=np.array([[0,1,0,1,0,1,0,1,0],[0,0,0,0,0,0,0,0,0]],dtype=bool)
    atoms=[
        (1,[(1,7,.98)],[(0,7,.97)]),
        (2,[(0,7,.5)],[]),
        (4,[],[(0,8,.01)]),
    ]
    stream=[dict(t=t,arms={a:dict(roots=roots,extra=extra if a=='ACTIVE' else []) for a in ARMS})
            for t,roots,extra in atoms]
    out=decode(obs,base,base.astype(float),stream,2)
    assert out['ACTIVE'][0].tolist()==[1,1,0,1,0,1,0,0,0]
    assert out['ORIGINAL'][0].tolist()==base[0].tolist()
    short=decode(obs[:6],base[:,:6],base[:,:6].astype(float),stream[:2],2)
    for a in METHODS:
        np.testing.assert_array_equal(short[a],out[a][:,:6])
    for cols in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(out['ACTIVE_FIXED'][:,cols].sum(axis=1),
                                      out['ORIGINAL'][:,cols].sum(axis=1))
    print('PASS candidate eligibility, prefix invariance and fixed counts',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    current=earlier.OUT/'confirm'/'tracking'/'before_GT.json'
    assets=native.OUT/'plan.json'
    source=review.OUT/'plan.json'
    z,b,p=map(read,(current,assets,source))
    assert not any(x['GT_open_attempts'] for x in (z,b,p))
    roster={verify(x)['key']:list(x) for x in z['units'].items()}
    assert len(roster)==148 and set(roster)==set(b['units'])==set(p['units'])
    work={}
    for k,r in roster.items():
        t=verify(b['units'][k])
        assert t['key']==k and not t['GT_open_attempts']
        f=OUT/'plan'/k/'seal.json'
        write(f,dict(key=k,baseline=r,original=t['book'],parent=p['units'][k],
                     queries=t['queries'],GT_open_attempts=0))
        work[k]=pin(f)
    assert sum(verify(x)['queries'] for x in work.values())==3506 and not guard
    write(OUT/'plan.json',dict(units=work,scope=[k for k in work if k[:2] not in ('C2','C5')],
          protocol=pin(PROTO),sources=list(map(pin,(current,assets,source))),GT_open_attempts=0))
    print('REGISTERED ALL 148 UNITS',flush=True)


def parent_context(item,md):
    key=item['key']
    d,v=key.split('/')
    ancestor=verify(item['baseline'])
    primary=ancestor['tasks']['FOCUS_VCD']
    anchor=run.official.fair.source_mask(primary,ancestor['pins']['FOCUS_VCD'],md)
    return primary,ancestor['pins']['FOCUS_VCD'],anchor


def acquire(stamp,teacher,guard):
    p=verify(stamp)
    key=p['key']
    d,v=key.split('/')
    _,target=gaze.PAIRS[d]
    output=OUT/'answers'/key/'seal.json'
    if output.exists():
        z=read(output)
        assert not z['GT_open_attempts'] and z['plan']==list(stamp)
        verify(z['data'])
        return pin(output)
    md=gaze.subset_metadata(target,v)
    _,_,anchor=parent_context(p,md)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    boxes=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    raw=review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    texts=[r['query_text'] for r in md['episodes']]
    attrs=parse_v4_query_semantics(texts)
    risky=np.asarray([dynamic(t,a) for t,a in zip(texts,attrs,strict=True)])
    qids={e['expression_id']:q for q,e in enumerate(md['episodes'])}
    eligible_q=np.flatnonzero(~risky)
    book=verify(p['original'])
    requests=review.atoms.event_frames(book)
    timeline=[]
    ext='.png' if target=='Dance' else '.jpg'
    spec=dict(target=target,video_id=v,image_root=video['image_root'],extension=ext,observations=timeline,
              image_offset=0,delta=2 if target=='Dance' else 3)
    fps=review.archive.FPS[target]
    backend=teacher.backend
    rows=[]
    counts=Counter()
    last_seen={}
    ages={}
    observed={}
    recent={a:set() for a in EXTRAS}
    credit=0
    previous={}
    start=perf_counter()
    for t,cols in gaze.by_frame(obs).items():
        if t>max(requests):
            break
        locations={int(obs[j,1]):int(j) for j in cols}
        alive={k for k in locations if last_seen.get(k)==t-1}
        ages={k:ages[k]+1 if k in alive else 1 for k in locations}
        for a in EXTRAS:
            recent[a].intersection_update(alive)
        last_seen=dict.fromkeys(locations,t)
        observed={k:v for k,v in observed.items() if k in alive}
        timeline.extend(dict(frame_id=int(t),track_id=k,bbox_xywh=boxes[j].tolist())
                        for k,j in locations.items())
        if t not in requests:
            previous=locations
            continue
        begin=perf_counter()
        teacher.set_videos([spec])
        batch=requests[t]
        groups=review.atoms.groups(batch,teacher)
        counts['render']+=perf_counter()-begin
        normal=[]
        small=[]
        err_order=[]
        began=perf_counter()
        for g in groups:
            root=native.branch_data(backend,g['images'],g['root'])
            temporary=list(g['images'])
            safe=(temporary[-1].size==(320,320) and all(not risky[qids[batch[j]['query_id']]] for j in g['ids']))
            if safe:
                temporary[-1]=temporary[-1].resize((256,256),Image.Resampling.LANCZOS)
                compact=native.branch_data(backend,temporary,g['root'])
                assert root[3]-compact[3]==36
                counts['reduced_groups']+=1
            else:
                compact=root
            normal.append(root)
            small.append(compact)
            err_order.extend(g['ids'])
        torch.cuda.synchronize()
        counts['packed_prepare']+=perf_counter()-began
        f=sum(x[3] for x in normal)
        s=sum(x[3] for x in small)
        credit+=f-s
        counts['saved_tokens']+=f-s
        counts['original_roots']+=len(batch)
        roots={int(r['track_id']):boxes[locations[int(r['track_id'])]] for r in batch}
        old_set=set(roots)
        for a in EXTRAS:
            recent[a].update(old_set)
        old_side={k:(boxes[j],previous.get(k,j) if k in alive else j) for k,j in locations.items()}
        pool=sorted(set(locations)-recent['ACTIVE']-recent['RANDOM'])
        extras=(select(key,t,pool,old_side,roots,observed,ages,anchor,raw,eligible_q,fps)
                if credit>=64 else {})
        groups_by_arm={'ORIGINAL':normal,'LOW':small,'ACTIVE':small,'RANDOM':small}
        if extras:
            t0=perf_counter()
            image=teacher.views.frame((target,v),t)[0]
            for a,row in extras.items():
                k=row['track']
                x,y,w,h=boxes[locations[k]]
                patch=backend.upstream['crop_with_margin'](image,(x,y,w,h),.20,None,8)
                patch=patch.resize((256,256),Image.Resampling.LANCZOS)
                center=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}'
                prompts=[teacher.prompts['official_single'].format(coord=center,sentence=texts[q])
                         for q in row['queries']]
                fovea=native.branch_data(backend,[patch],prompts)
                assert fovea[3]==64
                groups_by_arm[a]=[*small,fovea]
                recent[a].add(k)
                counts[a+'_new_first_second']+=ages[k]<=fps
                row['image_sha']=native.images_sha([patch])
            torch.cuda.synchronize()
            counts['reinvest_prepare']+=perf_counter()-t0
            counts['new_sites']+=1
            counts['new_questions']+=len(extras['ACTIVE']['queries'])
            credit-=64
        frame={}
        high=[float(batch[j]['probability']) for j in err_order]
        for a in (ARMS if len(rows)%2 else ARMS[::-1]):
            batch_groups=groups_by_arm[a]
            begin=perf_counter()
            p1,c=native.forward(backend,batch_groups)
            torch.cuda.synchronize()
            counts[a+'_seconds']+=perf_counter()-begin
            assert c['visual']==(f if a=='ORIGINAL' else s+64*int(a in extras))
            n=len(err_order)
            answers={(qids[batch[j]['query_id']],int(batch[j]['track_id'])):float(p0)
                          for j,p0 in zip(err_order,p1[:n],strict=True)}
            assert len(answers)==len(batch)
            # A prefix output owns no labels from another image or prompt.
            new=extras.get(a)
            more=[] if new is None else [(q,new['track'],b) for q,b in zip(new['queries'],p1[n:],strict=True)]
            frame[a]=dict(roots=[(q,k,b) for (q,k),b in answers.items()],extra=more,
                          image_sha=new['image_sha'] if new is not None else None)
            counts.update({a+'_visual':c['visual'],a+'_language':c['language'],a+'_forwards':1})
            frame[a]['flat']=p1[:n]
        parity=np.abs(np.asarray(frame['ORIGINAL']['flat'])-high).tolist()
        mismatch=max(float(np.max(np.abs(np.asarray(frame[a]['flat'])-frame['LOW']['flat'])))
                     for a in EXTRAS)
        for arm in frame.values():
            del arm['flat']
        rows.append(dict(t=int(t),arms=frame,original_p_error=parity,low_agreement=mismatch,credit=credit))
        counts['frames']+=1
        observed.update({k:normalize(x) for k,x in roots.items()})
        previous=locations
        backend.check_versions()
        assert credit>=0
        for a in EXTRAS:
            assert counts[a+'_visual']<=counts['ORIGINAL_visual']
    assert not guard and counts['original_roots']==len(book)
    assert counts['saved_tokens']-64*counts['new_sites']==credit
    dest=output.with_name('answers.json')
    write(dest,rows)
    write(output,dict(key=key,plan=stamp,data=pin(dest),counts=counts,unspent=credit,
                      peak=torch.cuda.max_memory_allocated(),seconds=perf_counter()-start,GT_open_attempts=0))
    return pin(output)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    plan=read(OUT/'plan.json')
    allocation=read(OUT/'admission.json')
    assert allocation['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
             OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    units={}
    for key in allocation['jobs'][gpu]:
        units[key]=acquire(plan['units'][key],teacher,guard)
        print(gpu,key,'sealed',flush=True)
    audit=teacher.close()
    assert not guard and not audit['cache_hits'] and audit['backend_unmodified']
    assert audit['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=units,frozen=audit,GT_open_attempts=0))


def collect(seconds):
    allocation=read(OUT/'admission.json')
    reports=[pin(OUT/f'worker_{gpu}.json') for gpu in allocation['jobs']]
    units={k:v for r in reports for k,v in verify(r)['units'].items()}
    assert set(units)==set(read(OUT/'plan.json')['scope'])
    by_direction=defaultdict(Counter)
    totals=Counter()
    parity=[]
    isolated=[]
    peaks=[]
    gpu_seconds=0.
    for key,entry in units.items():
        v=verify(entry)
        assert not v['GT_open_attempts']
        totals.update(v['counts'])
        by_direction[key[:2]].update(v['counts'])
        peaks.append(v['peak'])
        gpu_seconds+=v['seconds']
        for frame in verify(v['data']):
            parity.extend(frame['original_p_error'])
            isolated.append(frame['low_agreement'])
    assert totals['ACTIVE_visual']==totals['RANDOM_visual']
    assert len({totals[a+'_forwards'] for a in ARMS})==1
    p99=float(np.quantile(parity,.99))
    side=float(np.max(isolated))
    passed=p99<=.075 and side<=.075
    write(OUT/'evidence.json',dict(units=units,workers=reports,counts=totals,by_direction=by_direction,
          gate=passed,original_p99=p99,root_isolation_max=side,peak_bytes=max(peaks),
          seconds=seconds,unit_seconds=gpu_seconds,plan=pin(OUT/'plan.json'),GT_open_attempts=0))
    print('SEALED 140 PAIRED VIDEOS',passed,p99,side,totals,flush=True)


def launch():
    start=perf_counter()
    f=OUT/'plan.json'
    plan=read(f)
    assert plan['protocol']==list(pin(PROTO)) and not plan['GT_open_attempts']
    devices=native.native.cold.snapshot()
    gpus=[i for i,r in sorted(devices.items(),key=lambda a:(len(a[1]['jobs']),-int(a[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert gpus
    fees={k:len(verify(verify(plan['units'][k])['original'])) for k in plan['scope']}
    jobs={g:[] for g in gpus}
    work=Counter()
    for k in sorted(fees,key=lambda k:-fees[k]):
        g=min(gpus,key=work.__getitem__)
        jobs[g].append(k)
        work[g]+=fees[k]
    write(OUT/'admission.json',dict(plan=sha(f),jobs=jobs,resources=devices,roots=work))
    print('ADMITTED A800',dict(work),flush=True)

    def call(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',gpu],check=True,
                           stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(call,gpus))
    collect(perf_counter()-start)


def decode(obs,base,raw,frames,fps):
    events={r['t']:r['arms'] for r in frames}
    held={a:defaultdict(dict) for a in ARMS}
    result={a:base.copy() for a in METHODS}
    previous={}
    for t,cols in gaze.by_frame(obs).items():
        ids={int(obs[j,1]):i for i,j in enumerate(cols)}
        alive=set(ids)&set(previous) if previous and t==previous['t']+1 else set()
        current=events.get(int(t),{})
        changes={}
        for a,state in held.items():
            for k in list(state):
                if k not in alive:
                    del state[k]
            answers=current.get(a,{})
            for q,k,p in (*answers.get('extra',()),*answers.get('roots',())):
                state[k][q]=int(t),review.label(p)
            rank=np.zeros((len(base),len(cols)),np.int8)
            for k,values in state.items():
                for q,(at,y) in list(values.items()):
                    if t-at>=10*fps:
                        del values[q]
                    else:
                        rank[q,ids[k]]=y
            q,j=np.nonzero(rank)
            result[a][q,np.asarray(cols)[j]]=rank[q,j]>0
            changes[a]=rank
        if any(np.any(z) for z in changes.values()) or current:
            cc=np.asarray(cols)
            original=result['ORIGINAL'][:,cc]
            lock=np.zeros(original.shape,bool)
            for q,k,_ in current.get('ORIGINAL',{}).get('roots',()):
                lock[q,ids[k]]=True
            for a in EXTRAS:
                for q in np.flatnonzero((changes[a]!=changes['ORIGINAL']).any(axis=1)):
                    result[a+'_FIXED'][q,cc]=review.atoms.transfer_count(
                        original[q],lock[q],changes[a][q],original[q],raw[q,cc],obs[cc,1])
                same=~(changes[a]!=changes['ORIGINAL']).any(axis=1)
                result[a+'_FIXED'][np.flatnonzero(same)[:,None],cc]=original[same]
        previous={**ids,'t':t}
    return result


def seal_unit(job):
    entry,evidence=job
    guard=gaze.generation_guard()
    p=verify(entry)
    key=p['key']
    d,v=key.split('/')
    source,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    reference,reference_sha,base=parent_context(p,md)
    folder=OUT/'tracking'/'masks'/key
    tasks={'BASE':reference}
    audit=dict(evidence=evidence,prefix=True,counts={},costs={},queries=p['queries'])
    if evidence is None:
        tasks.update(dict.fromkeys(METHODS,reference))
    else:
        z=verify(evidence)
        assert z['plan']==list(entry) and not z['GT_open_attempts']
        obs=np.asarray(md['videos'][v]['observations'])
        raw=review.atoms.margin_cube(target,source,md,v)
        cut=int((int(obs[0,0])+int(obs[-1,0]))//2)
        prefix=obs[:,0]<=cut
        frames=verify(z['data'])
        fps=review.archive.FPS[target]
        masks=decode(obs,base,raw,frames,fps)
        short=decode(obs[prefix],base[:,prefix],raw[:,prefix],[r for r in frames if r['t']<=cut],fps)
        card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=reference_sha)
        for arm,x in masks.items():
            np.testing.assert_array_equal(x[:,prefix],short[arm])
            assert x.shape==base.shape
            original=masks['ORIGINAL']
            if arm.endswith('_FIXED'):
                for ix in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(x[:,ix].sum(axis=1),original[:,ix].sum(axis=1))
            tasks[arm]=(run.official.compact.save_mask(folder/arm,md,x.ravel(),card,arm,reference)
                        if not np.array_equal(x,base) else reference)
        audit['costs']=z['counts']
    assert not guard
    return run.official.seal(folder,dict(key=key,tasks=tasks,audit=audit))


def generate():
    start=perf_counter()
    guard=gaze.generation_guard()
    contract()
    evidence=OUT/'evidence.json'
    plan=OUT/'plan.json'
    a,b=map(read,(evidence,plan))
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    assert len(a['units'])==140 and len(b['units'])==148
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(seal_unit,[(s,a['units'].get(k)) for k,s in b['units'].items()]))
    assert len(units)==148 and not guard
    path=OUT/'tracking'/'before_GT.json'
    write(path,dict(units=units,sources=dict(map(pin,(evidence,plan,PROTO))),GT_open_attempts=0,
                    totals=dict(videos=148,queries=3506),seconds=perf_counter()-start))
    print('SEALED COMPLETE TRACKING OUTPUT',pin(path),flush=True)


def purchase_accuracy(entry):
    from scripts.a800_face_proxy_risk import truth

    z=verify(entry)
    d,v=z['key'].split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=md['videos'][v]['observations']
    col={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    labels=truth(md,target,v)
    result=defaultdict(Counter)
    for rec in verify(z['data']):
        for a,data in rec['arms'].items():
            for subset,answers in (('root',data['roots']),('new',data['extra'])):
                for q,k,p in answers:
                    y=bool(labels[q,col[rec['t'],k]])
                    result[a+'_'+subset].update(n=1,brier=(p-y)**2,positive=y,
                         yes_true=int(p>=.9 and y),yes_false=int(p>=.9 and not y),
                         no_true=int(p<=.1 and not y),no_false=int(p<=.1 and y))
    return d,result


def evaluate():
    tick=perf_counter()
    folder=OUT/'tracking'
    evidence=read(OUT/'evidence.json')
    r=run.official.evaluate(folder,methods=METHODS,expected_units=148,
                            comparisons=[('LOW','ORIGINAL'),('ACTIVE','ORIGINAL'),('ACTIVE','LOW'),
                            ('RANDOM','LOW'),('ACTIVE','RANDOM'),('ACTIVE','BASE'),('ACTIVE_FIXED','RANDOM_FIXED'),
                            ('ACTIVE_FIXED','ORIGINAL'),('RANDOM_FIXED','ORIGINAL')],
                            aggregate_existing=(folder/'official_receipts.json').exists())
    a=r['metrics']['native']
    macro={m:float(np.mean([row[m]['HOTA'] for row in a.values()])) for m in ('BASE',*METHODS)}
    physical={d:a[d]['ACTIVE']['HOTA']-a[d]['ORIGINAL']['HOTA'] for d in ('C1','C3','C4','C6')}
    selectable=evidence['gate'] and macro['ACTIVE']-macro['RANDOM']>=.25 and min(physical.values())>=0
    stats=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(16) as pool:
        for d,rows in pool.map(purchase_accuracy,evidence['units'].values()):
            for name,counter in rows.items():
                stats[d][name].update(counter)
    write(OUT/'RESULT.json',dict(official=r,macro=macro,four_directions=physical,selection_gate=selectable,
          purchase=stats,evidence=pin(OUT/'evidence.json'),predictions=pin(folder/'before_GT.json'),
          seconds=perf_counter()-tick))
    print('OFFICIAL TRACKING',macro,physical,'selection gate',selectable,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('prepare','launch','worker','generate','evaluate','contract'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
