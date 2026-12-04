"""Same-price diagnostic for actual causal context beside the current fovea."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import argparse
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_causal_fovea_panel_20261204')
PROTOCOL=OUT/'PROTOCOL.md'
ARMS=('TIME','STATIC')
METHODS=(*ARMS,'TIME_FIXED')
gaze,official,native=crop.gaze,crop.official,crop.native
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
PROMPT=("The large top image shows the current tracked object. In the bottom row the "
        "left inset is the earlier scene and the right inset is the current scene. "
        "The red box marks the same target in both. Consider the target's motion "
        "relative to the nearby scene, allowing for camera motion. Does the target "
        "in the current image satisfy this description: {sentence} Answer Yes or No.")


def nominate(obs,book,motion):
    bank={}
    schedule=[]
    for t,cols in gaze.by_frame(obs).items():
        visible={int(obs[j,1]):int(j) for j in cols}
        now={}
        for k,j in visible.items():
            kept=bank.get(k,[])
            if kept and t==int(obs[kept[-1],0])+1:
                now[k]=[*kept[-6:],j]
            else:
                now[k]=[j]
        rec=book.get(t)
        if rec is not None and len(now[rec['k']])>=4 and any(motion[q] for q in rec['queries']):
            p=now[rec['k']][0]
            j=visible[rec['k']]
            assert 3<=t-obs[p,0]<=6 and obs[p,1]==obs[j,1]
            schedule.append(dict(frame=t,past=int(obs[p,0]),past_index=int(p),current_index=j,
                                 track=rec['k'],queries=rec['queries']))
        bank=now
    return schedule


def letterbox(image,size):
    im=ImageOps.contain(image,size,Image.Resampling.LANCZOS)
    out=Image.new('RGB',size,(24,24,24))
    out.paste(im,((size[0]-im.width)//2,(size[1]-im.height)//2))
    return out


def panel(current,past,current_box,past_box,clean):
    def bounds(x):
        x0,y0,w,h=map(float,x)
        return x0,y0,x0+w,y0+h
    ax,ay,ar,ab=bounds(current_box)
    bx,by,br,bb=bounds(past_box)
    lo,top,hi,bottom=min(ax,bx),min(ay,by),max(ar,br),max(ab,bb)
    size=max(1.,hi-lo,bottom-top)*1.65
    cx,cy=(lo+hi)/2,(top+bottom)/2
    x0,y0=round(cx-size/2),round(cy-size/2)
    n=max(1,round(size))
    window=x0,y0,x0+n,y0+n

    def context(im,box):
        pixels=im.crop(window).resize((120,120),Image.Resampling.LANCZOS)
        art=ImageDraw.Draw(pixels)
        x,y,w,h=bounds(box)
        coords=[round((u-a)*120/n) for u,a in zip((x,y,w,h),(x0,y0,x0,y0),strict=True)]
        art.rectangle(coords,outline=(255,32,32),width=2)
        return pixels

    core=Image.new('RGB',(320,320),(24,24,24))
    core.paste(letterbox(clean,(320,196)),(0,0))
    now=context(current,current_box)
    then=context(past,past_box)
    core.paste(now,(180,200))
    still=core.copy()
    core.paste(then,(20,200))
    still.paste(now,(20,200))
    return {'TIME':core,'STATIC':still}


def contract():
    x=Image.new('RGB',(220,220),(30,100,220))
    y=Image.new('RGB',(220,220),(100,170,30))
    clean=x.crop((30,40,120,150))
    r=panel(x,y,(30,40,90,110),(35,40,90,110),clean)
    assert r['TIME'].size==r['STATIC'].size==(320,320)
    a,b=np.asarray(r['TIME']),np.asarray(r['STATIC'])
    np.testing.assert_array_equal(a[:200],b[:200])
    np.testing.assert_array_equal(a[:,160:],b[:,160:])
    assert np.any(a[200:,:160]!=b[200:,:160])
    p=panel(x,x,(30,40,90,110),(30,40,90,110),clean)
    np.testing.assert_array_equal(np.asarray(p['TIME']),np.asarray(p['STATIC']))
    print('PASS temporal change restricted to the earlier inset',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    original=crop.OUT/'evidence.json'
    z=read(original)
    assert not z['GT_open_attempts'] and len(z['units'])==8
    output={}
    stats=Counter()
    for k,s in sorted(z['units'].items()):
        e=verify(s)
        plan=verify(e['plan'])
        target,md,obs,_,query,_,_=crop.prior.inputs(plan['card'])
        assert target=='KITTI-V2'
        attr=crop.prior.parse_v4_query_semantics(query)
        motion=[bool(q['mot']) for q in attr]
        records=verify(e['data'])
        book={r['t']:r for r in records}
        rows=nominate(obs,book,motion)
        mid=(obs[0,0]+obs[-1,0])//2
        assert nominate(obs[obs[:,0]<=mid],book,motion)==[r for r in rows if r['frame']<=mid]
        assert all(book[r['frame']]['queries']==r['queries'] for r in rows)
        f=OUT/'plan'/k/'seal.json'
        cost=dict(sites=len(rows),questions=sum(len(r['queries']) for r in rows),
                  motion_questions=sum(motion[q] for r in rows for q in r['queries']))
        write(f,dict(key=k,source=s,rows=rows,cost=cost,GT_open_attempts=0))
        output[k]=pin(f)
        stats.update(cost)
    assert not guard
    write(OUT/'plan.json',dict(units=output,inputs=dict(map(pin,(original,PROTOCOL))),totals=stats,GT_open_attempts=0))
    print('REGISTERED REAL CAUSAL INSETS',stats,flush=True)


def acquire(entry,teacher,guard):
    plan=verify(entry)
    key=plan['key']
    d,v=key.split('/')
    where=OUT/'evidence'/key/'seal.json'
    if where.exists():
        old=read(where)
        assert old['plan']==list(entry) and not old['GT_open_attempts']
        verify(old['data'])
        return pin(where)
    anchor=verify(plan['source'])
    p=verify(anchor['plan'])
    _,md,obs,_,txt,_,_=crop.prior.inputs(p['card'])
    video=md['videos'][v]
    boxes=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    backend=teacher.backend
    cost=Counter()
    out=[]
    watch=perf_counter()
    for r in plan['rows']:
        t,t0=r['frame'],r['past']
        j0,j=r['past_index'],r['current_index']
        k=r['track']
        assert 3<=t-t0<=6 and tuple(obs[j])==(t,k) and tuple(obs[j0])==(t0,k)
        begin=perf_counter()
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as im:
            now=im.convert('RGB')
        with Image.open(Path(video['image_root'])/f'{t0:06d}.png') as im:
            then=im.convert('RGB')
        clean=backend.upstream['crop_with_margin'](now,boxes[j],.20,None,8)
        canvases=panel(now,then,boxes[j],boxes[j0],clean)
        prompts=[PROMPT.format(sentence=txt[q]) for q in r['queries']]
        cost['render']+=perf_counter()-begin
        record=dict(r,visual={},scores={},audit={})
        for a in (ARMS if len(out)%2 else ARMS[::-1]):
            pic=canvases[a]
            s=perf_counter()
            group=native.branch_data(backend,[pic],prompts)
            torch.cuda.synchronize()
            cost[a+'_prepare']+=perf_counter()-s
            s=perf_counter()
            val,fee=native.forward(backend,[group])
            torch.cuda.synchronize()
            cost[a+'_forward_seconds']+=perf_counter()-s
            assert fee['visual']==100 and len(val)==len(r['queries'])
            cost.update({a+'_visual':fee['visual'],a+'_text':fee['language'],
                         a+'_forwards':1,a+'_questions':len(val)})
            record['visual'][a]=native.images_sha([pic])
            record['scores'][a]=val
            if len(out)<4:
                s=perf_counter()
                plain=backend.forward([[pic] for _ in prompts],prompts)
                torch.cuda.synchronize()
                cost[a+'_parity_seconds']+=perf_counter()-s
                record['audit'][a]=[float(abs(p-x['yes_probability'])) for p,x in zip(val,plain,strict=True)]
        out.append(record)
        backend.check_versions()
    assert not guard and len(out)==len(plan['rows'])
    assert all(cost['TIME_'+field]==cost['STATIC_'+field] for field in ('visual','text','forwards','questions'))
    f=where.with_name('answers.json')
    write(f,out)
    write(where,dict(key=key,plan=entry,data=pin(f),cost=cost,seconds=perf_counter()-watch,
                     peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(where)


def worker(g):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    plan=read(OUT/'plan.json')
    roster=read(OUT/'admission.json')
    assert sha(OUT/'plan.json')==roster['plan']
    backend=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                 OUT/f'worker_{g}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    labels={}
    for k in roster['jobs'][g]:
        labels[k]=acquire(plan['units'][k],backend,guard)
        print('SEALED',k,flush=True)
    confirmation=backend.close()
    assert not guard and not confirmation['cache_hits'] and confirmation['backend_unmodified']
    assert confirmation['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{g}.json',dict(units=labels,teacher=confirmation,GT_open_attempts=0))


def launch():
    t=perf_counter()
    f=OUT/'plan.json'
    p=read(f)
    assert not p['GT_open_attempts'] and len(p['units'])==8
    assert all(sha(Path(a))==b for a,b in p['inputs'].items())
    labels={k:verify(u)['cost']['sites'] for k,u in p['units'].items()}
    gpus=native.native.cold.snapshot()
    approved=[k for k,r in sorted(gpus.items(),key=lambda s:(len(s[1]['jobs']),-int(s[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert approved
    jobs={k:[] for k in approved}
    load=Counter()
    for k,w in sorted(labels.items(),key=lambda z:-z[1]):
        g=min(approved,key=load.__getitem__)
        load[g]+=max(1,w)
        jobs[g].append(k)
    write(OUT/'admission.json',dict(jobs=jobs,resources=gpus,plan=sha(f)))
    print('A800 TEMPORAL PANELS',dict(load),flush=True)

    def subprocess_worker(k):
        with (OUT/f'gpu_{k}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',k],stdout=fd,stderr=subprocess.STDOUT,
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=k))
    with ThreadPoolExecutor(len(approved)) as pool:
        list(pool.map(subprocess_worker,approved))
    worker_pins=[pin(OUT/f'worker_{g}.json') for g in approved]
    unit_pins={k:s for r in worker_pins for k,s in verify(r)['units'].items()}
    assert set(unit_pins)==set(labels)
    allcost=Counter()
    parity=defaultdict(list)
    for k,s in unit_pins.items():
        z=verify(s)
        allcost.update(z['cost'])
        for row in verify(z['data']):
            for a,v in row['audit'].items():
                parity[a].extend(v)
    p99={a:float(np.quantile(v,.99)) for a,v in parity.items()}
    assert len(p99)==2
    write(OUT/'evidence.json',dict(units=unit_pins,workers=worker_pins,cost=allcost,
         parity=p99,parity_passed=max(p99.values())<=.075,wall=perf_counter()-t,GT_open_attempts=0))
    print('SEALED SAME-TOKEN PANELS',p99,allcost,flush=True)


def readout(job):
    current,new=job
    guard=gaze.generation_guard()
    sealed=verify(current)
    key=sealed['key']
    d,v=key.split('/')
    baseline=sealed['tasks']['CROP_10']
    folder=OUT/'tracking'/'masks'/key
    tasks=dict(BASE=baseline,ORIGINAL_FIXED=sealed['tasks']['FIXED_COUNT'])
    if new is None:
        tasks.update(dict.fromkeys(ARMS,baseline))
        tasks['TIME_FIXED']=tasks['ORIGINAL_FIXED']
    else:
        actual=verify(new)
        plan=verify(actual['plan'])
        reference=verify(plan['source'])
        source=verify(reference['plan'])
        target,md,obs,base,text,_,typed=crop.prior.inputs(source['card'])
        _,_,_,roots=crop.prior.addresses(source['card'],target,md,text,typed)
        raw=crop.prior.recent.review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
        fps=crop.prior.recent.review.archive.FPS[target]
        original={r['t']:r for r in verify(reference['data'])}
        changed={r['frame']:r for r in verify(actual['data'])}
        baseline_mask=official.fair.source_mask(baseline,sealed['pins']['CROP_10'],md)
        np.testing.assert_array_equal(crop.replay(obs,base,raw,original,roots,fps)['CROP_10'],baseline_mask)
        prefix=obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
        doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=sealed['pins']['CROP_10'])
        for a in ARMS:
            pipe={**original,**{t:dict(original[t],prob=row['scores'][a]) for t,row in changed.items()}}
            pred=crop.replay(obs,base,raw,pipe,roots,fps)
            short=crop.replay(obs[prefix],base[:,prefix],raw[:,prefix],pipe,roots,fps)
            variants={a:'CROP_10'}
            if a=='TIME':
                variants['TIME_FIXED']='FIXED_COUNT'
            for name,r in variants.items():
                y=pred[r]
                np.testing.assert_array_equal(y[:,prefix],short[r])
                if name=='TIME_FIXED':
                    for c in gaze.by_frame(obs).values():
                        np.testing.assert_array_equal(y[:,c].sum(axis=1),base[:,c].sum(axis=1))
                reference_task=tasks['ORIGINAL_FIXED'] if name=='TIME_FIXED' else baseline
                tasks[name]=(official.compact.save_mask(folder/name,md,y.ravel(),doc,name,reference_task)
                              if not np.array_equal(y,baseline_mask) else baseline)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,
                      audit=dict(prefix=True,costs={},counts={},evidence=new,prior=current)))


def generate():
    t=perf_counter()
    src=crop.OUT/'tracking'/'before_GT.json'
    ev=OUT/'evidence.json'
    a,b=map(read,(src,ev))
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(readout,[(ref,b['units'].get(verify(ref)['key'])) for ref in a['units'].items()]))
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,sources=dict(map(pin,(src,ev,PROTOCOL,OUT/'plan.json'))),
           GT_open_attempts=0,seconds=perf_counter()-t,totals=dict(videos=148,queries=3506),
           parity_passed=b['parity_passed']))
    print('SEALED ALL PANELS AS COMPLETE TRACKING OUTPUT',len(units),flush=True)


def audit(entry):
    from scripts.a800_face_proxy_risk import truth

    z=verify(entry)
    d,v=z['key'].split('/')
    old=verify(z['plan'])
    baseline=verify(old['source'])
    plan=verify(baseline['plan'])
    target,md,obs,_,text,_,_=crop.prior.inputs(plan['card'])
    y=truth(md,target,v)
    kinds=crop.prior.parse_v4_query_semantics(text)
    pure={r['t']:r for r in verify(baseline['data'])}
    answers=defaultdict(lambda:defaultdict(Counter))
    tensors=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for f in verify(z['data']):
        t,k,j=f['frame'],f['track'],f['current_index']
        assert tuple(obs[j])==(t,k) and pure[t]['queries']==f['queries']
        values=dict(CROP=pure[t]['prob'],**f['scores'])
        for a,results in values.items():
            for q,p in zip(f['queries'],results,strict=True):
                gold=bool(y[q,j])
                motion='motion' if kinds[q]['mot'] else 'other'
                answers[a][motion].update(n=1,pos=gold,brier=(p-gold)**2,
                       TP=int(gold and p>=.90),FP=int(not gold and p>=.90),
                       TN=int(not gold and p<=.10),FN=int(gold and p<=.10),mid=int(.1<p<.9))
                tensors[a][motion]['p'].append(p)
                tensors[a][motion]['y'].append(int(gold))
    return d,{a:dict(b) for a,b in answers.items()},{a:{k:dict(v) for k,v in row.items()}
          for a,row in tensors.items()}


def evaluate():
    start=perf_counter()
    folder=OUT/'tracking'
    r=official.evaluate(folder,methods=METHODS,expected_units=148,
         comparisons=[('TIME','BASE'),('STATIC','BASE'),('TIME','STATIC'),('TIME_FIXED','ORIGINAL_FIXED')],
         aggregate_existing=(folder/'official_receipts.json').exists())
    e=read(OUT/'evidence.json')
    errors=defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    vectors=defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:defaultdict(list))))
    with ProcessPoolExecutor(8) as pool:
        for d,x,y in pool.map(audit,e['units'].values()):
            for a,row in x.items():
                for kind,b in row.items():
                    errors[d][a][kind].update(b)
            for a,row in y.items():
                for kind,vals in row.items():
                    for k,v in vals.items():
                        vectors[d][a][kind][k].extend(v)
    skill={}
    for d,variants in vectors.items():
        skill[d]={}
        for a,text in variants.items():
            skill[d][a]={}
            for k,tab in text.items():
                y=np.asarray(tab['y'])
                if (y==y[0]).all():
                    continue
                auc,ap=crop.ranking_metrics(y,np.asarray(tab['p']))
                skill[d][a][k]=dict(auroc=auc,auprc=ap)
    normal=r['metrics']['native']
    means={a:float(np.mean([row[a]['HOTA'] for row in normal.values()])) for a in ('BASE','ORIGINAL_FIXED',*METHODS)}
    assert abs(means['BASE']-48.09818987694035)<1e-10
    inc={d:row['TIME']['HOTA']-row['BASE']['HOTA'] for d,row in normal.items()}
    passed=(e['parity_passed'] and means['TIME']-means['BASE']>=.20
            and min(inc.values())>=0 and means['TIME_FIXED']>means['ORIGINAL_FIXED'])
    write(OUT/'RESULT.json',dict(scores=r,means=means,delta=inc,gate=passed,evidence=pin(OUT/'evidence.json'),
         teacher_errors=errors,teacher_ranking=skill,seconds=perf_counter()-start))
    print('REAL TEMPORAL PANEL TRACKING',means,inc,passed,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('prepare','worker','launch','generate','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
