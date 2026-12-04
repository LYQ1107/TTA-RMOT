"""Complete the observed three-view, two-template factorial without training."""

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
import torch

import a800_face_causal_fovea_panel as panel
import a800_face_original_purchase as crop

OUT=Path('/dev/shm/face_pixel_word_factorial_20261204')
ACQUIRE=('CROP_PANEL','STATIC_ORIG','TIME_ORIG')
RESIDENT=('BASE','STATIC_PANEL','TIME_PANEL')
METHODS=(*ACQUIRE,*RESIDENT[1:],'TIME_ORIG_FIXED')
SCORING=(*RESIDENT,*ACQUIRE)
read,write,verify,pin,sha=crop.read,crop.write,crop.verify,crop.pin,crop.sha
native,gaze,official=crop.native,crop.gaze,crop.official


def plan():
    guard=gaze.generation_guard()
    real=panel.OUT/'evidence.json'
    manifested=read(real)
    assert not manifested['GT_open_attempts'] and manifested['parity_passed']
    found={}
    for k,e in manifested['units'].items():
        current=verify(e)
        a=verify(current['plan'])
        assert k==a['key'] and len(a['rows'])==a['cost']['sites']
        found[k]=dict(panel=e,original=a['source'],locations=a['cost']['sites'],count=a['cost']['questions'])
    assert len(found)==8 and sum(z['locations'] for z in found.values())==1466
    assert sum(z['count'] for z in found.values())==5856 and not guard
    write(OUT/'plan.json',dict(units=found,sources=dict(map(pin,(real,OUT/'PROTOCOL.md'))),GT_open_attempts=0))
    print('REGISTERED FULL WORDING/VISUAL FACTORIAL',flush=True)


def acquire(k,item,teacher,guard):
    target_file=OUT/'evidence'/k/'seal.json'
    if target_file.exists():
        old=read(target_file)
        assert old['input']==item and not old['GT_open_attempts']
        verify(old['data'])
        return pin(target_file)
    panel_card=verify(item['panel'])
    old=verify(item['original'])
    plan=verify(old['plan'])
    target,md,obs,_,text,_,_=crop.prior.inputs(plan['card'])
    assert target=='KITTI-V2'
    v=k.split('/')[1]
    video=md['videos'][v]
    xy=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    old_crops={r['t']:r for r in verify(old['data'])}
    backend=teacher.backend
    start=perf_counter()
    cost=Counter()
    rows=[]
    for z in verify(panel_card['data']):
        tick=perf_counter()
        t,t0,j,j0,track=(z[s] for s in ('frame','past','current_index','past_index','track'))
        assert tuple(obs[j])==(t,track) and tuple(obs[j0])==(t0,track) and 3<=t-t0<=6
        current=old_crops[t]
        assert current['queries']==z['queries'] and current['k']==track
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as im:
            present=im.convert('RGB')
        with Image.open(Path(video['image_root'])/f'{t0:06d}.png') as im:
            earlier=im.convert('RGB')
        pix=backend.upstream['crop_with_margin'](present,xy[j],.20,None,8)
        composition=panel.panel(present,earlier,xy[j],xy[j0],pix)
        natural=pix.resize((320,320))
        image_sha={k:native.images_sha([im]) for k,im in composition.items()}
        image_sha['CROP']=native.images_sha([natural])
        assert image_sha['CROP']==current['crop_sha'] and all(image_sha[x]==z['visual'][x] for x in ('TIME','STATIC'))
        x,y,w,h=xy[j]
        center=f'{(x+w/2)/present.width:.3f} {(y+h/2)/present.height:.3f}'
        std=[teacher.prompts['official_single'].format(coord=center,sentence=text[q]) for q in z['queries']]
        panel_words=[panel.PROMPT.format(sentence=text[q]) for q in z['queries']]
        inputs={'CROP_PANEL':(natural,panel_words),'STATIC_ORIG':(composition['STATIC'],std),'TIME_ORIG':(composition['TIME'],std)}
        cost['shared_render']+=perf_counter()-tick
        vals=dict(BASE=current['prob'],STATIC_PANEL=z['scores']['STATIC'],TIME_PANEL=z['scores']['TIME'])
        check={}
        for a in (ACQUIRE if len(rows)%2 else ACQUIRE[::-1]):
            peek=perf_counter()
            im,sentences=inputs[a]
            data=native.branch_data(backend,[im],sentences)
            torch.cuda.synchronize()
            cost[a+'_prepare']+=perf_counter()-peek
            peek=perf_counter()
            values,fee=native.forward(backend,[data])
            torch.cuda.synchronize()
            cost[a+'_forward_sec']+=perf_counter()-peek
            assert len(values)==len(z['queries']) and fee['visual']==100
            cost.update({a+'_visual':fee['visual'],a+'_text':fee['language'],
                         a+'_forwards':1,a+'_questions':len(values)})
            vals[a]=values
            if len(rows)<4:
                peek=perf_counter()
                plain=backend.forward([[im] for _ in sentences],sentences)
                torch.cuda.synchronize()
                cost[a+'_parity_sec']+=perf_counter()-peek
                check[a]=[abs(float(p['yes_probability'])-num) for p,num in zip(plain,values,strict=True)]
        assert set(vals)==set(SCORING)
        rows.append(dict(t=t,k=track,q=z['queries'],image_sha=image_sha,values=vals,parity=check))
        backend.check_versions()
    assert not guard and len(rows)==item['locations']
    for a in ACQUIRE:
        assert cost[a+'_questions']==item['count'] and cost[a+'_visual']==100*item['locations']
    f=target_file.with_name('answers.json')
    write(f,rows)
    write(target_file,dict(key=k,input=item,data=pin(f),cost=cost,
        wall=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(target_file)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    p=OUT/'plan.json'
    plan_card=read(p)
    jobs=read(OUT/'admission.json')
    assert jobs['plan']==sha(p)
    runner=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
            OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    native.packed.FP32_HEAD=True
    ans={}
    for k in jobs['jobs'][gpu]:
        ans[k]=acquire(k,plan_card['units'][k],runner,guard)
        print('SEALED FACTORIAL',k,flush=True)
    teacher=runner.close()
    assert not guard and not teacher['cache_hits'] and teacher['backend_unmodified']
    assert teacher['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    write(OUT/f'worker_{gpu}.json',dict(units=ans,teacher=teacher,GT_open_attempts=0))


def launch():
    t0=perf_counter()
    p=OUT/'plan.json'
    c=read(p)
    assert not c['GT_open_attempts'] and all(sha(Path(f))==h for f,h in c['sources'].items())
    dev=native.native.cold.snapshot()
    available=[g for g,r in sorted(dev.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
               if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert available
    jobs={g:[] for g in available}
    count=Counter()
    for k,r in sorted(c['units'].items(),key=lambda z:-z[1]['locations']):
        g=min(available,key=count.__getitem__)
        jobs[g].append(k)
        count[g]+=max(1,r['locations'])
    write(OUT/'admission.json',dict(plan=sha(p),jobs=jobs,resources=dev))
    print('A800 FOR THREE NEW CONDITIONS',dict(count),flush=True)

    def call(g):
        with (OUT/f'gpu_{g}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],check=True,stdout=log,stderr=subprocess.STDOUT,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
    with ThreadPoolExecutor(len(available)) as pool:
        list(pool.map(call,available))
    marks=[pin(OUT/f'worker_{g}.json') for g in available]
    units={k:r for m in marks for k,r in verify(m)['units'].items()}
    assert set(units)==set(c['units'])
    costs=Counter()
    errors=defaultdict(list)
    for ref in units.values():
        run=verify(ref)
        costs.update(run['cost'])
        for row in verify(run['data']):
            for a,b in row['parity'].items():
                errors[a].extend(b)
    p99={a:float(np.quantile(errors[a],.99)) for a in ACQUIRE}
    for a in ACQUIRE:
        assert costs[a+'_visual']==146600 and costs[a+'_questions']==5856 and costs[a+'_forwards']==1466
    pass_check=max(p99.values())<=.075
    write(OUT/'evidence.json',dict(units=units,workers=marks,p99=p99,verified=pass_check,
          costs=costs,wall=perf_counter()-t0,GT_open_attempts=0))
    print('SEALED TEXT X PIXELS',p99,costs,flush=True)


def seal(job):
    baseline,panel_ref,measured=job
    guard=gaze.generation_guard()
    prior=verify(baseline)
    grid=verify(panel_ref)
    key=prior['key']
    d,v=key.split('/')
    assert key==grid['key']
    old=prior['tasks']['CROP_10']
    fixed=prior['tasks']['FIXED_COUNT']
    folder=OUT/'tracking'/'masks'/key
    tasks=dict(BASE=old,ORIGINAL_FIXED=fixed,
               STATIC_PANEL=grid['tasks']['STATIC'],TIME_PANEL=grid['tasks']['TIME'])
    if measured is None:
        tasks.update(dict.fromkeys(ACQUIRE,old))
        tasks['TIME_ORIG_FIXED']=fixed
    else:
        e=verify(measured)
        card=verify(e['input']['original'])
        funding=verify(card['plan'])
        target,md,obs,base,text,_,z=crop.prior.inputs(funding['card'])
        _,_,_,root=crop.prior.addresses(funding['card'],target,md,text,z)
        raw=crop.prior.recent.review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
        fps=crop.prior.recent.review.archive.FPS[target]
        original={r['t']:r for r in verify(card['data'])}
        grid_votes={r['t']:r for r in verify(e['data'])}
        mid=(int(obs[0,0])+int(obs[-1,0]))//2
        cutoff=obs[:,0]<=mid
        current=official.fair.source_mask(old,prior['pins']['CROP_10'],md)
        doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=prior['pins']['CROP_10'])
        for method in SCORING:
            new={**original,**{t:dict(original[t],prob=r['values'][method]) for t,r in grid_votes.items()}}
            y=crop.replay(obs,base,raw,new,root,fps)
            cut=crop.replay(obs[cutoff],base[:,cutoff],raw[:,cutoff],new,root,fps)
            np.testing.assert_array_equal(y['CROP_10'][:,cutoff],cut['CROP_10'])
            mask=y['CROP_10']
            if method in RESIDENT:
                source=prior if method=='BASE' else grid
                anchor={'BASE':'CROP_10','STATIC_PANEL':'STATIC','TIME_PANEL':'TIME'}[method]
                check=official.fair.source_mask(source['tasks'][anchor],source['pins'][anchor],md)
                np.testing.assert_array_equal(mask,check)
            else:
                tasks[method]=(old if np.array_equal(mask,current) else official.compact.save_mask(
                                folder/method,md,mask.ravel(),doc,method,old))
            if method=='TIME_ORIG':
                z=y['FIXED_COUNT']
                np.testing.assert_array_equal(z[:,cutoff],cut['FIXED_COUNT'])
                for cols in gaze.by_frame(obs).values():
                    np.testing.assert_array_equal(z[:,cols].sum(axis=1),base[:,cols].sum(axis=1))
                tasks['TIME_ORIG_FIXED']=official.compact.save_mask(folder/'TIME_ORIG_FIXED',md,z.ravel(),
                                      doc,'TIME_ORIG_FIXED',fixed)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,
                  audit=dict(prefix=True,counts={},costs={},source=baseline,panel=panel_ref,evidence=measured)))


def generate():
    t=perf_counter()
    a=crop.OUT/'tracking'/'before_GT.json'
    b=panel.OUT/'tracking'/'before_GT.json'
    c=OUT/'evidence.json'
    actual,paired,y=map(read,(a,b,c))
    assert not any(s['GT_open_attempts'] for s in (actual,paired,y))
    grid={verify(u)['key']:u for u in paired['units'].items()}
    jobs=[]
    for u in actual['units'].items():
        k=verify(u)['key']
        jobs.append((u,grid[k],y['units'].get(k)))
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(seal,jobs))
    assert len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,GT_open_attempts=0,seconds=perf_counter()-t,
           totals=dict(videos=148,queries=3506),sources=dict(map(pin,(a,b,c,OUT/'PROTOCOL.md',OUT/'plan.json')))))
    print('SEALED FULL FACTORIAL TRACKING OUTPUTS',len(units),flush=True)


def audit(stamp):
    from scripts.a800_face_proxy_risk import truth

    z=verify(stamp)
    d,v=z['key'].split('/')
    card=verify(z['input']['original'])
    plan=verify(card['plan'])
    target,md,obs,_,text,_,_=crop.prior.inputs(plan['card'])
    y=truth(md,target,v)
    typ=[bool(u['mot']) for u in crop.prior.parse_v4_query_semantics(text)]
    table={(int(t),int(k)):j for j,(t,k) in enumerate(obs)}
    values=[]
    for r in verify(z['data']):
        j=table[r['t'],r['k']]
        for i,q in enumerate(r['q']):
            values.append([typ[q],bool(y[q,j]),*[r['values'][a][i] for a in SCORING]])
    return d,values


def effects(m):
    # Additive interaction is calculated on a single named response.
    return dict(
        prompt_at_crop=m['CROP_PANEL']-m['BASE'],
        layout_at_original_prompt=m['STATIC_ORIG']-m['BASE'],
        prompt_at_static=m['STATIC_PANEL']-m['STATIC_ORIG'],
        actual_history_at_original_prompt=m['TIME_ORIG']-m['STATIC_ORIG'],
        actual_history_at_panel_prompt=m['TIME_PANEL']-m['STATIC_PANEL'],
        layout_prompt_interaction=m['STATIC_PANEL']-m['STATIC_ORIG']-m['CROP_PANEL']+m['BASE'],
    )


def evaluate():
    tick=perf_counter()
    dst=OUT/'tracking'
    r=official.evaluate(dst,methods=METHODS,expected_units=148,comparisons=[
      ('CROP_PANEL','BASE'),('STATIC_ORIG','BASE'),('TIME_ORIG','STATIC_ORIG'),
      ('TIME_PANEL','STATIC_PANEL'),('TIME_ORIG_FIXED','ORIGINAL_FIXED')],
      aggregate_existing=(dst/'official_receipts.json').exists())
    view=r['metrics']['native']
    avg={a:float(np.mean([m[a]['HOTA'] for m in view.values()])) for a in (*SCORING,'ORIGINAL_FIXED','TIME_ORIG_FIXED')}
    assert abs(avg['BASE']-48.09818987694035)<1e-10
    assert abs(avg['STATIC_PANEL']-48.08310887635195)<1e-10 and abs(avg['TIME_PANEL']-48.077552440647814)<1e-10
    source=read(OUT/'evidence.json')
    value=defaultdict(list)
    with ProcessPoolExecutor(8) as pool:
        for d,rows in pool.map(audit,source['units'].values()):
            value[d].extend(rows)
    detail={}
    explanation={}
    for d,rows in value.items():
        w=np.asarray(rows)
        detail[d]={}
        explanation[d]={}
        for subset,want in (('motion',True),('other',False)):
            m=w[w[:,0]==want]
            y=m[:,1].astype(int)
            bucket=detail[d][subset]={}
            for i,a in enumerate(SCORING,start=2):
                p=m[:,i]
                auc,ap=crop.ranking_metrics(y,p)
                bucket[a]=dict(n=len(y),positive=int(y.sum()),auroc=auc,ap=ap,brier=float(np.mean((p-y)**2)),
                    tp=int(np.count_nonzero((p>=.90)&(y==1))),fp=int(np.count_nonzero((p>=.90)&(y==0))),
                    tn=int(np.count_nonzero((p<=.10)&(y==0))),fn=int(np.count_nonzero((p<=.10)&(y==1))))
            explanation[d][subset]={k:effects({a:v[k] for a,v in bucket.items()}) for k in ('fp','tp','brier','auroc')}
    delta={d:effects({a:r[a]['HOTA'] for a in SCORING}) for d,r in view.items()}
    write(OUT/'RESULT.json',dict(scores=r,means=avg,effects_by_direction=delta,overall_effects=effects(avg),
         ask=detail,paired_effects=explanation,evidence=pin(OUT/'evidence.json'),eval_seconds=perf_counter()-tick))
    print('FULL INTERACTION',avg,effects(avg),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('phase',choices=('plan','launch','worker','generate','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.phase=='worker':
        worker(args.gpu)
    else:
        globals()[args.phase]()
