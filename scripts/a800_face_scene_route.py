"""Route a verification slot by expression and identity using the same scene evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.presence_review_budget import apply
from scripts import a800_face_paired_live as live
from scripts import a800_face_first_or_review as previous
from scripts import a800_face_visual_vocabulary as vision
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_pair_rank_graph import PAIRS, PUBLIC, by_frame, hota, load_unit, native_scores, official_part
from scripts.a800_face_physical_nomination import ROAD, TEAM, load_signal, descriptors, measure

bank = live.bank
NAME = 'face_scene_route_20261202'
OUT = previous.OUT.parent / NAME
PHYSICAL = ('SOURCE','QUERY','IDENTITY','FULL','GEOMETRY','SHAM')
MODES = (*PHYSICAL,'HALF','ONLINE')
ALL = ('PARENT',*MODES)


def scores(components, source, legal, previous_q):
    """Factorial changes in expression selection and per-expression track ranking."""
    true_a, true_b, wrong = components
    filled = np.any(legal,axis=1)
    def rank(a, mask, only=None):
        offered = mask.copy()
        if only is not None:
            offered[np.arange(len(a))!=only]=False
        result=np.where(offered,a,-np.inf)
        q,j = np.unravel_index(result.argmax(), result.shape)
        return (int(q),int(j)) if offered[q,j] else None
    control=rank(source,legal)
    assert control is not None and filled[previous_q]
    def fallback(x):
        return x if x is not None else control
    query=rank(true_a,legal)
    return dict(SOURCE=control, QUERY=fallback(rank(source,legal,query[0]) if query else None),
                IDENTITY=fallback(rank(true_a,legal,previous_q)),FULL=fallback(query),
                GEOMETRY=fallback(rank(true_b,legal)),SHAM=fallback(rank(wrong,legal)))


def combine(visual, geometric, prob, prior, age):
    """Combine a neutral-ineligible cue with the frozen source score."""
    typed_geo = np.isfinite(geometric)
    measured = np.isfinite(visual)|typed_geo
    color=np.where(np.isfinite(visual),visual,1.)
    geo=np.where(typed_geo,geometric,1.)
    fusion = np.where(measured, .5*prob+.5*np.minimum(color,geo), prob)
    only_geo = np.where(typed_geo, .5*prob+.5*geo, prob)
    wrong = np.where(np.roll(measured,1,axis=1),.5*prob+.5*np.roll(np.minimum(color,geo),1,axis=1),prob)
    return tuple((x*prior[:,None])*age[None,:] for x in (prob,fusion,only_geo,wrong))


def contract():
    source=np.array([[.9,.2],[.3,.2]])
    v=np.array([[.1,.2],[.1,.95]])
    q,f,g,w=combine(v,np.full_like(v,np.nan),source,np.ones(2),np.ones(2))
    assert q[0,0]>.8 and g[0,0]==q[0,0]
    out=scores((f,g,w),q,np.ones_like(source,bool),0)
    assert out['SOURCE']==(0,0) and out['QUERY']==(1,0) and out['FULL']==(1,1)
    assert out['IDENTITY']==(0,0) and out['SHAM']==(1,0)
    ok=np.array([[True,False],[False,False]])
    assert set(scores((f,g,w),q,ok,0).values())=={(0,0)}
    print('PASS independent expression and identity controls, neutral cues, and legal fallbacks',flush=True)


def parse_inputs(u):
    name,h=u['clock']
    assert live.sha(name)==h
    old=bank.read(Path(name))
    d,v=old['direction'],old['video']
    _,_,meta,ids,obs,base,_,_=load_unit(d,v,old['parent'])
    assert live.sha(Path(old['parent']['folder'])/'predictions_seal.json')==old['parent_sha']
    assert live.sha(old['journal'])==old['journal_sha'] and not old['GT_open_attempts']
    expr=Path(u['case']['temporal_queries'])
    assert live.sha(expr)==u['case']['temporal_queries_sha256']
    q=bank.read(expr)['queries']
    assert list(ids)==[x['query_id'] for x in q]
    txt=[x['query_text'] for x in q]
    events=defaultdict(list)
    fixed={}
    for a in bank.read(Path(old['journal'])):
        f,qi,tr,y=a['frame_id'],ids[a['query_id']],a['track_id'],a['probability']
        assert max(a['causal_frames'])<=f
        events[f].append((qi,tr,y))
        fixed.setdefault((qi,tr),f)
    return old,meta,obs,base,txt,events,fixed


def plan():
    guard=bank.generation_guard()
    f=previous.OUT/'plan.json'
    m=previous.OUT/'measured_before_GT.json'
    pre=previous.OUT/'before_GT.json'
    receipt=bank.read(pre)
    old=bank.read(f)
    assert live.sha(f)==bank.read(m)['plan'] and live.sha(m)==receipt['observations']
    assert not receipt['GT_open_attempts'] and not old['GT_open_attempts']
    assert len(old['units'])==148 and sum(old['paired'].values())==1934
    assert all(live.sha(p)==h for p,h in old['margins'].values()) and not guard
    bank.atomic_json(OUT/'plan.json',dict(units=old['units'],paired=old['paired'],margins=old['margins'],
              prior_plan=live.sha(f),prior_run=live.sha(pre),GT_open_attempts=0))


def physical_cues(txt,t,v,meta,obs):
    data=meta['videos'][v]
    raw=np.array([r.split(',')[2:6] for r in data['lines']],float)
    box=np.column_stack((raw[:,:2],raw[:,:2]+raw[:,2:]))
    wanted,types=np.zeros(len(txt),int),np.zeros(len(obs),int)
    road,team=None,None
    hashes={}
    if t=='KITTI-V2':
        types,_=typed_candidates(data)
        (road,road_obs,road_types),hashes['road']=load_signal(
            ROAD,['scores','obs','types'],v,'evidence.npz','sha','pins','seal.json')
        np.testing.assert_array_equal(road_obs,obs)
        np.testing.assert_array_equal(road_types,types)
        wanted=np.array([intent(q)[0] for q in txt])
    if t=='SportsMOT':
        (team,),hashes['team']=load_signal(TEAM,['prefix'],v,'signals.npz','data','outputs','sealed.json')
    return box,wanted,types,road,team,hashes


def candidate_cues(txt, tagged, atoms, cols, color, team, road, side, types, wanted):
    v=np.full((len(txt),len(cols)),np.nan)
    geo=np.full_like(v,np.nan)
    for q,(rules,colors) in enumerate(zip(tagged,atoms,strict=True)):
        if colors:
            k=np.array(colors)
            z=np.min(color[:,k[:,0],k[:,1]],axis=1)
            v[q]=.5+.5*np.tanh(z+np.log(9))
        physical=tuple(x for x in rules if x[0]!='color')
        if physical:
            g=measure(physical,cols,(None,team,road,side))
            geo[q]=g
        if wanted[q]:
            allowed=types[cols]==wanted[q]
            geo[q,~allowed]=0.
            geo[q,allowed & ~np.isfinite(geo[q])]=.5
    return v,geo


def examples(backend,u,schema):
    old,meta,obs,base,txt,events,_=parse_inputs(u)
    d,v=old['direction'],old['video']
    t=PAIRS[d][1]
    box,wanted,types,road,team,pins=physical_cues(txt,t,v,meta,obs)
    tags=[descriptors(x,t) for x in txt]
    atoms=[vision.atoms(x) for x in txt]
    data=meta['videos'][v]
    p=expit(native_scores(d,v,meta).astype(float)/2.)
    archived={x['frame']:x for x in u['questions']}
    past,blocked=defaultdict(set),defaultdict(set)
    recent=np.column_stack((np.full(len(base),-np.inf),np.full(len(base),.5)))
    trail=defaultdict(list)
    last,age=None,{}
    ttl=round(2.4*FPS[t])
    ext='.jpg' if t=='SportsMOT' else '.png'
    for f,k in by_frame(obs).items():
        ix=k[np.argsort(obs[k,1],kind='stable')]
        track=obs[ix,1]
        a=age if last is not None and f==last+1 else {}
        age={int(tr):a.get(int(tr),0)+1 for tr in track}
        last=f
        for col,tr in zip(ix,track,strict=True):
            trail[tr]=[x for x in trail[tr] if x.frame_id>=f-6][-4:]
            trail[tr].append(SimpleNamespace(frame_id=f,bbox_xyxy=box[col].tolist()))
        for q,tr,y in events.get(f,()):
            past[tr].add(q)
            if y>=.5:
                recent[q]=f,y
        if f not in archived:
            continue
        old_offer=archived[f]['offers']['FIRST']
        legal=np.broadcast_to((~base[:,ix].any(1))[:,None],(len(txt),len(ix))).copy()
        for j,tr in enumerate(track):
            for q in past[tr]|blocked[tr]:
                legal[q,j]=False
        pixel=Path(data['image_root'])/f'{f:06d}{ext}'
        with Image.open(pixel) as im:
            rgb=im.convert('RGB')
        side=np.clip((box[:,0]+box[:,2])/rgb.width-1.,-1,1) if t=='KITTI-V2' else None
        normalized=np.clip(box[ix]/np.asarray(rgb.size*2),0,1)
        wide=vision.resize(rgb,448)
        tick=vision.sync(backend)
        visual=vision.visual(backend,[wide],*schema)[0]
        _,region,_=vision.pool(visual,normalized)
        scene_seconds=vision.sync(backend)-tick
        color,geo=candidate_cues(txt,tags,atoms,ix,region,team,road,side,types,wanted)
        spent=(f-recent[:,0])<=ttl
        prior=.5+.5*np.where(spent,recent[:,1],.5)
        seen=.5+.5*np.asarray([min(1.,age[tr]/ttl) for tr in track])
        source,full,phys,sham=combine(color,geo,p[:,ix],prior,seen)
        choices=scores((full,phys,sham),source,legal,old_offer['q'])
        assert (choices['SOURCE'][0],int(track[choices['SOURCE'][1]]))==(old_offer['q'],old_offer['track'])
        blocked[old_offer['track']].add(old_offer['q'])
        proposals={}
        request={}
        for m,(q,j) in choices.items():
            tr=int(track[j])
            proposals[m]=dict(q=q,track=tr,selected=False,current_count=0,value=float((source if m=='SOURCE' else full)[q,j]))
            if (q,tr) in request:
                continue
            raw=trail[tr]
            per,drawn=live._draw_peripheral_frame(rgb,raw[-1],raw,max_side=448,draw_trail=True)
            crop=live._draw_foveal_crop(rgb,raw[-1],backend.upstream)
            prompt=live.PROMPT.format(trail='The cyan line shows earlier positions of that track. ' if drawn else '',
                                   text=json.dumps(txt[q],ensure_ascii=False))
            images=[per,crop]
            request[q,tr]=(images,prompt,[x.frame_id for x in raw],
                           [live.sha256(a.tobytes()).hexdigest() for a in images])
        yield dict(frame=f,offers=proposals,image=live.sha(pixel),feature=pins,
                   scene_tokens=int(np.prod(visual[0])),scene_seconds=scene_seconds,
                   eligible=int(legal.sum())),request


def worker(slot):
    import torch
    bank.configure_worker()
    guard=bank.generation_guard()
    start=perf_counter()
    plan=OUT/'plan.json'
    config=bank.read(OUT/'admission.json')
    assert live.sha(plan)==config['plan']
    teacher=bank.PeripheralFovealTeacher(bank.ROOT,[],OUT/f'teacher_{slot}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    assert b.weight_sha==bank.EXPECTED_WEIGHT_SHA
    schema=vision.schema(b.processor.tokenizer)
    units=bank.read(plan)['units']
    rows={}
    for i in config['groups'][slot]:
        received=[]
        for row,render in examples(b,units[i],schema):
            keys=list(render)
            cache={}
            for off in range(0,len(keys),4):
                group=keys[off:off+4]
                shots=[render[k] for k in group]
                a=b.forward([x[0] for x in shots],[x[1] for x in shots])
                for k,x,y in zip(group,shots,a,strict=True):
                    assert max(x[2])<=row['frame']
                    cache[k]=dict(y,causal_frames=x[2],render=x[3])
            assert len({x['visual_tokens'] for x in cache.values()})==1
            row['physical_replies']=list(cache.values())
            row['answers']={m:cache[x['q'],x['track']] for m,x in row['offers'].items()}
            received.append(row)
        assert len(received)==len(units[i]['questions'])
        rows[str(i)]=received
    frozen=b.seal_frozen()
    teacher.close()
    assert not guard
    bank.atomic_json(OUT/f'worker_{slot}.json',dict(rows=rows,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                    GT_open_attempts=0,plan=config['plan'],teacher=frozen,peak=torch.cuda.max_memory_allocated(),
                    wall=perf_counter()-start))


def acquire():
    guard=bank.generation_guard()
    start=perf_counter()
    p=OUT/'plan.json'
    plan=bank.read(p)
    a=OUT/'admission.json'
    cards,snapshot=bank.admit()
    if not a.exists():
        indices=[i for i,x in enumerate(plan['units']) if x['questions']]
        assert cards and len(indices)>=len(cards)
        groups=[[] for _ in cards]
        load=[0]*len(groups)
        for i in sorted(indices,key=lambda i:-len(plan['units'][i]['questions'])):
            j=min(range(len(load)),key=lambda i:(load[i],i))
            groups[j].append(i)
            load[j]+=len(plan['units'][i]['questions'])
        bank.atomic_json(a,dict(groups=groups,cards=cards,snapshot=snapshot,plan=live.sha(p)))
    config=bank.read(a)
    assert config['plan']==live.sha(p)
    leaves=[OUT/f'worker_{i}.json' for i in range(len(config['groups']))]
    pending=[i for i,f in enumerate(leaves) if not f.exists()]
    assert len(cards)>=len(pending)
    def go(arg):
        i,c=arg
        with (OUT/f'worker_{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_scene_route','worker',str(i)],
                           check=True,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=c))
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(go,zip(pending,cards)))
    seen={}
    for p0 in leaves:
        w=bank.read(p0)
        assert not w['GT_open_attempts'] and w['plan']==config['plan']
        assert w['teacher']['final_parameter_sha256']==bank.EXPECTED_WEIGHT_SHA
        for i,rows in w['rows'].items():
            assert i not in seen
            seen[i]=len(rows)
    assert not guard and sum(seen.values())==1934
    assert all(seen.get(str(i),0)==len(u['questions']) for i,u in enumerate(plan['units']))
    bank.atomic_json(OUT/'replies_before_GT.json',dict(files={str(f):live.sha(f) for f in leaves},plan=live.sha(p),
                           slots=sum(seen.values()),GT_open_attempts=0,seconds=perf_counter()-start))
    print('measured 1,934 peripheral scans and their paired verification alternatives',flush=True)


def replay(rows,method):
    wins=np.ones(2)
    total=np.full(2,2.)
    results=[]
    for j,row in enumerate(rows):
        w=wins/total
        if method in PHYSICAL:
            key=method
        else:
            if method=='HALF' or j%4==0:
                index=(j if method=='HALF' else j//4)%2
            else:
                index=int(w.argmax())
            key=('SOURCE','FULL')[index]
        a=row['answers'][key]['yes_probability_fp32']
        if key in ('SOURCE','FULL'):
            at=('SOURCE','FULL').index(key)
            total[at]+=1
            wins[at]+=a>=.8
        results.append(dict(frame=row['frame'],method=key,role='FIRST',action=row['offers'][key],
                            answer=a,edit=a>=.8,preweight=w.tolist()))
    return results


def seal_unit(item):
    u,rows=item
    guard=bank.generation_guard()
    old,meta,obs,base,_,_,fixed=parse_inputs(u)
    d,v=old['direction'],old['video']
    m,t=PAIRS[d]
    root=OUT/'units'/d/v
    groups=by_frame(obs)
    ttl=round(2.4*FPS[t])
    cut=(min(groups)+max(groups))//2
    before=obs[:,0]<=cut
    jobs=[]
    log={}
    for mode in MODES:
        chosen=replay(rows,mode)
        reduced=[dict(z,answers={r['method']:z['answers'][r['method']]})
                 for z,r in zip(rows,chosen,strict=True)]
        assert replay(reduced,mode)==chosen
        z,_,_=apply(base,obs,groups,fixed,chosen,ttl)
        h=replay([row for row in reduced if row['frame']<=cut],mode)
        assert h==[row for row in chosen if row['frame']<=cut]
        prefix=obs[before]
        out,_,_=apply(base[:,before],prefix,by_frame(prefix),fixed,h,ttl)
        np.testing.assert_array_equal(z[:,before],out)
        path=root/mode
        live.seal_mask(path,meta,z.ravel(),target=t,model=m,method=mode,GT_open_attempts=len(guard))
        live.verify_predictions(path)
        jobs.append(dict(pair=d,video=v,method=mode,folder=str(path)))
        log[mode]=chosen
    assert not guard
    bank.atomic_json(root/'choices.json',log)
    bank.atomic_json(root/'sealed.json',dict(tasks=jobs,parent=dict(old['parent'],method='PARENT'),
        slots=len(rows),queries=len(meta['episodes']),paid=old['calls'],choices=live.sha(root/'choices.json'),GT_open_attempts=0))
    return str(root),live.sha(root/'sealed.json')


def generate():
    guard=bank.generation_guard()
    start=perf_counter()
    path=OUT/'plan.json'
    a=OUT/'replies_before_GT.json'
    r=bank.read(a)
    assert live.sha(path)==r['plan'] and not r['GT_open_attempts']
    replies={}
    for f,h in r['files'].items():
        assert live.sha(f)==h
        replies.update(bank.read(Path(f))['rows'])
    tasks=[(u,replies.get(str(i),[])) for i,u in enumerate(bank.read(path)['units'])]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(seal_unit,tasks))
    leaves=[bank.read(Path(f)/'sealed.json') for f in units]
    assert not guard and len(units)==148 and sum(z['slots'] for z in leaves)==1934
    assert sum(z['queries'] for z in leaves)==3506 and sum(z['paid'] for z in leaves)==14038
    bank.atomic_json(OUT/'before_GT.json',dict(units=units,tasks=[x for z in leaves for x in z['tasks']],
          replies=live.sha(a),GT_open_attempts=0,seconds=perf_counter()-start))
    print('sealed',len(units)*len(MODES),'tracking predictions',flush=True)


def assess(item):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_roster_choice import mask_from_seal

    path,h=Path(item[0]),item[1]
    assert live.sha(path/'sealed.json')==h
    old=bank.read(path/'sealed.json')
    assert not old['GT_open_attempts'] and live.sha(path/'choices.json')==old['choices']
    d,v=path.parts[-2:]
    t=PAIRS[d][1]
    md=live.subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'])
    idx={tuple(z):i for i,z in enumerate(obs)}
    y=truth(md,t,v)
    base=mask_from_seal(Path(old['parent']['folder']),md)
    logs=bank.read(path/'choices.json')
    stats={}
    for a in old['tasks']:
        mode=a['method']
        z=mask_from_seal(Path(a['folder']),md)
        assert np.all(z|~base)
        new=z&~base
        c=Counter(slots=len(logs[mode]),true_rows=int((new&y).sum()),false_rows=int((new&~y).sum()))
        for r,b in zip(logs[mode],logs['SOURCE'],strict=True):
            f=r['frame']
            q,t0=r['action']['q'],r['action']['track']
            iy=bool(y[q,idx[f,t0]])
            c.update(hit=int(iy),correct_yes=int(iy and r['edit']),false_yes=int(not iy and r['edit']),
                     new_expression=int(b['action']['q']!=q),new_candidate=int(b['action']['track']!=t0),
                     selected_scene=int(r['method']=='FULL'))
        stats[mode]=c
    return d,v,old,stats


def evaluate():
    from scripts.a800_face_deferred_gaze import result

    start=perf_counter()
    p=OUT/'before_GT.json'
    seal=bank.read(p)
    q=OUT/'replies_before_GT.json'
    m=bank.read(q)
    assert not seal['GT_open_attempts'] and seal['replies']==live.sha(q)
    official=official_part(p,OUT/'official.json')['official']
    grouped=defaultdict(list)
    with ProcessPoolExecutor(12) as pool:
        for row in pool.map(assess,seal['units'].items()):
            grouped[row[0]].append(row)
    contrasts=[(m,b) for m,b in [
        *((z,'PARENT') for z in MODES),('QUERY','SOURCE'),('IDENTITY','SOURCE'),('FULL','SOURCE'),
        ('FULL','GEOMETRY'),('FULL','SHAM'),('ONLINE','HALF'),('ONLINE','FULL')]]
    output,boot_series={},defaultdict(list)
    for d,ones in sorted(grouped.items()):
        refs,stats=defaultdict(list),defaultdict(Counter)
        for _,_,old,c in ones:
            for a in [old['parent'],*old['tasks']]:
                refs[a['method']].append(a)
            for k,v in c.items():
                stats[k].update(v)
        arrays,metrics,maxerr=defaultdict(dict),{},0.
        for name in ALL:
            score,frames,err=result(refs[name])
            metrics[name]=score
            maxerr=max(maxerr,err)
            for v,x in frames.items():
                key=live.recording(v) if PAIRS[d][1]=='SportsMOT' else v
                arrays[key][name]=arrays[key].get(name,0)+x
        arr=np.stack([np.stack([w[m] for m in ALL]) for _,w in sorted(arrays.items())])
        n=len(arr)
        pt=hota(arr.sum(0))
        np.testing.assert_allclose(pt,[metrics[m]['HOTA'] for m in ALL],rtol=0,atol=1e-9)
        boot=hota(arr[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1))
        effects={}
        for a,b in contrasts:
            i,j=map(ALL.index,(a,b))
            x=boot[:,i]-boot[:,j]
            name=a+'-'+b
            boot_series[name].append(x)
            effects[name]=dict(point=float(pt[i]-pt[j]),interval=np.quantile(x,[.025,.975]).tolist() if n>4 else None)
        output[d]=dict(metrics=metrics,stats=stats,effects=effects,clusters=n,error=maxerr)
    macro={m:float(np.mean([r['metrics'][m]['HOTA'] for r in output.values()])) for m in ALL}
    effects={k:dict(point=float(np.mean([x['effects'][k]['point'] for x in output.values()])),
        interval=np.quantile(np.mean(draws,axis=0),[.025,.975]).tolist()) for k,draws in boot_series.items()}
    costs=defaultdict(Counter)
    totals=Counter()
    gpus=[]
    for f,h in m['files'].items():
        assert live.sha(f)==h
        a=bank.read(Path(f))
        gpus.append({k:a[k] for k in ('gpu','wall','peak','teacher')})
        for rows in a['rows'].values():
            for r in rows:
                totals.update(scans=1,scan_seconds=r['scene_seconds'],scan_tokens=r['scene_tokens'],
                              real_qa=len(r['physical_replies']))
                for z in r['physical_replies']:
                    totals.update(qa_visual_tokens=z['visual_tokens'],qa_seconds=z['batch_forward_seconds']/z['batch_size'])
                for k,z in r['answers'].items():
                    costs[k].update(slots=1,visual_tokens=z['visual_tokens'],input_tokens=z['input_tokens'])
    assert len({z['visual_tokens'] for z in costs.values()})==1 and m['slots']==totals['scans']==1934
    credible=(effects['FULL-SOURCE']['point']>=.3 and effects['FULL-SOURCE']['interval'][0]>0
              and effects['FULL-SHAM']['interval'][0]>0 and effects['FULL-GEOMETRY']['point']>0
              and sum(r['effects']['FULL-SOURCE']['point']>0 for r in output.values())>=4)
    bank.atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,effects=effects,directions=output,promote=bool(credible),
              exact_qa_visual=costs,actual_cost=totals,gpus=gpus,official=official,predictions=live.sha(p),
              acquisition=m['seconds'],generation=seal['seconds'],evaluation=perf_counter()-start,GT_open_attempts=0))
    print('full official',macro,'go to same total cost:',credible,flush=True)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['contract','plan','worker','acquire','generate','evaluate'])
    ap.add_argument('slot',type=int,nargs='?')
    args=ap.parse_args()
    worker(args.slot) if args.phase=='worker' else globals()[args.phase]()
