"""Audit unique-match errors and evaluate causal competing-track suppression."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_formal_reader_crossed as formal
from scripts import a800_face_random_audit_risk as audit
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table

NAME='face_causal_duplicate_audit_20261204'
OUT=Path('/dev/shm')/NAME
run, crossed, previous=formal.run,formal.crossed,formal.previous
read,write,sha=formal.read,formal.write,formal.sha
pinned,verified=formal.pinned,formal.verified
PUBLIC=run.PUBLIC
PROTOCOL=PUBLIC/f'{NAME}_PROTOCOL.md'
ARMS=('FRAME','PERSIST','PERSIST_AT_ACTIVE','ACTIVE_AT_PERSIST')
CATEGORIES=('MATCH','ALTERNATE','OTHER','NEAR','EMPTY','FAR')


def iou(boxes):
    lo=np.maximum(boxes[:,None,:2],boxes[None,:,:2])
    hi=np.minimum(boxes[:,None,2:],boxes[None,:,2:])
    area=(boxes[:,2:]-boxes[:,:2]).prod(axis=1)
    shared=np.maximum(hi-lo,0).prod(axis=2)
    return shared/np.maximum(area[:,None]+area[None,:]-shared,1e-12)


def edges(t, ids, boxes, types, past, length):
    instant=np.triu((iou(boxes)>=.75)&(types[:,None]==types[None,:]),1)
    live={}
    persistent=np.zeros(instant.shape,dtype=bool)
    centers=(boxes[:,:2]+boxes[:,2:])*.5
    scale=np.maximum((boxes[:,2:]-boxes[:,:2]).min(axis=1),1.)
    for i,j in zip(*np.nonzero(instant),strict=True):
        a,b=int(ids[i]),int(ids[j])
        assert a<b
        diff=(centers[i]-centers[j])/(.5*(scale[i]+scale[j]))
        older=past.get((a,b))
        history=1
        if older is not None and older[0]==t-1 and np.linalg.norm(diff-older[2])<=.10:
            history=older[1]+1
        if history>=length:
            persistent[i,j]=True
        live[a,b]=(t,history,diff)
    return (instant|instant.T),(persistent|persistent.T),live


def suppress(mask, edge, score, age=None):
    local=mask.copy()
    active=np.argwhere(((mask.astype(np.int32)@edge.astype(np.int32))>0)&mask)
    for q in np.unique(active[:,0]):
        candidates=np.flatnonzero(mask[q])
        tie=-score[q,candidates]
        order=np.argsort(tie,kind='stable') if age is None else np.lexsort((tie,-age[q,candidates]))
        keep=[]
        for j in candidates[order]:
            if edge[j,keep].any():
                local[q,j]=False
            else:
                keep.append(j)
    return local


def refill(base,reduced,edge,priority):
    result=reduced.copy()
    failure=0
    for q in np.flatnonzero((base!=reduced).any(1)):
        wanted=int(base[q].sum())
        keep=np.flatnonzero(reduced[q]).tolist()
        candidates=np.flatnonzero(~base[q])
        for j in candidates[np.argsort(-priority[q,candidates],kind='stable')]:
            if not edge[j,keep].any():
                keep.append(j)
                if len(keep)==wanted:
                    break
        if len(keep)!=wanted:
            result[q]=base[q]
            failure+=1
        else:
            result[q,keep]=True
    return result,failure


def move(obs,boxes,types,base,priority,fps):
    out={name:base.copy() for name in ARMS[:3]}
    tally=Counter()
    per_frame={}
    past={}
    former={}
    old_age=np.zeros((len(base),0),dtype=np.int32)
    last_frame=None
    for t,index in run.gaze.by_frame(obs).items():
        ix=index[np.argsort(obs[index,1],kind='stable')]
        track=obs[ix,1]
        frame=base[:,ix]
        rank=priority[:,ix]
        age=frame.astype(np.int32)
        if last_frame==t-1:
            clock=[(j,former[int(k)]) for j,k in enumerate(track) if int(k) in former]
            if clock:
                cols,old=np.asarray(clock).T
                age[:,cols]+=old_age[:,old]*frame[:,cols]
        instantaneous,persistent,past=edges(t,track,boxes[ix],types[ix],past,int(np.ceil(.25*fps)))
        tally['edges_frame']+=int(instantaneous.sum()//2)
        tally['edges_persist']+=int(persistent.sum()//2)
        tally['frames_with_persist']+=int(persistent.any())
        if instantaneous.any():
            out['FRAME'][:,ix]=suppress(frame,instantaneous,rank)
        if persistent.any():
            reduced=suppress(frame,persistent,rank,age)
            out['PERSIST'][:,ix]=reduced
            out['PERSIST_AT_ACTIVE'][:,ix],failed=refill(frame,reduced,persistent,rank)
            tally['capacity_fallback']+=failed
        tally['removed_frame']+=int((frame&~out['FRAME'][:,ix]).sum())
        tally['removed_persist']+=int((frame&~out['PERSIST'][:,ix]).sum())
        tally['active_rows']+=int(frame.sum())
        np.testing.assert_array_equal(out['PERSIST_AT_ACTIVE'][:,ix].sum(1),frame.sum(1))
        if instantaneous.any():
            where=np.flatnonzero(instantaneous.any(axis=1))
            per_frame[str(int(t))]=dict(frame=[int(track[r]) for r in where],
                                       persist=[int(k) for k in track[persistent.any(1)]])
        last_frame=t
        former={int(k):j for j,k in enumerate(track)}
        old_age=age
    return out,dict(tally),per_frame


def contract():
    bb=np.array([[0,0,20,20],[1,0,21,20],[30,30,50,50]],dtype=float)
    ids=np.arange(3)
    graphs={}
    for f in (0,1,2,4):
        near,found,graphs=edges(f,ids,bb,np.zeros(3),graphs,3)
        assert near[0,1] and not near[1,2] and bool(found[0,1])==(f==2)
    obs=np.array([[f,k] for f in range(7) for k in ids])
    roster=np.tile([True,True,False],(1,7))
    ranks=np.tile([3,2,1],(1,7))
    all_boxes=np.tile(bb,(7,1))
    types=np.ones(len(obs),int)
    all_time,_,_=move(obs,all_boxes,types,roster,ranks,10)
    prefix,_,_=move(obs[:12],all_boxes[:12],types[:12],roster[:,:12],ranks[:,:12],10)
    for a,m in all_time.items():
        np.testing.assert_array_equal(prefix[a],m[:,:12])
    assert all_time['PERSIST'].sum()==roster.sum()-5
    assert all_time['PERSIST_AT_ACTIVE'].sum()==roster.sum()
    # Non-transitive conflicts must not collapse non-adjacent ID 2.
    conflict=np.array([[0,1,0],[1,0,1],[0,1,0]],dtype=bool)
    np.testing.assert_array_equal(suppress(np.ones((1,3),bool),conflict,np.array([[3,2,1]])),[[1,0,1]])
    print('PASS persistent geometry, ID continuity, causal prefix and fixed-count refill',flush=True)


def register():
    guard=run.gaze.generation_guard()
    contract()
    crossed_plan=crossed.OUT/'registration.json'
    active=read(formal.OUT/'before_GT.json')
    delayed=read(audit.OUT/'before_GT.json')
    observed=crossed.PREVIOUS/'evidence_all.json'
    book=read(observed)
    assert len(active['units'])==len(delayed['units'])==len(book['units'])==148
    assert not active['GT_open_attempts'] and not delayed['GT_open_attempts'] and not book['GT_open_attempts']
    manifest={}
    previous_sites={verified(u)['key']:u for u in delayed['units'].items()}
    for f,h in active['units'].items():
        key=verified((f,h))['key']
        source=crossed.PREVIOUS/'evidence'/key/'sealed.json'
        assert book['units'][str(source)]==sha(source)
        manifest[key]=dict(anchor=(f,h),teacher=pinned(source),audit=previous_sites[key])
    assert not guard
    write(OUT/'plan.json',dict(manifest=manifest,registration=pinned(crossed_plan),
                               protocol=sha(PROTOCOL),GT_open_attempts=0))
    print('REGISTERED',len(manifest),flush=True)


def generation(item):
    import torch

    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    start=perf_counter()
    key,cfg,entry=item
    unit=verified(entry['anchor'])
    assert unit['key']==key and not unit['GT_open_attempts']
    folder=OUT/'predictions'/key
    f=folder/'sealed.json'
    if f.is_file():
        assert read(f)['source']==entry['anchor'][1] and not guard
        return pinned(f)
    _,source,slots=run.addresses(cfg)
    _,_,_,target,md,obs,_,margins=run.archive.bank(source['unit'])
    case=cfg['pin']['case']
    video=case['evaluated_video']
    bank=md['videos'][video]
    boxes=np.array([r.split(',')[2:6] for r in bank['lines']],dtype=float)
    boxes[:,2:]+=boxes[:,:2]
    types=typed_candidates(bank)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    get=lambda a:run.official.fair.source_mask(unit['tasks'][a],unit['pins'][a],md)
    root,base=get('ACTIVE_ROOT'),get('ACTIVE_HOLD')
    teacher=verified(entry['teacher'])
    tape=Path(entry['teacher'][0]).with_name('scores.npz')
    assert sha(tape)==teacher['scores'] and not teacher['GT_open_attempts']
    with np.load(tape,allow_pickle=False) as x:
        labels,paid,peers=formal.pilot.make_book(slots['ACTIVE'],x['ACTIVE'],x['ACTIVE_frontier'],case,md)
    original,held=formal.held(obs,margins,root,paid,peers,target)
    np.testing.assert_array_equal(base,original)
    score=run.controls.wide_order(base,margins,held,obs)
    fps=run.archive.FPS[target]
    masks,stats,conflicts=move(obs,boxes,types,base,score,fps)
    cut=(obs[0,0]+obs[-1,0])//2
    first=obs[:,0]<=cut
    pre,*_=move(obs[first],boxes[first],types[first],base[:,first],score[:,first],fps)
    for a,y in pre.items():
        np.testing.assert_array_equal(y,masks[a][:,first])
    masks['ACTIVE_AT_PERSIST']=run.controls.project(score,masks['PERSIST'],np.zeros_like(base),obs)
    tasks={a:unit['tasks'][a] for a in ('BASE','ACTIVE_HOLD')}
    card=dict(unit=dict(case=case),baseline_sha=unit['pins']['BASE'])
    seen=[]
    for arm in ARMS:
        y=masks[arm]
        same=next((a for a in seen if np.array_equal(y,masks[a])),None)
        if np.array_equal(y,base):
            tasks[arm]=tasks['ACTIVE_HOLD']
        elif same:
            tasks[arm]=tasks[same]
        else:
            tasks[arm]=run.official.compact.save_mask(folder/arm,md,y.ravel(),card,arm,tasks['BASE'])
        seen.append(arm)
    p=folder/'overlap_support.json'
    write(p,conflicts)
    answers=len(paid)+sum(len(x['probabilities']) for x in peers)
    assert not guard and answers>=len(labels)
    return run.official.seal(folder,dict(key=key,tasks=tasks,source=entry['anchor'][1],samples=entry['audit'],
                                        prefix=True,geometry=pinned(p),audit=dict(stats,queries=len(base),slots=len(labels),
                                                                                  answers=answers,seconds=perf_counter()-start)))


def generate():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    path=OUT/'plan.json'
    plan=read(path)
    assert plan['protocol']==sha(PROTOCOL) and not plan['GT_open_attempts']
    reg=verified(plan['registration'])['units']
    args=[(key,reg[key],ref) for key,ref in plan['manifest'].items()]
    with ProcessPoolExecutor(14) as pool:
        units=dict(pool.map(generation,args))
    stats=[verified(x)['audit'] for x in units.items()]
    total={k:sum(r[k] for r in stats) for k in ('queries','slots','answers')}
    assert len(units)==148 and not guard and total==dict(queries=3506,slots=14038,answers=146857)
    write(OUT/'before_GT.json',dict(units=units,plan=sha(path),sources=dict(pinned(x) for x in (path,PROTOCOL)),
                                    totals=dict(total,teacher_new_calls=0,GPU_calls=0,tokens=2422554),
                                    seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),total,flush=True)


def overlap_unit(item):
    target,v=item
    guard=run.gaze.generation_guard()
    md=run.gaze.subset_metadata(target,v)
    slot=md['videos'][v]
    obs=np.asarray(slot['observations'])
    boxes=np.array([r.split(',')[2:6] for r in slot['lines']],dtype=float)
    boxes[:,2:]+=boxes[:,:2]
    kinds=typed_candidates(slot)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    counts=np.zeros(6,dtype=np.int64)
    thresholds=np.array([.25,.40,.50,.60,.70,.75])
    maximum=0.
    for ix in run.gaze.by_frame(obs).values():
        i,j=np.triu_indices(len(ix),1)
        keep=kinds[ix[i]]==kinds[ix[j]]
        values=iou(boxes[ix])[i[keep],j[keep]]
        if len(values):
            maximum=max(maximum,float(values.max()))
            counts+=(values[:,None]>=thresholds).sum(0)
    assert not guard
    return v,dict(target=target,n=len(boxes),maximum=maximum,counts=counts.tolist(),GT_open_attempts=0)


def coverage():
    guard=run.gaze.generation_guard()
    master=read(OUT/'before_GT.json')
    assert not master['GT_open_attempts']
    physical=set()
    for f,h in master['units'].items():
        d,v=verified((f,h))['key'].split('/')
        physical.add((run.gaze.PAIRS[d][1],v))
    assert len(physical)==74
    with ProcessPoolExecutor(10) as pool:
        values=dict(pool.map(overlap_unit,sorted(physical)))
    write(OUT/'overlap_inventory.json',dict(units=values,thresholds=[.25,.40,.50,.60,.70,.75],
                                           predictions=sha(OUT/'before_GT.json'),GT_open_attempts=len(guard)))
    assert not guard
    for target in sorted({t for t,v in physical}):
        group=[r for r in values.values() if r['target']==target]
        print(target,max(r['maximum'] for r in group),np.sum([r['counts'] for r in group],axis=0).tolist(),flush=True)


def contrast_atoms(text):
    from scripts.a800_face_kitti_object_evidence import rules
    from scripts.a800_face_kitti_tracker_type import intent

    recognized=rules(text)
    category,_=intent(text)
    atoms={} if recognized is None else {k:set(v) for k,v in recognized['atoms'].items()}
    if category:
        atoms['category']={category}
    if recognized is not None and recognized['side']:
        atoms['side']={recognized['side']}
    return atoms


def differing_atoms(reference, assigned):
    pairs=defaultdict(set)
    for label in assigned:
        for atom,value in reference.items():
            if atom in label:
                pairs[atom].add(bool(value&label[atom]))
    return dict(opposed=sorted(k for k,v in pairs.items() if v=={False}),
                mixed=sorted(k for k,v in pairs.items() if v=={True,False}),
                shared=sorted(k for k,v in pairs.items() if v=={True}))


def diagnosis(item):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, overlaps
    from scripts.a800_face_proxy_risk import truth

    src=verified(item)
    donor=verified(src['samples'])
    assert donor['key']==src['key'] and not donor['GT_open_attempts']
    sample_rows=[r for r in verified(donor['audit']['samples']) if r[3]==1]
    direction,v=src['key'].split('/')
    _,target=run.gaze.PAIRS[direction]
    values=defaultdict(Counter)
    detailed=[]
    if not sample_rows:
        return src['key'],dict(counts=values,samples=detailed)
    md=run.gaze.subset_metadata(target,v)
    bank=md['videos'][v]
    clock={tuple(k):i for i,k in enumerate(bank['observations'])}
    raw=np.array([r.split(',')[:6] for r in bank['lines']],dtype=float)
    boxes=raw[:,2:6].copy()
    boxes[:,2:]+=boxes[:,:2]
    qnames=[e['expression_id'] for e in md['episodes']]
    atoms=[contrast_atoms(e['query_text']) for e in md['episodes']] if target=='KITTI-V2' else []
    truth_root=gt_root(target)
    target_frames={int(raw[clock[t,k],0]) for t,_,k,_,_,_,_ in sample_rows}
    official_index=[]
    same_frame=defaultdict(dict)
    for q,e in enumerate(qnames):
        xy=load_eval_gt(truth_root,v,e)
        official_index.append((bool(xy),{t:xy[t] for t in target_frames if t in xy}))
        for t in target_frames&xy.keys():
            for identity,coords in xy[t]:
                if identity in same_frame[t]:
                    np.testing.assert_array_equal(same_frame[t][identity],coords)
                same_frame[t][identity]=coords
    labels=truth(md,target,v)
    geometry=verified(src['geometry'])
    for t,q,k,_,pi,p,_ in sample_rows:
        i=clock[t,k]
        frame=int(raw[i,0])
        ever,at_frame=official_index[q]
        q_gt=at_frame.get(frame,[])
        members={j for j,_ in q_gt}
        other_candidates=[(j,b) for j,b in same_frame[frame].items() if j not in members]
        others=[b for _,b in other_candidates]
        q_iou=float(overlaps(boxes[[i]],[b for _,b in q_gt]).max(initial=0))
        other_overlaps=overlaps(boxes[[i]],others)[0]
        other_iou=float(other_overlaps.max(initial=0))
        if labels[q,i]:
            assert q_iou>=.5-1e-8
            category='MATCH'
        elif q_iou>=.5:
            category='ALTERNATE'
        elif other_iou>=.5:
            category='OTHER'
        elif q_iou>=.1:
            category='NEAR'
        else:
            category='FAR' if q_gt else 'EMPTY'
        present=geometry.get(str(t),{})
        detail=dict(t=t,q=q,k=k,p=p,pi=pi,kind=category,
                    query_iou=q_iou,other_iou=other_iou,frame_has_GT=bool(q_gt),query_has_GT=ever,
                    frame_overlap=k in present.get('frame',[]),persist_overlap=k in present.get('persist',[]))
        if category=='OTHER' and atoms:
            plausible=np.flatnonzero(other_overlaps>=.5)
            if len(plausible)==1:
                oid=other_candidates[plausible[0]][0]
                alternatives=[a for a,(_,fork) in zip(atoms,official_index,strict=True)
                              if any(j==oid for j,_ in fork.get(frame,[]))]
                detail['alternate_atom_status']=differing_atoms(atoms[q],alternatives)
                detail['alternate_memberships']=len(alternatives)
            else:
                detail['alternate_box_ambiguous']=True
        detailed.append(detail)
        for key in ('all','high' if p>=.85 else 'low'):
            g=values[key]
            g[category]+=1
            g['w_'+category]+=1./pi
            g['count']+=1
            g['weighted']+=1./pi
            g['weighted_proxy']+=p/pi
            g['frame_empty']+=not q_gt
            g['video_empty']+=not ever
            g['geometry']+=detail['frame_overlap']
            g['persistent']+=detail['persist_overlap']
    return src['key'],dict(counts=values,samples=detailed)


def contrast():
    """Supplemental descriptive decomposition after immutable official results."""
    source=OUT/'before_GT.json'
    master=read(source)
    official=read(OUT/'official_receipts.json')
    assert official['predictions']==sha(source) and official['exact_recompute_error']==0.
    payload=[item for item in master['units'].items()
             if verified(item)['key'].startswith(('C2/','C5/'))]
    with ProcessPoolExecutor(8) as pool:
        variants=dict(pool.map(diagnosis,payload))
    checked=read(OUT/'diagnosis.json')['causes']
    result=defaultdict(Counter)
    for key,u in variants.items():
        direction=key.split('/')[0]
        result[direction].update(total=0)
        assert u['counts']==checked[key]['counts'] and len(u['samples'])==len(checked[key]['samples'])
        for r,old in zip(u['samples'],checked[key]['samples'],strict=True):
            assert all(r[k]==v for k,v in old.items())
            if r['kind']!='OTHER':
                continue
            stats=result[direction]
            stats['total']+=1
            if r.get('alternate_box_ambiguous'):
                stats['ambiguous_detection']+=1
                continue
            pieces=r['alternate_atom_status']
            stats['opposed_any' if pieces['opposed'] else 'no_opposed']+=1
            for status,values in pieces.items():
                for a in values:
                    stats[status+'/'+a]+=1
    write(OUT/'contrasting_attributes.json',dict(result=result,details=variants,
                                                 previous=sha(OUT/'diagnosis.json')))
    print('ALTERNATE ATTRIBUTES',dict(result),flush=True)


def evaluate():
    path=OUT/'before_GT.json'
    master=read(path)
    assert master['plan']==sha(OUT/'plan.json') and not master['GT_open_attempts']
    items=list(master['units'].items())
    units=[verified(x) for x in items]
    comparisons=(('PERSIST','ACTIVE_HOLD'),('PERSIST','FRAME'),
                 ('PERSIST_AT_ACTIVE','ACTIVE_HOLD'),('PERSIST','ACTIVE_AT_PERSIST'))
    official_order=[verified(v)['key'] for v in read(previous.OUT/'before_GT.json')['units'].items()]
    scores=run.official.evaluate(OUT,methods=ARMS,expected_units=148,comparisons=comparisons,
                                 unit_order=official_order,aggregate_existing=(OUT/'official_receipts.json').exists())
    native=scores['metrics']['native']
    original=read(PUBLIC/(formal.NAME+'.json'))['scores']['metrics']['native']
    assert all(native[q][a]['HOTA']==original[q][a]['HOTA'] for q in native for a in ('BASE','ACTIVE_HOLD'))
    macro={a:float(np.mean([r[a]['HOTA'] for r in native.values()])) for a in ('BASE','ACTIVE_HOLD',*ARMS)}
    check=dict(native=macro['PERSIST']>=max(macro['FRAME'],macro['ACTIVE_HOLD'])+.15,
               directions=sum(x['PERSIST']['HOTA']>=x['ACTIVE_HOLD']['HOTA'] for x in native.values())>=4,
               fixed=macro['PERSIST_AT_ACTIVE']>macro['ACTIVE_HOLD'] and macro['PERSIST']>macro['ACTIVE_AT_PERSIST'])
    with ProcessPoolExecutor(12) as pool:
        causes=dict(pool.map(diagnosis,items))
    shape=defaultdict(Counter)
    breakdown=defaultdict(lambda:defaultdict(Counter))
    for u in units:
        d=u['key'].split('/')[0]
        shape[d].update(u['audit'])
        for split,c in causes[u['key']]['counts'].items():
            breakdown[d][split].update(c)
    write(OUT/'assessment.json',dict(macro=macro,check=check,scores=scores,attribution=breakdown,
                                     geometry=shape,sealed_sha=sha(path)))
    write(OUT/'diagnosis.json',dict(causes=causes,sealed_sha=sha(path)))
    arms=('BASE','ACTIVE_HOLD',*ARMS)
    report=['# 同一句候选的匹配归因与因果重复框',
            f'全量 148 个方向–视频、3,506 条表达。晋级 {all(check.values())}。'
            '生成 GT 打开 0，新增教师和 GPU 调用 0。官方精确复算误差为 0.0。',
            table(['方向',*arms],[[d,*[z[a]['HOTA'] for a in arms]] for d,z in native.items()]
                  +[['六向宏',*[macro[a] for a in arms]]]),
            table(['方向','同帧冲突边','持续冲突边','原输出行','瞬时删行','持续删行','人数回退'],
                  [[d,*[c[k] for k in ('edges_frame','edges_persist','active_rows','removed_frame','removed_persist',
                                       'capacity_fallback')]] for d,c in sorted(shape.items())]),
            table(['方向','范围','样本',*CATEGORIES,'全序列空','当帧空','持续框冲突'],
                  [[d,s,c['count'],*[c[k] for k in CATEGORIES],c['video_empty'],c['frame_empty'],c['persistent']]
                   for d,groups in sorted(breakdown.items()) for s,c in sorted(groups.items())]),
            table(['方向','范围',*CATEGORIES,'加权教师成功率'],
                  [[d,s,*[c['w_'+k]/c['weighted'] for k in CATEGORIES],c['weighted_proxy']/c['weighted']]
                   for d,groups in sorted(breakdown.items()) for s,c in sorted(groups.items()) if c['weighted']]),
            f'[预登记]({PROTOCOL.name}) · [全量电子记录]({NAME}.json)']
    (OUT/'REPORT.md').write_text('\n\n'.join(report)+'\n')
    print('DUPLICATE AUDIT',macro,check,dict(shape),flush=True)
    print('CAUSES',dict(breakdown),flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','register','generate','coverage','contrast','evaluate'))
    globals()[cli.parse_args().phase]()
