"""Test causal foreground colour evidence on the complete six-direction cohort."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import re

import numpy as np
from PIL import Image

from flex_uda.active.chromatic_evidence import BIN, GRIDS
from flex_uda.active.foveated_closed_form_core import (
    _V4_BOT_W, _V4_COLOR_MAP, _V4_HUM_W, _V4_TOP_W, _V4_VEH_W, parse_v4_query_semantics,
)
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_first_identity_tracking import result
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask, subset_metadata,
    verify_predictions,
)

NAME = 'face_colour_constancy_20261202'
OUT = CLOCK.parent / NAME
READOUTS = ('RAW','NORMALIZED','FIXED','ADAPT')
MODES = (*READOUTS,'SHAM','ADAPT_AT_PARENT','PARENT_AT_ADAPT')
VETO = {'not','no','or','without','except','neither','unlike','instead','multicolored','multicoloured'}
LITERALS = set('a an the with wearing dressed all in of has have is are person people dancing dacning dancer dancers shirt tshirt jacket top pants trousers'.split())
LITERALS.update(_V4_COLOR_MAP)
LITERALS.update(_V4_VEH_W)


def frame_index(observations):
    index = defaultdict(list)
    for i,(f,_) in enumerate(observations):
        index[int(f)].append(i)
    return {f:np.asarray(cols,dtype=int) for f,cols in sorted(index.items())}


def sample_frames(observations, fps):
    selected=[]
    previous=set()
    last_frame=-2
    last_image=-1000
    for frame,local in frame_index(observations).items():
        tracks=set(map(int,observations[local,1]))
        if frame-last_image >= .5*fps or last_frame+1!=frame or tracks-previous:
            selected.append(frame)
            last_image=frame
        last_frame,previous=frame,tracks
    return selected


def inside(points,boxes):
    return np.all((points[:,None]>=boxes[None,:,:2])
                  & (points[:,None]<boxes[None,:,:2]+boxes[None,:,2:]),axis=-1)


def white_balance(image, boxes):
    h,w=image.shape[:2]
    u,v=np.meshgrid((np.arange(48)+.5)*w/48,(np.arange(27)+.5)*h/27)
    points=np.column_stack((u.ravel(),v.ravel())).astype(int)
    points=points[~inside(points,boxes).any(1)]
    rgb=image[points[:,1],points[:,0]].astype(float)
    m=rgb.max(axis=1)
    neutral=(rgb.mean(axis=1)>=80)&(m<245)&(m-rgb.min(axis=1)<=.2*m)
    if neutral.sum()<32:
        return np.ones(3),False
    median=np.median(rgb[neutral],axis=0)
    return np.clip(median.mean()/median,.8,1.25),True


def parts(image, boxes):
    gain,estimated=white_balance(image,boxes)
    valid=np.zeros((len(boxes),3),bool)
    counts=np.zeros((2,len(boxes),3,9),np.uint8)
    h,w=image.shape[:2]
    for channel,(u,v) in enumerate(GRIDS[:3]):
        for j,(x,y,bw,bh) in enumerate(boxes):
            points=np.floor(np.column_stack((x+u*bw,y+v*bh))).astype(int)
            screen=((points>=0)&(points<[w,h])).all(1)
            screen&=~np.delete(inside(points,boxes),j,axis=1).any(1)
            if screen.sum()<24:
                continue
            x,y=points[screen].T
            colors=image[y,x]
            stable=np.clip(colors*gain+.5,0,255).astype(np.uint8)
            for i,color in enumerate((colors,stable)):
                c=color.astype(np.int32)//8
                lookup=c[:,0]*1024+c[:,1]*32+c[:,2]
                counts[i,j,channel]=np.bincount(BIN[lookup],minlength=9)
            valid[j,channel]=True
    return counts, valid, gain, estimated


def temporal(observations, sampled, counts, fps, cutoff=None):
    """A batch first emits using earlier trust, then learns from newly seen pixels."""
    index=frame_index(observations)
    if cutoff is not None:
        index={f:cols for f,cols in index.items() if f<=cutoff}
    n=sum(len(cols) for cols in index.values())
    out=np.full((4,n,3,9),np.nan,'float32')
    states={}
    cross=np.full(3,.5)
    quads=np.ones(3)
    updates=np.zeros(3,int)
    forecaster=np.zeros((3,3))
    history=[]
    last_frame=-2
    for frame,cols in index.items():
        if frame!=last_frame+1:
            states={}
        ready=sampled.get(frame)
        current={}
        w=np.clip(cross/quads,0,1)
        losses=np.zeros(3)
        mass=np.zeros(3)
        number=np.zeros(3,int)
        for j,col in enumerate(cols):
            track=int(observations[col,1])
            old=states.get(track)
            if ready is None:
                if old is not None and frame-old[0]<=.5*fps:
                    out[:,col]=old[3]
                    current[track]=old
                continue
            hist=counts[:,ready[j]].astype('float32')
            norm=hist.sum(-1,keepdims=True)
            raw,now=np.divide(hist,norm,out=np.full_like(hist,np.nan),where=norm>0)
            available=np.isfinite(now).all(-1)
            past=old is not None and frame-old[0]<=fps
            if past:
                _,instant,mean,_=old
                both=available&np.isfinite(instant).all(-1)&np.isfinite(mean).all(-1)
                agree=(np.nan_to_num(raw).argmax(-1)==np.nan_to_num(now).argmax(-1))
                check=both&agree&(np.nan_to_num(raw).max(-1)>=.55)&(np.nan_to_num(now).max(-1)>=.55)
                diff=mean-instant
                losses[check]+=np.sum(diff[check]*(now[check]-instant[check]),axis=-1)
                mass[check]+=np.sum(diff[check]**2,axis=-1)
                number+=check
                raw_loss=np.nansum((instant-now)**2,axis=-1)
                fixed_loss=np.nansum((instant+.5*diff-now)**2,axis=-1)
                adapted_loss=np.nansum((instant+w[:,None]*diff-now)**2,axis=-1)
                forecaster[:,check]+=np.stack((raw_loss,fixed_loss,adapted_loss))[:,check]
                halfway=np.where(both[:,None],(now+mean)*.5,now)
                fused=np.where(both[:,None],(now+w[:,None]*(mean-now)),now)
            else:
                halfway=fused=now
            emit=np.stack((raw,now,halfway,fused))
            out[:,col]=emit
            current[track]=(frame,now,halfway,emit)
        states=current
        last_frame=frame
        if np.any(number):
            history.append([frame,*w.tolist(),*number.tolist()])
            cross+=losses
            quads+=mass
            updates+=number
    return out, dict(updates=updates.tolist(), weights=np.clip(cross/quads,0,1).tolist(),
                     brier_sums=forecaster.tolist(),history=history)


def parse(text):
    tokens=set(re.findall(r'[a-z]+',text.lower().replace('t-shirt','tshirt')))
    q=parse_v4_query_semantics([text])[0]
    if tokens&VETO or not q['all_cols'] or q['ent']==0:
        return [],False
    if (tokens&_V4_VEH_W) and (tokens&_V4_HUM_W):
        return [],False
    if q['ent']>0:
        required=[(2,next(iter(q['all_cols'])))] if len(q['all_cols'])==1 else []
    else:
        required=[(j,next(iter(q[zone]))) for j,zone in enumerate(('top_cols','bot_cols')) if len(q[zone])==1]
        # Handle an isolated lower-body phrase without treating it as a shirt.
        if tokens&_V4_BOT_W and not tokens&_V4_TOP_W and 'all' not in tokens:
            required=[(1,next(iter(q['all_cols'])))] if len(q['all_cols'])==1 else []
    return required,bool(required and not tokens-LITERALS and not (q['side'] or q['mot'] or q['hdir']))


def membership(base,native,probabilities,specs,legal):
    out=base.copy()
    affinity=np.full(base.shape,.5,dtype='float32')
    for q,(rules,simple) in enumerate(specs):
        if not rules:
            continue
        values=np.stack([probabilities[:,zone,colour] for zone,colour in rules])
        alt=np.stack([np.max(np.delete(probabilities[:,zone,:],colour,axis=-1),axis=1) for zone,colour in rules])
        contradict=((values<=.12)&(alt>=.55)).any(0)
        support=(values>=.45).all(0)
        out[q,contradict&legal[q]]=False
        if simple:
            out[q,support&legal[q]&(native[q]>0)]=True
        both=np.isfinite(values).all(0)&legal[q]
        affinity[q,both]=values[:,both].min(0)
    return out,affinity


def permuted(pdf,obs,types):
    change=np.full_like(pdf,np.nan)
    for ix in frame_index(obs).values():
        for k in np.unique(types[ix]):
            group=ix[types[ix]==k]
            if len(group)>1:
                group=group[np.argsort(obs[group,1])]
                change[group]=pdf[np.roll(group,1)]
    return change


def top_count(selected,affinity,native,donor,obs):
    out=np.zeros_like(selected)
    for cols in frame_index(obs).values():
        tie=np.broadcast_to(obs[cols,1],selected[:,cols].shape)
        order=np.lexsort((tie,-native[:,cols],-affinity[:,cols],~selected[:,cols]),axis=1)
        local=np.zeros_like(order,dtype=bool)
        k=donor[:,cols].sum(axis=1,keepdims=True)
        np.put_along_axis(local,order,np.arange(len(cols))[None,:]<k,axis=1)
        np.testing.assert_array_equal(local.sum(1,keepdims=True),k)
        out[:,cols]=local
    return out


def contract():
    obs=np.array([[f,t] for f in range(11) for t in (5,7)])
    assert sample_frames(obs,10)==[0,5,10]
    image=np.full((70,70,3),[145,160,150],np.uint8)
    boxes=np.array([[14,10,26,44],[16,10,26,44]])
    hist,mask,gain,ok=parts(image,boxes)
    assert ok and not mask.any() and hist.sum()==0 and gain[0]>gain[1]
    boxes=np.array([[12,8,20,40],[44,8,20,40]])
    hist,mask,_,_=parts(image,boxes)
    assert mask.all() and hist.shape==(2,2,3,9) and np.array_equal(hist.sum(-1),np.full((2,2,3),81))
    sampled={i:np.arange(j,j+2) for i,j in zip((0,5,10),(0,2,4),strict=True)}
    h=np.concatenate((hist,hist,hist),axis=1)
    large,trace=temporal(obs,sampled,h,10)
    small,check=temporal(obs,sampled,h,10,cutoff=5)
    np.testing.assert_array_equal(large[:,:12],small)
    assert trace['history'][:len(check['history'])]==check['history']
    assert parse('dancing person dressed all in black')==([(0,1),(1,1)],True)
    assert parse('people in yellow pants')==([(1,6)],True)
    assert parse('cars moving left in red')==([(2,3)],False)
    assert parse('a person without a black coat')==([],False)
    a=np.arange(12).reshape(1,12).astype(float)
    bits=a>4
    np.testing.assert_array_equal(top_count(bits,a,a,bits,obs[:12]),bits)
    print('calibrated illumination, occlusion, colour grammar, causal and count contracts passed',flush=True)


def collect_unit(item):
    guard=generation_guard()
    target,video=item
    md=subset_metadata(target,video)
    bank=md['videos'][video]
    obs=np.asarray(bank['observations'])
    boxes=np.asarray([line.split(',')[2:6] for line in bank['lines']],float)
    folder=OUT/'pixels'/target/video
    folder.mkdir(exist_ok=True,parents=True)
    stamp=folder/'sealed.json'
    archive=folder/'samples.npz'
    if stamp.exists():
        old=read(stamp)
        assert not old['gt'] and old['data']==file_sha(archive)
        return str(stamp),file_sha(stamp)
    start=perf_counter()
    by=frame_index(obs)
    frames=sample_frames(obs,FPS[target])
    mid=int((obs[:,0].max()+obs[:,0].min())//2)
    assert sample_frames(obs[obs[:,0]<=mid],FPS[target])==[t for t in frames if t<=mid]
    pins={}
    reads=[]
    series=[]
    for frame in frames:
        source=Path(bank['image_root'])/f'{frame:06d}{".jpg" if target=="SportsMOT" else ".png"}'
        pins[frame]=file_sha(source)
        with Image.open(source) as fd:
            pixels=np.asarray(fd.convert('RGB'))
        array,keep,scale,ok=parts(pixels,boxes[by[frame]])
        reads.append(array)
        series.append([frame,len(by[frame]),int(keep.sum()),bool(ok),*scale.tolist()])
    assert not guard and frames
    np.savez_compressed(archive,obs=obs,counts=np.concatenate(reads,axis=1))
    atomic_json(stamp,dict(target=target,video=video,frames=frames,readouts=series,data=file_sha(archive),images=pins,
                           wall=perf_counter()-start,gt=0))
    return str(stamp),file_sha(stamp)


def collect():
    guard=generation_guard()
    cases=cohort('full')
    work=sorted({(c['target'],c['evaluated_video']) for c in cases})
    assert len(cases)==148 and len(work)==74
    start=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        rows=dict(pool.map(collect_unit,work))
    assert not guard
    atomic_json(OUT/'observed.json',dict(units=rows,wall=perf_counter()-start,gt=0))
    print('real RGB observations sealed',len(rows),flush=True)


def cast_unit(entry):
    guard=generation_guard()
    location,pin=entry
    source=Path(location)
    assert file_sha(source)==pin
    unit=read(source)
    assert not unit['gt']
    target,video=unit['target'],unit['video']
    md=subset_metadata(target,video)['videos'][video]
    obs=np.asarray(md['observations'])
    boxes=np.asarray([line.split(',')[2:6] for line in md['lines']],float)
    blocks=frame_index(obs)
    outcomes=defaultdict(Counter)
    for f in unit['frames'][:3]:
        path=Path(md['image_root'])/f'{f:06d}{".jpg" if target=="SportsMOT" else ".png"}'
        assert file_sha(path)==unit['images'][str(f)]
        with Image.open(path) as handle:
            image=np.asarray(handle.convert('RGB'))
        ref,valid,_,estimated=parts(image,boxes[blocks[f]])
        a=ref[:,valid].astype(float)
        a/=a.sum(-1,keepdims=True)
        for channel,gains in enumerate(((1.12,.92,1.),(.92,1.12,1.),(1.,.93,1.12))):
            cast=np.clip(image*np.asarray(gains)+.5,0,255).astype(np.uint8)
            other,same,_,cal=parts(cast,boxes[blocks[f]])
            np.testing.assert_array_equal(same,valid)
            b=other[:,same].astype(float)
            b/=b.sum(-1,keepdims=True)
            tv=.5*np.abs(a-b).sum(-1)
            flip=a.argmax(-1)!=b.argmax(-1)
            count=Counter(n=int(valid.sum()),raw_tv=tv[0].sum(),balanced_tv=tv[1].sum(),
                          raw_flips=int(flip[0].sum()),balanced_flips=int(flip[1].sum()))
            outcomes[channel,'all'].update(count)
            if estimated and cal:
                outcomes[channel,'both_valid'].update(count)
    assert not guard
    return target,len(unit['frames'][:3]),outcomes


def cast():
    guard=generation_guard()
    seal=OUT/'observed.json'
    source=read(seal)
    assert not source['gt'] and len(source['units'])==74
    with ProcessPoolExecutor(10) as pool:
        measures=list(pool.map(cast_unit,source['units'].items()))
    counts=Counter()
    total=defaultdict(Counter)
    for target,n,studies in measures:
        counts[target]+=n
        for (channel,scope),item in studies.items():
            total[target,channel,scope].update(item)
    rows=[]
    for (target,channel,scope),v in sorted(total.items()):
        n=v['n']
        rows.append([target,channel,scope,n,*[v[k]/n if n else None
                    for k in ('raw_tv','balanced_tv','raw_flips','balanced_flips')]])
    assert not guard and sum(counts.values())==222
    atomic_json(PUBLIC/(NAME+'_cast.json'),dict(gt=0,images=counts,source=file_sha(seal),rows=rows))
    print('paired photo-perturbation diagnostic',dict(counts),rows,flush=True)


def read_features(target,video,obs,first):
    provider=OUT/'pixels'/target/video/'sealed.json'
    master=read(OUT/'observed.json')
    assert not master['gt'] and master['units'][str(provider)]==file_sha(provider)
    sample=read(provider)
    archive=provider.with_name('samples.npz')
    assert not sample['gt'] and sample['data']==file_sha(archive)
    groups=frame_index(obs)
    offset=0
    recorded={}
    for frame in sample['frames']:
        nxt=offset+len(groups[frame])
        recorded[frame]=np.arange(offset,nxt)
        offset=nxt
    with np.load(archive) as data:
        np.testing.assert_array_equal(obs,data['obs'])
        counts=data['counts']
    assert offset==counts.shape[1]
    result,fit=temporal(obs,recorded,counts,FPS[target])
    cut,check=temporal(obs,recorded,counts,FPS[target],cutoff=first)
    early=obs[:,0]<=first
    np.testing.assert_array_equal(result[:,early],cut)
    assert [row for row in fit['history'] if row[0]<=first]==check['history']
    return result,fit,file_sha(provider)


def decode_unit(item):
    guard=generation_guard()
    c,r=item
    d,v,target=c['pair'],c['evaluated_video'],c['target']
    model,_,md,ids,obs,base,_,_=load_unit(d,v,r['parent'])
    pin=Path(r['parent']['folder'])/'predictions_seal.json'
    assert file_sha(pin)==r['parent_sha']
    cap=int((obs[:,0].max()+obs[:,0].min())//2)
    early=obs[:,0]<=cap
    storage=OUT/'predictions'/d/v
    start=perf_counter()
    if (storage/'sealed.json').exists():
        stamp=storage/'sealed.json'
        prior=read(stamp)
        assert not prior['gt'] and prior['source']==r['parent_sha']
        for task in prior['tasks']:
            verify_predictions(Path(task['folder']))
        return str(storage),file_sha(stamp),prior['tasks']
    data,fit,measure=read_features(target,v,obs,cap)
    mf=Path(c['temporal_queries'])
    assert file_sha(mf)==c['temporal_queries_sha256']
    q=read(mf)['queries']
    assert [x['query_id'] for x in q]==list(ids)
    specs=[parse(a['query_text']) for a in q]
    types=np.zeros(len(obs),int)
    legal=np.ones(base.shape,bool)
    if target=='KITTI-V2':
        types,_=typed_candidates(md['videos'][v])
        wanted=np.array([int(parse_v4_query_semantics([a['query_text']])[0]['ent']) for a in q])
        wanted=np.where(wanted<0,2,wanted)
        legal=wanted[:,None]==types
    native=native_scores(d,v,md)
    masks={}
    scrutiny={}
    def add(mode,pdf):
        result,support=membership(base,native,pdf,specs,legal)
        prefix,_=membership(base[:,early],native[:,early],pdf[early],specs,legal[:,early])
        np.testing.assert_array_equal(result[:,early],prefix)
        masks[mode]=result
        scrutiny[mode]=[int((result&~base).sum()),int((base&~result).sum())]
        return support
    for mode,pdf in zip(READOUTS,data,strict=True):
        support=add(mode,pdf)
    add('SHAM',permuted(data[-1],obs,types))
    adapt=masks['ADAPT']
    neutral=np.zeros_like(native)
    np.testing.assert_array_equal(top_count(adapt,support,native,adapt,obs),adapt)
    np.testing.assert_array_equal(top_count(base,neutral,native,base,obs),base)
    for name,rank,values,donor in [
        ('ADAPT_AT_PARENT',adapt,support,base),('PARENT_AT_ADAPT',base,neutral,adapt),
    ]:
        masks[name]=top_count(rank,values,native,donor,obs)
        prefix=top_count(rank[:,early],values[:,early],native[:,early],donor[:,early],obs[early])
        np.testing.assert_array_equal(masks[name][:,early],prefix)
    tasks=[dict(r['parent'],method='PARENT')]
    assert len(specs)==len(base)
    for mode,mask in masks.items():
        target_folder=storage/mode
        if np.array_equal(mask,base):
            tasks.append(dict(r['parent'],method=mode))
            continue
        seal_mask(target_folder,md,mask.ravel(),target=target,model=model,method=mode,GT_open_attempts=len(guard))
        verify_predictions(target_folder)
        tasks.append(dict(pair=d,video=v,method=mode,folder=str(target_folder)))
    assert not guard
    stamp=storage/'sealed.json'
    atomic_json(stamp,dict(gt=0,source=r['parent_sha'],measurement=measure,wall=perf_counter()-start,
                           budget=r['calls'],queries=len(specs),rules=sum(bool(x) for x,_ in specs),
                           simple=sum(only for _,only in specs),fit=fit,effects=scrutiny,tasks=tasks))
    return str(storage),file_sha(stamp),tasks


def decode():
    guard=generation_guard()
    original=CLOCK/'before_GT.json'
    pin=read(original)
    cmap={(c['pair'],c['evaluated_video']):c for c in cohort('full')}
    jobs=[]
    for path,h in pin['units'].items():
        name=Path(path)
        assert file_sha(name)==h
        r=read(name)
        assert not r['GT_open_attempts']
        jobs.append((cmap[r['direction'],r['video']],r))
    assert len(jobs)==148 and not pin['GT_open_attempts']
    start=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        output=list(pool.map(decode_unit,jobs))
    cases=[t for _,_,tasks in output for t in tasks]
    assert not guard and len(cases)==148*(len(MODES)+1)
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in output},tasks=cases,
                                        source=file_sha(original),wall=perf_counter()-start))
    print('six directions of hypotheses and paired controls sealed',len(cases),flush=True)


def attribution(pair):
    from scripts.a800_face_proxy_risk import truth

    path,checksum=pair
    base=Path(path)
    receipt=base/'sealed.json'
    assert file_sha(receipt)==checksum
    unit=read(receipt)
    assert not unit['gt']
    d,v=base.parent.name,base.name
    target=PAIRS[d][1]
    md=subset_metadata(target,v)
    y=truth(md,target,v)
    ref=mask_from_seal(Path(unit['tasks'][0]['folder']),md)
    changes={}
    touched=np.zeros_like(ref)
    for t in unit['tasks'][1:]:
        f=mask_from_seal(Path(t['folder']),md)
        changes[t['method']]=[int((f&y&~ref).sum()),int((ref&y&~f).sum()),
                              int((f&~y&~ref).sum()),int((ref&~y&~f).sum())]
        if t['method'] in READOUTS:
            touched|=f!=ref
    missed=y&~ref
    wrong=~y&ref
    coverage=[int(k.sum()) for k in (missed,wrong,touched,touched&missed,touched&wrong)]
    return d,v,changes,coverage


def report():
    path=OUT/'before_GT.json'
    master=read(path)
    assert not master['gt']
    o=official_part(path,OUT/'official.json')
    assert o['seal']==file_sha(path)
    with ProcessPoolExecutor(10) as pool:
        effects=list(pool.map(attribution,master['units'].items()))
    measured=read(OUT/'observed.json')
    cast_data=read(PUBLIC/(NAME+'_cast.json'))
    assert not cast_data['gt'] and cast_data['source']==file_sha(OUT/'observed.json')
    geom=defaultdict(Counter)
    for f,h in measured['units'].items():
        file=Path(f)
        assert file_sha(file)==h
        z=read(file)
        geom[z['target']].update(videos=1,images=len(z['frames']),seconds=z['wall'],
               balanced=sum(r[3] for r in z['readouts']),supports=sum(r[2] for r in z['readouts']))
    table_rows=[]
    diff=[]
    cuts=[]
    results={}
    scopes=[]
    reference=[]
    errors=[]
    reach=[]
    physical_feedback=[]
    equal=read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    full=read(PUBLIC/'face_full_budget_fixed4800_20261201.json')['results']
    preds=('PARENT',*MODES)
    for d,(_,target) in PAIRS.items():
        unit=[read(Path(file)/'sealed.json') for file in master['units'] if Path(file).parent.name==d]
        tasks=[t for t in master['tasks'] if t['pair']==d]
        scores,stats={},{}
        by_cluster=defaultdict(lambda:defaultdict(lambda:np.zeros((2,19))))
        base_metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
        for mode in preds:
            tt=[t for t in tasks if t['method']==mode]
            assert len(tt)==len(unit)
            scores[mode]=result(tt)
            errors.append(abs(scores[mode]['HOTA']-aggregates(tt)))
            table_rows.append([d,mode,*[scores[mode][x] for x in base_metrics]])
        for mode in ('PARENT','FIXED','ADAPT','SHAM'):
            for t in [z for z in tasks if z['method']==mode]:
                vid=t['video']
                cluster=vid.rsplit('_c',1)[0] if target=='SportsMOT' else vid
                by_cluster[cluster][mode]+=official([t])
        for mode in MODES:
            a=np.sum([s[mode] for p,_,s,_ in effects if p==d],axis=0)
            stats[mode]=a.tolist()
            cuts.append([d,mode,*a.tolist()])
        reach.append([d,*np.sum([r for p,_,_,r in effects if p==d],axis=0).tolist()])
        assert scores['ADAPT_AT_PARENT']['rows']==scores['PARENT']['rows']
        assert scores['PARENT_AT_ADAPT']['rows']==scores['ADAPT']['rows']
        intervals_dir={m:intervals(by_cluster,'ADAPT',m,target=='KITTI-V2') for m in ('PARENT','FIXED','SHAM')}
        results[d]=dict(scores=scores,membership=stats,intervals=intervals_dir,
                        budget=sum(x['budget'] for x in unit),queries=sum(x['queries'] for x in unit))
        same=equal[d]['metrics'][equal[d]['strongest']]['HOTA']
        single=full[d]['metrics']['FIXED4800_SOFT_KD_SINGLE_FULL']['HOTA']
        all_calls=max(full[d]['metrics'][m]['HOTA'] for m in ('FIXED4800_SOFT_KD_FACE_FULL','FIXED4800_POOLED_FACE_FULL',
                                                            'FIXED4800_SOFT_KD_SINGLE_FULL'))
        h=scores['ADAPT']['HOTA']
        reference.append([d,same,h-same,single,h-single,all_calls,h-all_calls])
        scopes.append([d,len(unit),sum(z['queries'] for z in unit),sum(z['rules'] for z in unit),sum(z['simple'] for z in unit),
                        *np.sum([z['fit']['updates'] for z in unit],axis=0).tolist()])
        forecasters=np.sum([z['fit']['brier_sums'] for z in unit],axis=0)
        total=np.sum([z['fit']['updates'] for z in unit],axis=0)
        for j,region in enumerate(('上区','下区','主体')):
            n=int(total[j])
            physical_feedback.append([d,region,n,*[float(x/n) if n else None for x in forecasters[:,j]]])
        diff.append([d,*[scores['ADAPT']['HOTA']-scores[m]['HOTA'] for m in ('PARENT','FIXED','SHAM')],
                     ci(intervals_dir['PARENT']['ci95']),
                     scores['ADAPT_AT_PARENT']['HOTA']-scores['PARENT']['HOTA']])
    assert sum(x['budget'] for x in results.values())==14038 and sum(x['queries'] for x in results.values())==3506
    mean={m:float(np.mean([row['scores'][m]['HOTA'] for row in results.values()])) for m in preds}
    passed=mean['ADAPT']-mean['PARENT']>=.5 and sum(r[1]>0 for r in diff)>=4 and mean['ADAPT']>max(mean['FIXED'],mean['SHAM'])
    reference.append(['六向等权',*np.mean([r[1:] for r in reference],axis=0).tolist()])
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=results,means=mean,advance=bool(passed),effects=diff,scope=scopes,
                images=geom,gt=0,new_teacher=0,new_gpu=0,seal=file_sha(path),official=o['official'],
                measurement_wall=measured['wall'],decode_wall=master['wall'],controls=reference,
                max_hota_reproduction_error=max(errors),counterfactual_member_reach=reach,
                prior_photo_forecast=physical_feedback,cast_diagnostics=cast_data))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 颜色恒常性是否提供了独立数字证据',
        '全 148 个方向–视频、3,506 条表达，74 个物理视频的过去与当前图像。'
        f'原 14,038 个教师名额继续计入，新增教师与 GPU 调用为 0。ADAPT 晋级{"通过" if passed else "未通过"}。',
        table(['方向','读出',*base_metrics],table_rows),
        table(['方法','六向平均 HOTA'],list(mean.items())),
        table(['方向','ADAPT − 父','ADAPT − FIXED','ADAPT − SHAM','相对父 95% CI','同父人数排序差'],diff),
        table(['方向','同费最强','ADAPT − 同费','满费单框','ADAPT − 满费单框','满费最强','ADAPT − 满费最强'],reference),
        table(['方向','方法','真恢复','真损失','新增误选','消除误选'],cuts),
        table(['方向','父漏选','父误选','四种独立读出覆盖单元','可触及漏选','可触及误选'],reach),
        '覆盖集合取 RAW、NORMALIZED、FIXED 与 ADAPT 改动的并集，逐行检测旧错项。'
        '它是完美选择这些变化时的候选成员修正容量，不给出 HOTA 上界。',
        table(['方向','单元','表达','可解析','可增选','上区反馈','下区反馈','主体反馈'],scopes),
        table(['目标','真实物理视频','实际采样帧','可校正帧','区域实际测量','CPU 工作者秒'],[
            [k,*[v[x] for x in ('videos','images','balanced','supports','seconds')]] for k,v in sorted(geom.items())]),
        table(['方向','身体区','复核区域数','上一观测 Brier','固定历史 Brier','递归 Brier'],physical_feedback),
        table(['目标','色偏','范围','区域','原像素 TV','白平衡 TV','原主色变化率','白平衡主色变化率'],[
            r for r in cast_data['rows'] if r[2]=='all']),
        'Sports 按原录像聚类，KITTI 仅点估计。'
        '白平衡参考是场景像素近似，随后像素的验证仍受同一颜色词表影响。'
        '只在予以区别的衣着颜色或外观名词上测量，不把它当作运动、角色或身份的直接证据。',
        '[事前协议](face_colour_constancy_protocol_20261202.md) · [机器表](face_colour_constancy_20261202.json)',
    ])+'\n')
    print('all directions evaluated',mean,diff,'advance',bool(passed),flush=True)


def reach_oracle_unit(entry):
    from scripts.a800_face_proxy_risk import truth

    root,checksum=entry
    source=Path(root)/'sealed.json'
    assert file_sha(source)==checksum
    z=read(source)
    assert not z['gt']
    d,v=source.parent.parent.name,source.parent.name
    model,target=PAIRS[d]
    md=subset_metadata(target,v)
    tasks={q['method']:q for q in z['tasks']}
    parent=Path(tasks['PARENT']['folder'])
    assert file_sha(parent/'predictions_seal.json')==z['source']
    base=mask_from_seal(parent,md)
    reachable=np.zeros_like(base)
    for m in READOUTS:
        f=Path(tasks[m]['folder'])
        verify_predictions(f)
        reachable|=mask_from_seal(f,md)!=base
    y=truth(md,target,v)
    ideal=np.where(reachable,y,base)
    count=int(np.count_nonzero(reachable&(y!=base)))
    assert np.count_nonzero(ideal!=base)==count
    folder=OUT/'oracle'/d/v
    receipt=folder/'predictions_seal.json'
    if receipt.exists():
        got=read(receipt)
        assert got['status']=='SEALED_ORACLE_AFTER_GT' and got['claim_sha']==checksum
        np.testing.assert_array_equal(mask_from_seal(folder,md),ideal)
    else:
        seal_mask(folder,md,ideal.ravel(),target=target,model=model,method='EDIT_ORACLE',
                  status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                  extra=dict(offline_oracle_uses_GT=True,claim_sha=checksum))
    return dict(pair=d,video=v,method='EDIT_ORACLE',folder=str(folder),prediction_sha=file_sha(receipt),fixed=count)


def oracle():
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    master=OUT/'before_GT.json'
    begin=perf_counter()
    base=read(master)
    assert not base['gt'] and len(base['units'])==148
    with ProcessPoolExecutor(12) as pool:
        predictions=list(pool.map(reach_oracle_unit,base['units'].items()))
    seal=OUT/'oracle'/'sealed.json'
    atomic_json(seal,dict(tasks=predictions,source=file_sha(master),oracle_uses_GT=True,
                          wall=perf_counter()-begin))
    assert all(file_sha(Path(t['folder'])/'predictions_seal.json')==t['prediction_sha'] for t in predictions)
    start=perf_counter()
    with ProcessPoolExecutor(14) as pool:
        graded=list(pool.map(oracle_evaluate,predictions))
    official=OUT/'oracle'/'official.json'
    atomic_json(official,dict(seal=file_sha(seal),outputs={f:file_sha(Path(f)/'official_completion.json') for f in graded},
                              wall=perf_counter()-start,oracle_uses_GT=True))
    reference=read(PUBLIC/(NAME+'.json'))
    rows=[]
    details={}
    differences=[]
    for d in PAIRS:
        part=[q for q in predictions if q['pair']==d]
        a=full_metrics(part)
        err=abs(aggregates(part)-a['HOTA'])
        assert err<1e-9
        parent=reference['results'][d]['scores']['PARENT']['HOTA']
        rows.append([d,parent,a['HOTA'],a['HOTA']-parent,a['DetA'],a['AssA'],sum(q['fixed'] for q in part)])
        details[d]=dict(metrics=a,metric_error=err)
        differences.append(a['HOTA']-parent)
    atomic_json(PUBLIC/(NAME+'_oracle.json'),dict(rows=rows,metrics=details,oracle_uses_GT=True,
                 seal=file_sha(seal),evaluation=file_sha(official),mean_delta=float(np.mean(differences))))
    (PUBLIC/(NAME+'_oracle.md')).write_text('\n\n'.join([
        '# 在已触及的候选上用完美编辑能补回多少',
        '【ORACLE，仅诊断】六个方向的全部 148 个单元。只纠正四种物理读出实际改动的行。'
        '保持其余父名单，固定 MOT 框与轨迹 ID。生成使用了事后 GT，随后封存才做官方 TrackEval。',
        table(['方向','父 HOTA','理想编辑 HOTA','增量','DetA','AssA','修正成员'],rows+
              [['六向等权',*np.mean([r[1:6] for r in rows],axis=0).tolist(),sum(r[6] for r in rows)]]),
        '这是给定编辑范围内的成员错误最优读出，追踪 HOTA 仍由官方评测定义。'
        '该诊断不能产生可部署的选择器，也不能改变物理方法的晋级规则。',
        '[原方案及观察诊断](face_colour_constancy_20261202.md) · [预注册与补记](face_colour_constancy_protocol_20261202.md)',
    ])+'\n')
    print('fixed reach oracle',rows,'mean delta',float(np.mean(differences)),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','collect','cast','decode','report','oracle'))
    globals()[parser.parse_args().stage]()
