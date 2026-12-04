"""Measure when a paid direct answer can safely be held on a fixed track."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_query_scope_coverage as focus
from scripts import a800_face_kitti_camera_relay as relay

OUT = Path('/dev/shm/face_verified_evidence_lifetime_20261204')
PROTO = OUT/'PROTOCOL.md'
METHODS = ('HOLD10','HOLD2','STATE','VERIFIED','STATE_FIXED','VERIFIED_FIXED')
ORACLES = ('ORACLE_HOLD2','ORACLE_STATE')
shared,review,gaze,run = focus.shared,focus.review,focus.gaze,focus.run
read,write,pin,verify,sha = focus.read,focus.write,focus.pin,focus.verify,focus.sha
REASONS = ('side','motion','occlusion')


def geometry(obs, boxes, width, speed=None):
    floor = .5*width
    dead = .025*width
    sides = np.where(boxes[:,0]+boxes[:,2]<floor-dead,-1,
                     np.where(boxes[:,0]>floor+dead,1,0)).astype(np.int8)
    motion = np.zeros(len(obs),np.int8)
    if speed is not None:
        s,e = speed
        motion[(s-e)>.45]=1
        motion[(s+e)<.12]=-1
    size = np.maximum(1.,boxes[:,2:4])
    center = boxes[:,:2]+.5*size
    stable_side = np.zeros_like(sides)
    stable_motion = np.zeros_like(motion)
    high = np.zeros(len(obs),bool)
    dxy = np.zeros_like(center)
    old = {}
    before = None
    for f,ids in gaze.by_frame(obs).items():
        lo = boxes[ids,:2]
        hi = lo + size[ids]
        inter = np.maximum(0,np.minimum(hi[:,None,:],hi[None,:,:])
                                -np.maximum(lo[:,None,:],lo[None,:,:])).prod(axis=2)
        area = size[ids].prod(1)
        iou = inter/(area[:,None]+area[None,:]-inter)
        np.fill_diagonal(iou,0.)
        crowd = iou.max(axis=0)>=.25
        here = {int(obs[i,1]):int(i) for i in ids}
        if before is not None and f==before+1:
            for n,(k,i) in enumerate(here.items()):
                if k not in old:
                    continue
                j = old[k]
                if sides[j]==sides[i]:
                    stable_side[i]=sides[i]
                if motion[j]==motion[i]:
                    stable_motion[i]=motion[i]
                dxy[i]=center[i]-center[j]
                drift=np.linalg.norm((dxy[i]-dxy[j])/((size[i]+size[j])/2))
                stretch=np.max(np.abs(np.log(size[i]/size[j])))
                high[i]=crowd[n] and (drift>.4 or stretch>np.log(1.5))
        old,before=here,f
    return stable_side,stable_motion,high


def cause(q, indices, readouts, attrs):
    side,motion,occlusion = readouts
    a = attrs[q]
    st = indices[0]
    changes = []
    for name,can,val in (('side',a['side'],side),('motion',a['mot'],motion)):
        if can and val[st]:
            later = np.flatnonzero(val[indices]==-val[st])
            if len(later):
                changes.append((int(later[0]),name))
    later=np.flatnonzero(occlusion[indices[1:]])
    if len(later):
        changes.append((int(later[0]+1),'occlusion'))
    return min(changes,key=lambda x:(x[0],REASONS.index(x[1]))) if changes else (len(indices),'')


def tracks(obs):
    by_track = defaultdict(list)
    for p,(_,k) in enumerate(obs):
        by_track[int(k)].append(p)
    return {k:np.asarray(v,dtype=int) for k,v in by_track.items()}


def scopes(obs, tape, roots, sensors, attrs, fps):
    # Future row indices only delimit committed intervals when replaying the stream.
    # A root at t does not influence any earlier frame or any earlier certification.
    ids = tracks(obs)
    occurrence = defaultdict(dict)
    root_times = defaultdict(list)
    for t,row in roots.items():
        for a in row:
            root_times[a].append(t)
    for t,q,k,p in tape:
        assert (q,k) not in roots.get(t,{})
        assert t not in occurrence[q,k]
        occurrence[q,k][t] = p
    records=[]
    for (q,k),line in occurrence.items():
        j=ids[k]
        time=obs[j,0]
        breaks=np.r_[np.flatnonzero(np.diff(time)!=1)+1,len(time)]
        arrivals=sorted(line)
        booked=sorted(root_times[q,k])
        for n,t in enumerate(arrivals):
            i=int(np.searchsorted(time,t))
            assert time[i]==t
            next_check=int(np.searchsorted(booked,t,side='right'))
            next_original=booked[next_check] if next_check<len(booked) else np.inf
            next_new=arrivals[n+1] if n+1<len(arrivals) else np.inf
            physical=int(breaks[np.searchsorted(breaks,i,side='right')])
            final=min(t+10*fps,next_original,next_new)
            end=min(int(np.searchsorted(time,final)),physical)
            short=min(int(np.searchsorted(time,t+2*fps)),end)
            trigger,reason=cause(q,j[i:end],sensors,attrs)
            verify_at=int(final) if final==next_original and np.searchsorted(time,final)==end and end<physical else None
            records.append((t,q,k,float(line[t]),i,end,short,i+trigger,reason,verify_at))
    return sorted(records)


def render_records(obs, base, raw, attrs, root, true_original, records, fixed=True):
    where=tracks(obs)
    book=defaultdict(list)
    pending=defaultdict(list)
    for entry in records:
        t,q,k,p,lo,hi,fast,stop,why,validate=entry
        if review.label(p) and why:
            indices=where[k]
            book[int(obs[indices[stop],0])].append(entry)
            if validate is not None and (q,k) in true_original.get(validate,{}):
                pending[validate].append(entry)
    prior=defaultdict(lambda:np.zeros(2))
    bytrack=defaultdict(lambda:np.zeros(2))
    accepted=set()
    used=set()
    stats=Counter()
    events=[(t,False,entry) for t,rows in book.items() for entry in rows]
    events.extend((t,True,entry) for t,rows in pending.items() for entry in rows)
    for t,later,entry in sorted(events):
        at,q,k,p,lo,hi,fast,stop,why,validate=entry
        mode=why,review.label(p)
        if not later:
            nz,delta=prior[mode]-bytrack[mode,k]
            if nz>=5 and delta>0:
                accepted.add((at,q,k))
                stats[why+'_verified']+=1
            stats[why+'_trigger']+=1
            continue
        address=q,k
        term=mode,k
        if address in used or term in used:
            continue
        used.update((address,term))
        r=where[k]
        j=r[hi]
        assert obs[j,0]==t
        outcome=true_original[t][address]
        improvement=(p-outcome)**2-(float(expit(raw[q,j]))-outcome)**2
        value=np.array([1.,improvement])
        prior[mode]+=value
        bytrack[mode,k]+=value
        stats[why+'_checks']+=1
        stats[why+'_loss_reduction']+=float(improvement)
    out={a:base.copy() for a in METHODS[:4]}
    signs={a:np.zeros(base.shape,np.int8) for a in ('STATE','VERIFIED')}
    for t,q,k,p,lo,hi,fast,stop,why,check in records:
        label=review.label(p)
        if not label:
            continue
        for a,limit in zip(METHODS[:4],(hi,fast,stop,stop if (t,q,k) in accepted else hi),strict=True):
            js=where[k][lo:limit]
            out[a][q,js]=label>0
            if a in signs:
                signs[a][q,js]=label
            stats[a+'_edits_possible']+=len(js)
    if fixed:
        for a,sig in signs.items():
            mask=out[a+'_FIXED']=base.copy()
            for f,ids in gaze.by_frame(obs).items():
                root_lock=defaultdict(set)
                for q,k in root.get(f,{}):
                    root_lock[q].add(k)
                for q in np.flatnonzero(sig[:,ids].any(axis=1)):
                    locked=np.isin(obs[ids,1],list(root_lock[q]))
                    mask[q,ids]=review.atoms.edit_count(base[q,ids],locked,sig[q,ids],raw[q,ids],obs[ids,1])
    return out,stats


def contract():
    obs=np.array([[1,1],[2,1],[3,1],[4,1],[6,1]])
    xs=(np.array([-1,-1,1,1,1]),np.zeros(5,int),np.zeros(5,bool))
    semantic=[dict(side=1,mot=0)]
    old={4:{(0,1):.2}}
    tape=[(1,0,1,.96)]
    ledger=scopes(obs,tape,old,xs,semantic,2)
    assert ledger==[(1,0,1,.96,0,3,3,2,'side',4)]
    a,s=render_records(obs,np.zeros((1,5),bool),np.zeros((1,5)),semantic,old,old,ledger)
    assert a['STATE'].tolist()==[[True,True,False,False,False]]
    assert a['HOLD10'].tolist()==[[True,True,True,False,False]]
    assert a['VERIFIED'].tolist()==a['HOLD10'].tolist() and s['side_checks']==1
    assert not a['STATE_FIXED'].any()
    print('PASS semantic crossing, delayed calibration, direct lock and held counts',flush=True)


def read_state(target,md,obs,v,source):
    video=md['videos'][v]
    ext='.jpg' if target=='SportsMOT' else '.png'
    path=Path(video['image_root'])/f'{int(obs[0,0]):06d}{ext}'
    with Image.open(path) as frame:
        width=frame.width
    boxes=np.asarray([line.split(',')[2:6] for line in video['lines']],float)
    speed=None
    if source:
        s=verify(source['seal'])
        assert not s['GT_open_attempts']
        file,digest=source['npz']
        assert sha(Path(file))==s['data']==digest
        with np.load(file) as vec:
            np.testing.assert_array_equal(vec['obs'],obs)
            speed=vec['signals'][1,2:]
    return geometry(obs,boxes,width,speed)


def unit(args):
    old,dividend,sealed_sensor=args
    guard=gaze.generation_guard()
    opt=verify(old)
    funds=verify(dividend)
    k=opt['key']
    assert k==funds['key'] and not (opt['GT_open_attempts'] or funds['GT_open_attempts'])
    root,target,md,obs,base,other,book=shared.model_inputs(k,opt)
    d,v=k.split('/')
    raw=review.atoms.margin_cube(target,gaze.PAIRS[d][0],md,v)
    attrs=parse_v4_query_semantics([q['query_text'] for q in md['episodes']])
    fps=review.archive.FPS[target]
    roots=review.original_replies(book,md)
    qmap={r['expression_id']:q for q,r in enumerate(md['episodes'])}
    direct=defaultdict(dict)
    for a in book['book']:
        direct[a['frame_id']][qmap[a['query_id']], int(a['track_id'])]=a['probability']
    xs=read_state(target,md,obs,v,sealed_sensor)
    physical=tracks(obs)
    # Retain candidates with an actual parent answer. Same-time exact measurements supersede extras.
    actual=[(r['frame'],q,k,p) for r in verify(funds['data']) for q,k,p in r['answers']
            if (q,k) not in roots.get(r['frame'],{})]
    plan=[(int(t),q,r['COVERAGE']['track'],.5) for t,r in opt['schedule'].items()
          for q in r['COVERAGE']['queries']]
    real=scopes(obs,actual,roots,xs,attrs,fps)
    diagnostics=scopes(obs,plan,roots,xs,attrs,fps)
    masks,changes=render_records(obs,base,raw,attrs,roots,direct,real)
    short=obs[:,0]<=opt['mid']
    prefix_sensors=tuple(v[short] for v in xs)
    sub=obs[short]
    trust=lambda x:[a for a in x if a[0]<=opt['mid']]
    rshort=scopes(sub,trust(actual),roots,prefix_sensors,attrs,fps)
    dshort=scopes(sub,trust(plan),roots,prefix_sensors,attrs,fps)
    shortened,_=render_records(sub,base[:,short],raw[:,short],attrs,roots,direct,rshort)
    for m,x in masks.items():
        np.testing.assert_array_equal(x[:,short],shortened[m])
    last={k:int(short[idx].sum()) for k,idx in physical.items()}
    def status(ledger):
        return {r[:3]:(r[4],min(r[5],last[r[2]]),min(r[6],last[r[2]]),min(r[7],last[r[2]]))
                for r in trust(ledger)}
    assert status(diagnostics)==status(dshort)
    where=OUT/'tracking'/'masks'/k
    old_task= root['tasks']['COVER_FIXED']
    sq=root['pins']['COVER_FIXED']
    tasks={'BASE':old_task}
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=sq)
    for name,x in masks.items():
        tasks[name]=(run.official.compact.save_mask(where/name,md,x.ravel(),card,name,old_task)
                     if not np.array_equal(x,base) else old_task)
    stash=where/'lifetimes.json'
    write(stash,dict(rows=diagnostics,actual_count=len(real),receipt_count=sum(len(r['answers']) for r in verify(funds['data'])),
                     plan=old,sensor=sealed_sensor,base=sq))
    assert not guard
    return run.official.seal(where,dict(key=k,tasks=tasks,audit=dict(trace=pin(stash),notes=changes,
                cost=funds['cost'],counts={},funds=dividend,prefix=True)))


def generate():
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    plan=focus.OUT/'plan.json'
    evidence=review.native.OUT/'evidence.json'
    raw_seal=relay.OUT/'before_GT.json'
    a,b,c=map(read,(plan,evidence,raw_seal))
    assert not any(z['GT_open_attempts'] for z in (a,b,c))
    assert len(a['units'])==len(b['units'])==148 and b['passed']
    cameras={}
    for file,h in c['sensors'].items():
        doc=verify((file,h))
        x=Path(file)
        cameras[x.parent.name]=dict(seal=(file,h),npz=(str(x.with_name('motion.npz')),doc['data']))
    assert len(cameras)==4
    jobs=[(r,b['units'][k],cameras.get(k.split('/')[1]) if k[:2] in ('C2','C5') else None)
          for k,r in a['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(unit,jobs))
    assert not guard and len(units)==148
    write(OUT/'tracking'/'before_GT.json',dict(units=units,sources=dict(map(pin,(plan,evidence,raw_seal,PROTO))),
          GT_open_attempts=0,totals=dict(videos=148,queries=3506),seconds=perf_counter()-start))
    print('SEALED LIFETIME READOUT AND ORACLE SUPPORT',flush=True)


def diagnostic_one(args):
    from scripts.a800_face_proxy_risk import truth

    receipt,old=map(verify,args)
    k=receipt['key']
    assert k==old['key'] and not receipt['GT_open_attempts']
    exposure=verify(receipt['audit']['trace'])
    plan=verify(exposure['plan'])
    origin,target,md,obs,base,_,_=shared.model_inputs(k,plan)
    d,v=k.split('/')
    true=truth(md,target,v)
    column=tracks(obs)
    physical=true.any(0)
    primitive=parse_v4_query_semantics([q['query_text'] for q in md['episodes']])
    fps=review.archive.FPS[target]
    stats=Counter()
    masks={a:base.copy() for a in ORACLES}
    uncut=base.copy()
    for t,q,k0,p,lo,hi,short,stop,why,checked_at in exposure['rows']:
        js=column[k0][lo:hi]
        label=bool(true[q,js[0]])
        labels=true[q,js]
        flip=labels!=label
        initially=physical[js[0]]
        attrs=primitive[q]
        tags=['ALL','side' if attrs['side'] else 'no_side','motion' if attrs['mot'] else 'no_motion',
              'human' if attrs['ent']<0 else 'vehicle' if attrs['ent']>0 else 'other',
              'anchor_yes' if label else 'anchor_no']
        if initially:
            stable=physical[js]
        else:
            stable=np.zeros(len(js),bool)
        for tag in tags:
            stats[tag+'/addresses']+=1
            stats[tag+'/rows']+=len(js)
            stats[tag+'/flipped']+=int(flip.sum())
            stats[tag+'/flipped_assoc']+=int((flip&stable).sum())
            for start,end in ((0,1),(1,2),(2,5),(5,10)):
                region=flip[start*fps:end*fps]
                stats[f'{tag}/age{start}/rows']+=len(region)
                stats[f'{tag}/age{start}/flipped']+=int(region.sum())
        relative=stop-lo
        if why:
            head,tail=flip[:relative],flip[relative:]
            stats[why+'/events']+=1
            stats[why+'/old_already_wrong']+=bool(head.any())
            stats[why+'/later_flip']+=bool((not head.any()) and tail.any())
            stats[why+'/no_flip']+=bool(not flip.any())
            stats[why+'/saved_error']+=int((tail & (base[q,js[relative:]]!=label)).sum())
            stats[why+'/lost_correction']+=int((~tail & (base[q,js[relative:]]!=label)).sum())
        masks['ORACLE_HOLD2'][q,column[k0][lo:short]]=label
        masks['ORACLE_STATE'][q,column[k0][lo:stop]]=label
        uncut[q,js]=label
    stamp=old['pins']['COVERAGE_AT_PURCHASE']
    old_stamp=run.official.stamp_for(old['tasks']['COVERAGE_AT_PURCHASE'])
    assert sha(old_stamp)==stamp
    former=read(old_stamp)
    expected=list(run.official.compact.canonical_rows(md,uncut.ravel()))
    status=former.get('status')
    if status=='SEALED_ORACLE_AFTER_GT':
        assert former['offline_oracle_uses_GT']
        assert all(sha(Path(a['prediction_path']))==a['prediction_sha256'] for a in former['episodes'])
        actual=[dict(video=a['video'],expression=a['expression'],rows=a['selected_rows'],
                     sha=a['prediction_sha256']) for a in former['episodes']]
        assert actual==expected
    else:
        np.testing.assert_array_equal(uncut,
                  run.official.fair.source_mask(old['tasks']['COVERAGE_AT_PURCHASE'],stamp,md))
    methods={'BASE':origin['tasks']['COVER_FIXED'],
             'ORACLE_HOLD10':old['tasks']['COVERAGE_AT_PURCHASE']}
    sealed={'BASE':origin['pins']['COVER_FIXED'],'ORACLE_HOLD10':stamp}
    for a,x in masks.items():
        stats[a+'/recovered']=int((x&~base&true).sum())
        stats[a+'/false_added']=int((x&~base&~true).sum())
        stats[a+'/lost']=int((~x&base&true).sum())
        stats[a+'/fp_removed']=int((~x&base&~true).sum())
        if np.array_equal(x,uncut):
            methods[a],sealed[a]=methods['ORACLE_HOLD10'],stamp
            continue
        if np.array_equal(x,base):
            methods[a],sealed[a]=methods['BASE'],sealed['BASE']
            continue
        folder=OUT/'oracle'/receipt['key']/a
        gaze.seal_mask(folder,md,x.ravel(),target=target,model=gaze.PAIRS[d][0],method=a,
                       GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                       extra=dict(offline_oracle_uses_GT=True,support_sha=receipt['audit']['trace'][1]))
        methods[a]=dict(folder=str(folder),method=a,pair=d,video=v)
        sealed[a]=sha(folder/'predictions_seal.json')
    f=OUT/'oracle'/receipt['key']/'seal.json'
    write(f,dict(key=receipt['key'],tasks=methods,pins=sealed,stats=stats,offline_oracle=True))
    return receipt['key'],pin(f)


def cut():
    source=OUT/'tracking'/'before_GT.json'
    history=focus.OUT/'before_eval.json'
    actual,original=map(read,(source,history))
    assert not actual['GT_open_attempts'] and original['offline_oracle_uses_GT']
    prior=original['units']
    jobs=[(s,prior[verify(s)['key']]) for s in actual['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        units=dict(pool.map(diagnostic_one,jobs))
    assert len(units)==148
    write(OUT/'before_oracle_eval.json',dict(units=units,pins=dict(map(pin,(source,history,PROTO))),offline_oracle=True))
    print('SEALED THREE TEMPORAL ORACLES',flush=True)


def eval_oracles():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_dividend_neighbors import uncached_oracle

    inputs=OUT/'before_oracle_eval.json'
    z=read(inputs)
    assert z['offline_oracle'] and all(sha(Path(f))==h for f,h in z['pins'].items())
    units={k:verify(s) for k,s in z['units'].items()}
    local,baseline={},{}
    for a in units.values():
        assert a['offline_oracle']
        for method,b in a['tasks'].items():
            p=Path(b['folder'])
            assert sha(run.official.stamp_for(b))==a['pins'][method]
            (local if p.is_relative_to(OUT) else baseline)[p]=b
    with ProcessPoolExecutor(24) as pool:
        files={x:sha(Path(x)/'official_completion.json') for x in pool.map(uncached_oracle,local.values())}
    metrics,detail={},defaultdict(Counter)
    baseline_source=read(focus.OUT/'RESULT.json')['metrics']
    with TemporaryDirectory(prefix='face-kind-of-expiry-',dir='/dev/shm') as folder:
        reuse={}
        for p,a in baseline.items():
            anchor=run.official.stamp_for(a)
            if read(anchor).get('offline_oracle_uses_GT'):
                uncached_oracle(a)
                reuse[p]=a
                continue
            item=run.official.compact.rehydrate(a,Path(folder)/sha(anchor)[:16])
            if anchor.name=='packed.json':
                assert run.official.context.balance.restore_official(a,item)
            reuse[p]=item
        for d in gaze.PAIRS:
            chosen=[v for k,v in units.items() if k.startswith(d+'/')]
            row={}
            for a in ('BASE','ORACLE_HOLD10',*ORACLES):
                tasks=[reuse.get(Path(x['tasks'][a]['folder']),x['tasks'][a]) for x in chosen]
                row[a],_,error=result(tasks)
                assert error==0.
            assert abs(row['ORACLE_HOLD10']['HOTA']-baseline_source[d]['COVERAGE_AT_PURCHASE']['HOTA'])<1e-10
            metrics[d]=row
            for x in chosen:
                detail[d].update(x['stats'])
    return dict(metrics=metrics,details=detail,proofs=files,source=pin(inputs),exact_recompute_error=0.,
                means={a:float(np.mean([v[a]['HOTA'] for v in metrics.values()]))
                       for a in ('BASE','ORACLE_HOLD10',*ORACLES)})


def evaluate():
    t0=perf_counter()
    dst=OUT/'tracking'
    p=dst/'before_GT.json'
    source=read(p)
    assert not source['GT_open_attempts'] and len(source['units'])==148
    r=run.official.evaluate(dst,methods=METHODS,expected_units=148,
         comparisons=[(a,'HOLD10') for a in METHODS[1:]]+[('HOLD10','BASE')],
         aggregate_existing=(dst/'official_receipts.json').exists())
    aux=eval_oracles()
    actual=r['metrics']['native']
    mean={m:float(np.mean([v[m]['HOTA'] for v in actual.values()])) for m in ('BASE',*METHODS)}
    grades={m:dict(delta=mean[m]-mean['HOLD10'],
                   positive=sum(v[m]['HOTA']>v['HOLD10']['HOTA'] for v in actual.values()),
                   losses=sum(v[m]['HOTA']<v['BASE']['HOTA'] for v in actual.values())) for m in ('STATE','VERIFIED')}
    for q in grades.values():
        q['pass']=q['delta']>=.25 and q['positive']>=4 and not q['losses']
    events=defaultdict(Counter)
    total=Counter()
    for a,x in r['audits'].items():
        events[a.split('/')[1]].update(x['notes'])
        total.update(x['cost'])
    write(OUT/'RESULT.json',dict(actual=r,means=mean,grades=grades,events=events,costs=total,
              oracle=aux,phase=perf_counter()-t0,prediction=pin(p)))
    print('REAL CAUSAL LIFETIME',mean,grades,'DIAGNOSTIC',aux['means'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase')
    globals()[parser.parse_args().phase]()
