"""Learn relative evidence on the frozen F25 tape before the roster is selected."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.special import expit

import a800_face_continuous_evidence as previous

OUT = Path('/dev/shm/face_pairwise_readout_20261204')
read, write, pin, verify, sha = previous.read, previous.write, previous.pin, previous.verify, previous.sha
gaze, official, main = previous.gaze, previous.official, previous.main
project = previous.parent.project_framewise
OPPONENTS = previous.parent.OPPONENTS
ARMS = ('LOCAL_AT_P', 'STREAM_AT_P', 'STREAM_RECENT_AT_P')
METHODS = ('P_NATIVE','P_AT_P','FIXED_AT_P','RECURSIVE_AT_P',*ARMS,'STREAM_NATIVE',
           *[x for name in OPPONENTS for x in (name,name+'_AT_P','STREAM_AT_'+name)])
LABELS = ('FIXED','POINTWISE','LOCAL','STREAM','STREAM_RECENT')
REG = 4*np.eye(4)


def empty():
    return np.zeros((4,5))


def pair_key(i,j):
    return (i,j) if i<j else (j,i)


class Evidence:
    def __init__(self):
        self.total = empty()
        self.by_track = defaultdict(empty)
        self.by_pair = defaultdict(empty)

    def insert(self,i,j,stat):
        self.total += stat
        self.by_track[i] += stat
        self.by_track[j] += stat
        self.by_pair[pair_key(i,j)] += stat

    def drop(self,i,j=None):
        result = self.total - self.by_track[i]
        if j is not None:
            result -= self.by_track[j]
            result += self.by_pair[pair_key(i,j)]
        return result


def preference(p,q):
    p,q = np.clip([p,q],.01,.99)
    positive,negative=p*(1-q),q*(1-p)
    return positive/(positive+negative), positive+negative


def observation(delta, fixed_margin, y, quality):
    baseline = expit(np.clip(fixed_margin,-8.,8.))
    curvature = max(.05,baseline*(1-baseline))
    return quality*np.column_stack((curvature*np.outer(delta,delta), delta*(y-baseline)))


def correction(stats):
    h = stats[..., :4] + REG
    g = stats[..., 4:5]
    return np.clip(np.linalg.solve(h,g)[...,0],-.75,1.)


def features(b,a,g,history):
    w,d=history
    fixed=(b+a+g)*(1-w)+w*d
    return fixed.astype(np.float32),np.stack((b*(1-w),a*(1-w),g*(1-w),d*w),axis=-1)


def observations(t, incoming, recent, tracks, fps):
    by=defaultdict(list)
    for q,k,p in incoming:
        by[q].append((k,p))
    for q, visits in by.items():
        for i,j in combinations(visits,2):
            yield q,i,j,True
        active={k for k,_ in visits}
        for k in tracks:
            other=recent.get(k,{}).get(q)
            if other and k not in active and t-other[0]<=2*fps:
                for new in visits:
                    yield q,new,(k,other[1]),False


def score(obs, inputs, rows, fps, prior=None, through=None):
    pre, post, g = inputs
    neg, spread = (empty(),empty()) if prior is None else prior
    n,m=g.shape
    output=np.full((4,n,m),np.nan,np.float32)
    state=previous.History(fps)
    same,recentstat=Evidence(),Evidence()
    audit=Counter()
    seen=set()
    recent={}
    for t,cols in gaze.by_frame(obs).items():
        if through is not None and t>through:
            break
        tracks=list(map(int,obs[cols,1]))
        index=dict(zip(tracks,range(len(cols)),strict=True))
        state.advance(t,tracks)
        for k in recent.keys()-state.memory.keys():
            del recent[k]
        old=state.latest((n,len(cols)),tracks,t)
        incoming=rows.get(t,())
        pending=[]
        if incoming:
            before, x=features(pre[0][:,cols],pre[1][:,cols],g[:,cols],old)
            point=state.probabilities(pre[0][:,cols], pre[1][:,cols],g[:,cols],old,tracks,old[0]>0)
            for q,(i,a),(j,b),exact in observations(t,incoming,recent,tracks,fps):
                u,v=index[i],index[j]
                delta=x[q,u]-x[q,v]
                baseline=float(before[q,u]-before[q,v])
                y,quality=preference(a,b)
                old_local=same.drop(i,j)
                old_recent=recentstat.drop(i,j)
                batch=np.stack((old_local,old_local+neg,old_recent+spread))
                probs=np.r_[expit(baseline),preference(point[8,q,u],point[8,q,v])[0],
                            expit(baseline+correction(batch)@delta)]
                category='same' if exact else 'recent'
                audit[category+'_pairs']+=1
                audit[category+'_confident']+=abs(a-b)>=.25
                # Targets are read only after the forecast for this frame is determined.
                for tag,p in zip(LABELS,probs,strict=True):
                    audit[f'{category}_brier_{tag}']+=(p-y)**2
                    p=float(np.clip(p,1e-8,1-1e-8))
                    audit[f'{category}_logloss_{tag}']-=y*np.log(p)+(1-y)*np.log1p(-p)
                pending.append((i,j,observation(delta,baseline,y,quality*(1 if exact else .5)),exact))
                seen.add(q)
            for q,k,y in incoming:
                state.memory.setdefault(k,{})[q]=(t,float(previous.odds(np.clip(y,.01,.99))))
                recent.setdefault(k,{})[q]=(t,y)

        after=state.latest((n,len(cols)),tracks,t)
        base,x=features(post[0][:,cols],post[1][:,cols],g[:,cols],after)
        local=np.stack([same.drop(k) for k in tracks])
        extended=np.stack([recentstat.drop(k) for k in tracks])
        delta=correction(np.stack((local,local+neg,extended+spread)))
        output[0][:,cols]=expit(base)
        output[1:,:,cols]=expit(base[None]+np.einsum('lkd,qkd->lqk',delta,x).astype(np.float32))
        # No feedback from a pair can change any ranking on its answer frame.
        for i,j,stat,exact in pending:
            if exact:
                same.insert(i,j,stat)
            recentstat.insert(i,j,stat)
        if incoming:
            state.update(t,incoming,index,old[0]>0,point,Counter())
    audit['query_with_pair']=len(seen)
    return output, dict(audit), (same.total,recentstat.total)


def contract():
    theta=empty()
    np.testing.assert_array_equal(correction(theta),[0,0,0,0])
    x=np.array([1,.2,-.7,.9])
    y,w=preference(.8,.2)
    local=Evidence()
    a=observation(x,1.4,y,w)
    np.testing.assert_allclose(a,observation(-x,-1.4,1-y,w),atol=1e-15)
    local.insert(1,2,a)
    local.insert(2,3,a*2)
    local.insert(4,5,a*3)
    np.testing.assert_allclose(local.drop(1,2),3*a,atol=1e-15)
    np.testing.assert_allclose(local.drop(1),5*a,atol=1e-15)
    obs=np.array([[t,k] for t in (1,2,5) for k in (1,3,7)])
    z=np.zeros((1,len(obs)),np.float32)
    evidence=(z,z+.1)
    rows={1:[(0,1,.9),(0,3,.1)],2:[(0,3,.2),(0,7,.8)],5:[(0,3,.8)]}
    inputs=(evidence,evidence,z)
    all_,audit,_=score(obs,inputs,rows,1)
    half,_,_=score(obs,inputs,rows,1,through=2)
    np.testing.assert_array_equal(all_[:,:,:6],half[:,:,:6])
    np.testing.assert_array_equal(all_[0,:,:3],all_[1,:,:3])
    assert audit['same_pairs']==2 and audit['recent_pairs']==2
    np.testing.assert_allclose(all_[0,0,6],expit(.1))
    print('PASS soft preference, reciprocal symmetry, exact one-pair exclusion, delayed update and prefix',flush=True)


def capture(job):
    guard=gaze.generation_guard()
    u,source,control,prefix=job
    c=u['case']
    d,v,target=c['pair'],c['evaluated_video'],c['target']
    start=perf_counter()
    folder=OUT/'inputs'/d/v
    receipt=folder/'seal.json'
    if receipt.exists():
        remembered=verify(pin(receipt))
        assert remembered['source']==source and remembered['control']==control and not guard
        return f'{d}/{v}',pin(receipt)
    row=verify(source)
    tape=verify((row['book'],row['answers_sha']))
    assert len(tape)==row['calls'] and not row['GT_open_attempts']
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in tape)
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    cuda=previous.Capture.schur_device=='cuda'
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()
    pre,post,bits,_=previous.replay(c,md,tape,folder/'replay')
    g,pins=previous.geometry(c,md,obs)
    orig=previous.OUT/'tracking'/'masks'/d/v/'sealed.json'
    p=verify(pin(orig))
    assert p['audit']['source']==source and p['audit']['control']==control
    np.testing.assert_array_equal(bits,official.fair.source_mask(p['tasks']['P_NATIVE'],p['pins']['P_NATIVE'],md))
    np.save(folder/'features.npy',np.stack((*pre,*post,g)))
    prefix_end=None
    if prefix:
        prefix_end=int((obs[:,0].min()+obs[:,0].max())//2)
        pre2,post2,_,_=previous.replay(c,md,tape,folder/'prefix',cutoff=prefix_end)
        early=obs[:,0]<=prefix_end
        for a,b in zip((*pre,*post),(*pre2,*post2),strict=True):
            np.testing.assert_array_equal(a[:,early],b[:,early])
        np.save(folder/'prefix.npy',np.stack([a[:,early] for a in (*pre2,*post2)]))
    assert not guard
    record=gpu_receipt(cuda,start)
    write(receipt,dict(key=f'{d}/{v}',source=source,control=control,prior=pin(orig),calls=len(tape),
          query_count=len(md['episodes']),capture=pin(folder/'features.npy'),geometry=pins,fps=previous.FPS[target],
          prefix_end=prefix_end,prefix=pin(folder/'prefix.npy') if prefix else None,costs=record,GT_open_attempts=0))
    return f'{d}/{v}',pin(receipt)


def gpu_receipt(cuda,start):
    device=None
    peak=0.
    if cuda:
        import torch

        device=os.environ['CUDA_VISIBLE_DEVICES']
        peak=torch.cuda.max_memory_allocated()/(1<<30)
    return dict(gpu=device,peak_gib=peak,wall=perf_counter()-start)


def launch(job,gpu):
    key=previous.identify(job)
    f=OUT/'gpu'/f"{key.replace('/','_')}.log"
    f.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu))
    with f.open('w') as out:
        subprocess.run([sys.executable,__file__,'cuda',key],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    return key,pin(OUT/'inputs'/key/'seal.json')


def capture_all():
    start=perf_counter()
    contract()
    jobs,sources=previous.scope(False)
    gpu=[q for q in jobs if q[0]['case']['target']=='KITTI-V2'
         and not (OUT/'inputs'/previous.identify(q)/'seal.json').exists()]
    gpu.sort(key=lambda x:-verify(x[1])['calls'])
    cpu=[q for q in jobs if q not in gpu]
    cards=(0,2,3,4,5,6,7)
    with ProcessPoolExecutor(20) as cp, ThreadPoolExecutor(len(cards)) as gp:
        running=[cp.submit(capture,x) for x in cpu]
        for offset in range(0,len(gpu),len(cards)):
            batch=[gp.submit(launch,x,g) for x,g in zip(gpu[offset:offset+len(cards)],cards)]
            running.extend((x.result() for x in batch))
        results=dict(x.result() if hasattr(x,'result') else x for x in running)
    assert len(results)==148
    write(OUT/'captures.json',dict(units=results,seconds=perf_counter()-start,GT_open_attempts=0,
           sources=dict(map(pin,(*sources,previous.OUT/'tracking'/'before_GT.json',
                                 previous.OUT/'PAIR_SUPPORT.json',OUT/'PROTOCOL.md',Path(__file__))))))
    print('CAPTURED',len(results),flush=True)


def cuda_capture(key):
    import torch

    contract()
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and torch.cuda.mem_get_info()[0]>8*(1<<30)
    previous.Capture.schur_device='cuda'
    job=next(x for x in previous.scope(False)[0] if previous.identify(x)==key)
    print(capture(job),flush=True)


def recording(target,video):
    return video.rsplit('_c',1)[0] if target=='SportsMOT' else video


def unit(address, stamp, history, n_previous):
    guard=gaze.generation_guard()
    start=perf_counter()
    e=verify(stamp)
    assert e['key']==address and not e['GT_open_attempts']
    d,v=address.split('/')
    _,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    source=verify(e['source'])
    tape=verify((source['book'],source['answers_sha']))
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    messages=main.events(tape,ids)
    f,h=e['capture']
    assert sha(Path(f))==h
    a,b,c,p,g=np.load(f,mmap_mode='r')
    result,audit,stats=score(obs,((a,b),(c,p),g),messages,e['fps'],history)
    if e['prefix'] is not None:
        f,h=e['prefix']
        assert sha(Path(f))==h
        a2,b2,c2,p2=np.load(f)
        cut=e['prefix_end']
        select=obs[:,0]<=cut
        prefix,_,_=score(obs[select],((a2,b2),(c2,p2),g[:,select]),messages,e['fps'],history)
        np.testing.assert_array_equal(prefix,result[:,:,select])
    assert np.isfinite(result).all()
    ref=verify(e['prior'])
    names=('P_NATIVE','P_AT_P','FIXED_AT_P','RECURSIVE_AT_P',*OPPONENTS,*[x+'_AT_P' for x in OPPONENTS])
    tasks={a:ref['tasks'][a] for a in names}
    p_counts=official.fair.source_mask(tasks['P_NATIVE'],ref['pins']['P_NATIVE'],md)
    fixed=official.fair.source_mask(tasks['FIXED_AT_P'],ref['pins']['FIXED_AT_P'],md)
    np.testing.assert_array_equal(project(result[0],p_counts,obs),fixed)
    folder=OUT/'tracking'/'masks'/d/v
    doc=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=ref['pins']['P_NATIVE'])
    folder.mkdir(parents=True,exist_ok=True)
    np.save(folder/'stream_scores.npy',result[2])
    edits={}
    def save(name,value,donor,old):
        edits[name]=int(np.count_nonzero(value!=old))
        tasks[name] = tasks[donor] if not edits[name] else official.compact.save_mask(
                                                             folder/name,md,value.ravel(),doc,name,tasks[donor])
    for i,m in enumerate(ARMS,1):
        save(m,project(result[i],p_counts,obs),'FIXED_AT_P',fixed)
    for o in OPPONENTS:
        counts=official.fair.source_mask(tasks[o],ref['pins'][o],md)
        save('STREAM_AT_'+o,project(result[2],counts,obs),o,counts)
    save('STREAM_NATIVE',result[2]>.5,'P_NATIVE',p_counts)
    assert not guard and len(tasks)==len(METHODS)
    receipt=official.seal(folder,dict(key=address,tasks=tasks,audit=dict(
                    source=stamp,old=e['prior'],rank=pin(folder/'stream_scores.npy'),queries=len(ids),calls=e['calls'],
                    prefix=e['prefix'] is not None, counts=dict(audit,edits=edits,recordings=n_previous),
                    channel_weights=dict(initial=(1+correction(history)).tolist(),
                                         after=(1+correction(history+np.stack(stats))).tolist()),
                    costs=dict(capture=e['costs'],decode=perf_counter()-start))))
    return receipt,stats


def direction(items):
    items=sorted(items)
    d=items[0][0][:2]
    _,target=gaze.PAIRS[d]
    groups=defaultdict(list)
    for key,src in items:
        groups[recording(target,key.split('/')[1])].append((key,src))
    current=np.stack((empty(),empty()))
    out=[]
    for n,(_,clips) in enumerate(sorted(groups.items())):
        then=np.stack((empty(),empty()))
        for key,src in clips:
            receipt,stats=unit(key,src,current,n)
            out.append(receipt)
            then+=stats
        current+=then
    return d,out


def generate():
    start=perf_counter()
    captures=OUT/'captures.json'
    src=read(captures)
    assert not src['GT_open_attempts'] and all(sha(Path(f))==h for f,h in src['sources'].items())
    groups=defaultdict(list)
    for key,stamp in src['units'].items():
        groups[key[:2]].append((key,stamp))
    with ProcessPoolExecutor(6) as pool:
        rows=dict(pool.map(direction,groups.values()))
    units=dict(x for group in rows.values() for x in group)
    assert len(units)==148
    units_audit=[verify(x)['audit'] for x in units.items()]
    tot=dict(videos=len(units),queries=sum(x['queries'] for x in units_audit),
             calls=sum(x['calls'] for x in units_audit))
    assert tot['queries']==3506 and tot['calls']==14038 and sum(x['prefix'] for x in units_audit)==6
    seal=OUT/'tracking'/'before_GT.json'
    write(seal,dict(units=units,totals=tot,seconds=perf_counter()-start,GT_open_attempts=0,
                    sources=dict(map(pin,(captures,OUT/'PROTOCOL.md',Path(__file__))))))
    print('SEALED',tot,flush=True)


def evaluate():
    out=OUT/'tracking'
    before=out/'before_GT.json'
    parents=read(before)
    assert not parents['GT_open_attempts']
    pairs=[(m,'FIXED_AT_P') for m in ARMS]+[('STREAM_AT_P','P_NATIVE'),('STREAM_NATIVE','P_NATIVE')]
    for o in OPPONENTS:
        pairs += [('STREAM_AT_'+o,o),('STREAM_AT_P',o+'_AT_P')]
    official.row_edits=previous.parent.edits_with_primary
    r=official.evaluate(out,methods=METHODS,expected_units=148,comparisons=pairs,
                        aggregate_existing=(out/'official_receipts.json').exists())
    by=r['metrics']['native']
    mean={m:float(np.mean([row[m]['HOTA'] for row in by.values()])) for m in METHODS}
    assert abs(mean['FIXED_AT_P']-42.46959022940819)<1e-10
    assert abs(mean['P_NATIVE']-43.650825252083045)<1e-10
    wins=sum(x['STREAM_AT_P']['HOTA']>x['P_NATIVE']['HOTA'] for x in by.values())
    gate=mean['STREAM_AT_P']-mean['P_NATIVE']>=.25 and wins>=4
    fairness={o:all(x['STREAM_AT_'+o]['HOTA']>x[o]['HOTA'] and
                    x['STREAM_AT_P']['HOTA']>x[o+'_AT_P']['HOTA'] for x in by.values()) for o in OPPONENTS}
    write(OUT/'RESULT.json',dict(means=mean,passes_native=gate,wins_native=wins,passes_fairness=fairness,official=r,
           sources=dict(map(pin,(before,out/'official_receipts.json',OUT/'captures.json')))))
    print('OFFICIAL',mean,gate,fairness,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','capture_all','generate','evaluate','cuda'))
    parser.add_argument('key',nargs='?')
    args=parser.parse_args()
    if args.phase=='cuda':
        cuda_capture(args.key)
    else:
        globals()[args.phase]()
