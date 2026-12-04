"""Reinvest exact same-frame visual token savings in independent candidate crops."""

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
from scipy.special import expit
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route, EXPECTED_WEIGHT_SHA
from scripts import a800_face_raw_reuse as native
from scripts import a800_face_formal_reader_crossed as formal
from scripts import a800_face_shared_query_tree as trie
from scripts import a800_face_packed_clock_full as clock
from scripts.a800_face_measurement_tables import table

NAME = 'face_visual_dividend_20261204'
OUT = Path('/dev/shm') / NAME
PROTOCOL = OUT/'PROTOCOL.md'
gaze, archive = clock.gaze, clock.archive
read, write, sha = clock.read, clock.write, clock.sha
joint, packed = trie.joint, clock.packed
run = formal.run
METHODS = ('FORMAL_ONE','FORMAL_MANY','ACTIVE_ONE','ACTIVE_MANY')


def pin(path):
    return str(path),sha(path)


def verify(seal):
    path,h = seal
    path = Path(path)
    assert sha(path)==h
    return read(path)


def route(request):
    name,tags = classify_semantic_cortical_route(request['query_text'],request['view'])
    return int(request['track_id']),request['view'],name


def screen(rows):
    frames = defaultdict(list)
    for row in rows:
        frames[row['frame_id']].append(row)
    candidate = {frame:list(v) for frame,v in frames.items() if len({route(r) for r in v})<len(v)}
    return candidate


def plan_unit(job):
    key,src,current = job
    guard = gaze.generation_guard()
    p = verify(src)
    z = verify(current)
    assert z['key']==key and not p['GT_open_attempts'] and not z['GT_open_attempts']
    answers = p['book'],p['answers_sha']
    rows = verify(answers)
    assert len(rows)==p['calls']
    frames = screen(rows)
    dirname = OUT/'plan'/key
    receipt = dirname/'sealed.json'
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    cutoff=int((md['videos'][v]['observations'][0][0]+md['videos'][v]['observations'][-1][0])//2)
    assert screen([r for r in rows if r['frame_id']<=cutoff])=={t:r for t,r in frames.items() if t<=cutoff}
    assert not guard
    write(receipt,dict(source=src,key=key,formal=current,book=answers,slots=p['calls'],queries=len(md['episodes']),
                       frames=list(frames),max_saved=sum(len(a)-len({route(x) for x in a}) for a in frames.values()),
                       GT_open_attempts=0))
    return key,pin(receipt)


def prepare():
    from scripts import a800_face_causal_f25_independent as independent

    guard = gaze.generation_guard()
    start = perf_counter()
    p = independent.OUT/'before_GT.json'
    q = formal.OUT/'before_GT.json'
    a,b = read(p),read(q)
    assert len(a['units'])==len(b['units'])==148 and not a['GT_open_attempts'] and not b['GT_open_attempts']
    form = {verify(s)['key']:s for s in b['units'].items()}
    with ProcessPoolExecutor(16) as pool:
        units = dict(pool.map(plan_unit,((f'{Path(k).parent.name}/{Path(k).name}',
                      (str(Path(k)/'sealed.json'),h),form[f'{Path(k).parent.name}/{Path(k).name}'])
                      for k,h in a['units'].items())))
    total = Counter()
    for pt in units.values():
        v=verify(pt)
        total.update(slots=v['slots'],possible=len(v['frames']),potential=v['max_saved'],queries=v['queries'])
    assert total['slots']==14038 and total['queries']==3506 and not guard
    write(OUT/'plan.json',dict(units=units,roots=pin(p),formal=pin(q),protocol=sha(PROTOCOL),
                              totals=total,GT_open_attempts=0))
    print('SEALED VISUAL SHARING PLAN',total,perf_counter()-start,flush=True)


def branch_data(backend,images,prompts):
    visual,rows,bind = joint.encode_views(backend,images,prompts)
    common = joint.ref.common(rows)
    cfg = backend.model.config
    assert rows[0][:common].count(cfg.image_token_id)==visual
    tree,depth,end,leaf = trie.tree(rows,common)
    record = bind(tree)
    root = bind(rows[0][:common])
    pos,_ = backend.model.model.get_rope_index(input_ids=root['input_ids'],image_grid_thw=record['image_grid_thw'])
    tail = pos.new_tensor(depth[common:])+pos.amax()
    record['position_ids'] = torch.cat([pos,tail.expand(3,1,-1)],dim=-1)
    return record,end,leaf,visual


def spectrum(groups):
    lengths=np.asarray([len(g[1]) for g in groups],int)
    start=np.cumsum(np.r_[0,lengths[:-1]])
    end=np.concatenate([lo+g[1] for lo,g in zip(start,groups,strict=True)])
    leaves=np.concatenate([lo+np.asarray(g[2],int) for lo,g in zip(start,groups,strict=True)])
    return end,leaves


@torch.inference_mode()
def forward(backend,groups):
    model=backend.model
    end,leaf=spectrum(groups)
    b=[r[0] for r in groups]
    batch={k:torch.cat([x[k] for x in b],dim=-1)
           for k in ('input_ids','position_ids','mm_token_type_ids') if k in b[0]}
    for k in ('pixel_values','image_grid_thw'):
        batch[k]=torch.cat([x[k] for x in b],dim=0)
    raw=batch['input_ids']
    i=torch.arange(len(end),device=raw.device)
    mask=(i[None,:]<=i[:,None]) & (i[:,None]<raw.new_tensor(end)[None,:])
    batch['attention_mask']=torch.zeros_like(mask,dtype=model.dtype).masked_fill(
          ~mask,torch.finfo(model.dtype).min)[None,None]
    out=model.model(**batch,use_cache=False).last_hidden_state[0,raw.new_tensor(leaf)]
    v=sum(s[3] for s in groups)
    return packed.score_tokens(backend,out).cpu().tolist(), dict(visual=v,language=int(raw.numel()-v))


def contract():
    def group(rows,n):
        x,y,z,k=trie.tree(rows,n)
        return x,z,k,0
    groups=[group([[1,3,4],[1,3,5],[1,8]],1),group([[7,9],[7,2,3]],1)]
    end,leaf=spectrum(groups)
    a=np.arange(len(end))
    windows=(a[None,:]<=a[:,None])&(a[:,None]<end[None,:])
    n=len(groups[0][1])
    assert not windows[n:,:n].any() and not windows[:n,n:].any()
    expected=[[1,3,4],[1,3,5],[1,8],[7,9],[7,2,3]]
    received=[np.concatenate([g[0] for g in groups])[windows[j]].tolist() for j in leaf]
    assert expected==received
    print('PASS complete visual path and root-text ancestor isolation',flush=True)


def prioritize(cols,obs,raw,types,qt,selected,known,prior_slots,t,fps,n):
    out=[]
    for j in cols:
        k=int(obs[j,1])
        if k in known:
            continue
        qs=np.flatnonzero(qt==types[j])
        if not len(qs):
            continue
        confidence=expit(raw[qs,j].astype(float))
        admissible=[(-int(not selected[q,j]),-int(prior_slots.get((int(q),k),-fps)<t-fps+1),
                     -float(v),int(q)) for q,v in zip(qs,confidence,strict=True)]
        ranks=sorted(admissible)
        out.append((*ranks[0][:3],k,[q for _,_,_,q in ranks[:8]]))
    out.sort(key=lambda r:r[:4])
    return [(k,qs) for _,_,_,k,qs in out[:n]]


def acquire(seal,teacher,guard,*,audit):
    z=verify(seal)
    d,v=z['key'].split('/')
    root=OUT/'answers'/z['key']
    receipt=root/'sealed.json'
    if receipt.exists():
        old=read(receipt)
        assert old['plan']==list(seal) and not old['GT_open_attempts']
        verify(old['data'])
        return pin(receipt)
    model,target=gaze.PAIRS[d]
    meta=gaze.subset_metadata(target,v)
    video=meta['videos'][v]
    obs=np.asarray(video['observations'])
    global_episodes=[q for q in gaze.metadata(target)['episodes'] if q['video_id']==v]
    assert [e['expression_id'] for e in global_episodes]==[q['expression_id'] for q in meta['episodes']]
    m=gaze.margin_bank(target,model)
    raw=np.stack([m[q['start']:q['stop']] for q in global_episodes])
    ty=clock.KINDS.typed_candidates(video)[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    qt=np.asarray([clock.KINDS.intent(q['query_text'])[0] for q in meta['episodes']]) if target=='KITTI-V2' else np.ones(len(raw),int)
    canonical=verify(z['formal'])
    assert not canonical['GT_open_attempts']
    root_mask=run.official.fair.source_mask(canonical['tasks']['BASE'],canonical['pins']['BASE'],meta)
    frames=gaze.by_frame(obs)
    all_rows=verify(z['book'])
    requests=screen(all_rows)
    assert list(requests)==z['frames']
    events=defaultdict(list)
    for a in all_rows:
        events[a['frame_id']].append(a)
    prior_slots={}
    qmap={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    history=[]
    spec=dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
              extension='.jpg' if target=='SportsMOT' else '.png',delta=archive.FPS[target]//10+int(target=='SportsMOT'))
    boxes=np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    fps=archive.FPS[target]
    backend=teacher.backend
    previous_columns={}
    result=[]
    selected=np.zeros_like(root_mask)
    cost=Counter()
    start=perf_counter()
    for t,cols in frames.items():
        history.extend(dict(frame_id=int(a),track_id=int(b),bbox_xywh=boxes[i].tolist())
                       for i,(a,b) in zip(cols,obs[cols],strict=True))
        if t in requests:
            begin=perf_counter()
            teacher.set_videos([spec])
            rr=requests[t]
            tree={}
            order=[]
            raw_inputs=[]
            for j,r in enumerate(rr):
                key,images,prompt,info=teacher.prepare(r)
                assert key==r['key'] and info['clip']['causal_frames']==r['causal_frames']
                sig=images_sha(images)
                if sig not in tree:
                    tree[sig]=dict(images=images,prompts=[],roots=[])
                tree[sig]['prompts'].append(prompt)
                tree[sig]['roots'].append(j)
                raw_inputs.append((images,prompt))
            rendered=perf_counter()-begin
            if len(tree)<len(rr):
                # No response from this frame participates in the choice of new questions.
                selected[:,cols]=False
                for j in cols:
                    k=int(obs[j,1])
                    old=previous_columns.get(k)
                    if old is not None and obs[old,0]==t-1:
                        selected[:,j]=root_mask[:,old]
                torch.cuda.synchronize()
                begin=perf_counter()
                roots=[branch_data(backend,a['images'],a['prompts']) for a in tree.values()]
                max_tokens=sum(r[3]*len(a['roots']) for r,a in zip(roots,tree.values(),strict=True))
                price=sum(r[3] for r in roots)
                available=(max_tokens-price)//100
                spend=prioritize(cols,obs,raw,ty,qt,selected,{r['track_id'] for r in rr},prior_slots,t,fps,min(2,available))
                stage=[]
                if spend:
                    file=Path(video['image_root'])/f"{t:06d}{spec['extension']}"
                    with Image.open(file) as im:
                        image=im.convert('RGB')
                    by_track={int(obs[j,1]):int(j) for j in cols}
                    for k,qs in spend:
                        x,y,w,h=boxes[by_track[k]]
                        crop=backend.upstream['crop_with_margin'](image,(x,y,w,h),.20,None,8)
                        assert crop is not None
                        view=crop.resize((320,320))
                        coord=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}'
                        prompts=[teacher.prompts['official_single'].format(coord=coord,sentence=meta['episodes'][q]['query_text'])
                                 for q in qs]
                        branch=branch_data(backend,[view],prompts)
                        assert branch[3]==100
                        stage.append(branch)
                        order.extend([(q,k) for q in qs])
                assert price+100*len(stage)<=max_tokens
                torch.cuda.synchronize()
                build=perf_counter()-begin

                def ordinary():
                    t0=perf_counter()
                    x=backend.forward([i for i,p in raw_inputs],[p for i,p in raw_inputs])
                    torch.cuda.synchronize()
                    assert sum(q['visual_tokens'] for q in x)==max_tokens
                    return [a['yes_probability'] for a in x],sum(a['input_tokens']-a['visual_tokens'] for a in x),perf_counter()-t0

                def shared():
                    t0=perf_counter()
                    p,tally=forward(backend,[*roots,*stage])
                    torch.cuda.synchronize()
                    assert tally['visual']==price+100*len(stage)
                    return p,tally,perf_counter()-t0

                if len(result)%2:
                    p,price_new,secs=shared()
                    ordinary_p,l0,baseline=ordinary()
                else:
                    ordinary_p,l0,baseline=ordinary()
                    p,price_new,secs=shared()
                anchor=[i for a in tree.values() for i in a['roots']]
                err=[abs(x-ordinary_p[i]) for x,i in zip(p[:len(rr)],anchor,strict=True)]
                old_error=[abs(u-r['probability']) for u,r in zip(ordinary_p,rr,strict=True)]
                parity=None
                if not result and audit:
                    base,_=forward(backend,roots)
                    parity=max(abs(u-vv) for u,vv in zip(base,p[:len(rr)],strict=True))
                    cost['audit_forwards']+=1
                answers=[(int(q),int(k),float(pr)) for (q,k),pr in zip(order,p[len(rr):],strict=True)]
                result.append(dict(frame=t,answers=answers,first=[(int(qs[0]),int(k)) for k,qs in spend],visual=price_new['visual'],
                                   native_visual=max_tokens,raw_groups=len(rr),unique_groups=len(tree),err=err,raw_err=old_error,
                                   audit_isolation=parity,build=build,stock=baseline,packed=secs))
                cost.update(root_questions=len(rr),new_questions=len(answers),new_objects=len(spend),frames=1,raw_visual=max_tokens,
                            packed_visual=price_new['visual'],raw_language=l0,packed_language=price_new['language'],
                            duplicate_visual=max_tokens-price,render_seconds=rendered,pack_prepare_seconds=build,ordinary_seconds=baseline,
                            forest_seconds=secs,ordinary_forwards=1,forest_forwards=1)
                backend.check_versions()
                for q,k,_ in answers:
                    prior_slots[q,k]=t
        for a in events.get(t,[]):
            prior_slots[qmap[a['query_id']],int(a['track_id'])]=t
        previous_columns={int(obs[j,1]):int(j) for j in cols}
    assert not guard
    file=root/'rows.json'
    write(file,result)
    write(receipt,dict(key=z['key'],plan=seal,data=pin(file),cost=cost,seconds=perf_counter()-start,
                        peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(receipt)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    start=perf_counter()
    guard=gaze.generation_guard()
    configure()
    p=OUT/'plan.json'
    z=read(p)
    admission=read(OUT/'admission.json')
    assert admission['plan']==sha(p)
    teacher=native.IncrementalTeacher(native.cold.kd.ROOT,[],OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    packed.FP32_HEAD=True
    units={}
    audited=False
    for key in admission['jobs'][gpu]:
        value=acquire(z['units'][key],teacher,guard,audit=not audited)
        units[key]=value
        if verify(value)['cost'].get('audit_forwards'):
            audited=True
    summary=teacher.close()
    assert summary['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and summary['backend_unmodified']
    assert not summary['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=units,teacher=summary,wall=perf_counter()-start,GT_open_attempts=0))


def launch():
    start=perf_counter()
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    z=read(p)
    assert z['protocol']==sha(PROTOCOL) and not z['GT_open_attempts']
    audit=native.cold.snapshot()
    free=[i for i,r in sorted(audit.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20*1024]
    assert free
    totals=Counter()
    jobs={g:[] for g in free}
    load={k:len(verify(p)['frames']) for k,p in z['units'].items()}
    for k in sorted(load,key=lambda k:-load[k]):
        g=min(free,key=lambda g:totals[g])
        jobs[g].append(k)
        totals[g]+=max(1,load[k])
    write(OUT/'admission.json',dict(jobs=jobs,plan=sha(p),snapshot=audit))
    print('A800 WORK',totals,flush=True)

    def execute(g):
        with (OUT/f'gpu_{g}.log').open('a') as f:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                           stdout=f,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(len(free)) as pool:
        list(pool.map(execute,free))
    receipts={}
    workers={}
    em,eo,ei=[],[],[]
    price=Counter()
    for g in free:
        p=OUT/f'worker_{g}.json'
        workers[g]=pin(p)
        x=read(p)
        assert not x['GT_open_attempts']
        receipts.update(x['units'])
        for s in x['units'].values():
            r=verify(s)
            price.update(r['cost'])
            for a in verify(r['data']):
                em.extend(a['err'])
                eo.extend(a['raw_err'])
                if a['audit_isolation'] is not None:
                    ei.append(a['audit_isolation'])
    assert not guard and len(receipts)==148
    parity={name:dict(n=len(a),p99=float(np.quantile(a,.99)),maximum=max(a))
            for name,a in (('shared_vs_stock',em),('stock_vs_archived',eo),('added_branch_vs_root_only',ei))}
    assert len(parity)==3
    passed=parity['shared_vs_stock']['p99']<=.075 and parity['added_branch_vs_root_only']['p99']<=.075
    assert price['packed_visual']<=price['raw_visual'] and price['ordinary_forwards']==price['forest_forwards']
    write(OUT/'evidence.json',dict(units=receipts,workers=workers,plan=pin(OUT/'plan.json'),cost=price,
                                  parity=parity,passed=passed,elapsed=perf_counter()-start,GT_open_attempts=0))
    print('ALL REAL SHARED FRAMES SEALED',passed,parity,price,flush=True)

def extend_single_track(obs, base, evidence, fps):
    """Hold affirmative evidence only within the same continuous visibility run."""
    output = base.copy()
    by_track = defaultdict(list)
    for frame in evidence:
        for q, k, p in frame['answers']:
            by_track[k].append((q, frame['frame'], p))
    for track, answers in by_track.items():
        indices = np.flatnonzero(obs[:,1] == track)
        times = obs[indices,0]
        gaps = np.split(np.arange(len(times)), np.flatnonzero(np.diff(times) != 1) + 1)
        run_end = np.repeat([g[-1]+1 for g in gaps], [len(g) for g in gaps])
        by_query = defaultdict(list)
        for q,t,p in answers:
            by_query[q].append((t,p))
        for q, timeline in by_query.items():
            ts = np.asarray([t for t,_ in timeline])
            positions = np.searchsorted(times,ts)
            assert np.all(np.diff(ts)>0) and np.array_equal(times[positions],ts)
            end = np.minimum.reduce([np.r_[positions[1:],len(times)],
                                     np.searchsorted(times,ts+10*fps),run_end[positions]])
            for first,last,(_,p) in zip(positions,end,timeline,strict=True):
                if p>=.90:
                    output[q,indices[first:last]]=True
    return output


def check_hold():
    obs = np.asarray([(1,1),(1,2),(2,1),(3,1),(4,2),(5,1),(6,1),(8,1),(9,1)])
    before = np.zeros((2,len(obs)),bool)
    data = [dict(frame=1,answers=[(0,1,.95),(1,2,.95)]),
            dict(frame=3,answers=[(0,1,.20)]),dict(frame=5,answers=[(0,1,.93)])]
    after = extend_single_track(obs,before,data,1)
    assert np.flatnonzero(after[0]).tolist()==[0,2,5,6]
    assert np.flatnonzero(after[1]).tolist()==[1]
    long = np.column_stack((np.arange(1,13),np.ones(12,int)))
    yes = [dict(frame=1,answers=[(0,1,.90)])]
    assert extend_single_track(long,np.zeros((2,12),bool),yes,1).sum()==10


def generate_unit(job):
    guard = gaze.generation_guard()
    actual, planned = job
    r,z = verify(actual),verify(planned)
    assert r['plan']==list(planned) and not r['GT_open_attempts']
    d,v = z['key'].split('/')
    old = verify(z['formal'])
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    fps = archive.FPS[target]
    names = {'BASE':'BASE','ACTIVE_REF':'ACTIVE_HOLD'}
    masks = {a:run.official.fair.source_mask(old['tasks'][b],old['pins'][b],md) for a,b in names.items()}
    rows = verify(r['data'])
    first = [dict(frame=a['frame'],answers=[(q,k,p) for q,k,p in a['answers'] if [q,k] in a['first']]) for a in rows]
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    keep = obs[:,0]<=cut
    folder = OUT/'tracking'/'sealed'/z['key']
    tasks = {a:old['tasks'][b] for a,b in names.items()}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    audit = {}
    for method in METHODS:
        anchor = 'BASE' if method.startswith('FORMAL_') else 'ACTIVE_REF'
        source = masks[anchor]
        evidence = first if method.endswith('ONE') else rows
        output = extend_single_track(obs,source,evidence,fps)
        earlier = extend_single_track(obs[keep],source[:,keep],[a for a in evidence if a['frame']<=cut],fps)
        np.testing.assert_array_equal(output[:,keep],earlier)
        added = int((output & ~source).sum())
        audit[method] = dict(added=added,questions=sum(len(x['answers']) for x in evidence))
        tasks[method] = (run.official.compact.save_mask(folder/method,md,output.ravel(),card,method,tasks[anchor])
                         if added else tasks[anchor])
    assert not guard
    return run.official.seal(folder,dict(key=z['key'],tasks=tasks,audit=dict(methods=audit,cost=r['cost'],prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    plan,evidence = OUT/'plan.json',OUT/'evidence.json'
    z,e = read(plan),read(evidence)
    assert e['plan']==list(pin(plan))
    assert len(z['units'])==len(e['units'])==148 and not e['GT_open_attempts']
    check_hold()
    jobs = [(e['units'][k],p) for k,p in z['units'].items()]
    with ProcessPoolExecutor(16) as pool:
        outputs = dict(pool.map(generate_unit,jobs))
    assert len(outputs)==148 and not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=outputs,sources=dict(map(pin,(plan,evidence,PROTOCOL))),
          GT_open_attempts=0,seconds=perf_counter()-start,totals=dict(videos=148,queries=3506,
          teacher_new_calls=e['cost']['forest_forwards'],GT_open_attempts=0)))
    print('ALL ANCHORED PREDICTIONS SEALED',perf_counter()-start,flush=True)


def evaluate():
    results = OUT/'tracking'
    base_map = {'FORMAL_ONE':'BASE','FORMAL_MANY':'BASE','ACTIVE_ONE':'ACTIVE_REF','ACTIVE_MANY':'ACTIVE_REF'}
    order = [verify(t)['key'] for t in read(formal.previous.OUT/'before_GT.json')['units'].items()]
    scores = run.official.evaluate(results,methods=('ACTIVE_REF',*METHODS),expected_units=148,
                                  comparisons=list(base_map.items()),unit_order=order,
                                  aggregate_existing=(results/'official_receipts.json').exists())
    mk = scores['metrics']['native']
    macro = {m:float(np.mean([a[m]['HOTA'] for a in mk.values()])) for m in ('BASE','ACTIVE_REF',*METHODS)}
    np.testing.assert_allclose([macro['BASE'],macro['ACTIVE_REF']],[45.16985835044164,45.58077793545619],
                               rtol=0,atol=1e-10)
    delta = {d:{m:a[m]['HOTA']-a[b]['HOTA'] for m,b in base_map.items()} for d,a in mk.items()}
    gates = {m:dict(delta=macro[m]-macro[b],directions_won=sum(x[m]>0 for x in delta.values()))
             for m,b in base_map.items()}
    e = read(OUT/'evidence.json')
    for a in gates.values():
        a['passed'] = e['passed'] and a['delta']>=.25 and a['directions_won']==6
    per_pair = {}
    for d in mk:
        totals=Counter()
        for k,p in e['units'].items():
            if k.startswith(d+'/'):
                totals.update(verify(p)['cost'])
        per_pair[d] = dict(totals)
    r = dict(macro=macro,delta=delta,gate=gates,per_pair=per_pair,scores=scores,
             evidence=dict(pin=pin(OUT/'evidence.json'),cost=e['cost'],parity=e['parity'],
                           wall=e['elapsed'],GT_open_attempts=e['GT_open_attempts'],workers=e['workers']))
    write(OUT/'RESULT.json',r)
    print(macro,delta,gates,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage')
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
