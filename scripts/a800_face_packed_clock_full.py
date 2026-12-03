"""Full six-direction causal replay with extra independent questions at the same fixation pixels."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.stats import rankdata
import torch

from scripts import a800_face_kitti_packed_fixation as packed
from scripts import a800_face_kitti_shared_fixation as shared
from scripts.a800_face_latest_count_identity import visible_age
from scripts.a800_face_measurement_tables import table

NAME = 'face_packed_clock_full_20261204'
MODULE = 'scripts.a800_face_packed_clock_full'
OUT = Path('/dev/shm')/NAME
PUBLIC = shared.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
archive, gaze, official = shared.archive, shared.gaze, shared.official
read, write, sha = shared.read, shared.write, shared.sha
KINDS = shared.parent.motion
METHODS = shared.METHODS
ANCHOR_RECEIPT = PUBLIC/'face_kitti_packed_fixation_canonical_20261204.json'


def shortlist(obs, raw, base, book, texts, names, target, types, *, max_queries=3):
    frames = gaze.by_frame(obs)
    age = visible_age(obs)
    ttl = archive.FPS[target]
    families = {view:[shared.query_family(text,view) for text in texts] for view in {p[3] for p in book}}
    original = defaultdict(set)
    for t,q,k,*_ in book:
        original[t].add((q,k))
    addresses, seen, ranks = [], {}, {}
    previous = None
    for t,q,k,view,_ in book:
        if t!=previous:
            ranks.clear()
            previous=t
        ix = frames[t]
        j, = ix[obs[ix,1]==k]
        tags = families[view]
        key = tags[q]
        kind = types[j]
        if target=='KITTI-V2' and (not kind or kind!=key[0]):
            addresses.append([])
            seen[q,k] = t
            continue
        if kind not in ranks:
            cols = ix[types[ix]==kind]
            ranks[kind] = (cols,(rankdata(raw[:,cols],axis=1,method='average')-.5)/len(cols))
        cols, rank = ranks[kind]
        percent = rank[:,np.searchsorted(cols,j)]
        evidence_start = max(t-ttl+1,t-int(age[j]))
        available = [p for p,tag in enumerate(tags) if tag==key and (p,k) not in original[t]
                     and seen.get((p,k),-ttl-1)<evidence_start]
        missing = sorted((p for p in available if not base[p,j] and percent[p]>=.5),
                         key=lambda p:(-percent[p],names[p]))
        surplus = sorted((p for p in available if base[p,j] and percent[p]<=.5),
                         key=lambda p:(percent[p],names[p]))
        primary = missing[:1]+surplus[:1]
        rest = sorted(missing[1:]+surplus[1:],key=lambda p:(-abs(percent[p]-.5),names[p]))
        query_set = (primary+rest)[:max_queries]
        addresses.append([[p,'REMOVE' if base[p,j] else 'ADD',float(percent[p])] for p in query_set])
        for p in [q,*query_set]:
            seen[p,k] = t
    return addresses


def contract():
    packed.contract()
    shared.contract()
    obs = np.array([[0,1],[0,2],[1,1],[1,2],[12,1],[12,2]])
    raw = np.array([[0,1,0,1,0,1],[1,0,1,0,1,0],[0,1,0,1,0,1]],float)
    y = np.array([[1,1,1,1,1,1],[0,0,0,0,0,0],[1,1,1,1,1,1]],bool)
    book = [(t,0,1,'CROP',.8) for t in (0,1,12)]
    text = ['cars','dark cars','white cars']
    ty = np.ones(len(obs),int)
    out = shortlist(obs,raw,y,book,text,text,'KITTI-V2',ty)
    assert [p[1] for p in out[0]]==['ADD','REMOVE']
    assert not out[1] and out[0]==out[2]
    assert out[:2]==shortlist(obs[:4],raw[:,:4],y[:,:4],book[:2],text,text,'KITTI-V2',ty[:4])
    print('PASS causal same-fixation priority, paid exclusions and observed expiry',flush=True)


def plan_one(item):
    guard = gaze.generation_guard()
    f,h = item
    source = Path(f)
    assert sha(source)==h
    z = read(source)
    assert not z['GT_open_attempts']
    d,v,_,target,meta,obs,base,raw=archive.bank(z['unit'])
    episodes = meta['episodes']
    text = [x['query_text'] for x in episodes]
    names = [x['expression_id'] for x in episodes]
    ty = KINDS.typed_candidates(meta['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    frame = int((obs[0,0]+obs[-1,0])//2)
    keep = obs[:,0]<=frame
    paid = z['paid']
    changed = shortlist(obs,raw,base,paid,text,names,target,ty)
    prefix = shortlist(obs[keep],raw[:,keep],base[:,keep],[x for x in paid if x[0]<=frame],text,names,target,ty[keep])
    assert prefix==[a for x,a in zip(paid,changed,strict=True) if x[0]<=frame]
    independent = shared.parent.independent.OUT/'units'/d/v/'sealed.json'
    timing = read(independent)
    book = Path(timing['book'])
    assert sha(book)==timing['answers_sha'] and not timing['GT_open_attempts']
    qindex = {name:j for j,name in enumerate(names)}
    assert [[r['frame_id'],qindex[r['query_id']],r['track_id'],r['view'],r['probability']] for r in read(book)]==paid
    path = OUT/'plans'/d/(v+'.json')
    write(path,dict(key=f'{d}/{v}',src=[f,h],book=[str(book),sha(book)],selected=changed,mid=frame,
                    calls=len(paid),tokens=z['unit']['tokens'],queries=len(episodes),GT_open_attempts=len(guard)))
    assert not guard
    return str(path),sha(path)


def plan():
    guard = gaze.generation_guard()
    contract()
    start = perf_counter()
    source = archive.OUT/'before_GT.json'
    parent = read(source)
    assert len(parent['plans'])==148 and not parent['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in parent['margin_hashes'].items())
    audit = read(ANCHOR_RECEIPT)
    assert audit['status']['admit'] and not audit['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(plan_one,parent['plans'].items()))
    summary = defaultdict(Counter)
    for f in units:
        x = read(Path(f))
        d = x['key'].split('/')[0]
        summary[d].update({k:x[k] for k in ('calls','tokens','queries')})
        summary[d].update(planned_extra=sum(map(len,x['selected'])),videos=1)
    totals = {k:sum(a[k] for a in summary.values()) for k in ('calls','tokens','queries')}
    assert totals==dict(calls=14038,tokens=2422554,queries=3506) and not guard
    write(OUT/'plan.json',dict(units=units,counts=summary,totals=totals,protocol=sha(PROTOCOL),
              source=sha(source),packed_contract=sha(ANCHOR_RECEIPT),seconds=perf_counter()-start,GT_open_attempts=0))
    print('FULL CLOCK SEALED',dict(summary),flush=True)


def prepare_for(t, meta, v, target, frame, track, view, q):
    e = meta['episodes'][q]
    req = dict(target=target,video_id=v,frame_id=frame,track_id=track,view=view,
               query_id=e['expression_id'],query_text=e['query_text'])
    key, images, prompt, info = t.prepare(req)
    assert max(info['clip']['causal_frames'])<=frame
    assert info['input']['image'] and info['input']['visual']
    return key,images,prompt,info


def acquire(file, proof, teacher, guard):
    start = perf_counter()
    assert sha(file)==proof
    p = read(file)
    d,v = p['key'].split('/')
    root = OUT/'evidence'/d/v
    receipt = root/'sealed.json'
    if receipt.exists():
        z=read(receipt)
        assert z['plan']==proof and z['scores']==sha(root/'scores.json') and not z['GT_open_attempts']
        return
    src,digest = p['src']
    book,book_sha = p['book']
    assert sha(Path(src))==digest and sha(Path(book))==book_sha and not p['GT_open_attempts']
    z = read(Path(src))
    _,_,_,target,meta,obs,_,_=archive.bank(z['unit'])
    original = read(Path(book))
    tab=meta['videos'][v]
    boxes=np.asarray([r.split(',')[2:6] for r in tab['lines']],float)
    history=[]
    spec = dict(target=target,video_id=v,image_root=tab['image_root'],observations=history,image_offset=0,
                extension='.jpg' if target=='SportsMOT' else '.png',delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([spec])
    backend = teacher.backend
    old=0
    answers=[]
    cost=Counter()
    errors=[]
    reorder=[]
    for slot,(known,options) in enumerate(zip(original,p['selected'],strict=True)):
        f,q,k,view,ref = z['paid'][slot]
        begin=perf_counter()
        end=np.searchsorted(obs[:,0],f,side='right')
        if end!=old:
            history.extend(dict(frame_id=int(a),track_id=int(b),bbox_xywh=box.tolist())
                           for (a,b),box in zip(obs[old:end],boxes[old:end],strict=True))
            teacher.set_videos([spec])
            old=end
        key,images,prompt,info=prepare_for(teacher,meta,v,target,f,k,view,q)
        assert key==known['key'] and info['clip']['causal_frames']==known['causal_frames'],(d,v,slot,key,known['key'])
        prepared=[]
        names=[prompt]
        for other,decision,rank in options:
            peer,_,text,ci=prepare_for(teacher,meta,v,target,f,k,view,other)
            if ci['input']['visual']==info['input']['visual']:
                prepared.append((other,peer,decision,rank))
                names.append(text)
            else:
                cost['incompatible']+=1
        ready=perf_counter()
        model='PACK' if prepared else 'SINGLE'
        pyes,visual=packed.score(backend,model,images,names)
        finish=perf_counter()
        errors.append(abs(pyes[0]-ref))
        if len(prepared) and not reorder:
            prior,repeated_visual=packed.score(backend,model,images,names[::-1])
            assert visual==repeated_visual
            reorder = np.abs(np.asarray(prior[::-1])-pyes).tolist()
            cost.update(audit_forwards=1,audit_queries=len(names),audit_visual_tokens=visual,audit_seconds=perf_counter()-finish)
        if prepared:
            qualified=[[int(c),peer,float(prob),decision,float(rank)] for (c,peer,decision,rank),prob in zip(prepared,pyes[1:],strict=True)]
            answers.append(dict(t=f,q=q,track=k,slot=slot,known=ref,replay=pyes[0],visual=info['input']['visual'],
                             probabilities=[[q,key,pyes[0]],*[r[:3] for r in qualified]],roles=[r[3:] for r in qualified]))
        cost.update(calls=1,tokens=visual,new_queries=len(prepared),packed=int(bool(prepared)),
                    prepare_seconds=ready-begin,score_seconds=finish-ready)
    backend.check_versions()
    assert cost['calls']==p['calls'] and cost['tokens']==p['tokens'],(d,v,dict(cost),p['tokens'])
    assert not guard and max(reorder,default=0.)==0.
    root.mkdir(parents=True,exist_ok=True)
    payload=root/'scores.json'
    write(payload,answers)
    write(receipt,dict(plan=proof,scores=sha(payload),errors=errors,cost=dict(cost),reorder=reorder,
                       seconds=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
                       device=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))
    print('SEALED',d,v,'new',cost['new_queries'],'visual',cost['tokens'],'time',round(perf_counter()-start,2),flush=True)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    batch=read(OUT/'admission.json')
    p=OUT/'plan.json'
    assert batch['plan']==sha(p)
    units=read(p)['units']
    start=perf_counter()
    root=OUT/'workers'
    root.mkdir(parents=True,exist_ok=True)
    temp=shared.parent.probe.full.run.raw.IncrementalTeacher(shared.parent.probe.full.run.cold.kd.ROOT,[],
                                                     root/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    packed.PADDED=packed.CANONICAL=packed.FP32_HEAD=True
    outputs={}
    for path in batch['cards'][gpu]:
        f=Path(path)
        acquire(f,units[path],temp,guard)
        target=OUT/'evidence'/f.parent.name/f.stem/'sealed.json'
        outputs[str(target)] = sha(target)
    frozen=temp.close()
    assert frozen['backend_unmodified'] and not frozen['cache_hits'] and not guard
    write(root/f'{gpu}.json',dict(units=outputs,teacher=frozen,wall_seconds=perf_counter()-start,GT_open_attempts=0))


def launch(*, expected_units=148, exact_budget=True):
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    p=read(plan)
    assert not p['GT_open_attempts'] and p['protocol']==sha(PROTOCOL)
    paths = [Path(f) for f in p['units']]
    pending = [f for f in paths if not (OUT/'evidence'/f.parent.name/f.stem/'sealed.json').exists()]
    start=perf_counter()
    if pending:
        snapshot=shared.parent.probe.full.run.cold.snapshot()
        gpus=[g for g,z in sorted(snapshot.items(),key=lambda x:len(x[1]['jobs']))
              if 'A800' in z['name'] and int(z['memory.free'])>=30*1024]
        assert gpus
        costs={gpu:0 for gpu in gpus}
        cards={gpu:[] for gpu in gpus}
        counts={f:read(f)['calls'] for f in pending}
        for f in sorted(pending,key=lambda f:-counts[f]):
            gpu = min(gpus,key=costs.get)
            cards[gpu].append(str(f))
            costs[gpu]+=counts[f]
        marker=OUT/'admission.json'
        write(marker,dict(cards={g:fs for g,fs in cards.items() if fs},snapshot=snapshot,plan=sha(plan),cost=costs))
        logs=OUT/'logs'
        logs.mkdir(exist_ok=True)
        print('GPU ADMISSION',costs,flush=True)

        def execute(gpu):
            with (logs/f'{gpu}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',gpu],check=True,stdout=log,stderr=subprocess.STDOUT,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))

        with ThreadPoolExecutor(len(gpus)) as pool:
            list(pool.map(execute,read(marker)['cards']))
    rows, units, costs = defaultdict(list), {}, defaultdict(Counter)
    for f in paths:
        m=OUT/'evidence'/f.parent.name/f.stem/'sealed.json'
        r=read(m)
        assert r['plan']==p['units'][str(f)] and r['scores']==sha(m.with_name('scores.json')) and not r['GT_open_attempts']
        rows[f.parent.name].extend(r['errors'])
        costs[f.parent.name].update(r['cost'])
        units[str(m)]=sha(m)
    all_errors=[e for src in rows.values() for e in src]
    parity={d:dict(n=len(a),mean=mean(a),p99=float(np.quantile(a,.99)),max=max(a)) for d,a in dict(rows,ALL=all_errors).items()}
    passed=all(x['mean']<=.015 and x['p99']<=.075 for x in parity.values())
    assert not guard and len(units)==expected_units
    visual = sum(x['tokens'] for x in costs.values())
    assert visual <= p['totals']['tokens']
    assert not exact_budget or visual == p['totals']['tokens']
    write(OUT/'evidence_seal.json',dict(plan=sha(plan),units=units,cost=costs,parity=parity,passed=passed,
                   wall=perf_counter()-start,GT_open_attempts=0))
    print('FULL CLOCK OBSERVED',parity,'passed',passed,flush=True)


def predict_one(item, *, use_video_ttl=False):
    guard=gaze.generation_guard()
    f,h = item
    marker=Path(f)
    seal=read(marker)
    assert sha(marker)==h and not seal['GT_open_attempts']
    d,v=marker.parent.parent.name,marker.parent.name
    file=OUT/'plans'/d/(v+'.json')
    p=read(file)
    assert sha(file)==seal['plan']
    src,pin=p['src']
    assert sha(Path(src))==pin
    z=read(Path(src))
    _,_,_,target,md,obs,base,raw=archive.bank(z['unit'])
    evidence=marker.with_name('scores.json')
    assert sha(evidence)==seal['scores']
    answers=read(evidence)
    paid=z['paid']
    ttl=archive.FPS[target] if use_video_ttl else shared.TTL
    masks=shared.replay(obs,raw,base,paid,answers,ttl=ttl)
    keep=obs[:,0]<=p['mid']
    prefix=shared.replay(obs[keep],raw[:,keep],base[:,keep],[x for x in paid if x[0]<=p['mid']],
                         [x for x in answers if x['t']<=p['mid']],ttl=ttl)
    root=OUT/'predictions'/d/v
    old=z['unit']['task']
    tasks={'BASE':old}
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['unit']['seal_sha256'])
    for a,mask in masks.items():
        np.testing.assert_array_equal(mask[:,keep],prefix[a])
        tasks[a]=old if np.array_equal(mask,base) else official.compact.save_mask(root/a,md,mask.ravel(),card,a,old)
    assert not guard
    root.mkdir(exist_ok=True,parents=True)
    return official.seal(root,dict(key=p['key'],tasks=tasks,source=h,calls=p['calls'],tokens=p['tokens'],
                      queries=p['queries'],audit=seal['cost']))


def predict(*, expected_units=148, use_video_ttl=False):
    guard=gaze.generation_guard()
    start=perf_counter()
    p=OUT/'evidence_seal.json'
    z=read(p)
    assert not z['GT_open_attempts'] and len(z['units'])==expected_units and z['passed']
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(partial(predict_one,use_video_ttl=use_video_ttl),z['units'].items()))
    assert len(units)==expected_units and not guard
    totals=read(OUT/'plan.json')['totals']
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(PROTOCOL):sha(PROTOCOL)},
                  totals=totals,seconds=perf_counter()-start,GT_open_attempts=0))
    print('FULL CLOCK PREDICTIONS SEALED',len(units),flush=True)


def verify_answers(item):
    from scripts.a800_face_proxy_risk import truth
    f,digest=item
    p=Path(f)
    z=read(p)
    assert sha(p)==digest and z['scores']==sha(p.with_name('scores.json'))
    d,v=p.parent.parent.name,p.parent.name
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    lab=truth(md,target,v)
    ids={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    quality=defaultdict(Counter)
    for x in read(p.with_name('scores.json')):
        i=ids[x['t'],x['track']]
        peer_answers = [answer for answer in x['probabilities'] if answer[0]!=x['q']]
        for (q,_,p),(role,_) in zip(peer_answers,x['roles'],strict=True):
            y=bool(lab[q,i])
            r=quality[role]
            r.update(n=1,positive=int(y),brier=(p-y)**2,high=int(p>=.9),high_true=int(p>=.9 and y),
                     low=int(p<=.1),low_correct=int(p<=.1 and not y))
    return d,quality


def evaluate():
    refs=read(PUBLIC/'face_latest_count_identity_20261203.json')['single_box_reference']
    result=official.evaluate(OUT,methods=METHODS,expected_units=148,comparisons=[(a,'BASE') for a in METHODS])
    sealed=read(OUT/'evidence_seal.json')
    with ProcessPoolExecutor(12) as pool:
        records=list(pool.map(verify_answers,sealed['units'].items()))
    quality=defaultdict(lambda:defaultdict(Counter))
    for d,t in records:
        for a,b in t.items():
            quality[d][a].update(b)
    metric=result['metrics']['native']
    formal=mean(r['BASE']['HOTA'] for r in metric.values())
    delta={d:{a:m['HOTA']-r['BASE']['HOTA'] for a,m in r.items()} for d,r in metric.items()}
    macro={a:mean(x[a] for x in delta.values()) for a in METHODS}
    wins=sum(x['HOLD']>0 for x in delta.values())
    passed=macro['HOLD']>=.5 and wins>=4 and all(delta[d]['HOLD_AT_BASE']>0 for d in ('C2','C5'))
    result.update(teacher_new_calls=sum(x['calls']+x.get('audit_forwards',0) for x in sealed['cost'].values()),
                  teacher_scored_answers=sum(x['calls']+x['new_queries']+x.get('audit_queries',0)
                                             for x in sealed['cost'].values()),
                  extra_text_answers=sum(x['new_queries'] for x in sealed['cost'].values()),formal=formal,
                  macro_delta=macro,deltas=delta,hold_wins=wins,passed=passed,quality=quality,costs=sealed['cost'],
                  parity=sealed['parity'],engine_wall=sealed['wall'],future_frames=0)
    write(PUBLIC/(NAME+'.json'),result)
    summary=[[d,refs[d]['single'],r['BASE']['HOTA'],*[r[a]['HOTA'] for a in METHODS],
              delta[d]['HOLD'],r['HOLD']['HOTA']-refs[d]['single']] for d,r in metric.items()]
    costs=[[d,c['calls'],c['tokens'],c['packed'],c['new_queries'],c['prepare_seconds'],c['score_seconds'],
              c.get('audit_visual_tokens',0)] for d,c in sealed['cost'].items()]
    rows=[[d,a,n['n'],n['positive'],n['brier']/n['n'],n['high'],n['high_true'],n['low'],n['low_correct']]
          for d,r in quality.items() for a,n in r.items()]
    sections=['# 同视觉成本的六方向打包观察扩展',
              f'148 个方向–视频，3,506 条表达，14,038 个原注视地址。独立增加 {result["extra_text_answers"]:,} 个文字答案。'
              f'HOLD 的六方向平均 HOTA 差为 {macro["HOLD"]:+.6f}，正向 {wins}/6，晋级 {passed}。',
              table(['方向','历史单框','BASE',*METHODS,'HOLD 减 BASE','HOLD 减单框'],summary),
              table(['方向','原地址','视觉 token','打包地址','增加整句','视觉准备秒','模型评分秒','审计额外 token'],costs),
              table(['方向','提名','候选','GT 正','Brier','高置信 Yes','高置信真正','高置信 No','高置信真负'],rows),
              '官评与精确复算为独立离线进程，生成阶段 GT 打开 0、未来帧 0。原付费时钟锁定。'
              'GPU 重新计算全部原视觉前缀并核对同样的预算；原模型使用封存答复。单元共用已加载权重，不是完整三域冷启动。',
              f'[预登记]({NAME}_PROTOCOL.md) · [完整 DetA、AssA、IDF1、行数、误差归因和区间]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(sections)+'\n')
    print('HOLD',macro,'wins',wins,'passed',passed,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','worker','launch','predict','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
