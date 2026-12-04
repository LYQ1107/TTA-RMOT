"""Share visual and linguistic prefixes across isolated questions at sealed fixations."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from scripts import a800_face_multifocal as multi
from scripts import a800_face_shared_query_tree as trie

NAME = 'face_query_fanout_20261204'
OUT = Path('/dev/shm') / NAME
PARENT = multi.PILOT_OUT.with_name(multi.NAME+'_full')
ARMS = ('RANDOM','MARGIN','FOCUS')
METHODS = ('K4',*ARMS,'FOCUS_POINT')
PROTOCOL = OUT/'PROTOCOL.md'
panel, run, formal, gaze = multi.panel, multi.run, multi.formal, multi.gaze
read, write, sha = multi.read, multi.write, multi.sha
pin, verified = multi.witness.pinned, multi.witness.verified
INSTRUCTION = ('The first image is a wide view with the candidates A green, B orange, C blue, and D pink. '
               'Short lines indicate only earlier positions. The second image is the close-up of the requested candidate. ')


def task_inputs(z):
    record = verified(z)
    rows = verified(record['rows'])
    plan = verified(record['plan'])
    d,v,source,target,md,obs,_,raw = multi.archive.bank(verified(plan['clock'])['unit'])
    ty = multi.typed_candidates(md['videos'][v])[0] if target == 'KITTI-V2' else np.ones(len(obs),int)
    qt = np.asarray([multi.intent(e['query_text'])[0] for e in md['episodes']]) if target == 'KITTI-V2' else np.ones(len(raw),int)
    return d,v,target,md,obs,raw,ty,qt,rows


def schedule(key,rows,obs,raw,ty,qt,fps):
    by_frame = gaze.by_frame(obs)
    asked, today = {}, set()
    previous = None
    jobs = []
    for r in rows:
        t = r['frame']
        if previous is not None and t != previous:
            for q,k in today:
                asked[q,k] = previous
            today.clear()
        previous = t
        arms = {a:[] for a in ARMS}
        exhaustive = []
        for owner,(i,k) in enumerate(zip(r['cols'],r['tracks'],strict=True)):
            excluded = set(r['queries'][owner])
            qids = np.asarray([q for q in np.flatnonzero(qt==ty[i]) if q not in excluded],int)
            c = by_frame[t]
            same = c[ty[c]==ty[i]]
            margins = raw[np.ix_(qids,same)]
            s = margins.std(axis=1)
            z = (raw[qids,i]-margins.mean(axis=1))/np.maximum(s,.10)
            novelty = np.asarray([asked.get((int(q),k),-fps) < t-fps+1 for q in qids])
            seed = int.from_bytes(sha256(f'0/{key}/{t}/{r["slot"]}/{k}'.encode()).digest()[:4],'little')
            order = (np.random.RandomState(seed).permutation(len(qids)),
                     np.lexsort((qids,-raw[qids,i])),
                     np.lexsort((qids,-z,-novelty.astype(int))))
            for arm,idx in zip(ARMS,order,strict=True):
                arms[arm].extend([owner,int(q)] for q in qids[idx[:8]])
            today.update((q,k) for j,q in arms['FOCUS'] if j==owner)
            if r['slot']%32==0:
                exhaustive.extend([owner,int(q)] for q in qids)
        assert len({len(r) for r in arms.values()})==1
        jobs.append(dict(slot=r['slot'],arms=arms,exhaustive=exhaustive))
    return jobs


def prepare_unit(job):
    key,evidence = job
    guard = gaze.generation_guard()
    d,v,target,md,obs,raw,ty,qt,rows = task_inputs(evidence)
    assert key == f'{d}/{v}'
    frames = obs[:,0]
    stop = int((frames.min()+frames.max())//2)
    keep = frames<=stop
    args = (key,rows,obs,raw,ty,qt,multi.archive.FPS[target])
    jobs = schedule(*args)
    short = schedule(key,[r for r in rows if r['frame']<=stop],obs[keep],raw[:,keep],ty[keep],qt,args[-1])
    assert jobs[:len(short)]==short and not guard
    path = OUT/'plan'/key/'sealed.json'
    budget = sum(len(z['arms']['FOCUS']) for z in jobs)
    write(path,dict(evidence=evidence,jobs=jobs,key=key,budget=budget,frames=len(rows),GT_open_attempts=0))
    return key,pin(path)


def prepare():
    guard = gaze.generation_guard()
    p = PARENT/'evidence.json'
    first = read(p)
    assert len(first['units'])==148 and not first['GT_open_attempts']
    trie.contract()
    multi.contract()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(prepare_unit,first['units'].items()))
    assert not guard
    total = sum(verified(r)['budget'] for r in units.values())
    write(OUT/'plan.json',dict(units=units,source=pin(p),protocol=sha(PROTOCOL),budget=total,GT_open_attempts=0))
    print('SEALED SCHEDULE',len(units),'answers per arm',total,flush=True)


def spine(prefix, branches):
    """Compose independent mixed-resolution branches in preorder."""
    size = len(prefix)+sum(len(b[0]) for b in branches)
    flat, end = list(prefix), [size]*len(prefix)
    starts = []
    for tokens,_,right,_ in branches:
        at = len(flat)
        starts.append(at)
        flat.extend(tokens)
        end.extend((at+right).tolist())
    return flat,np.asarray(end),starts


@torch.inference_mode()
def score(backend,images,prompts,owners):
    start = perf_counter()
    model = backend.model
    visual, ids, bind = panel.encode_panel(backend,images,prompts)
    owners = np.asarray(owners)
    head,crops,_ = multi.split_tokens(ids[0],model.config,4)
    tails = []
    for row in ids:
        h,c,t = multi.split_tokens(row,model.config,4)
        assert h==head and c==crops
        tails.append(t)
    reference = bind(ids[0])
    grid = reference['image_grid_thw']
    raw = reference['input_ids']
    h = len(head)
    branches,axes = [],[]
    groups = [np.flatnonzero(owners==i) for i in range(4)]
    for i,crop in enumerate(crops):
        group = groups[i]
        keys = [crop+tails[idx] for idx in group] if len(group) else [crop]
        b = trie.tree(keys,len(crop))
        branches.append(b)
        seq = raw.new_tensor(head+crop)[None,:]
        pos,_ = model.model.get_rope_index(input_ids=seq,image_grid_thw=grid[[0,i+1]])
        axes.append(pos)
    flat,end,offset = spine(head,branches)
    events = np.zeros(len(owners),int)
    data = bind(flat)
    positions = [axes[0][:,:,:h]]
    for group,branch,axis,at in zip(groups,branches,axes,offset,strict=True):
        _,depth,_,leaves = branch
        assert torch.equal(axis[:,:,:h],positions[0])
        positions.append(axis[:,:,h:])
        extra = sum(int(x)>0 for x in depth)
        if extra:
            tail = axis.new_tensor(depth[-extra:])+axis.amax()
            positions.append(tail.expand(3,1,-1))
        if len(group):
            events[group] = np.asarray(leaves)+at
    data['position_ids'] = torch.cat(positions,dim=-1)
    ix = torch.arange(len(flat),device=raw.device)
    visible = (ix[None,:]<=ix[:,None]) & (ix[:,None]<ix.new_tensor(end)[None,:])
    data['attention_mask'] = torch.zeros_like(visible,dtype=model.dtype).masked_fill(
        ~visible,torch.finfo(model.dtype).min)[None,None]
    hidden = model.model(**data,use_cache=False).last_hidden_state[0,raw.new_tensor(events)]
    p = panel.packed.score_tokens(backend,hidden).cpu().tolist()
    return dict(p=p,visual=visual,language=len(flat)-visual,seconds=perf_counter()-start)


def run_unit(plan,backend,guard,check):
    z = verified(plan)
    dest = OUT/'answers'/z['key']
    receipt = dest/'sealed.json'
    if receipt.exists():
        r = read(receipt)
        assert r['plan']==plan and not r['GT_open_attempts']
        verified(r['rows'])
        return pin(receipt)
    d,v,target,md,obs,_,_,_,rows = task_inputs(z['evidence'])
    active = md['videos'][v]
    root = Path(active['image_root'])
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    box = {tuple(o):tuple(map(float,line.split(',')[2:6])) for o,line in zip(obs,active['lines'],strict=True)}

    @lru_cache(maxsize=2)
    def frame(t):
        f = root/f'{t:06d}{extension}'
        with Image.open(f) as im:
            return im.convert('RGB'), sha(f)

    result, cost, audit = [],defaultdict(Counter),{}
    for idx,(r,s) in enumerate(zip(rows,z['jobs'],strict=True)):
        t = r['frame']
        assert s['slot']==r['slot']
        im,stamp = frame(t)
        assert stamp==r['frame_sha256']
        tracks = r['tracks']
        tails = {}
        for k in tracks:
            trail = []
            for time in range(t,t-5,-1):
                if (time,k) not in box:
                    break
                trail.append(box[time,k])
            tails[k] = trail[::-1]
        with patch.object(panel,'COLORS',multi.COLORS), patch.object(panel,'MARKS',multi.MARKS):
            surround = panel.scene(im,tracks,tails,(256,128))
        crops = [backend.upstream['crop_with_margin'](im,box[t,k],.20,None,8) for k in tracks]
        views = [surround,*[panel.letterbox(c,(128,128))[0] for c in crops]]
        assert multi.images_sha(views)==r['arms']['K4']['image_sha256']
        booked = [(j,q) for j,q,_ in r['arms']['K4']['answers']]
        union = sorted(set(booked).union(*(map(tuple,a) for a in s['arms'].values())))

        def query(labels,arm,dense=False):
            prompts = [INSTRUCTION+f"For candidate {multi.MARKS[j]} only, does the marked object match this description? "
                       f"Description: {md['episodes'][q]['query_text']}. Answer Yes or No." for j,q in labels]
            who = [j for j,q in labels]
            torch.cuda.synchronize()
            start = perf_counter()
            if dense:
                out = multi.score(backend,views,prompts,who)
            else:
                out = score(backend,views,prompts,who)
            torch.cuda.synchronize()
            cost[arm].update(seconds=perf_counter()-start,answers=len(labels),forwards=1,
                             visual=out['visual'],language=out['language'])
            assert out['visual']==96
            return dict(zip(labels,out['p'],strict=True))

        bank = query(union,'BANK')
        if idx==0 and check:
            focus = sorted(set(booked+list(map(tuple,s['arms']['FOCUS']))))
            small = query(booked,'K4_TIMED')
            alone = query(focus,'FOCUS_TIMED')
            # Match the full roster and prevent other crops from being visible.
            old = query(focus,'UNSHARED_TIMED',dense=True)
            audit = {'old': [abs(bank[j,q]-p) for j,q,p in r['arms']['K4']['answers']],
                     'unshared': [abs(alone[k]-old[k]) for k in focus],
                     'union': [abs(bank[k]-alone[k]) for k in focus],
                     'base': [abs(bank[k]-small[k]) for k in booked]}
        extras = sorted(set(map(tuple,s['exhaustive']))-bank.keys())
        for begin in range(0,len(extras),80):
            bank.update(query(extras[begin:begin+80],'EXHAUSTIVE'))
        result.append(dict(slot=s['slot'],prob=[[j,q,score] for (j,q),score in sorted(bank.items())]))
        backend.check_versions()
    path = dest/'scores.json'
    write(path,result)
    assert not guard
    write(receipt,dict(key=z['key'],plan=plan,rows=pin(path),cost=cost,audit=audit,
                       peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(receipt)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    start = perf_counter()
    p = OUT/'plan.json'
    roles = read(OUT/'admission.json')
    assert roles['plan']==sha(p)
    units = read(p)['units']
    teacher = panel.clock.shared.parent.probe.full.run.raw.IncrementalTeacher(
        panel.clock.shared.parent.probe.full.run.cold.kd.ROOT,[],OUT/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    panel.packed.FP32_HEAD = True
    jobs = {k:run_unit(units[k],teacher.backend,guard,i==0) for i,k in enumerate(roles['jobs'][gpu])}
    status = teacher.close()
    assert status['backend_unmodified'] and status['teacher_weight_sha256']==multi.EXPECTED_WEIGHT_SHA
    assert not status['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=jobs,teacher=status,elapsed=perf_counter()-start,GT_open_attempts=0))


def launch():
    start = perf_counter()
    guard = gaze.generation_guard()
    p = OUT/'plan.json'
    plans = read(p)
    assert plans['protocol']==sha(PROTOCOL) and not plans['GT_open_attempts']
    inventory = panel.clock.shared.parent.probe.full.run.cold.snapshot()
    devices = [g for g,r in sorted(inventory.items(),key=lambda a:(len(a[1]['jobs']),-int(a[1]['memory.free'])))
               if 'A800' in r['name'] and int(r['memory.free'])>=20*1024]
    assert devices
    jobs,sizes = {gpu:[] for gpu in devices},Counter()
    weights = {k:(x['frames']+x['budget']/32+sum(len(r['exhaustive']) for r in x['jobs'])/40)
               for k,pin in plans['units'].items() if (x:=verified(pin))}
    for key in sorted(weights,key=lambda k:-weights[k]):
        gpu = min(devices,key=sizes.__getitem__)
        jobs[gpu].append(key)
        sizes[gpu] += weights[key]
    write(OUT/'admission.json',dict(jobs=jobs,plan=sha(p),inventory=inventory))
    print('GPUS',dict(sizes),flush=True)

    def launch_one(gpu):
        with (OUT/f'gpu_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u',__file__,'worker',gpu],check=True,stdout=log,
                           stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))

    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(launch_one,devices))
    roots,units,audit = {},{},defaultdict(list)
    for gpu in devices:
        r = OUT/f'worker_{gpu}.json'
        info = read(r)
        assert not info['GT_open_attempts']
        roots[gpu] = pin(r)
        units.update(info['units'])
    for unit in units.values():
        for name,v in verified(unit)['audit'].items():
            audit[name].extend(v)
    assert len(units)==148 and not guard
    errors = {k:dict(n=len(v),p99=float(np.quantile(v,.99)),maximum=max(v)) for k,v in audit.items()}
    assert len(errors)==4 and all(v['p99']<=.075 for v in errors.values()),errors
    write(OUT/'evidence.json',dict(units=units,workers=roots,parity=errors,elapsed=perf_counter()-start,
                                 plan=pin(p),GT_open_attempts=0))
    print('SEALED TEACHER RESPONSES',errors,perf_counter()-start,flush=True)


def add_evidence(obs,raw,base,ty,events,fps):
    """Apply immediate and recent observations as additive predictions."""
    result = {a:base.copy() for a in (*ARMS,'FOCUS_POINT')}
    active = {a:{} for a in ARMS}
    last = None
    for t,columns in gaze.by_frame(obs).items():
        where = {int(obs[i,1]):i for i in columns}
        relatives = {kind:columns[ty[columns]==kind] for kind in np.unique(ty[columns])}
        if last != t-1:
            for state in active.values():
                state.clear()
        for a in ARMS:
            for q,k in list(active[a]):
                if k not in where or t-active[a][q,k]>=fps:
                    del active[a][q,k]
            for (q,k),values in events[a].get(t,{}).items():
                j = where[k]
                if float(np.mean(values))>=.90:
                    active[a][q,k] = t
                    result[a][q,j] = True
                    if a=='FOCUS':
                        result['FOCUS_POINT'][q,j] = True
                else:
                    active[a].pop((q,k),None)
            for (q,k),start in active[a].items():
                j = where[k]
                if start==t:
                    continue
                pool = relatives[ty[j]]
                scores = raw[q,pool]
                value = raw[q,j]
                better = int(((scores>value) | ((scores==value)&(obs[pool,1]<k))).sum())
                if better < (len(pool)+1)//2:
                    result[a][q,j] = True
        last = t
    return result


def runtime_contract():
    obs = np.asarray([[t,k] for t in (1,2,3,5) for k in (1,2)])
    raw = np.tile([[2.,-1.]],(1,4))
    base = np.zeros_like(raw,dtype=bool)
    ty = np.ones(len(obs),int)
    events = {a:{1:{(0,1):[.95]},3:{(0,1):[.5]}} for a in ARMS}
    full = add_evidence(obs,raw,base,ty,events,4)
    np.testing.assert_array_equal(full['FOCUS'],[[1,0,1,0,0,0,0,0]])
    np.testing.assert_array_equal(full['FOCUS_POINT'],[[1,0,0,0,0,0,0,0]])
    assert all(np.all(full[a]>=base) for a in full)
    print('PASS causal add, rank, contrary answers, missing-frame reset and terminal prefix',flush=True)


def predictions(job):
    key,answer,prior = job
    guard = gaze.generation_guard()
    receipt = verified(answer)
    s = verified(receipt['plan'])
    old = verified(prior)
    assert key==s['key']==old['key']
    d,v,target,md,obs,raw,ty,qt,rows = task_inputs(s['evidence'])
    base = run.official.fair.source_mask(old['tasks']['K4_ADD'],old['pins']['K4_ADD'],md)
    events = {a:defaultdict(lambda:defaultdict(list)) for a in ARMS}
    for row,pick,record in zip(rows,s['jobs'],verified(receipt['rows']),strict=True):
        assert row['slot']==pick['slot']==record['slot']
        cache = {(j,q):p for j,q,p in record['prob']}
        for a in ARMS:
            for j,q in pick['arms'][a]:
                events[a][row['frame']][q,row['tracks'][j]].append(cache[j,q])
    fps = multi.archive.FPS[target]
    output = add_evidence(obs,raw,base,ty,events,fps)
    stop = int((obs[0,0]+obs[-1,0])//2)
    keep = obs[:,0]<=stop
    short = add_evidence(obs[keep],raw[:,keep],base[:,keep],ty[keep],
                         {a:{t:ev for t,ev in e.items() if t<=stop} for a,e in events.items()},fps)
    tasks = {'BASE':old['tasks']['BASE'],'K4':old['tasks']['K4_ADD']}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
    dest = OUT/'tracking'/'predictions'/key
    counts = {}
    for a,mask in output.items():
        np.testing.assert_array_equal(short[a],mask[:,keep])
        assert np.all(mask>=base)
        tasks[a] = (tasks['K4'] if np.array_equal(mask,base) else
                    run.official.compact.save_mask(dest/a,md,mask.ravel(),card,a,tasks['BASE']))
        counts[a] = int((mask!=base).sum())
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=tasks,source=answer,audit=dict(changes=counts)))


def generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    runtime_contract()
    p = OUT/'evidence.json'
    prior = PARENT/'official'/'before_GT.json'
    old = {verified(u)['key']:u for u in read(prior)['units'].items()}
    e = read(p)
    assert len(e['units'])==len(old)==148 and not e['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(predictions,((k,u,old[k]) for k,u in e['units'].items())))
    assert not guard
    write(OUT/'tracking'/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(prior):sha(prior)},
          seconds=perf_counter()-start,totals=dict(videos=148,queries=3506),GT_open_attempts=0))
    print('SEALED TRACKING',len(units),perf_counter()-start,flush=True)


def answer_diagnostic(job):
    from scripts.a800_face_proxy_risk import truth

    key,pin = job
    rec = verified(pin)
    s = verified(rec['plan'])
    d,v,target,md,obs,raw,ty,qt,rows = task_inputs(s['evidence'])
    y = truth(md,target,v)
    official = verified(multi.witness.pinned(PARENT/'official'/'masks'/key/'sealed.json'))
    base = run.official.fair.source_mask(official['tasks']['K4_ADD'],official['pins']['K4_ADD'],md)
    m = defaultdict(Counter)
    for r,step,sc in zip(rows,s['jobs'],verified(rec['rows']),strict=True):
        probs = {(j,q):p for j,q,p in sc['prob']}
        for a,asks in (*step['arms'].items(),('EXHAUSTIVE',step['exhaustive'])):
            for j,q in asks:
                p = probs[j,q]
                ok = bool(y[q,r['cols'][j]])
                if step['exhaustive']:
                    missed = ok and not base[q,r['cols'][j]]
                    m[a].update(audit_reachable=int(missed),audit_high=int(missed and p>=.90))
                m[a].update(answers=1,true=int(ok),yes=int(p>=.90),true_yes=int(ok and p>=.90),
                            brier=(p-ok)**2)
    return d,m,rec['cost'],rec['peak']


def official():
    e = read(OUT/'evidence.json')
    p = OUT/'tracking'
    assert not read(p/'before_GT.json')['GT_open_attempts']
    prior = read(formal.previous.OUT/'before_GT.json')
    order = [verified(r)['key'] for r in prior['units'].items()]
    comps = [(a,'K4') for a in ARMS] + [('FOCUS','MARGIN'),('FOCUS','RANDOM'),('FOCUS','FOCUS_POINT')]
    scores = run.official.evaluate(p,methods=METHODS,expected_units=148,unit_order=order,comparisons=comps)
    native = scores['metrics']['native']
    h = lambda m: float(np.mean([r[m]['HOTA'] for r in native.values()]))
    base = h('BASE')
    assert abs(base-45.580778)<.000001
    gains = {m:h(m)-base for m in METHODS}
    deltas = {m:h(m)-h('K4') for m in METHODS}
    qualify = deltas['FOCUS'] >= .25 and all(r['FOCUS']['HOTA']>r['K4']['HOTA'] for r in native.values())
    qualify &= min(deltas['FOCUS']-deltas['MARGIN'],deltas['FOCUS']-deltas['RANDOM'])>0
    with ProcessPoolExecutor(12) as pool:
        bank_diagnostics = list(pool.map(answer_diagnostic,e['units'].items()))
    qstats = defaultdict(lambda:defaultdict(Counter))
    qtotal = defaultdict(Counter)
    costs = defaultdict(Counter)
    peak = 0
    for d,stats,cost,mem in bank_diagnostics:
        for a,c in cost.items():
            costs[a].update(c)
        for a,m in stats.items():
            qstats[d][a].update(m)
            qtotal[a].update(m)
        peak = max(peak,mem)
    result = dict(scores=scores,gains=gains,delta_vs_K4=deltas,qualifies=qualify,posthoc=qstats,
                  question_totals=qtotal,actual=costs,peak=peak,elapsed=e['elapsed'],parity=e['parity'],
                  teacher=pin(OUT/'evidence.json'),GT_open_attempts=0,exact_recompute_error=0.)
    write(OUT/'results.json',result)
    names = ('BASE',*METHODS)
    table = multi.table
    lines = ['# 同像素多问句的完整六向诊断','',
             f"完整 148 单元、3,506 表达。原 ACTIVE_HOLD 为 {base:.6f}。相对于已有四候选同帧追加，FOCUS 变化为 {deltas['FOCUS']:+.6f}。"
             f"接受进入正式预算交换验证的预登记门槛 {qualify}。所有生成阶段 GT 打开为 0，TrackEval 精确复算误差 0.0。",'',
             table(['方向',*names],[[d,*[f"{r[a]['HOTA']:.6f}" for a in names]] for d,r in native.items()]
                   +[['六向均值',*[f'{h(a):.6f}' for a in names]]]),'',
             table(['臂','询问','匹配','高置信 Yes','高置信真 Yes','均值 Brier','全问面板上的漏选真目标','其中高置信'],
                   [[a,m['answers'],m['true'],m['yes'],m['true_yes'],m['brier']/m['answers'],m['audit_reachable'],m['audit_high']]
                    for a,m in qtotal.items()]),'',
             table(['测量','前向次数','真实回答','视觉 token','语言 token','累计秒'],
                   [[a,v['forwards'],v['answers'],v['visual'],v['language'],v['seconds']] for a,v in costs.items()]),'',
             f"八卡教师作业实际墙钟 {e['elapsed']:.2f} 秒，包含进程启动、模型加载、预处理、并集和全问抽查。峰值分配显存 {peak/1024**3:.3f} GiB。"
             '前向时间独立于已有视觉窗口生成和 TrackEval。并集的实际成本按上表记账。','',
             '树中共享相同图像和完全相同的文字前缀，记录每个叶子的独立答复。共享注意力的实现借鉴前缀缓存与层次分解思想。'
             ' [SGLang](https://arxiv.org/abs/2312.07104) · [Hydragen](https://arxiv.org/abs/2402.05099)','',
             '[预登记](face_query_fanout_20261204_PROTOCOL.md) · [机器结果](face_query_fanout_20261204.json)']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('OFFICIAL',deltas,'qualified',qualify,'question counts',qtotal,flush=True)



def missed_readout(job):
    from scripts.a800_face_proxy_risk import truth

    key,pin = job
    rec = verified(pin)
    plan = verified(rec['plan'])
    if not any(s['exhaustive'] for s in plan['jobs']):
        return []
    d,v,target,md,obs,raw,ty,qt,rows = task_inputs(plan['evidence'])
    y = truth(md,target,v)
    old = verified(multi.witness.pinned(PARENT/'official'/'masks'/key/'sealed.json'))
    base = run.official.fair.source_mask(old['tasks']['K4_ADD'],old['pins']['K4_ADD'],md)
    observed = []
    for r,s,a in zip(rows,plan['jobs'],verified(rec['rows']),strict=True):
        if not s['exhaustive']:
            continue
        p = {(j,q):p for j,q,p in a['prob']}
        for j,q in s['exhaustive']:
            i = r['cols'][j]
            if not base[q,i]:
                observed.append([d,key,r['slot'],j,q,int(y[q,i]),p[j,q],float(raw[q,i])])
    return observed


def confidence():
    from scipy.stats import rankdata

    def auc(y,score):
        positive = y.astype(bool)
        n1 = int(positive.sum())
        return float((rankdata(score)[positive].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1)))

    def ap(y,score):
        order = np.argsort(-score,kind='stable')
        breaks = np.r_[np.flatnonzero(np.diff(score[order]))+1,len(y)]
        true = np.cumsum(y[order])[breaks-1]
        return float(np.dot(np.diff(np.r_[0,true])/true[-1],true/breaks))

    assert auc(np.array([0,1,1,0]),np.array([.2,.2,.8,.3]))==.625
    assert abs(ap(np.array([0,1,1,0]),np.array([.2,.2,.8,.3]))-.75)<1e-12

    pre = OUT/'tracking'/'before_GT.json'
    ev = OUT/'evidence.json'
    assert not read(pre)['GT_open_attempts']
    with ProcessPoolExecutor(12) as pl:
        by_unit = list(pl.map(missed_readout,read(ev)['units'].items()))
    slices = defaultdict(list)
    for v in by_unit:
        for r in v:
            slices[r[0]].append(r)
            slices['ALL'].append(r)
    edges = [0,.05,.2,.5,.7,.9,1.000001]
    results = {}
    for name,rows in slices.items():
        y,p,margin = np.array([r[-3:] for r in rows],float).T
        item = dict(n=len(y),matched=int(y.sum()),models={},groups={})
        for a,vals in (('teacher',p),('source',margin)):
            item['models'][a] = dict(auprc=ap(y,vals),auroc=auc(y,vals))
        item['probability_bins'] = [[int(((p>=lo)&(p<hi)).sum()),int(y[(p>=lo)&(p<hi)].sum())]
                                    for lo,hi in zip(edges[:-1],edges[1:],strict=True)]
        for dimension,index in (('hold_object',3),('hold_query',4)):
            groups = defaultdict(list)
            for r in rows:
                groups[r[1],r[2],r[index]].append(r[-3:])
            matched = []
            for cells in groups.values():
                labels,scores,prior = np.asarray(cells).T
                if labels.min()<labels.max():
                    matched.append([auc(labels,scores),auc(labels,prior)])
            item['groups'][dimension] = dict(mixed=len(matched),all=len(groups),
                mean=np.asarray(matched).mean(axis=0).tolist() if matched else [None,None])
        results[name] = item
    result = dict(slices=results,bins=edges,inputs={'teacher':pin(ev),'sealed_tracking':pin(pre)},
                  protocol=sha(OUT/'READOUT_PROTOCOL.md'))
    write(OUT/'readout.json',result)
    labels = ['方向','候选-问句','符合GT','教师 AUROC','源 AUROC','教师 AUPRC','源 AUPRC',
              '固定对象混合名单','教师/源','固定表达混合名单','教师/源']
    table = multi.table
    lines = []
    for d in sorted(results):
        item = results[d]
        x = item['models']
        g = item['groups']
        fmt = lambda ar: ' / '.join(f'{v:.3f}' if v is not None else '—' for v in ar)
        lines.append([d,item['n'],item['matched'],x['teacher']['auroc'],x['source']['auroc'],
                      x['teacher']['auprc'],x['source']['auprc'],g['hold_object']['mixed'],
                      fmt(g['hold_object']['mean']),g['hold_query']['mixed'],fmt(g['hold_query']['mean'])])
    text = ['# 全问抽查的排序与置信度归因','',
            '完全相同的候选–表达地址，排除 K4 已输出的候选和原先已问过的两个问题。固定对象衡量跨表达排序，固定表达衡量跨候选排序。','',
            table(labels,lines),'',
            table(['教师 p 区间','候选–表达','符合GT'],
                [[s,*c] for s,c in zip(('[0,.05)','[.05,.2)','[.2,.5)','[.5,.7)','[.7,.9)','[.9,1]'),
                                       results['ALL']['probability_bins'],strict=True)]),'',
            '[补充预登记](face_query_fanout_20261204_READOUT_PROTOCOL.md) · [完整诊断](face_query_fanout_20261204_readout.json)']
    (OUT/'READOUT.md').write_text('\n'.join(text)+'\n')
    print('READOUT',results['ALL'],flush=True)


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage')
    cli.add_argument('gpu',nargs='?')
    args = cli.parse_args()
    if args.stage == 'worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
