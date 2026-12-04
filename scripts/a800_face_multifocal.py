"""Acquire independent narrow observations at a fixed shared visual budget."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_branched_region as panel
from scripts import a800_face_asymmetric_witness as witness
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import table

NAME = 'face_multifocal_20261204'
MODULE = 'scripts.a800_face_multifocal'
PILOT_OUT = Path('/dev/shm') / NAME
OUT = PILOT_OUT
PROTOCOL = panel.PUBLIC / (NAME + '_PROTOCOL.md')
archive, gaze, read, sha, write = panel.archive, panel.gaze, panel.read, panel.sha, panel.write
formal, run = witness.formal, witness.run
ARMS = {'K2': (2, (256,128)), 'K4': (4, (128,128))}
KEY_VIDEO = {'Dance': 'dancetrack0004', 'SportsMOT': 'v_00HRwkvvjtQ_c001'}
COLORS = (*panel.COLORS, (80,173,255), (246,118,233))
MARKS = 'ABCD'
FULL_METHODS = ('K2_SWAP','K4_SWAP','K2_ADD','K4_ADD')


def schedule(obs, raw, types, query_types, paid, fps):
    frames = gaze.by_frame(obs)
    questions = {(t,q,k) for t,q,k,*_ in paid}
    visits, result = {}, []
    for slot, (t,q,k,*_) in enumerate(paid):
        if slot % 5:
            continue
        cols = frames[t]
        focal, = cols[obs[cols,1] == k]
        kind = types[focal]
        candidates = [int(i) for i in cols if types[i] == kind and i != focal]
        if kind != query_types[q] or len(candidates) < 3:
            continue

        def priority(i):
            track = int(obs[i,1])
            return (visits.get(track, -fps) > t - fps, raw[q,i] > 0, -float(raw[q,i]), track)

        chosen = [int(focal), *sorted(candidates, key=priority)[:3]]
        queries = []
        for i in chosen:
            track = int(obs[i,1])
            visits[track] = t
            choices = [int(j) for j in np.flatnonzero(query_types == kind)
                       if (t,j,track) not in questions]
            rr = [int(q)]
            questions.add((t,q,track))
            if choices:
                extra = min(choices,key=lambda j:(-float(raw[j,i]),j))
                rr.append(extra)
                questions.add((t,extra,track))
            queries.append(rr)
        result.append(dict(slot=slot,frame=int(t),tracks=obs[chosen,1].tolist(),cols=chosen,queries=queries))
    return result


def prepare_unit(job):
    key,pin = job
    guard = gaze.generation_guard()
    z = witness.verified(pin)
    assert not z['GT_open_attempts']
    d,v,_,target,md,obs,_,raw = archive.bank(z['unit'])
    assert key == f'{d}/{v}'
    ty = typed_candidates(md['videos'][v])[0] if target == 'KITTI-V2' else np.ones(len(obs),int)
    qt = np.asarray([intent(e['query_text'])[0] for e in md['episodes']]) if target == 'KITTI-V2' else np.ones(len(raw),int)
    fps = archive.FPS[target]
    rows = schedule(obs,raw,ty,qt,z['paid'],fps)
    stop = int((obs[0,0]+obs[-1,0])//2)
    keep = obs[:,0] <= stop
    early = schedule(obs[keep],raw[:,keep],ty[keep],qt,[a for a in z['paid'] if a[0]<=stop],fps)
    assert early == [r for r in rows if r['frame'] <= stop] and not guard
    path = OUT/'plan'/key/'sealed.json'
    write(path,dict(key=key,target=target,rows=rows,clock=pin,prefix_cut=stop,GT_open_attempts=0))
    return key,witness.pinned(path)


def plan():
    guard = gaze.generation_guard()
    path = archive.OUT/'before_GT.json'
    z = read(path)
    assert not z['GT_open_attempts'] and len(z['plans']) == 148
    assert all(sha(Path(f)) == h for f,h in z['margin_hashes'].items())
    indexed = {f'{Path(f).parent.name}/{Path(f).stem}':(f,h) for f,h in z['plans'].items()}
    assert len(indexed) == 148
    pilot = read(PILOT_OUT/'plan.json')['units'] if OUT != PILOT_OUT else {}
    chosen = {}
    for d,(source,target) in gaze.PAIRS.items():
        names = sorted(k.split('/')[1] for k in indexed if k.startswith(d+'/'))
        if OUT == PILOT_OUT and target in KEY_VIDEO:
            a = KEY_VIDEO[target]
            b = next(v for v in names if v != a and
                     (target != 'SportsMOT' or archive.recording(a) != archive.recording(v)))
            names = [a,b]
        for v in names:
            key = f'{d}/{v}'
            chosen[key] = indexed[key]
    assert len(chosen) == (16 if OUT == PILOT_OUT else 148)
    with ProcessPoolExecutor(12) as pool:
        units = dict(pilot)
        units.update(pool.map(prepare_unit,((k,p) for k,p in chosen.items() if k not in pilot)))
    assert set(units) == set(chosen)
    assert all(witness.verified(u)['clock'] == list(chosen[k]) for k,u in units.items())
    counts = {k:len(witness.verified(p)['rows']) for k,p in units.items()}
    assert sum(bool(v) for v in counts.values()) >= 8 and not guard
    write(OUT/'plan.json',dict(units=units,counts=counts,parent=witness.pinned(path),protocol=sha(PROTOCOL),
                              GT_open_attempts=0))
    print('PLAN',counts,'total',sum(counts.values()),flush=True)


def attention(head, crops, tails, owners, device):
    ends = np.cumsum([0,head,*crops,*tails])
    regions = [slice(i,j) for i,j in zip(ends[:-1],ends[1:],strict=True)]
    mask = torch.zeros((int(ends[-1]),int(ends[-1])),device=device,dtype=torch.bool)
    for region in regions:
        n = region.stop-region.start
        mask[region,:head] = True
        mask[region,region] = torch.ones((n,n),device=device,dtype=torch.bool).tril()
    for suffix,owner in zip(regions[1+len(crops):],owners,strict=True):
        mask[suffix,regions[1+owner]] = True
    return mask


def split_tokens(ids,config,n):
    starts = [i for i,t in enumerate(ids) if t == config.vision_start_token_id]
    assert len(starts) == n+1
    end = starts[-1]+1
    while ids[end] == config.image_token_id:
        end += 1
    bounds = [*starts[1:],end+1]
    return ids[:bounds[0]], [ids[a:b] for a,b in zip(bounds[:-1],bounds[1:],strict=True)], ids[bounds[-1]:]


@torch.inference_mode()
def score(backend,images,prompts,owners,*,audit=False):
    model = backend.model
    vis, ids, bind = panel.encode_panel(backend,images,prompts)
    n = len(images)-1
    head,crops,_ = split_tokens(ids[0],model.config,n)
    tails = []
    for seq in ids:
        h,c,tail = split_tokens(seq,model.config,n)
        assert h == head and c == crops
        tails.append(tail)
    data = bind([x for piece in (head,*crops,*tails) for x in piece])
    grid = data['image_grid_thw']
    tid = data['input_ids']
    positions = []
    for i,tail in zip(owners,tails,strict=True):
        p,_ = model.model.get_rope_index(input_ids=tid.new_tensor(head+crops[i]+tail)[None,:],
                                         image_grid_thw=grid[[0,i+1]])
        positions.append(p)
    h = len(head)
    crop_pos = [positions[owners.index(i)][:,:,h:h+len(c)] for i,c in enumerate(crops)]
    tail_pos = [p[:,:,h+len(crops[i]):] for i,p in zip(owners,positions,strict=True)]
    assert all(torch.equal(p[:,:,:h],positions[0][:,:,:h]) for p in positions)
    data['position_ids'] = torch.cat([positions[0][:,:,:h],*crop_pos,*tail_pos],dim=2)
    mask = attention(h,list(map(len,crops)),list(map(len,tails)),owners,backend.device)
    data['attention_mask'] = torch.zeros_like(mask,dtype=model.dtype).masked_fill(
        ~mask,torch.finfo(model.dtype).min)[None,None]
    ends = np.cumsum(list(map(len,tails))) + h + sum(map(len,crops)) - 1
    hidden = model.model(**data,use_cache=False).last_hidden_state[0,tid.new_tensor(ends)]
    p = panel.packed.score_tokens(backend,hidden).cpu().tolist()
    result = dict(p=p,visual=vis,language=int(tid.numel()-vis))
    if audit:
        own = owners[-1]
        _,single,attach = panel.encode_panel(backend,[images[0],images[own+1]],[prompts[-1]])
        assert single[0] == head+crops[own]+tails[-1]
        z = model.model(**attach(single[0]),use_cache=False).last_hidden_state[:,-1]
        result['parity'] = abs(p[-1] - panel.packed.score_tokens(backend,z).item())
    return result


def contract():
    mask = attention(3,[2]*4,[2]*8,[0,0,1,1,2,2,3,3],'cpu')
    assert not mask.triu(1).any()
    for i in range(8):
        rows = mask[11+i*2:13+i*2]
        own = 3+2*(i//2)
        assert rows[:,:3].all() and rows[:,own:own+2].all()
        assert not rows[:,3:own].any() and not rows[:,own+2:11+2*i].any()
    print('PASS eight prompts, four isolated local crops, shared causal scene',flush=True)


def process(pin,teacher,guard,*,do_audit):
    p = witness.verified(pin)
    key = p['key']
    dest = OUT/'answers'/key
    seal = dest/'sealed.json'
    if seal.exists():
        old = read(seal)
        assert old['plan'] == pin and not old['GT_open_attempts']
        witness.verified(old['rows'])
        return witness.pinned(seal)
    _,v,_,target,md,obs,_,_ = archive.bank(witness.verified(p['clock'])['unit'])
    active = md['videos'][v]
    src = Path(active['image_root'])
    box = {tuple(o):tuple(map(float,line.split(',')[2:6])) for o,line in zip(obs,active['lines'],strict=True)}
    backend = teacher.backend
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    rows, costs = [], defaultdict(Counter)
    start = perf_counter()

    @lru_cache(maxsize=2)
    def frame(t):
        path = src/f'{t:06d}{extension}'
        with Image.open(path) as im:
            return im.convert('RGB'), sha(path)

    for i,row in enumerate(p['rows']):
        t,tracks = row['frame'],row['tracks']
        im,stamp = frame(t)
        tails = {}
        for k in tracks:
            trail = []
            for time in range(t,t-5,-1):
                if (time,k) not in box:
                    break
                trail.append(box[time,k])
            tails[k] = trail[::-1]
        with patch.object(panel,'COLORS',COLORS), patch.object(panel,'MARKS',MARKS):
            surround = panel.scene(im,tracks,tails,(256,128))
        local = [backend.upstream['crop_with_margin'](im,box[t,k],.20,None,8) for k in tracks]
        assert all(x is not None for x in local)
        common = ('The first image is a wide view with the candidates A green, B orange, C blue, and D pink. '
                  'Short lines indicate only earlier positions. The second image is the close-up of the requested candidate. ')
        values = {}
        order = tuple(ARMS) if i%2 == 0 else tuple(reversed(ARMS))
        for arm in order:
            n,size = ARMS[arm]
            views = [surround,*[panel.letterbox(c,size)[0] for c in local[:n]]]
            labels = [(j,q) for j,queries in enumerate(row['queries'][:n]) for q in queries]
            prompts = [common+f"For candidate {MARKS[j]} only, does the marked object match this description? "
                       f"Description: {md['episodes'][q]['query_text']}. Answer Yes or No." for j,q in labels]
            owners = [j for j,_ in labels]
            torch.cuda.synchronize()
            now = perf_counter()
            out = score(backend,views,prompts,owners)
            torch.cuda.synchronize()
            costs[arm].update(forwards=1,boxes=n,answers=len(labels),visual=out['visual'],
                              language=out['language'],seconds=perf_counter()-now)
            assert out['visual'] == 96
            out['image_sha256'] = images_sha(views)
            out['answers'] = [[j,q,prob] for (j,q),prob in zip(labels,out.pop('p'),strict=True)]
            if i == 0 and do_audit:
                now = perf_counter()
                verify = score(backend,views,prompts,owners,audit=True)
                changed = [*views]
                changed[1] = Image.new('RGB',size,(180,20,110))
                interference = score(backend,changed,prompts,owners)
                torch.cuda.synchronize()
                out['parity'] = verify['parity']
                out['isolation'] = abs(verify['p'][-1] - interference['p'][-1])
                costs['AUDIT'].update(forwards=3,seconds=perf_counter()-now)
            values[arm] = out
        rows.append(dict(row,arms=values,frame_sha256=stamp))
        backend.check_versions()
    assert not guard
    path = dest/'rows.json'
    write(path,rows)
    write(seal,dict(plan=pin,rows=witness.pinned(path),costs=costs,elapsed=perf_counter()-start,
                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return witness.pinned(seal)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    start = perf_counter()
    guard = gaze.generation_guard()
    configure()
    admission = read(OUT/'admission.json')
    assert admission['plan'] == sha(OUT/'plan.json')
    teacher = panel.clock.shared.parent.probe.full.run.raw.IncrementalTeacher(
        panel.clock.shared.parent.probe.full.run.cold.kd.ROOT,[],OUT/f'teacher_{gpu}.sqlite',pf_mode='FACE_V6')
    panel.packed.FP32_HEAD = True
    keys = admission['jobs'][gpu]
    plans = read(OUT/'plan.json')['units']
    units = {k:process(plans[k],teacher,guard,do_audit=(i == 0)) for i,k in enumerate(keys)}
    status = teacher.close()
    assert status['backend_unmodified'] and status['teacher_weight_sha256'] == EXPECTED_WEIGHT_SHA
    assert not status['cache_hits'] and not guard
    write(OUT/f'gpu_{gpu}.json',dict(units=units,teacher=status,elapsed=perf_counter()-start,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    start = perf_counter()
    plan_path = OUT/'plan.json'
    p = read(plan_path)
    assert p['protocol'] == sha(PROTOCOL) and not p['GT_open_attempts']
    pilot = read(PILOT_OUT/'evidence.json') if OUT != PILOT_OUT else {'units':{},'workers':{}}
    reused = pilot['units']
    for key,pin in reused.items():
        rec = witness.verified(pin)
        assert rec['plan'] == p['units'][key] and not rec['GT_open_attempts']
        witness.verified(rec['rows'])
    needed = [k for k,n in p['counts'].items() if n and k not in reused]
    inventory = panel.clock.shared.parent.probe.full.run.cold.snapshot()
    free = [g for g,r in sorted(inventory.items(),key=lambda a:(len(a[1]['jobs']),-int(a[1]['memory.free'])))
            if 'A800' in r['name'] and int(r['memory.free']) >= 20*1024]
    assert free
    jobs = {g:[] for g in free}
    size = Counter()
    for key in sorted(needed,key=lambda k:-p['counts'][k]):
        g = min(free,key=lambda g:size[g])
        size[g] += p['counts'][key]
        jobs[g].append(key)
    jobs = {g:keys for g,keys in jobs.items() if keys}
    write(OUT/'admission.json',dict(jobs=jobs,plan=sha(plan_path),inventory=inventory))
    print('ADMISSION',jobs,dict(size),flush=True)

    def execute(g):
        with (OUT/f'log_{g}.txt').open('a') as log:
            flags = ['--full'] if OUT != PILOT_OUT else []
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g,*flags],check=True,stdout=log,
                           stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))

    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(execute,jobs))
    units, workers = dict(reused), {f'pilot_{g}':r for g,r in pilot['workers'].items()}
    for gpu in jobs:
        path = OUT/f'gpu_{gpu}.json'
        receipt = read(path)
        assert not receipt['GT_open_attempts']
        units.update(receipt['units'])
        workers[gpu] = witness.pinned(path)
    assert set(units) == set(needed) | set(reused) and not guard
    write(OUT/'evidence.json',dict(units=units,workers=workers,plan=witness.pinned(plan_path),
                                  elapsed=perf_counter()-start,reused=len(reused),GT_open_attempts=0))
    print('EVIDENCE SEALED',len(units),perf_counter()-start,flush=True)


def compare():
    guard = gaze.generation_guard()
    path = OUT/'evidence.json'
    evidence = read(path)
    assert not evidence['GT_open_attempts']
    z = read(formal.OUT/'before_GT.json')
    keys = {Path(f).parent.relative_to(formal.OUT/'predictions').as_posix():(f,h)
            for f,h in z['units'].items()}
    units = {}
    plans = witness.verified(evidence['plan'])['units']
    for key,plan_pin in plans.items():
        parent = witness.verified(keys[key])
        pin = evidence['units'].get(key)
        record = witness.verified(pin) if pin else None
        rows = witness.verified(record['rows']) if record else []
        p = witness.verified(plan_pin)
        assert len(rows) == len(p['rows'])
        if record:
            assert record['plan'] == plan_pin
        _,v,_,_,md,obs,_,_ = archive.bank(witness.verified(p['clock'])['unit'])
        base = run.official.fair.source_mask(parent['tasks']['ACTIVE_HOLD'],parent['pins']['ACTIVE_HOLD'],md)
        picks = {a:defaultdict(lambda:defaultdict(list)) for a in ARMS}
        for r in rows:
            for a in ARMS:
                for j,q,ans in r['arms'][a]['answers']:
                    picks[a][(r['frame'],q)][r['cols'][j]].append(ans)
        alternatives = {}
        for a in ARMS:
            swaps, offers = [], []
            for (t,q),address in picks[a].items():
                votes = {col:float(np.mean(args)) for col,args in address.items()}
                add = sorted((i for i,vote in votes.items() if vote >= .90 and not base[q,i]),
                             key=lambda i:(-votes[i],obs[i,1]))
                drop = sorted((i for i,vote in votes.items() if vote <= .10 and base[q,i]),
                              key=lambda i:(votes[i],obs[i,1]))
                offers.extend([[q,i] for i in add])
                swaps.extend([[t,q,i,j] for i,j in zip(add,drop)])
            alternatives[a] = dict(swaps=swaps,offers=offers)
        f = OUT/'predictions'/key/'fixed_count.json'
        write(f,dict(key=key,base=keys[key],evidence=pin,plan=plan_pin,alternatives=alternatives,GT_open_attempts=0))
        units[key] = witness.pinned(f)
    assert not guard
    write(OUT/'before_GT.json',dict(evidence=witness.pinned(path),units=units,GT_open_attempts=0))
    print('DERIVED SELECTIONS SEALED',len(units),flush=True)


def statistics(job):
    from scripts.a800_face_proxy_risk import truth

    key,pin = job
    pred = witness.verified(pin)
    receipt = witness.verified(pred['evidence']) if pred['evidence'] else {'costs':{},'peak':0}
    rows = witness.verified(receipt['rows']) if pred['evidence'] else []
    plan = witness.verified(pred['plan'])
    _,v,_,target,md,obs,_,_ = archive.bank(witness.verified(plan['clock'])['unit'])
    label = truth(md,target,v)
    scores = defaultdict(Counter)
    for r in rows:
        for a in ARMS:
            for j,q,p in r['arms'][a]['answers']:
                y = bool(label[q,r['cols'][j]])
                for group in ('all','common' if j < 2 else 'extra'):
                    scores[f'{a}_{group}'].update(n=1,positive=int(y),brier=(p-y)**2,
                                                  correct=int((p>=.5)==y),high=int(p>=.90),
                                                  high_true=int(p>=.90 and y))
            for k in ('parity','isolation'):
                if k in r['arms'][a]:
                    scores[a][k] = r['arms'][a][k]
    parent = witness.verified(pred['base'])
    base = run.official.fair.source_mask(parent['tasks']['ACTIVE_HOLD'],parent['pins']['ACTIVE_HOLD'],md)
    assert base.shape == label.shape
    for a,x in pred['alternatives'].items():
        n = scores[a]
        n.update(offers=len(x['offers']),true_offers=sum(bool(label[q,i]) for q,i in x['offers']),
                 swaps=len(x['swaps']),true_add=sum(bool(label[q,i]) for _,q,i,j in x['swaps']),
                 true_drop=sum(bool(label[q,j]) for _,q,i,j in x['swaps']))
    extra_addresses = {(q,r['cols'][j]) for r in rows for j,q,_ in r['arms']['K4']['answers'] if j >= 2}
    k2_offers = set(map(tuple,pred['alternatives']['K2']['offers']))
    for q,i in pred['alternatives']['K4']['offers']:
        if (q,i) in extra_addresses and (q,i) not in k2_offers:
            scores['K4_extra_offers'].update(n=1,true=int(label[q,i]))
    scores['coverage']['reference_misses'] = int((~base & label).sum())
    scores['coverage']['panels'] = len(rows)
    return key,dict(scores),receipt['costs'],receipt['peak']


def evaluate():
    path = OUT/'before_GT.json'
    z = read(path)
    assert not z['GT_open_attempts']
    evidence = witness.verified(z['evidence'])
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(statistics,z['units'].items()))
    totals = defaultdict(Counter)
    costs = defaultdict(Counter)
    directions = defaultdict(lambda:defaultdict(Counter))
    parity, isolation = [], []
    for key,r,c,_ in rows:
        for a,zr in r.items():
            if 'parity' in zr:
                parity.append(zr.pop('parity'))
                isolation.append(zr.pop('isolation'))
            directions[key.split('/')[0]][a].update(zr)
            totals[a].update(zr)
        for a,x in c.items():
            costs[a].update(x)
    brier = {a:totals[a+'_common']['brier']/totals[a+'_common']['n'] for a in ARMS}
    extra = totals['K4_extra']
    new = totals['K4_extra_offers']
    precision = new['true']/new['n'] if new['n'] else 0.
    delta = {a:totals[a]['true_add']-totals[a]['true_drop'] for a in ARMS}
    checks = dict(parity=max(parity)<=.075,isolation=max(isolation)<=.015,
                  common_brier=brier['K4']-brier['K2']<=.015,extra_precision=precision>=.60,
                  swaps=delta['K4']>delta['K2'])
    result = dict(totals=totals,per_direction=directions,costs=costs,
                  per_unit={k:r for k,r,_,_ in rows},common_brier=brier,extra_total=new['n'],extra_true=new['true'],
                  extra_precision=precision,checks=checks,net_fixed_count=delta,parity_max=max(parity),
                  isolation_max=max(isolation),cold_wall_seconds=evidence['elapsed'],peak=max(r[-1] for r in rows),
                  workers=evidence['workers'],predictions=witness.pinned(path),GT_open_attempts=0)
    write(OUT/(NAME+'.json'),result)
    text = ['# 四候选支路的等视觉预算','',
            f"观测诊断覆盖 {len(rows)} 个方向–视频单元、{totals['coverage']['panels']} 个真实帧面板。"
            f"K4 新增高置信漏选提名的精度为 {new['true']}/{new['n']}（{precision:.2%}）。"
            f"共用地址的 Brier 差为 {brier['K4']-brier['K2']:+.4f}。"
            f"同帧固定数量交换的净匹配变化分别为 K2 {delta['K2']:+d}、K4 {delta['K4']:+d}。",'',
            table(['方向','面板','K2 漏选提名 真/总','K4 漏选提名 真/总','K2 净真交换','K4 净真交换'],
                  [[d,x['coverage']['panels'],f"{x['K2']['true_offers']}/{x['K2']['offers']}",
                    f"{x['K4']['true_offers']}/{x['K4']['offers']}",x['K2']['true_add']-x['K2']['true_drop'],
                    x['K4']['true_add']-x['K4']['true_drop']] for d,x in sorted(directions.items())]),'',
            table(['臂','前向','视觉 token','语言 token','独立答案','前向累计秒'],
                  [[a,m['forwards'],m['visual'],m['language'],m['answers'],m['seconds']]
                   for a,m in costs.items()]),'',
            f"八卡并行的冷启动测量墙钟 {evidence['elapsed']:.2f} 秒。峰值分配显存 {result['peak']/1024**3:.3f} GiB。"
            f"冻结教师权重一致，生成 GT 打开 0 次。独立前向误差最大 {max(parity):.5f}，相邻裁剪替换下误差最大 {max(isolation):.5f}。",'',
            f"预登记检验 {checks}。此处匹配为同帧候选诊断，不代表完整 TrackEval HOTA。",'',
            '[预登记](face_multifocal_20261204_PROTOCOL.md) · [机器结果与封存路径](face_multifocal_20261204.json)']
    (OUT/(NAME+'.md')).write_text('\n'.join(text)+'\n')
    print('OBSERVATION DIAGNOSTIC',checks,brier,precision,delta,'extra answers',extra['n'],flush=True)


def score_mask(job):
    key,pin = job
    guard = gaze.generation_guard()
    u = witness.verified(pin)
    d,v = key.split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    parent = witness.verified(u['base'])
    base = parent['tasks']['ACTIVE_HOLD']
    fingerprint = parent['pins']['ACTIVE_HOLD']
    selected = run.official.fair.source_mask(base,fingerprint,md)
    tasks = {'BASE':base}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=fingerprint)
    path = OUT/'official'/'masks'/key
    unchanged = dict(selected=int(selected.sum()))
    for a,r in u['alternatives'].items():
        local = selected.copy()
        for t,q,i,j in r['swaps']:
            assert t == obs[i,0] == obs[j,0] and local[q,j] and not local[q,i]
            local[q,i],local[q,j] = True,False
        for name,mask in ((a+'_SWAP',local),(a+'_ADD',selected.copy())):
            if name.endswith('_ADD'):
                for q,i in r['offers']:
                    mask[q,i] = True
            tasks[name] = (base if np.array_equal(mask,selected) else
                           run.official.compact.save_mask(path/name,md,mask.ravel(),card,name,base))
    assert set(tasks) == {'BASE',*FULL_METHODS}
    assert not guard
    proof = run.official.seal(path,dict(key=key,tasks=tasks,source=pin,audit=unchanged))
    return proof,len(md['episodes'])


def prepare_official():
    start = perf_counter()
    guard = gaze.generation_guard()
    assert OUT != PILOT_OUT
    path = OUT/'before_GT.json'
    selection = read(path)
    assert not selection['GT_open_attempts'] and len(selection['units']) == 148
    with ProcessPoolExecutor(12) as pool:
        results = list(pool.map(score_mask,selection['units'].items()))
    assert sum(n for _,n in results) == 3506 and not guard
    inference = witness.verified(selection['evidence'])
    write(OUT/'official'/'before_GT.json',dict(units=dict(r for r,_ in results),
          sources={str(path):sha(path)},seconds=perf_counter()-start,GT_open_attempts=0,
          totals=dict(videos=148,queries=3506,new_units=len(inference['units'])-inference['reused'])))
    print('ALL TRACKING PREDICTIONS SEALED',perf_counter()-start,flush=True)


def official():
    prior = read(formal.previous.OUT/'before_GT.json')
    order = [witness.verified(p)['key'] for p in prior['units'].items()]
    path = OUT/'official'
    comparisons = [(a,'BASE') for a in FULL_METHODS] + [('K4_SWAP','K2_SWAP'),('K4_ADD','K2_ADD')]
    result = run.official.evaluate(path,methods=FULL_METHODS,expected_units=148,unit_order=order,
                                   comparisons=comparisons)
    metrics = result['metrics']['native']
    gains = {a:float(np.mean([r[a]['HOTA']-r['BASE']['HOTA'] for r in metrics.values()])) for a in FULL_METHODS}
    base = float(np.mean([r['BASE']['HOTA'] for r in metrics.values()]))
    assert abs(base-45.580778)<.000001
    write(OUT/(NAME+'_official.json'),dict(scores=result,gains=gains,mean_reference=base,exact_recompute_error=0.))
    columns = ('BASE',*FULL_METHODS)
    lines = ['# 四候选观察的全量官方评测','',
             f"148 个方向–视频单元、3,506 个表达。算法在线阶段 GT 打开 0 次。TrackEval 复算误差为 0.0。"
             f"参照 ACTIVE_HOLD 的六方向均值为 {base:.6f}。",'',
             table(['方向',*columns],[[d,*[r[a]['HOTA'] for a in columns]] for d,r in metrics.items()]
                   + [['六向均值',base,*[base+gains[a] for a in FULL_METHODS]]]),'',
             table(['臂','HOTA 差值','新增匹配','删除匹配','新增未匹配','删除未匹配'],
                   [[a,gains[a],*np.sum([r[a] for r in result['fixed_match_edits'].values()],axis=0).tolist()]
                    for a in FULL_METHODS]),'',
             "[预登记](face_multifocal_20261204_FULL_PROTOCOL.md) · [全量诊断](face_multifocal_20261204_full.md) · "
             "[指标、视频聚类区间与归档路径](face_multifocal_20261204_official.json)"]
    (OUT/(NAME+'_official.md')).write_text('\n'.join(lines)+'\n')
    print('OFFICIAL',base,gains,flush=True)

COVERAGE = ('HIGH','ASKED','CROP','FRAME')


def cover_unit(job):
    key,pin = job
    guard = gaze.generation_guard()
    pred = witness.verified(pin)
    p = witness.verified(pred['plan'])
    _,v,_,target,md,obs,_,_ = archive.bank(witness.verified(p['clock'])['unit'])
    evidence = witness.verified(pred['evidence']) if pred['evidence'] else None
    rows = witness.verified(evidence['rows']) if evidence else []
    ty = typed_candidates(md['videos'][v])[0] if target == 'KITTI-V2' else np.ones(len(obs),int)
    nq = len(md['episodes'])
    qt = np.asarray([intent(e['query_text'])[0] for e in md['episodes']]) if target == 'KITTI-V2' else np.ones(nq,int)
    eligible = {k:np.flatnonzero(qt==k) for k in np.unique(ty)}
    look = {tuple(r):i for i,r in enumerate(obs)}
    times = gaze.by_frame(obs)
    fps = archive.FPS[target]
    cover = {a:np.zeros((nq,len(obs)),dtype=bool) for a in COVERAGE}
    for row in rows:
        t = row['frame']
        span = {}
        for i in times[t]:
            track = int(obs[i,1])
            available = []
            for u in range(t,t+fps):
                j = look.get((u,track))
                if j is None:
                    break
                available.append(j)
            span[i] = available
            cover['FRAME'][np.ix_(eligible[ty[i]],available)] = True
        for i in row['cols']:
            cover['CROP'][np.ix_(eligible[ty[i]],span[i])] = True
        for j,q,prob in row['arms']['K4']['answers']:
            i = row['cols'][j]
            cover['ASKED'][q,span[i]] = True
            if prob >= .90:
                cover['HIGH'][q,span[i]] = True
    for a,b in zip(COVERAGE[:-1],COVERAGE[1:],strict=True):
        assert not np.any(cover[a] & ~cover[b])
    assert not guard
    folder = OUT/'coverage'/key
    folder.mkdir(parents=True,exist_ok=True)
    arr = folder/'mask.npz'
    np.savez_compressed(arr,shape=np.asarray((nq,len(obs))),
                        **{a:np.packbits(m,axis=None) for a,m in cover.items()})
    record = folder/'sealed.json'
    write(record,dict(key=key,prediction=pin,array=witness.pinned(arr),GT_open_attempts=0))
    return key,witness.pinned(record)


def cover():
    assert OUT != PILOT_OUT
    guard = gaze.generation_guard()
    p = OUT/'before_GT.json'
    result = read(p)
    assert len(result['units']) == 148 and not result['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        caps = dict(pool.map(cover_unit,result['units'].items()))
    assert not guard
    write(OUT/'coverage_seal.json',dict(units=caps,parents=witness.pinned(p),GT_open_attempts=0))
    print('COVERAGE SEALED',len(caps),flush=True)


def coverage_score(job):
    from scripts.a800_face_proxy_risk import truth

    key,pin = job
    p = witness.verified(pin)
    d,v = key.split('/')
    target = gaze.PAIRS[d][1]
    meta = gaze.subset_metadata(target,v)
    y = truth(meta,target,v)
    pred = witness.verified(p['prediction'])
    parent = witness.verified(pred['base'])
    base = run.official.fair.source_mask(parent['tasks']['ACTIVE_HOLD'],parent['pins']['ACTIVE_HOLD'],meta)
    missed = y & ~base
    path,h = p['array']
    assert sha(Path(path)) == h and not p['GT_open_attempts']
    with np.load(path) as arrays:
        assert tuple(arrays['shape']) == missed.shape
        recovered = {}
        for a in COVERAGE:
            addressed = np.unpackbits(arrays[a],count=missed.size).reshape(missed.shape).astype(bool)
            recovered[a] = int((addressed & missed).sum())
    return d,dict(missed=int(missed.sum()),**recovered)


def coverage_eval():
    p = OUT/'coverage_seal.json'
    z = read(p)
    assert not z['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        got = list(pool.map(coverage_score,z['units'].items()))
    values = defaultdict(Counter)
    for d,row in got:
        values[d].update(row)
    total = Counter()
    for x in values.values():
        total.update(x)
    write(OUT/'capacity.json',dict(seal=witness.pinned(p),total=total,directions=values))
    print('COVERAGE',total,flush=True)

if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','plan','worker','launch','compare','evaluate','prepare_official','official','cover','coverage_eval'))
    cli.add_argument('gpu',nargs='?')
    cli.add_argument('--full',action='store_true')
    args = cli.parse_args()
    if args.full:
        OUT = PILOT_OUT.with_name(NAME+'_full')
        PROTOCOL = panel.PUBLIC/(NAME+'_FULL_PROTOCOL.md')
    if args.stage == 'worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
