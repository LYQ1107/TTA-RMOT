"""Qualify additions and removals with strictly earlier teacher decisions."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import betainc

from scripts import a800_face_contrastive_memory as memory
from scripts.a800_face_measurement_tables import table

NAME = 'face_signed_decision_20261203'
OUT = memory.OUT.with_name(NAME)
clock,pixels = memory.clock,memory.pixels
full,gaze,read,sha,write = memory.full,memory.gaze,memory.read,memory.sha,memory.write
METHODS = ('ADD_ALL','DROP_ALL','POOLED','SIGNED','SIGNED_AT_BASE','BASE_AT_SIGNED')
REFERENCES = ('BASE','RECURSIVE')


def approved(counts):
    n,s = np.moveaxis(counts,-1,0)
    return (n>=4) & (betainc(1+s,1+n-s,.5)<=.05)


def feedback(record):
    """Keep the first eligible witness for each physical ID and each operation."""
    out = defaultdict(list)
    seen = set()
    for f,q,tr,p,source,visual,_ in record:
        if visual<=.2 and source>=.5:
            side,answer = 0,1-p
        elif visual>=.8 and source<.5:
            side,answer = 1,p
        else:
            continue
        key = int(tr),side
        if key not in seen:
            seen.add(key)
            out[int(f)].append((key[0],side,answer))
    return out


def gate(obs, base, proposals, record, initial):
    """The current answer cannot change this frame's decision."""
    counts = initial.copy()
    effects = np.zeros((2,2),float)
    known = defaultdict(lambda:np.zeros((2,2),float))
    witnesses = feedback(record)
    signed = base.copy()
    pooled = base.copy()
    stats = np.zeros((2,3),np.int64)
    for f,ix in gaze.by_frame(obs).items():
        window = proposals[:,:,ix]
        if window.any():
            state = np.stack([counts-known.get(int(tr),0) for tr in obs[ix,1]])
            # Subtraction for a physical ID can leave a tiny negative round-off in the evidence sum.
            state[...,1] = np.clip(state[...,1],0,state[...,0])
            left = approved(state).T[:,None,:] & window
            both = approved(state.sum(1))[None,None,:] & window
            signed[:,ix] = (base[:,ix] & ~left[0]) | left[1]
            pooled[:,ix] = (base[:,ix] & ~both[0]) | both[1]
            stats += np.stack((window.sum(axis=(1,2)),left.sum(axis=(1,2)),both.sum(axis=(1,2))),axis=1)
        for tr,side,outcome in witnesses.get(f,()):
            add = np.array([1.,outcome])
            counts[side] += add
            known[tr][side] += add
            effects[side] += add
    np.testing.assert_allclose(counts,initial+effects,atol=1e-10,rtol=0)
    return signed,pooled,counts,effects,stats


def contract():
    np.testing.assert_array_equal(approved(np.array([[0,0],[3,3],[4,4],[7,2]],float)),[False,False,True,False])
    obs = np.asarray([(f,tr) for f in range(5) for tr in (1,2,3,4,5)])
    prior = np.ones((1,len(obs)),bool)
    mask = np.stack((prior.copy(),np.zeros_like(prior)))
    history = [[f,0,tr,0.,.8,0.,.4] for f,tr in enumerate((1,2,3,4))]
    zeros = np.zeros((2,2))
    signed,pooled,stop,n,selected = gate(obs,prior,mask,history,zeros)
    target = prior.copy()
    target[0,-1] = False
    np.testing.assert_array_equal(signed,target)
    np.testing.assert_array_equal(pooled,target)
    np.testing.assert_array_equal(stop,[[4,4],[0,0]])
    np.testing.assert_array_equal(selected,[[25,1,1],[0,0,0]])
    cut = obs[:,0]<=2
    pre = gate(obs[cut],prior[:,cut],mask[:,:,cut],[r for r in history if r[0]<=2],zeros)
    np.testing.assert_array_equal(pre[0],signed[:,cut])
    assert len(feedback(history+[[4,0,1,0.,.79,.1,.2]]))==4
    print('PASS strict delay, sign evidence, exact prefix and physical-ID exclusion',flush=True)


def lock_rows(obs, shape, book):
    first = {}
    for f,q,tr,*_ in book:
        first.setdefault((q,tr),f)
    result = np.zeros(shape,bool)
    for tr in np.unique(obs[:,1]):
        ix=np.flatnonzero(obs[:,1]==tr)
        for q in range(shape[0]):
            if (q,tr) in first:
                result[q,ix]=obs[ix,0]>=first[q,tr]
    return result


def one(ref, source, item, initial):
    guard = gaze.generation_guard()
    start = perf_counter()
    f,h = item
    p = Path(f)
    assert sha(p)==h
    u = read(p)
    assert not u['GT_open_attempts'] and clock.sha(Path(source))==u['plan']
    row = read(Path(source))
    assert not row['GT_open_attempts']
    d,v,_,target,md,obs,base,native = clock.bank(row['unit'])
    dtypes = pixels.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.zeros(len(obs),int)
    color,_,pixel_pin = pixels.read_features(target,v,obs,row['cut'])
    assert pixel_pin==u['pixel']
    proposals = np.zeros((2,*base.shape),bool)
    old,trial,_ = memory.causal_readout(obs,native,base,color[1],dtypes,row['paid'],clock.FPS[target],proposals=proposals)
    assert trial==u['forecast']
    history = {t['method']:t for t in u['tasks']}
    for name in ('BASE',*memory.MODES):
        w = Path(history[name]['folder'])
        assert sha(w/'predictions_seal.json')==u['pins'][str(w)]
        if name!='BASE':
            np.testing.assert_array_equal(old[name],gaze.mask_from_seal(w,md))
    del old
    chosen,pooled,state,effects,stats = gate(obs,base,proposals,trial,initial)
    cut = obs[:,0]<=row['cut']
    prefix = gate(obs[cut],base[:,cut],proposals[:,:,cut],[r for r in trial if r[0]<=row['cut']],initial)
    np.testing.assert_array_equal(prefix[0],chosen[:,cut])
    np.testing.assert_array_equal(prefix[1],pooled[:,cut])
    locks = lock_rows(obs,base.shape,row['paid'])
    assert not proposals[:,locks].any() and not guard
    native_rank = memory.operational_order(native,base,obs)
    signed_rank = memory.operational_order(native,chosen,obs)
    masks = dict(ADD_ALL=base|proposals[1], DROP_ALL=base&~proposals[0], POOLED=pooled, SIGNED=chosen,
                 SIGNED_AT_BASE=memory.protected_projection(signed_rank,base,locks,obs),
                 BASE_AT_SIGNED=memory.protected_projection(native_rank,chosen,locks,obs))
    root = OUT/d/v
    root.mkdir(parents=True,exist_ok=True)
    evidence = root/'proposals.npz'
    np.savez_compressed(evidence,mask=np.packbits(proposals,axis=-1),width=np.array(base.shape[-1]))
    tasks = [history[n] for n in REFERENCES]
    new = []
    similar = [(tasks[0],base),(tasks[1],gaze.mask_from_seal(Path(tasks[1]['folder']),md))]
    for k,mask in masks.items():
        np.testing.assert_array_equal(mask[locks],base[locks])
        same = next((t for t,x in similar if np.array_equal(mask,x)),None)
        if same is None:
            t = full.publish_prediction(root/k,md,mask,d,k)
            new.append(t)
            similar.append((t,mask))
        else:
            t=dict(same,method=k)
        tasks.append(t)
    assert not guard
    p = root/'sealed.json'
    write(p,dict(direction=d,video=v,parent=ref,base_plan=source,GT_open_attempts=0,
                 calls=u['calls'],tokens=u['tokens'],episodes=u['episodes'],tasks=tasks,new=new,
                 pins={str(t['folder']):sha(Path(t['folder'])/'predictions_seal.json') for t in tasks},
                 start=initial.tolist(),end=state.tolist(),feedback=effects.tolist(),stats=stats.tolist(),
                 evidence=sha(evidence),seconds=perf_counter()-start))
    return state,str(p),sha(p)


def run_direction(args):
    units,source = args
    state = np.zeros((2,2))
    rows = {}
    for v,item in sorted(units.items()):
        state,p,digest = one(item[1],source[v],item[0],state)
        rows[p] = digest
    return rows


def generate():
    guard = gaze.generation_guard()
    f = memory.OUT/'before_GT.json'
    source = clock.OUT/'before_GT.json'
    x = read(f)
    reg = read(source)
    assert not x['GT_open_attempts'] and x['parent']==sha(source) and not reg['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in reg['source'].items())
    assert all(sha(Path(p))==h for p,h in reg['margin_hashes'].items())
    units = defaultdict(dict)
    files = defaultdict(dict)
    for p,h in reg['plans'].items():
        assert sha(Path(p))==h
        t = read(Path(p))['unit']['task']
        files[t['pair']][t['video']] = p
    for p,h in x['units'].items():
        assert sha(Path(p))==h
        r = read(Path(p))
        units[r['direction']][r['video']] = (p,h),sha(f)
    with ProcessPoolExecutor(6) as pool:
        jobs = [(u,files[d]) for d,u in units.items()]
        receipts = {p:h for group in pool.map(run_direction,jobs) for p,h in group.items()}
    data = [read(Path(p)) for p in receipts]
    for d in gaze.PAIRS:
        simulated = np.zeros((2,2))
        for u in sorted((r for r in data if r['direction']==d),key=lambda r:r['video']):
            assert not u['GT_open_attempts']
            np.testing.assert_allclose(u['start'],simulated,atol=1e-10,rtol=0)
            simulated += np.asarray(u['feedback'])
            np.testing.assert_allclose(u['end'],simulated,atol=1e-10,rtol=0)
    tasks = [t for u in data for t in u['new']]
    assert len(data)==148 and sum(u['calls'] for u in data)==14038 and sum(u['episodes'] for u in data)==3506 and not guard
    write(OUT/'before_GT.json',dict(source=sha(f),units=receipts,tasks=tasks,GT_open_attempts=0))
    print('SEALED 148 signed-memory units',len(tasks),'new official predictions',flush=True)


def capacity(item):
    from scripts.a800_face_proxy_risk import truth

    f,h = item
    p = Path(f)
    u = read(p)
    assert sha(p)==h and not u['GT_open_attempts']
    d,v = u['direction'],u['video']
    source,target = gaze.PAIRS[d]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    proposal = p.with_name('proposals.npz')
    assert sha(proposal)==u['evidence']
    with np.load(proposal) as z:
        drop,add = np.unpackbits(z['mask'],axis=-1,count=int(z['width'])).astype(bool)
    cache = {}
    for t in u['tasks']:
        path = Path(t['folder'])
        assert sha(path/'predictions_seal.json')==u['pins'][str(path)]
        if path not in cache:
            cache[path] = gaze.mask_from_seal(path,md)
    by_name = {t['method']:cache[Path(t['folder'])] for t in u['tasks']}
    base = by_name['BASE']
    assert not (drop&~base).any() and not (add&base).any()
    final = (base & ~(drop&~y)) | (add&y)
    by_name['ORACLE'] = final
    stats = {}
    for arm,mask in by_name.items():
        keep,remove = mask&~base,base&~mask
        stats[arm] = [int(a.sum()) for a in (keep&y,keep&~y,remove&y,remove&~y)]
    folder = p.parent/'ORACLE'
    gaze.seal_mask(folder,md,final.ravel(),target=target,model=source,method='ORACLE',
                   GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                   extra=dict(offline_oracle_uses_GT=True,source_sha256=h))
    t = dict(pair=d,video=v,method='ORACLE',folder=str(folder))
    return dict(task=t,stats=stats,pin=sha(folder/'predictions_seal.json'))


def oracle():
    p = OUT/'before_GT.json'
    u = read(p)
    assert not u['GT_open_attempts'] and u['source']==sha(memory.OUT/'before_GT.json')
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(capacity,u['units'].items()))
    assert len(rows)==148
    write(OUT/'oracle_before_eval.json',dict(source=sha(p),units=rows,oracle=True))
    print('SEALED 148 oracle edit-capacity predictions',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    started = perf_counter()
    p = OUT/'before_GT.json'
    z = read(p)
    oracle_reg = OUT/'oracle_before_eval.json'
    a = read(oracle_reg)
    assert not z['GT_open_attempts'] and a['source']==sha(p) and a['oracle']
    new = z['tasks']
    verify = []
    for f,h in z['units'].items():
        u = read(Path(f))
        assert sha(Path(f))==h and not u['GT_open_attempts']
        assert all(sha(Path(p)/'predictions_seal.json')==key for p,key in u['pins'].items())
        verify.append(u)
    official = evaluate_many(new,max_workers=22,use_cache=False) if new else dict(evaluated_tasks=0,cache_hits=0)
    assert not official['cache_hits'] and official['evaluated_tasks']==len(new)
    for r in a['units']:
        f = Path(r['task']['folder'])
        assert sha(f/'predictions_seal.json')==r['pin']
    with ProcessPoolExecutor(16) as pool:
        oracles = list(pool.map(oracle_evaluate,[r['task'] for r in a['units']]))
    write(OUT/'oracle_official.json',dict(source=sha(oracle_reg),official={f:sha(Path(f)/'official_completion.json') for f in oracles}))
    modes = (*REFERENCES,*METHODS,'ORACLE')
    result = {}
    scores,edit_rows,behavior,paired = [],[],[],[]
    for d,(_,target) in gaze.PAIRS.items():
        units = [u for u in verify if u['direction']==d]
        o = [u for u in a['units'] if u['task']['pair']==d]
        assert len(units)==len(o)
        tasks = [t for u in units for t in u['tasks']]+[u['task'] for u in o]
        clusters = defaultdict(dict)
        values = {}
        for mode in modes:
            selected = [t for t in tasks if t['method']==mode]
            assert len(selected)==len(units)
            metric,by,err = full.run.cold.result(selected)
            assert err==0
            values[mode] = metric
            scores.append([d,mode,*[metric[k] for k in ('HOTA','AssA','DetA','DetRe','TP50','FP50')]])
            for v,s in by.items():
                slot = clusters[clock.recording(v) if target=='SportsMOT' else v]
                slot[mode] = slot.get(mode,0)+s
            edit_rows.append([d,mode,*np.asarray([r['stats'][mode] for r in o]).sum(0).tolist()])
        tests = {'SIGNED-'+k:('SIGNED',k) for k in ('BASE','RECURSIVE','POOLED','ADD_ALL','DROP_ALL')}
        tests.update(rank=('SIGNED_AT_BASE','BASE'),reverse_rank=('SIGNED','BASE_AT_SIGNED'),
                     capacity=('ORACLE','BASE'))
        contrast = {k:clock.intervals(clusters,x,y,target=='KITTI-V2') for k,(x,y) in tests.items()}
        for k,v in contrast.items():
            paired.append([d,k,v['delta'],v['ci95']])
        total = np.asarray([u['stats'] for u in units]).sum(0)
        memory_end = np.asarray([u['feedback'] for u in units]).sum(0)
        behavior.extend([d,label,*counts.tolist(),*end.tolist()] for label,counts,end in
                        zip(('DROP','ADD'),total,memory_end,strict=True))
        result[d]=dict(metrics=values,pairs=contrast,coverage=total.tolist(),feedback=memory_end.tolist())
    macros = {a:mean(u['metrics'][a]['HOTA'] for u in result.values()) for a in modes}
    gain = macros['SIGNED']-macros['BASE']
    rank = macros['SIGNED_AT_BASE']-macros['BASE']
    wins = sum(u['pairs']['SIGNED-BASE']['delta']>0 for u in result.values())
    passed = wins>=4 and gain>=.3 and rank>0 and macros['SIGNED']>max(macros[a] for a in ('POOLED','ADD_ALL','DROP_ALL'))
    elapsed = perf_counter()-started
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(source=sha(p),oracle=sha(oracle_reg),oracle_official=sha(OUT/'oracle_official.json'),
                                       official=official,results=result,macro=macros,passed=passed,positive_directions=wins,
                                       edits=edit_rows,GT_open_attempts=0,seconds=elapsed))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 分开核验新增与剔除的六向试验',
        f'全六方向 148 个方向–视频和 3,506 条表达。沿用原 14,038 次教师答复。{len(new)} 份真实新预测与 '
        f'{len(oracles)} 份离线完美编辑预测均在官评前封存。HOTA 独立复算最大误差 0.0。生成 GT、新教师和新 GPU 为 0。',
        f"SIGNED 原生变化 {gain:+.6f}，4/6 门槛对应的实测正方向为 {wins}/6，固定原人数内部排序差 {rank:+.6f}。"
        f"整合门槛{'通过' if passed else '未通过'}。",
        table(['方案','六方向宏 HOTA'],list(macros.items())),
        table(['方向','方案','HOTA','AssA','DetA','DetRe','TP50','FP50'],scores),
        table(['方向','操作','合格行','独立通过','混合通过','首次见证','教师软正确质量'],behavior),
        table(['方向','方案','新增真','新增误选','删掉真','删掉误选'],edit_rows),
        table(['方向','比较','HOTA 差','95% 视频聚类区间'],paired),
        'ORACLE 使用同一强证据范围内事后真能改对的行，保留其余候选与预算。两向固定人数是共同冻结顺序的内部诊断。'
        f'官方阶段及汇总 {elapsed:.3f} 秒。全部为 DEV。',
        f'[事前登记]({NAME}_PROTOCOL.md) · [原双符号视觉记忆]({memory.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macros,wins,passed,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','oracle','evaluate'))
    globals()[p.parse_args().phase]()
