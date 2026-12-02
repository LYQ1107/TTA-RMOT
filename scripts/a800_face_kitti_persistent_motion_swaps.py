"""Apply causal pair confirmation to count-matched KITTI motion proposals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from scripts import a800_face_kitti_numeric_motion as numeric
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_nomination_slices import complete_statistics
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

NAME = 'face_kitti_persistent_motion_swaps_20261203'
OUT = numeric.OUT.with_name(NAME)
gaze,joint,fixed,read,write,sha = numeric.gaze,numeric.joint,numeric.fixed,numeric.read,numeric.write,numeric.sha
REPORT = joint.primary.PUBLIC/NAME
ARMS = ('DIRECT','ENDPOINT3','PAIR3','MATCHED')
DONORS = ('RETAIN','P')
GEO_NAME = 'face_kitti_stable_geometry_swaps_20261203'
GEO_OUT = OUT.with_name(GEO_NAME)
GEO_LABELS = {'PAIR3':'GEO3','MATCHED':'MATCHED_GEO3'}


def assignment(eligible, gain, count=None):
    if not eligible.any() or count==0:
        return np.empty((0,2),int)
    n,m = eligible.shape
    if count is None:
        # One additional feasible edge outweighs all possible gain differences.
        score = np.where(eligible,gain+3*(1+min(n,m)),0.)
        a,b = linear_sum_assignment(score,maximize=True)
        take = eligible[a,b]
    else:
        # Forbid dummy-to-dummy assignments, which forces exactly count real edges.
        size = n+m-count
        score = np.zeros((size,size))
        score[:n,:m] = np.where(eligible,gain,-np.inf)
        score[n:,m:] = -np.inf
        a,b = linear_sum_assignment(score,maximize=True)
        take = (a<n)&(b<m)
        assert int(take.sum())==count
    return np.column_stack((a[take],b[take]))


def lock_cells(obs, qids, ledger):
    runs,_,_ = blocks(obs)
    journals = defaultdict(list)
    for row in ledger:
        f,q,tr = fixed.address(row)
        assert max(row['causal_frames'])<=f
        journals[tr].append((f,qids[q],row['probability']))
    locked = np.zeros((len(qids),len(obs)),bool)
    for indices in runs:
        tr = obs[indices[0],1]
        frames = obs[indices,0]
        given = defaultdict(list)
        for f,q,p in journals[tr]:
            if frames[0]<=f<=frames[-1]:
                given[q].append((f,p!=.5))
        for q,answers in given.items():
            t,bits = np.asarray(answers).T
            latest = np.searchsorted(t,frames,side='right')-1
            locked[q,indices] = (latest>=0)&(bits[latest]>=1)
    return locked


def past_indices(obs):
    runs,_,_ = blocks(obs)
    previous = np.full(len(obs),-1,int)
    for ix in runs:
        previous[ix[1:]] = ix[:-1]
    return previous,np.where(previous>=0,previous[np.maximum(0,previous)],-1)


def stable_order(inc, exc, sign, ranks, observed, past):
    keep = np.ones((len(inc),len(exc)),bool)
    for link in past:
        a,b = link[inc],link[exc]
        visible = (a[:,None]>=0)&(b>=0)
        a,b = np.where(a>=0,a,inc),np.where(b>=0,b,exc)
        valid = observed[a,None]&observed[b]
        keep &= visible & valid & (sign*(ranks[a,None]-ranks[b])>0)
    return keep


def edit(obs, base, proposed, ranks, observed, categories, query_types, signs, locked, origins=None, *, geometry=False):
    masks = {a:base.copy() for a in ARMS}
    total = {a:Counter() for a in ARMS}
    old_edges, old_in, old_out = {},{},{}
    old_selected = {a:set() for a in ARMS}
    last_frame = -2
    past = past_indices(obs) if geometry else ()
    for frame,ix in gaze.by_frame(obs).items():
        if frame!=last_frame+1:
            old_edges,old_in,old_out = {},{},{}
            old_selected = {a:set() for a in ARMS}
        last_frame = frame
        edges,incoming,outgoing = {},{},{}
        selected = {a:set() for a in ARMS}
        before,after = base[:,ix],proposed[:,ix]
        support = (~locked[:,ix]&observed[ix])&(query_types[:,None]==categories[ix])
        entrants = ~before&after&support
        exits = before&~after&support
        for q in np.flatnonzero((signs!=0)&entrants.any(1)&exits.any(1)):
            inc,exc = ix[entrants[q]],ix[exits[q]]
            score = signs[q]*(ranks[inc,None]-ranks[exc])
            feasible = score>0
            if not feasible.any():
                continue
            inc_keys = [(q,obs[j,1]) for j in inc]
            exc_keys = [(q,obs[j,1]) for j in exc]
            in_age = np.array([old_in.get(k,0)+1 for k in inc_keys])
            out_age = np.array([old_out.get(k,0)+1 for k in exc_keys])
            incoming.update((inc_keys[j],in_age[j]) for j in np.flatnonzero(feasible.any(1)))
            outgoing.update((exc_keys[j],out_age[j]) for j in np.flatnonzero(feasible.any(0)))
            age = np.zeros(score.shape,int)
            for a,b in np.argwhere(feasible):
                pair = (q,obs[inc[a],1],obs[exc[b],1])
                age[a,b] = edges[pair] = old_edges.get(pair,0)+1
            confirmation = stable_order(inc,exc,signs[q],ranks,observed,past) if geometry else age>=3
            persistent = assignment(feasible&confirmation,score)
            immediate = assignment(feasible,score)
            if origins is not None:
                origins.extend((frame,q,obs[inc[i],1],obs[exc[j],1]) for i,j in immediate if age[i,j]==1)
            choices = (immediate,
                       assignment(feasible&(in_age[:,None]>=3)&(out_age>=3),score),
                       persistent,assignment(feasible,score,len(persistent)))
            paired_set = {tuple(x) for x in persistent}
            for arm,chosen in zip(ARMS,choices,strict=True):
                a,b = chosen.T
                masks[arm][q,inc[a]] = True
                masks[arm][q,exc[b]] = False
                pairs = {(q,obs[inc[i],1],obs[exc[j],1]) for i,j in chosen}
                selected[arm].update(pairs)
                total[arm].update(swaps=len(pairs),existing_pair=len(pairs&old_selected[arm]),
                                  pair3_overlap=sum(tuple(x) in paired_set for x in chosen))
            total['PAIR3'].update(proposals=int(feasible.sum()))
        old_edges,old_in,old_out,old_selected = edges,incoming,outgoing,selected
        for mask in masks.values():
            np.testing.assert_array_equal(mask[:,ix].sum(1),before.sum(1))
    for mask in masks.values():
        np.testing.assert_array_equal(mask[locked],base[locked])
    assert total['PAIR3']['swaps']==total['MATCHED']['swaps']
    return masks,total


def contract():
    available = np.array([[True,True],[True,False]])
    gain = np.array([[2.,1.],[.5,0.]])
    np.testing.assert_array_equal(assignment(available,gain),[[0,1],[1,0]])
    np.testing.assert_array_equal(assignment(available,gain,1),[[0,0]])
    obs = np.array([(t,tr) for t in (1,2,3,5,6) for tr in (11,12)])
    base = np.array([[True,False]*5])
    proposed = ~base
    ranks = np.array([0.,1.]*5)
    valid = np.ones(10,bool)
    locks = np.zeros_like(base)
    args = (ranks,valid,np.ones(10,int),np.ones(1,int),np.ones(1,int),locks)
    tests,stats = edit(obs,base,proposed,*args)
    np.testing.assert_array_equal(tests['DIRECT'],proposed)
    expected = base.copy()
    expected[:,4:6] = proposed[:,4:6]
    for key in ARMS[1:]:
        np.testing.assert_array_equal(tests[key],expected)
    assert stats['MATCHED']['swaps']==1
    locks[0,2] = True
    tests,_ = edit(obs,base,proposed,*args)
    np.testing.assert_array_equal(tests['PAIR3'],base)
    tests,_ = edit(obs,base,proposed,*args,geometry=True)
    np.testing.assert_array_equal(tests['PAIR3'],expected)
    ledger = [dict(frame_id=2,query_id='q',track_id=11,probability=.8,causal_frames=[1,2])]
    np.testing.assert_array_equal(lock_cells(obs,{'q':0},ledger)[0,::2],[False,True,True,False,False])
    print('PASS exact matching, equal-volume control, three-frame identity, current evidence and gap reset',flush=True)


def input_case(row, master):
    c = row['unit']['case']
    d,v = c['pair'],c['evaluated_video']
    source = fixed.parent.OUT/'units'/d/v/fixed.parent.ARM
    original = read(fixed.parent.OUT/'before_GT.json')
    assert sha(fixed.parent.OUT/'before_GT.json')==master['source']
    _,md,obs,setup,ledger,_,_,qids = fixed.books(row,original['units'][str(source)])
    p = numeric.OUT/'units'/d/v/'COMP_RECURSIVE'
    sheet = p/'sealed.json'
    assert sha(sheet)==master['units'][str(p)]
    known = read(sheet)
    assert not known['GT_open_attempts'] and len(ledger)==known['calls']
    _, sensor = numeric.verified_sensors(v,obs,setup)
    data = numeric.OUT/'sensor'/v/'references.npz'
    assert sha(data)==sensor['data']==known['sensor']
    with np.load(data) as u:
        speed,rank,types = u['speeds'][1],u['normalized'][1],u['types']
    signs = np.array([1 if g=='moving' else -1 if g=='still' else 0 for g in setup['groups']])
    args = (rank,np.isfinite(speed),types,np.asarray(setup['category']),signs,lock_cells(obs,qids,ledger))
    return d,v,md,obs,known,args


def unit(row, *, geometry=False):
    guard = gaze.generation_guard()
    start = perf_counter()
    source = numeric.OUT/'predictions_before_eval.json'
    master = read(source)
    assert not master['GT_open_attempts'] and master['sensor']==sha(numeric.OUT/'sensor_before_GT.json')
    d,v,md,obs,known,inputs = input_case(row,master)
    root = (GEO_OUT if geometry else OUT)/'units'/d/v
    root.mkdir(exist_ok=True,parents=True)
    seal = root/'sealed.json'
    if seal.exists():
        saved = read(seal)
        assert saved['input']==sha(source) and not saved['GT_open_attempts']
        for t in saved['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        assert not guard
        return str(root),sha(seal)
    clip = obs[:,0]<=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    prefix_args = (inputs[0][clip],inputs[1][clip],inputs[2][clip],*inputs[3:5],inputs[5][:,clip])
    tasks,refs,total = [],{},{}
    if geometry:
        upstream = OUT/'before_eval.json'
        former = OUT/'units'/d/v/'sealed.json'
        assert sha(former)==read(upstream)['units'][str(former.parent)]
        archive = read(former)
        assert archive['input']==sha(source) and not archive['GT_open_attempts']
    for donor in DONORS:
        old = known['controls']['RETAIN' if donor=='RETAIN' else 'RETAIN_AT_P']
        new = next(t for t in known['tasks'] if t['method']=='COMP_RECURSIVE_AT_'+donor)
        for name,t in (('BASE',old),('NUMERIC',new)):
            gaze.verify_predictions(Path(t['folder']))
            refs[name+'_AT_'+donor] = dict(t,method=name+'_AT_'+donor)
        base,proposed = (gaze.mask_from_seal(Path(t['folder']),md) for t in (old,new))
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(base[:,cols].sum(1),proposed[:,cols].sum(1))
        masks, stats = edit(obs,base,proposed,*inputs,geometry=geometry)
        short,_ = edit(obs[clip],base[:,clip],proposed[:,clip],*prefix_args,geometry=geometry)
        if geometry:
            for arm in ('DIRECT','PAIR3'):
                name = arm+'_AT_'+donor
                t = next(t for t in archive['tasks'] if t['method']==name)
                gaze.verify_predictions(Path(t['folder']))
                refs[name] = t
            np.testing.assert_array_equal(masks['DIRECT'],
                gaze.mask_from_seal(Path(refs['DIRECT_AT_'+donor]['folder']),md))
        for arm,mask in masks.items():
            np.testing.assert_array_equal(mask[:,clip],short[arm])
            if geometry and arm not in GEO_LABELS:
                continue
            name = GEO_LABELS.get(arm,arm)+'_AT_'+donor if geometry else arm+'_AT_'+donor
            total[name] = dict(stats[arm])
            path = root/name
            gaze.seal_mask(path,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=name,GT_open_attempts=0)
            gaze.verify_predictions(path)
            tasks.append(dict(folder=str(path),pair=d,video=v,method=name))
    assert not guard
    write(seal,dict(tasks=tasks,refs=refs,input=sha(source),stats=total,seconds=perf_counter()-start,
                    GT_open_attempts=0,calls=known['calls']))
    print(d,v,{k:s.get('swaps',0) for k,s in total.items()},flush=True)
    return str(root),sha(seal)


def generate(*, geometry=False):
    guard = gaze.generation_guard()
    start = perf_counter()
    source = numeric.OUT/'predictions_before_eval.json'
    root = GEO_OUT if geometry else OUT
    manifest = root/'before_eval.json'
    if manifest.exists():
        saved = read(manifest)
        assert saved['input']==sha(source) and saved.get('geometry_only_history',False)==geometry
        assert not saved['GT_open_attempts'] and len(saved['tasks'])==(32 if geometry else 64)
        assert len(saved['units'])==8 and all(sha(Path(p)/'sealed.json')==h for p,h in saved['units'].items())
        assert not guard
        print('Verified existing prediction seal',sha(manifest),flush=True)
        return
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(partial(unit,geometry=geometry),joint.fixed.registration()))
    tasks = [t for k in units for t in read(Path(k)/'sealed.json')['tasks']]
    assert len(units)==8 and len(tasks)==(32 if geometry else 64) and not guard
    write(manifest,dict(units=units,tasks=tasks,input=sha(source),seconds=perf_counter()-start,
                                      GT_open_attempts=0,geometry_only_history=geometry))


def transitions(obs, mask):
    runs,_,_ = blocks(obs)
    return int(sum(np.count_nonzero(mask[:,a[1:]]!=mask[:,a[:-1]]) for a in runs))


def interrupted(obs, base, proposed, ranks, observed, categories, query_types, signs, locked, origins):
    columns = {tuple(x):j for j,x in enumerate(obs)}
    last = obs[:,0].max()
    causes = Counter()
    for f,q,entrant,leaver in origins:
        reason = 'persists'
        for t in range(f+1,f+3):
            if t>last:
                reason = 'video_end'
                break
            i = columns.get((t,entrant))
            j = columns.get((t,leaver))
            if i is None or j is None:
                reason = 'track_not_visible'
                break
            if not (categories[i]==categories[j]==query_types[q]):
                reason = 'category'
                break
            if locked[q,i] or locked[q,j]:
                reason = 'paid_lock'
                break
            if not (~base[q,i] and proposed[q,i] and base[q,j] and ~proposed[q,j]):
                reason = 'proposal_reversed'
                break
            if not (observed[i] and observed[j]):
                reason = 'no_geometry'
                break
            if signs[q]*(ranks[i]-ranks[j])<=0:
                reason = 'rank_reversed'
                break
        causes[reason] += 1
    assert sum(causes.values())==len(origins)
    return causes


def diagnose_unit(row):
    guard = gaze.generation_guard()
    before = OUT/'before_eval.json'
    snapshots = read(before)
    source = numeric.OUT/'predictions_before_eval.json'
    assert snapshots['input']==sha(source) and not snapshots['GT_open_attempts']
    d,v,md,obs,_,inputs = input_case(row,read(source))
    p = OUT/'units'/d/v
    assert sha(p/'sealed.json')==snapshots['units'][str(p)]
    published = read(p/'sealed.json')
    counts = {}
    for donor in DONORS:
        base,proposed = (gaze.mask_from_seal(Path(published['refs'][a+'_AT_'+donor]['folder']),md)
                         for a in ('BASE','NUMERIC'))
        origins = []
        predictions,_ = edit(obs,base,proposed,*inputs,origins=origins)
        immediate = next(t for t in published['tasks'] if t['method']=='DIRECT_AT_'+donor)
        np.testing.assert_array_equal(predictions['DIRECT'],gaze.mask_from_seal(Path(immediate['folder']),md))
        counts[donor] = interrupted(obs,base,proposed,*inputs,origins)
    assert not guard
    return f'{d}/{v}',counts


def diagnose():
    before = OUT/'before_eval.json'
    with ProcessPoolExecutor(8) as pool:
        values = dict(pool.map(diagnose_unit,joint.fixed.registration()))
    assert len(values)==8
    write(OUT/'interruptions.json',dict(units=values,seal=sha(before),GT_open_attempts=0))
    print(values,flush=True)


def offline_membership(stamp, variants):
    from scripts.a800_face_proxy_risk import truth

    out = {}
    for h in stamp['units']:
        root = Path(h)
        meta = read(root/'sealed.json')
        d,v = root.parts[-2:]
        md = gaze.subset_metadata('KITTI-V2',v)
        obs = np.asarray(md['videos'][v]['observations'])
        y = truth(md,'KITTI-V2',v)
        for donor in DONORS:
            old = meta['refs']['BASE_AT_'+donor]
            base = gaze.mask_from_seal(Path(old['folder']),md)
            before = transitions(obs,base)
            base_true = transitions(obs,base&y)
            source = {t['method']:t for t in (*meta['refs'].values(),*meta['tasks'])}
            for arm in variants:
                if arm=='BASE':
                    continue
                key = arm+'_AT_'+donor
                t = source[key]
                selected = gaze.mask_from_seal(Path(t['folder']),md)
                out[d,v,key] = dict(in_true=int((selected&~base&y).sum()),
                                    out_true=int((~selected&base&y).sum()),
                                    switches=transitions(obs,selected)-before,
                                    real_switches=transitions(obs,selected&y)-base_true)
    return out


def evaluate(*, geometry=False):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    root = GEO_OUT if geometry else OUT
    report = REPORT.with_name(GEO_NAME) if geometry else REPORT
    path = root/'before_eval.json'
    stamp = read(path)
    assert stamp['input']==sha(numeric.OUT/'predictions_before_eval.json') and not stamp['GT_open_attempts']
    groups, counters = defaultdict(lambda:defaultdict(list)),defaultdict(Counter)
    costs = {}
    for k,h in stamp['units'].items():
        root = Path(k)
        assert sha(root/'sealed.json')==h
        r = read(root/'sealed.json')
        d,v = root.parts[-2:]
        assert not r['GT_open_attempts']
        costs[f'{d}/{v}'] = dict(path=k,sha=h,calls=r['calls'],seconds=r['seconds'])
        for a,x in r['stats'].items():
            counters[d,a].update(x)
        for t in (*r['refs'].values(),*r['tasks']):
            groups[d][t['method']].append(t)
    official_path = root/'official.json'
    if official_path.exists():
        saved = read(official_path)
        assert saved['seal']==sha(path)
        official = saved['results']
    else:
        official = evaluate_many(stamp['tasks'],max_workers=20,use_cache=False)
        write(official_path,dict(seal=sha(path),results=official))
    semantic, detail_pins = complete_statistics([t for g in groups.values() for h in g.values() for t in h])
    metrics,rows,gates,by_video = {},[],{},{}
    variants = ('BASE','NUMERIC','DIRECT','PAIR3',*GEO_LABELS.values()) if geometry else ('BASE','NUMERIC',*ARMS)
    main,matched = tuple(GEO_LABELS.values()) if geometry else ('PAIR3','MATCHED')
    for d,arms in sorted(groups.items()):
        scores = {}
        for donor in DONORS:
            for arm in variants:
                name = arm+'_AT_'+donor
                jobs = arms[name]
                assert len(jobs)==4
                score,_,error = result(jobs)
                assert error==0 and abs(score['HOTA']-semantic[d,'ALL'][name]['HOTA'])<1e-9
                scores[name] = score
                by_video[f'{d}/{name}'] = {t['video']:result([t])[0]['HOTA'] for t in jobs}
                rows.append([d,donor,arm,*[score[k] for k in ('HOTA','DetA','AssA','IDF1','rows')]])
            x,b,m = (scores[a+'_AT_'+donor] for a in (main,'BASE',matched))
            gate = dict(hota=x['HOTA']>max(b['HOTA'],m['HOTA']),assoc=x['AssA']>b['AssA'])
            if geometry:
                gate['over_direct'] = x['HOTA']>scores['DIRECT_AT_'+donor]['HOTA']
            gates[f'{d}/{donor}'] = gate
        metrics[d] = scores
    foot = offline_membership(stamp,variants)
    grouped = defaultdict(Counter)
    for (d,_,arm),counts in foot.items():
        grouped[d,arm].update(counts)
    passed = all(all(r.values()) for r in gates.values())
    doc = '# KITTI 数值几何独立累积的换位' if geometry else '# KITTI 数值运动换位的连续身份检验'
    doc += f"\n\n晋级要求{'满足' if passed else '未满足'}。两种人数各四个录像，新增教师和 GPU 调用为 0。{len(stamp['tasks'])} 套预测通过前缀逐行对比，在 GT 打开 0 的条件下封存。官方 TrackEval 复算误差为 0.0。\n\n"
    doc += table(['方向','人数来源','方法','HOTA','DetA','AssA','IDF1','输出行'],rows)
    doc += '\n\n'+table(['方向','方法','换位数','续用上一帧同一对',f'与 {main} 相同的换位'],
                             [[d,a,*[s[k] for k in ('swaps','existing_pair','pair3_overlap')]]
                              for (d,a),s in sorted(counters.items())])
    doc += '\n\n'+table(['方向','方法','换入真匹配','换出真匹配','可见段内名单切换变化','真匹配名单切换变化'],
                             [[d,a,*[s[k] for k in ('in_true','out_true','switches','real_switches')]]
                              for (d,a),s in sorted(grouped.items())])
    selected = tuple(a+'_AT_RETAIN' for a in ('BASE','NUMERIC',main,matched))
    doc += '\n\n'+table(['方向','固定 RETAIN 人数切面','查询数',*selected],
                             [[d,g,s[selected[0]]['expressions'],*[s[k]['HOTA'] for k in selected]]
                              for (d,g),s in sorted(semantic.items()) if g!='ALL'])
    doc += f"\n\n生成墙钟 {stamp['seconds']:.3f} 秒，从已封存的数值与问答开始。四个录像只报告点估计，逐录像结果见机器记录。\n\n"
    doc += f'[登记]({report.name}_PROTOCOL.md) · [机器记录]({report.name}.json)\n'
    report.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(report.with_suffix('.json'),dict(metrics=metrics,by_video=by_video,gates=gates,passed=passed,official=official,
          detail_sha=detail_pins,units=costs,match={f'{d}/{a}':r for (d,a),r in counters.items()},
          observations={f'{d}/{v}/{a}':r for (d,v,a),r in foot.items()},
          slices={f'{d}/{g}':r for (d,g),r in semantic.items()},generation_seconds=stamp['seconds'],
          seal=sha(path),GT_open_attempts=0,teacher_calls=0,GPU_calls=0))
    print(gates,[(d,{a:round(r['HOTA'],6) for a,r in s.items()}) for d,s in sorted(metrics.items())],flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','generate','evaluate','diagnose'))
    ap.add_argument('--geometry',action='store_true')
    cli = ap.parse_args()
    if cli.phase in ('generate','evaluate'):
        globals()[cli.phase](geometry=cli.geometry)
    else:
        globals()[cli.phase]()
