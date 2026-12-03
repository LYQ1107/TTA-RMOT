"""Causal relative-order constraints for the sealed Dance F25 experiment."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_association_slices as slices
from scripts import a800_face_dance_order_evidence as order
from scripts import a800_face_dance_roster_relax as relaxation
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_dance_order_release_20261203'
OUT = slices.OUT.with_name(NAME)
gaze, read, sha, write = order.gaze, order.read, order.sha, order.write
SOURCES = order.SOURCES
CONTROLS = order.fair.WITH_SIDE
CROSS = tuple((a, b) for c in CONTROLS for a, b in (('P', c), (c, 'P')))
COMPARISONS = tuple((a, a) for a in SOURCES) + CROSS
THRESHOLD = 4.


def ordered_ranks(raw, locks):
    """Kahn order with the fresh unprojected rank and MOT ID as priority."""
    incoming = locks.sum(axis=1)
    priority = np.argsort(-raw, axis=1, kind='stable')
    q = np.arange(len(raw))
    ranks = np.empty_like(raw)
    for at in range(raw.shape[1]):
        available = np.take_along_axis(incoming == 0, priority, axis=1)
        assert available.any(axis=1).all()
        chosen = priority[q, available.argmax(axis=1)]
        ranks[q, chosen] = -at
        incoming -= locks[q, chosen]
        incoming[q, chosen] = -1
    return ranks


def release_order(obs, archived, roster, events, threshold=THRESHOLD):
    """Build each current ranking before consuming a source of counts."""
    output = np.empty_like(archived)
    last_frame, prior_ids = None, {}
    totals = dict(edges=0, cumulative=0, direct=0, inversions=0)
    query_count = len(archived)
    for frame, ix in gaze.by_frame(obs).items():
        ix = ix[np.argsort(obs[ix, 1], kind='stable')]
        ids = obs[ix, 1]
        n = len(ix)
        raw_score = archived[:, ix] + 2*n*(~roster[:, ix])
        np.testing.assert_array_equal(np.sort(raw_score, axis=1),
                                      np.broadcast_to(-np.arange(n)[::-1], raw_score.shape))
        locks = np.zeros((query_count, n, n), dtype=bool)
        credit = np.zeros((query_count, n, n))
        local = {tr: i for i, tr in enumerate(ids)}
        shared = [tr for tr in ids if tr in prior_ids] if last_frame == frame-1 else []
        if len(shared) > 1:
            now = np.asarray([local[tr] for tr in shared])
            prior = np.asarray([prior_ids[tr] for tr in shared])
            here = np.ix_(now, now)
            there = np.ix_(prior, prior)
            latest = raw_score[:, now]
            # Larger scores precede smaller ones. Positive difference favors the challenger j.
            delta = latest[:, None, :] - latest[:, :, None]
            increment = np.clip(delta/max(1., n/4), -1, 1)
            previous = prior_rank[:, prior]
            leading = previous[:, :, None] > previous[:, None, :]
            charge = np.maximum(0., prior_credit[:, there[0], there[1]] + increment) * leading
            high = np.zeros((query_count, n), dtype=bool)
            low = np.zeros_like(high)
            for q, tr, prob, _ in events.get(frame, ()):
                assert tr in local
                pos = local[tr]
                high[q, pos] |= prob >= .9
                low[q, pos] |= prob <= .1
            hi, lo = high[:, now], low[:, now]
            direct = (delta > 0) & (lo[:, :, None] | hi[:, None, :]) & ~(hi[:, :, None] | lo[:, None, :])
            confirmed = charge >= threshold
            locks[:, here[0], here[1]] = leading & ~(confirmed | direct)
            credit[:, here[0], here[1]] = charge
            totals['edges'] += int(leading.sum())
            totals['cumulative'] += int((leading & confirmed & ~direct).sum())
            totals['direct'] += int((leading & direct).sum())
            rank = ordered_ranks(raw_score, locks)
            changed = rank[:, now]
            totals['inversions'] += int((leading & (changed[:, :, None] < changed[:, None, :])).sum())
            credit *= rank[:, :, None] > rank[:, None, :]
        else:
            rank = raw_score
        output[:, ix] = rank
        prior_ids, prior_rank, prior_credit = local, rank, credit
        last_frame = frame
    return output, totals


def contract():
    obs = np.array([[f, tr] for f in (1, 2, 3, 4, 5, 8) for tr in (4, 10)])
    values = np.array([[0, -1] + [-1, 0]*5])
    roster = values == 0
    packed = values - 4*(~roster)
    plain, diagnostics = release_order(obs, packed, roster, {})
    np.testing.assert_array_equal(plain, [[0,-1,0,-1,0,-1,0,-1,-1,0,-1,0]])
    assert diagnostics['inversions'] == diagnostics['cumulative'] == 1
    event = {2: [(0, 10, .96, None)]}
    witness, diagnostics = release_order(obs, packed, roster, event)
    np.testing.assert_array_equal(witness, values)
    assert diagnostics['direct'] == diagnostics['inversions'] == 1
    prefix, _ = release_order(obs[:4], packed[:, :4], roster[:, :4], event)
    np.testing.assert_array_equal(prefix, witness[:, :4])
    contrary = {2: [(0, 10, .96, None), (0, 4, .96, None)]}
    np.testing.assert_array_equal(release_order(obs, packed, roster, contrary)[0], plain)
    locks = np.zeros((1, 3, 3), dtype=bool)
    locks[0, 2, 0] = True
    np.testing.assert_array_equal(ordered_ranks(np.array([[0, -1, -2]]), locks), [[-2, 0, -1]])
    print('PASS cumulative and direct release, veto, deterministic topology and causal reset', flush=True)


def task_pin(task):
    return sha(Path(task['folder'])/'predictions_seal.json')


def action_inputs(old, metadata):
    qids = {ep['expression_id']: i for i, ep in enumerate(metadata['episodes'])}
    control_path, own_path = map(Path, old['source'])
    assert sha(own_path) == old['primary'] and sha(control_path) == old['control']
    own, uniform = (read(p) for p in (own_path, control_path))
    for p, z in ((own_path, own), (control_path, uniform)):
        assert not z['GT_open_attempts'] and all(sha(p.parent/f) == h for f, h in z['files'].items())
    assert uniform['steps'] == 4800 and uniform['feature_dim'] == 9352
    direct = read(own_path.parent/'dual_actions.json')
    passive = [dict(r['request'], probability=r['answer']['yes_probability'], key=r['answer']['request_id'],
                    causal_frames=r['causal_frames'], cache_hit=False) for r in read(control_path.parent/'answers.json')]
    cost = {k:own['cost'][k] for k in ('calls','tokens')}
    active = order.dual.evidence(direct, read(own_path.parent/'dual_batches.json'), qids)
    passive_events = order.dual.evidence(passive, read(control_path.parent/'batches.json'), qids)
    for receipt, ledger, events in ((own,direct,active),(uniform,passive,passive_events)):
        side = sum(r[3] is not None for batch in events.values() for r in batch)
        assert len(ledger)==receipt['cost']['calls']==cost['calls'] and receipt['cost']['tokens']==cost['tokens']
        assert side==receipt['cost'].get('side_calls',0)
    cost.update({k:own['cost'].get(k,0) for k in ('side_calls','side_language','side_lm_vision')})
    assert all(uniform['cost'].get(k,0)==cost[k] for k in cost)
    return {key:active if key=='P' else passive_events for key in SOURCES}, cost


def seal_mask(folder, meta, mask, baseline, baseline_mask, direction, method):
    for q, entry in enumerate(gaze.verify_predictions(Path(baseline['folder']))['episodes']):
        if np.array_equal(mask[q], baseline_mask[q]):
            p = folder/'results'/entry['video']/entry['expression']/'predict.txt'
            p.parent.mkdir(parents=True, exist_ok=True)
            if not p.exists():
                p.symlink_to(entry['prediction_path'])
    gaze.seal_mask(folder, meta, mask.ravel(), target='Dance', model=gaze.PAIRS[direction][0],
                   method=method, GT_open_attempts=0)
    return dict(pair=direction, video=baseline['video'], method=method, folder=str(folder))


def generate_one(item):
    guard = gaze.generation_guard()
    name, digest = item
    previous = Path(name)
    assert sha(previous) == digest
    old = read(previous)
    assert not old['GT_open_attempts']
    d, v = (old['old']['P'][k] for k in ('pair','video'))
    root = OUT/d/v
    receipt = root/'sealed.json'
    if receipt.exists():
        existing = read(receipt)
        assert existing['source'] == {name:digest} and not existing['GT_open_attempts']
        return str(receipt), sha(receipt)
    meta = gaze.subset_metadata('Dance', v)
    obs = np.asarray(meta['videos'][v]['observations'])
    cut = int(obs[0, 0]+obs[-1, 0])//2
    keep = obs[:, 0] <= cut
    pin = previous.parent/'rank.npz'
    assert sha(pin) == old['data']
    rosters = {key:gaze.mask_from_seal(Path(old['old'][key]['folder']),meta) for key in SOURCES}
    events, cost = action_inputs(old, meta)
    ranks, stats = {}, {}
    with np.load(pin) as archived:
        for source in SOURCES:
            native = rosters[source]
            ranks[source], stats[source] = release_order(obs, archived[source], native, events[source])
            early, _ = release_order(obs[keep], archived[source][:, keep], native[:, keep],
                                     {f:r for f,r in events[source].items() if f<=cut})
            np.testing.assert_array_equal(ranks[source][:, keep], early)
    refs = {f'{a}_AT_{a}':old['old'][a] for a in SOURCES}
    refs.update(old['tasks'])
    assert all(task_pin(old['tasks'][key])==digest for key,digest in old['receipts'].items())
    tasks, pins, edits = {}, {}, {}
    for a,b in COMPARISONS:
        label = f'{a}_AT_{b}'
        mask = order.fair.project_framewise(ranks[a], rosters[b],obs)
        ref = refs[label]
        baseline_mask = gaze.mask_from_seal(Path(ref['folder']),meta)
        method = 'RELEASE_'+label
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(mask[:,ix].sum(1), baseline_mask[:,ix].sum(1))
        task = dict(ref,method=method) if np.array_equal(mask,baseline_mask) else seal_mask(
            root/method,meta,mask,ref,baseline_mask,d,method)
        tasks[label],pins[label] = task,task_pin(task)
        edits[label] = int((mask!=baseline_mask).sum())
    rankfile = root/'rank.npz'
    rankfile.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(rankfile,**ranks)
    assert not guard and len(meta['episodes']) == 17
    write(receipt,dict(pair=d,video=v,source={name:digest},tasks=tasks,pins=pins,
                      baseline_pins={k:task_pin(v) for k,v in refs.items()},
                      edits=edits, stats=stats, ranks_sha=sha(rankfile), cost=cost,
                      expressions=17, GT_open_attempts=len(guard)))
    return str(receipt),sha(receipt)


def generate():
    contract()
    guard = gaze.generation_guard()
    source, archive = order.references(slices.PARENT)
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_one, sorted(archive['units'].items())))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(source={str(source):sha(source)},units=units,
          seconds=perf_counter()-start, GT_open_attempts=0, additional_visual_calls=0, gpu_hours=0))
    print(f'SEALED {len(units)} units',flush=True)


def truth_interruptions(meta, video, refs):
    from scripts.a800_face_proxy_risk import truth

    labels = truth(meta, 'Dance', video)
    obs = np.asarray(meta['videos'][video]['observations'])
    previous = np.full(len(obs), -1, dtype=int)
    address = {tuple(k): i for i,k in enumerate(obs)}
    for i,(frame,tr) in enumerate(obs):
        previous[i] = address.get((frame-1,tr), -1)
    adjacent = labels & labels[:, previous] & (previous >= 0)
    out = dict(eligible_pairs=int(adjacent.sum()))
    selected = {tag:gaze.mask_from_seal(Path(task['folder']),meta) for tag,task in refs.items()}
    dropped = {tag:adjacent & mask[:,previous] & ~mask for tag,mask in selected.items()}
    out.update({tag:int(mask.sum()) for tag,mask in dropped.items()})
    effects = {}
    for suffix in ('P_AT_P', *(f'P_AT_{c}' for c in CONTROLS)):
        a,b = ('RELEASE_'+suffix, 'H100_'+suffix)
        new,old = selected[a],selected[b]
        restored = dropped[b] & new[:,previous] & new
        missing_before = dropped[b] & ~new[:,previous]
        introduced = dropped[a] & ~dropped[b]
        assert int(introduced.sum()-restored.sum()-missing_before.sum())==out[a]-out[b]
        effects[suffix] = dict(fixed_tp_added=int((labels & new & ~old).sum()),
                               fixed_tp_lost=int((labels & old & ~new).sum()),
                               repaired_breaks=int(restored.sum()),
                               lost_previous_selection=int(missing_before.sum()),
                               new_breaks=int(introduced.sum()))
    out['posthoc'] = effects
    return out


def verify_units(seal):
    master = read(seal)
    assert not master['GT_open_attempts'] and len(master['units'])==50
    assert all(sha(Path(p))==h for p,h in (master['units']|master['source']).items())
    old_hysteresis = read(relaxation.OUT/'before_GT.json')
    assert not old_hysteresis['GT_open_attempts'] and old_hysteresis['source']==master['source']
    units, runs, new = {}, defaultdict(lambda:defaultdict(list)), []
    for entry in sorted(master['units']):
        p = Path(entry)
        z = read(p)
        assert not z['GT_open_attempts'] and sha(p.parent/'rank.npz')==z['ranks_sha']
        old_path,digest = next(iter(z['source'].items()))
        assert sha(Path(old_path))==digest
        old = read(Path(old_path))
        d,v = z['pair'],z['video']
        control_path = relaxation.OUT/d/v/'sealed.json'
        assert sha(control_path)==old_hysteresis['units'][str(control_path)]
        old_control = read(control_path)
        assert not old_control['GT_open_attempts'] and old_control['source']==z['source']
        archive = {}
        for a,b in COMPARISONS:
            tag = f'{a}_AT_{b}'
            ref = old['old'][a] if a==b else old['tasks'][tag]
            task = z['tasks'][tag]
            comparator = old_control['tasks']['HYSTERESIS_'+tag]
            assert task_pin(task)==z['pins'][tag] and task_pin(ref)==z['baseline_pins'][tag]
            assert task_pin(comparator)==old_control['seals']['HYSTERESIS_'+tag]
            gaze.verify_predictions(Path(task['folder']))
            mapped = {'RELEASE_'+tag:task, 'H100_'+tag:ref, 'HYSTERESIS_'+tag:comparator}
            archive.update(mapped)
            for k,t in mapped.items():
                runs[d][k].append(t)
            if z['edits'][tag]:
                new.append(task)
        units[(d,v)] = (z, archive)
    return units,runs,new,master


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    start = perf_counter()
    seal = OUT/'before_GT.json'
    units,runs,new,master = verify_units(seal)
    evaluate_many(new,max_workers=16,use_cache=False)
    official = {}
    for task in new:
        path = Path(task['folder'])/'official_completion.json'
        z = read(path)
        assert z['status']=='PASS' and z['prediction_seal_sha256']==task_pin(task)
        assert z['detailed_sha256']==sha(path.parent/'results/pedestrian_detailed.csv')
        official[str(path)] = sha(path)
    write(OUT/'official_receipts.json',dict(source=sha(seal),receipts=official))
    samples = {}
    for (d,v),(z,tasks) in units.items():
        meta = gaze.subset_metadata('Dance',v)
        relevant = {k:t for k,t in tasks.items() if k.startswith(('RELEASE_P_AT_','H100_P_AT_'))}
        samples[d,v] = truth_interruptions(meta,v,relevant)
    rates, comparisons, gates, release, breaks_by_video, effects = {}, {}, {}, {}, {}, {}
    for d, jobs in sorted(runs.items()):
        group = sorted(v for (dd,v) in units if dd==d)
        assert len(group)==25
        rates[d], comparisons[d], gates[d] = {}, {}, {}
        video_values = defaultdict(dict)
        for method,tasks in jobs.items():
            m, by_video, error = result(tasks)
            assert len(by_video)==25 and error==0
            rates[d][method] = m
            for v,t in by_video.items():
                video_values[v][method] = t
        for name in ('P_AT_P', *(f'P_AT_{k}' for k in CONTROLS)):
            for ref in ('H100_','HYSTERESIS_'):
                a, b = 'RELEASE_'+name, ref+name
                comparisons[d][f'{a} - {b}'] = order.dual.parent.archive.intervals(video_values,a,b,False)
        for control in CONTROLS:
            for x,y in ((f'P_AT_{control}',f'{control}_AT_{control}'),('P_AT_P',f'{control}_AT_P')):
                a, b = 'RELEASE_'+x, 'RELEASE_'+y
                k = f'{a} - {b}'
                comparisons[d][k] = order.dual.parent.archive.intervals(video_values,a,b,False)
                gates[d][k] = comparisons[d][k]['delta']>0
        gates[d]['own_HOTA'] = rates[d]['RELEASE_P_AT_P']['HOTA'] >= rates[d]['H100_P_AT_P']['HOTA']
        rng=np.random.RandomState(0)
        draw=rng.randint(25,size=(2000,25))
        release[d] = {}
        breaks_by_video[d] = {v:samples[d,v] for v in group}
        effects[d] = {name:{key:sum(samples[d,v]['posthoc'][name][key] for v in group)
                           for key in stats} for name,stats in samples[d,group[0]]['posthoc'].items()}
        for source in SOURCES:
            release[d][source] = {k:sum(units[d,v][0]['stats'][source][k] for v in group)
                                  for k in ('edges','cumulative','direct','inversions')}
        for control in CONTROLS:
            a,b = (p+'P_AT_'+control for p in ('RELEASE_','H100_'))
            s,t = (np.asarray([samples[d,v][key] for v in group]) for key in (a,b))
            c = comparisons[d][f'{a} - {b}']
            c.update(breaks=[int(s.sum()),int(t.sum())], breaks_delta_ci=np.quantile((s-t)[draw].sum(1),(.025,.975)).tolist())
            gates[d][f'better_than_H100_{control}'] = c['delta']>0 and int(s.sum())<int(t.sum())
    cost = {d:{k:sum(z['cost'][k] for (dd,v),(z,_) in units.items() if d==dd)
               for k in ('calls','tokens','side_calls','side_language','side_lm_vision')} for d in rates}
    output = dict(seal=str(seal), seal_sha=sha(seal), rates=rates, comparisons=comparisons, gates=gates,
                  promoted=all(all(v.values()) for v in gates.values()), cost=cost, release=release,
                  interruptions=breaks_by_video, posthoc_effects=effects, official_count=len(new),
                  generation_resume_seconds=master['seconds'],
                  generation_seal_span_seconds=seal.stat().st_mtime-min(Path(p).stat().st_mtime for p in master['units']),
                  official_task_wall_sum_seconds=sum(read(Path(p))['wall_seconds'] for p in official),
                  report_resume_seconds=perf_counter()-start, generation_GT_open_attempts=0, new_teacher_calls=0)
    write(PUBLIC/f'{NAME}.json',output)
    report(output)
    print(f"EVALUATED {len(new)} changed units, promoted={output['promoted']}",flush=True)


def report(z):
    metrics, comparisons, counts, effects, native = [], [], [], [], []
    for d, modes in z['rates'].items():
        for a,s in modes.items():
            metrics.append([d,a,*[f'{s[k]:.3f}' for k in ('HOTA','DetA','AssA','IDF1')],int(s['rows'])])
        for a,v in z['comparisons'][d].items():
            comparisons.append([d,a,f"{v['delta']:+.3f}",ci(v['ci95']),v.get('breaks','—'),
                                ci(v['breaks_delta_ci']) if 'breaks_delta_ci' in v else '—'])
        for a,s in z['release'][d].items():
            counts.append([d,a,*s.values()])
        for a,s in z['posthoc_effects'][d].items():
            effects.append([d,a,*s.values()])
        for c in CONTROLS:
            native.append([d,c,f"{modes['RELEASE_P_AT_'+c]['HOTA']-modes['H100_'+c+'_AT_'+c]['HOTA']:+.3f}",
                           f"{modes['RELEASE_'+c+'_AT_'+c]['HOTA']-modes['H100_'+c+'_AT_'+c]['HOTA']:+.3f}"])
    message = '通过' if z['promoted'] else '未通过'
    text = ['# Dance 同场身份排序的变点释放',
            f'完整 C1/C6 各 25 个视频、425 条表达。本轮联合晋级{message}。'
            '三组输入的原生人数和真实问答均保留，分别评测原生与交叉人数。',
            table(['方向','方法','HOTA','DetA','AssA','IDF1','行数'],metrics),
            table(['方向','比较','Δ HOTA','95% 录像区间','真匹配中断（新／旧）','中断差区间'],comparisons),
            table(['方向','分数来源','继承边','累积释放','直接答复释放','实际换位'],counts),
            '以下为封存后归因。连续真匹配中断少可能来自保住下一帧，也可能来自丢掉前一帧的真匹配。'
            '新旧中断差等于新增中断数减去修复数与起点丢失数。固定候选的一对一匹配与官方匹配可不同。',
            table(['方向','人数来源','新增真匹配','丢失真匹配','中断修复','前一帧真匹配丢失','新增中断'],effects),
            table(['方向','对照','新 P 对旧原生对照 ΔHOTA','对照自身使用新读出 ΔHOTA'],native),
            f"{z['official_count']} 套有变化的预测先封存后做独立官方 TrackEval，聚合复算误差 0。"
            f"从首个有效视频收据到总封存 {z['generation_seal_span_seconds']:.2f} 秒，"
            f"生成恢复调用 {z['generation_resume_seconds']:.2f} 秒，报表恢复调用 {z['report_resume_seconds']:.2f} 秒。"
            '初次生成遇到一个零旁证视频省略费用字段，改为用真实账本核对零值，只补齐未封存单元。'
            '首次报表遇到 NumPy 布尔值无法序列化，改用原生类型后复用已完成官评收据。'
            '两方向均沿用原逐录像视觉及语言旁证预算，新增教师调用、GPU 时间、生成 GT 打开次数均为 0。'
            '记录各比较的 2,000 次配对录像聚类区间，seed 0。所有录像均为 DEV。',
            f'[预登记]({NAME}_PROTOCOL.md) · [原始统计与封存]({NAME}.json)']
    (PUBLIC/f'{NAME}.md').write_text('\n\n'.join(text)+'\n')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
