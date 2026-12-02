"""Replay frozen KITTI question addresses with independent answer and write controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_retained_clock as parent
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_reply_scope_20261203'
OUT = parent.OUT.with_name(NAME)
joint = parent.joint
gaze, read, write, sha = parent.gaze, parent.read, parent.write, parent.sha
REPORT = joint.primary.PUBLIC / NAME
REAL = ('FULL_REAL', 'LOCAL_REAL', 'CONFIRMED_REAL')
ORACLE = ('FULL_ORACLE', 'LOCAL_ORACLE')
PROJECTED = '_AT_P'


def address(item):
    return item['frame_id'], item['query_id'], item['track_id']


def strong_agreement(prob, previous):
    return (prob >= .8 and previous >= .8) or (prob <= .2 and previous <= .2)


def shared_confirmation(prob, previous, lag, age):
    return 0 < lag < age and lag <= 20 and strong_agreement(prob,previous)


def repair_probability(prob, match):
    return 1-prob if prob != .5 and (prob>.5) != match else prob


class FixedAddressClock(joint.JointClock):
    def __init__(self, *args, addresses, moved, **kwargs):
        super().__init__(*args, **kwargs)
        self.addresses = addresses
        self.moved = moved

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        fixed = self.addresses.get(frame)
        if not fixed:
            return np.empty(0, int), np.empty(0, int)
        assert len(fixed) <= batch
        q, k = joint.primary.BudgetGaze.choose(
            self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors)
        return self.finish_selection(frame, tracks, q, k, [a for a, _ in fixed],
                                     [self.edge_ids[t] for _, t in fixed])

    def local_evidence(self, frame, tracks, q, k, y):
        kept, direct = [], []
        for j, (row, col, prob) in enumerate(zip(q, k, y, strict=True)):
            track = int(tracks[col])
            key = int(row), track
            moved = (frame, *key) in self.moved
            permit = not moved or self.arm.startswith('FULL')
            if moved and self.arm == 'CONFIRMED_REAL':
                previous = self.calls.get(key)
                if previous:
                    when, p = previous[-1]
                    permit = shared_confirmation(prob, p, frame-when, self.by_age[track])
            (kept if permit else direct).append(j)
            self.allocation_audit.update(moved=int(moved), moved_into_shared=int(moved and permit))
        if direct:
            keep = np.array(kept, dtype=int)
            gaze.prune(self, kept, q[keep], k[keep])
            self.pending = [self.pending[j] for j in kept]
            for j in direct:
                self.calls.setdefault((int(q[j]), int(tracks[k[j]])), []).append((int(frame), float(y[j])))
            q, k, y = q[keep], k[keep], y[keep]
        return joint.primary.BudgetGaze.local_evidence(self, frame, tracks, q, k, y)


def contract():
    assert shared_confirmation(.8, .85, 20, 21)
    assert shared_confirmation(.15, .2, 1, 2)
    assert not shared_confirmation(.85, .17, 1, 2)
    assert not shared_confirmation(.79, .85, 1, 2)
    assert not shared_confirmation(.84, .85, 5, 5)
    assert not shared_confirmation(.1, .12, 21, 22)
    assert not shared_confirmation(.1, .12, 0, 22)
    np.testing.assert_allclose(
        [repair_probability(p, y) for p, y in ((.8, True), (.2, True), (.95, False), (.5, True))],
        [.8, .8, .05, .5])
    print('PASS causal corroboration including gaps, and confidence-preserving answer repair', flush=True)


def books(row, pin):
    old, _, original, md, obs, setup = joint.input_for(row)
    case = row['unit']['case']
    d, v = case['pair'], case['evaluated_video']
    src = parent.OUT/'units'/d/v/parent.ARM
    assert sha(src/'sealed.json')==pin
    saved = read(src/'sealed.json')
    assert saved['parent']==row['reference_sha256'] and not saved['GT_open_attempts']
    assert sha(src/'actions.json')==saved['actions']
    actual = read(src/'actions.json')
    assert len(actual)==len(original)==saved['calls']
    qids = {q['expression_id']: i for i, q in enumerate(md['episodes'])}
    schedule = defaultdict(list)
    moved = set()
    for a, b in zip(original, actual, strict=True):
        f,q,k = address(b)
        assert max(b['causal_frames'])<=f and f==a['frame_id'] and a['view']==b['view']
        qa, qb = qids[a['query_id']], qids[q]
        assert setup['routes'][qa]==setup['routes'][qb]
        schedule[f].append((qb,k))
        if address(a) != address(b):
            moved.add((f,qb,k))
    assert len(moved)==saved['audit']['replaced']
    setup.update(addresses=schedule, moved=moved)
    return saved, md, obs, setup, actual, src, old['task'], qids


def diagnose_answers(journal, md, obs, qids, moved, video):
    from scripts.a800_face_proxy_risk import truth

    labels = truth(md, 'KITTI-V2', video)
    loc = {tuple(x): i for i, x in enumerate(obs)}
    altered = []
    errors = Counter()
    for row in journal:
        frame, name, track = address(row)
        q = qids[name]
        p = row['probability']
        if (frame,q,track) in moved:
            y = labels[q,loc[frame,track]]
            changed = repair_probability(p,y)
            errors.update(answers=1, flipped=int(changed!=p), neutral=int(p==.5),
                          false_yes=int(p>.5 and not y), false_no=int(p<.5 and y))
            row = dict(row, probability=changed)
        altered.append(row)
    return altered, errors


def revisit_capacity(row, pin):
    """Count same-clock recheck opportunities using visible observations and past replies."""
    from scripts.a800_face_observable_clock import blocks

    guard = gaze.generation_guard()
    saved, _, obs, setup, journal, _, _, qids = books(row,pin)
    _, run_id, _ = blocks(obs)
    by_frame = gaze.by_frame(obs)
    replies = defaultdict(list)
    for r in journal:
        replies[r['frame_id']].append((qids[r['query_id']],r['track_id'],r['probability']))
    routes = list(zip(setup['routes'],setup['views'],strict=True))
    previous = {}
    checked = set()
    counts = Counter()
    for t, batch in sorted(replies.items()):
        visible = {int(obs[j,1]):run_id[j] for j in by_frame[t]}
        reserved = {(q,tr) for q,tr,_ in batch}
        recent = {}
        eligible = defaultdict(list)
        for (q,tr,run), (f,relocated) in previous.items():
            if t-f > 20 or visible.get(tr) != run:
                continue
            pair = (q,tr,run)
            recent[pair] = f,relocated
            if relocated and t-f >= 3 and pair not in checked and (q,tr) not in reserved:
                eligible[routes[q]].append((f,pair))
        slots = Counter(routes[q] for q,_,_ in batch)
        for route, n in slots.items():
            chosen = sorted(eligible[route])[:n]
            checked.update(pair for _,pair in chosen)
            counts.update(alternate_slots=len(chosen))
        for q,tr,_ in batch:
            pair = q,tr,visible[tr]
            moved = (t,q,tr) in setup['moved']
            counts.update(replaced=int(moved),previous_on_replaced=int(moved and pair in recent))
            recent[pair] = t,moved
        previous = recent
    assert counts['replaced']==saved['audit']['replaced'] and not guard
    return counts


def repeated_answer_audit(row, pin):
    """Measure error persistence for observed repeats after the replay is sealed."""
    from scripts.a800_face_observable_clock import blocks
    from scripts.a800_face_proxy_risk import truth

    _, md, obs, setup, journal, _, _, qids = books(row,pin)
    c = row['unit']['case']
    labels = truth(md,c['target'],c['evaluated_video'])
    _, runs, _ = blocks(obs)
    cells = {tuple(o): i for i,o in enumerate(obs)}
    past = {}
    counts = {'REPLACEMENT_FIRST': Counter(), 'RETAINED_FIRST': Counter()}
    for r in journal:
        t,key,tr = address(r)
        q = qids[key]
        j = cells[t,tr]
        idx = q,tr,runs[j]
        current = r['probability']
        moved = (t,q,tr) in setup['moved']
        earlier = past.get(idx)
        past[idx] = t,j,current,moved
        if earlier is None:
            continue
        prior_t,i,prior,changed = earlier
        if not 3 <= t-prior_t <= 20:
            continue
        name = 'REPLACEMENT_FIRST' if changed else 'RETAINED_FIRST'
        s = counts[name]
        y = labels[q,j]
        s['pairs'] += 1
        if y!=labels[q,i]:
            s['changed_label'] += 1
            continue
        stable_first_wrong, stable_second_wrong = (prior>.5)!=y,(current>.5)!=y
        s.update(stable=1, first_wrong=int(stable_first_wrong), second_wrong=int(stable_second_wrong),
                 wrong_twice=int(stable_first_wrong and stable_second_wrong))
        if current>=.8 or current<=.2:
            s.update(strong_second=1, strong_second_wrong=int(stable_second_wrong))
        if strong_agreement(current,prior):
            s.update(agree_strong=1, agree_strong_wrong=int(stable_second_wrong))
    return counts


def run(job):
    oracle, arm, row, pin, prerequisite = job
    guard = None if oracle else gaze.generation_guard()
    start = perf_counter()
    case = row['unit']['case']
    d, v = case['pair'], case['evaluated_video']
    saved, md, obs, setup, journal, src, old, qids = books(row,pin)
    work = OUT/'units'/d/v/arm
    done = work/'sealed.json'
    if done.exists():
        state = read(done)
        assert state['source']==pin and state['prerequisite']==prerequisite and state['oracle']==oracle
        return str(work),sha(done)
    work.mkdir(parents=True,exist_ok=True)
    assert arm in (ORACLE if oracle else REAL)
    intervention = {}
    if oracle:
        assert sha(OUT/'real_before_eval.json')==prerequisite
        journal, intervention = diagnose_answers(journal,md,obs,qids,setup['moved'],v)
    original = gaze.mask_from_seal(Path(old['folder']),md)
    mask, raw, fresh, timing, audit = joint.replay(
        row,work,setup,journal=journal,arm=arm,ranker=FixedAddressClock)
    assert not fresh and timing['actual_calls']==len(journal)
    ranking = operational_order(raw,mask,obs)
    mask_at_p = project_framewise(ranking,original,obs)
    np.testing.assert_array_equal(project_framewise(ranking,mask,obs),mask)
    for ix in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(mask_at_p[:,ix].sum(1),original[:,ix].sum(1))
    tasks = []
    if arm=='FULL_REAL':
        np.testing.assert_array_equal(mask,gaze.mask_from_seal(Path(saved['tasks'][0]['folder']),md))
        p = src/'order.npy'
        assert sha(p)==saved['order']
        np.testing.assert_array_equal(ranking,np.load(p,mmap_mode='r'))
        previous = parent.OUT/'projected'/d/v/'RETAIN_at_P'
        np.testing.assert_array_equal(mask_at_p,gaze.mask_from_seal(previous,md))
        tasks = [dict(saved['tasks'][0],method=arm),
                 dict(pair=d,video=v,method=arm+PROJECTED,folder=str(previous))]
    if not oracle:
        cut = int((obs[:,0].min()+obs[:,0].max())//2)
        keep = obs[:,0]<=cut
        prefix,p_raw,fresh,stats,_ = joint.replay(
            row,work,setup,journal=journal,cutoff=cut,arm=arm,ranker=FixedAddressClock)
        assert not fresh and stats['actual_calls']==sum(a['frame_id']<=cut for a in journal)
        np.testing.assert_array_equal(prefix,mask[:,keep])
        np.testing.assert_array_equal(operational_order(p_raw[:,keep],prefix,obs[keep]),ranking[:,keep])
        assert not guard
    if not tasks:
        for key, bits in ((arm,mask),(arm+PROJECTED,mask_at_p)):
            folder = work/key
            extra = dict(status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                         extra=dict(offline_oracle_uses_GT=True,online_source_seal=pin)) if oracle else dict(GT_open_attempts=0)
            gaze.seal_mask(folder,md,bits.ravel(),target=case['target'],model=gaze.PAIRS[d][0],method=key,**extra)
            if not oracle:
                gaze.verify_predictions(folder)
            tasks.append(dict(pair=d,video=v,method=key,folder=str(folder)))
    if not oracle:
        assert not guard
    output_pins = {t['method']:sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}
    write(done,dict(tasks=tasks,prediction_seals=output_pins,source=pin,prerequisite=prerequisite,oracle=oracle,
                    seconds=perf_counter()-start,fit=timing,audit=audit,intervention=intervention,
                    calls=len(journal),new_teacher_calls=0,GT_open_attempts=None if oracle else 0,
                    prefix_checked=not oracle,parent=dict(old,method='P')))
    print(d,v,arm,len(journal),audit.get('moved_into_shared',0),round(perf_counter()-start,1),flush=True)
    return str(work),sha(done)


def phase(oracle):
    frozen_path = parent.OUT/'before_GT.json'
    sources = read(frozen_path)
    assert len(sources['units'])==8 and not sources['GT_open_attempts']
    prerequisite = sha(frozen_path)
    if oracle:
        real = OUT/'real_before_eval.json'
        ready = read(real)
        assert not ready['oracle'] and ready['input']==prerequisite
        assert len(ready['units'])==24 and all(sha(Path(p)/'sealed.json')==pin for p,pin in ready['units'].items())
        prerequisite = sha(real)
    jobs = []
    for row in joint.fixed.registration():
        case = row['unit']['case']
        folder = parent.OUT/'units'/case['pair']/case['evaluated_video']/parent.ARM
        for arm in ORACLE if oracle else REAL:
            jobs.append((oracle,arm,row,sources['units'][str(folder)],prerequisite))
    jobs.sort(key=lambda r:-r[2]['calls'])
    OUT.mkdir(parents=True,exist_ok=True)
    start = perf_counter()
    with ProcessPoolExecutor(min(24,len(jobs))) as pool:
        units = dict(pool.map(run,jobs))
    assert len(units)==len(jobs)
    tasks = [task for key in units for task in read(Path(key)/'sealed.json')['tasks']]
    write(OUT/('oracle_before_eval.json' if oracle else 'real_before_eval.json'),
          dict(units=units,tasks=tasks,oracle=oracle,input=sha(frozen_path),parent=prerequisite,
               seconds=perf_counter()-start))


def real():
    phase(False)


def oracle():
    phase(True)


def opportunities():
    columns = {}
    source = parent.OUT/'before_GT.json'
    master = read(source)
    for row in joint.fixed.registration():
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        p = parent.OUT/'units'/d/v/parent.ARM
        columns[f'{d}/{v}'] = revisit_capacity(row,master['units'][str(p)])
    assert len(columns)==8
    write(OUT/'opportunities.json',dict(units=columns,source=sha(source),GT_open_attempts=0))
    print(columns,flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    from scripts.a800_face_kitti_nomination_slices import complete_statistics

    online, offline = (read(OUT/name) for name in ('real_before_eval.json','oracle_before_eval.json'))
    assert not online['oracle'] and offline['oracle'] and offline['parent']==sha(OUT/'real_before_eval.json')
    rows, by_video, cost = [], {}, {}
    groups = defaultdict(lambda:defaultdict(list))
    for phase_data in (online,offline):
        for name,pin in phase_data['units'].items():
            p = Path(name)/'sealed.json'
            assert sha(p)==pin
            record = read(p)
            d,v,arm = Path(name).parts[-3:]
            for t in record['tasks']:
                assert sha(Path(t['folder'])/'predictions_seal.json')==record['prediction_seals'][t['method']]
                groups[d][t['method']].append(t)
            if arm=='FULL_REAL':
                groups[d]['P'].append(record['parent'])
            cost[f'{d}/{v}/{arm}'] = dict(pin=pin,path=str(p),seconds=record['seconds'],
                                         audit=record['audit'],intervention=record['intervention'])
    output = REPORT.with_suffix('.json')
    if output.is_file():
        published = read(output)
        assert published['source']==online['input']
        assert {k:r['pin'] for k,r in published['cost'].items()}=={k:r['pin'] for k,r in cost.items()}
        evaluation, evaluated_oracles = published['real_official'], published['oracle_official']
    else:
        evaluation = evaluate_many([t for t in online['tasks'] if not t['method'].startswith('FULL_')],
                                   max_workers=20,use_cache=False)
        with ProcessPoolExecutor(16) as pool:
            evaluated_oracles = list(pool.map(oracle_evaluate,offline['tasks']))
    assert len(evaluated_oracles)==32
    values = {}
    for d, methods in sorted(groups.items()):
        for suffix in ('',PROJECTED):
            local = sorted(methods['LOCAL_REAL'+suffix],key=lambda t:t['video'])
            confirmed = sorted(methods['CONFIRMED_REAL'+suffix],key=lambda t:t['video'])
            for a,b in zip(local,confirmed,strict=True):
                assert a['video']==b['video']
                left, right = (read(Path(t['folder'])/'predictions_seal.json') for t in (a,b))
                assert [e['prediction_sha256'] for e in left['episodes']]==[
                    e['prediction_sha256'] for e in right['episodes']]
        values[d] = {}
        for name,tasks in methods.items():
            assert len({t['video'] for t in tasks})==4
            metrics,_,error = result(tasks)
            assert error==0
            values[d][name] = metrics
            by_video[f'{d}/{name}'] = {t['video']: result([t])[0]['HOTA'] for t in tasks}
            rows.append([d,name,metrics['HOTA'],metrics['DetA'],metrics['AssA'],metrics['IDF1'],metrics['rows']])

    effects, gates = [], {}
    for d,m in sorted(values.items()):
        for suffix in ('',PROJECTED):
            fr,lr,fo,lo = (m[a+suffix]['HOTA'] for a in ('FULL_REAL','LOCAL_REAL','FULL_ORACLE','LOCAL_ORACLE'))
            effects.append([d,suffix or 'NATIVE',fo-fr,lo-lr,lr-fr,lo-fo,(lo-fo)-(lr-fr)])
        gates[d] = {a:dict(native=m[a]['HOTA']>m['FULL_REAL']['HOTA'],
                            fixed_p=m[a+PROJECTED]['HOTA']>m['P']['HOTA']) for a in REAL[1:]}
    passed = {a:all(all(g[a].values()) for g in gates.values()) for a in REAL[1:]}
    h = '# KITTI 固定地址的误答与证据写入\n\n'
    h += '同一批 10,456 个已付费地址，4,718 个换问，新增教师和 GPU 均为 0。原臂名单和排序逐位复现。真实生成的 GT 打开为 0，通过半视频前缀核验。真值臂仅用于离线诊断。官方聚合复算误差均为 0.0。\n\n'
    h += table(['方向','臂','HOTA','DetA','AssA','IDF1','输出行'],rows)
    h += '\n\n'+table(['方向','人数','纠正共享误答','纠正局部误答','真实改为局部','真值改为局部','交互'],effects)
    slice_stats, slice_pins = complete_statistics([t for m in groups.values() for ts in m.values() for t in ts])
    for d in values:
        for method, out in values[d].items():
            assert abs(out['HOTA']-slice_stats[d,'ALL'][method]['HOTA']) < 1e-9
    selected = ('P','FULL_REAL_AT_P','LOCAL_REAL_AT_P','FULL_ORACLE_AT_P','LOCAL_ORACLE_AT_P')
    h += '\n\n'+table(['方向','固定人数切面','表达数',*selected],
                        [[d,grp,stats['P']['expressions'],*[stats[a]['HOTA'] for a in selected]]
                         for (d,grp),stats in sorted(slice_stats.items()) if grp!='ALL'])
    changed = defaultdict(Counter)
    for k,r in cost.items():
        d,_,arm = k.split('/')
        changed[d,arm].update(r['audit'])
        changed[d,arm].update(r['intervention'])
    h += '\n\n'+table(['方向','臂','换问','进入共享学习','离线翻转错答'],
                        [[d,a,r['moved'],r['moved_into_shared'],r['flipped']] for (d,a),r in sorted(changed.items())])
    h += '\n\nKITTI 仅四个物理录像。逐视频点估计和逐臂验收见机器记录。'
    coverage = read(OUT/'opportunities.json')
    assert coverage['source']==online['input'] and not coverage['GT_open_attempts']
    h += '\n\n'+table(['单元','换问实际已有本段近期答复','同路由同看法可另安排复核的地址'],
                        [[k,r['previous_on_replaced'],r['alternate_slots']] for k,r in sorted(coverage['units'].items())])
    h += '\n\n复核容量在固定提问帧上，按最近一次回答来自换问、间隔 3–20 帧、同一连续可见段、与本帧原地址不同来计数。每条句–轨迹连续段最多分配一次复核。该计数用于定位可安排复核的范围，实际视觉 token 与回答内容需再测。'
    intake = read(parent.OUT/'before_GT.json')
    assert sha(parent.OUT/'before_GT.json')==online['input']
    repeats, totals = {}, defaultdict(Counter)
    for row in joint.fixed.registration():
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        folder = parent.OUT/'units'/d/v/parent.ARM
        repeats[f'{d}/{v}'] = repeated_answer_audit(row,intake['units'][str(folder)])
        for group, stats in repeats[f'{d}/{v}'].items():
            totals[d,group].update(stats)
    h += '\n\n'+table(['方向','首答来源','实付复问','真值变化','稳定真值','首答错','首错后仍错',
                           '第二次强答错误/总计','两次强答一致仍错/总计'],
                        [[d,group,*[s[k] for k in ('pairs','changed_label','stable','first_wrong','wrong_twice')],
                          f"{s['strong_second_wrong']}/{s['strong_second']}",
                          f"{s['agree_strong_wrong']}/{s['agree_strong']}"]
                         for (d,group),s in sorted(totals.items())])
    h += '\n\n复问误差表仅用现有真实同句同轨同看法复问并在封存后查真值。相邻答复间隔 3–20 帧，遇轨迹中断分开处理。确认错误是选择后的描述性比例。'
    h += '\n\n'+f'[预登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(h,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(metrics=values,effects=effects,gates=gates,passed=passed,cost=cost,
          by_video=by_video,real_official=evaluation,oracle_official=evaluated_oracles,source=online['input'],
          revisit_coverage=coverage,observed_repeat_errors=repeats,official_detail_hashes=slice_pins,
          slices={f'{d}/{grp}':r for (d,grp),r in slice_stats.items()},
          seconds=dict(real=online['seconds'],oracle=offline['seconds']),new_teacher_calls=0,GPU_calls=0))
    print(effects,gates,passed,flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','real','oracle','opportunities','evaluate'))
    globals()[ap.parse_args().phase]()
