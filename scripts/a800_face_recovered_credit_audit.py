"""Spend only terminated credits on fresh visual checks of disagreements."""
import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_retime_reliability as base
from scripts.a800_face_measurement_tables import table

NAME = 'face_recovered_credit_audit_20261203'
OUT = base.OUT.with_name(NAME)
PUBLIC = base.PUBLIC
gaze, read, sha, write = base.gaze, base.read, base.sha, base.write
ARMS = ('FOCUS', 'UNIFORM')
ROUTE = base.prior.route


def unit_draw(serial, frame, namespace):
    raw = sha256(f'0/{namespace}/{serial}/{frame}'.encode()).digest()[:8]
    return (int.from_bytes(raw, 'big') >> 11) / 2**53


def book_index(orders, queries):
    by_name = {q['query_id']: i for i, q in enumerate(queries)}
    frame_rows = defaultdict(list)
    for row in orders:
        f, q, tr = base.prior.key(row)
        frame_rows[f].append((by_name[q], tr))
    return frame_rows


def schedule(obs, held, active, queries, old_orders, tickets, namespace):
    views = [(q['view'], ROUTE(q)) for q in queries]
    by_query = defaultdict(list)
    for i, view in enumerate(views):
        by_query[view].append(i)
    credits = defaultdict(list)
    for i, ticket in enumerate(tickets):
        if ticket['status'] in ('expired', 'superseded'):
            assert ticket['released'] <= ticket['terminal']
            credits[ticket['terminal']].append((i, ticket))
    old_by_frame = book_index(old_orders, queries)
    heard_pair, heard_track = set(), set()
    available, result = deque(), []
    for f, ix in gaze.by_frame(obs).items():
        visited = old_by_frame.get(f, ())
        heard_pair.update(visited)
        heard_track.update(tr for _, tr in visited)
        available.extend(sorted(credits.get(f, ()), key=lambda x: (x[1]['released'], x[0])))
        if not available or len(visited) == 4:
            continue
        differs = held[:, ix] != active[:, ix]
        if not differs.any():
            continue
        for serial, ticket in available:
            request = ticket['request']
            typ = (request['view'], ROUTE(request))
            selected = list(by_query.get(typ, ()))
            pairs = [(q, int(tr), int(i), bool(differs[q, j]))
                     for q in selected
                     for j, (i, tr) in enumerate(zip(ix, obs[ix, 1], strict=True)) if (q, tr) not in heard_pair]
            focus = [x for x in pairs if x[3]]
            if not focus:
                continue
            novel = any(tr not in heard_track for _, tr, _, _ in focus)
            if novel:
                pairs = [p for p in pairs if p[1] not in heard_track]
                focus = [p for p in focus if p[1] not in heard_track]
            draw = unit_draw(serial, f, namespace)
            chosen = {}
            for name, pool in zip(ARMS, (focus, pairs), strict=True):
                q, tr, position, changed = pool[int(draw*len(pool))]
                chosen[name] = dict(query=q, track=tr, probability=1/len(pool), disagreement=changed,
                                    base_vote=bool(active[q, position]), hold_vote=bool(held[q, position]))
                heard_pair.add((q, tr))
                heard_track.add(tr)
            result.append(dict(frame=f, serial=serial, terminal=ticket['terminal'], released=ticket['released'],
                route=typ[1], view=typ[0], novel_track=novel, donor=request, arms=chosen))
            available.remove((serial, ticket))
            break
    return result


def emit(obs, hold, retime, queries, old_orders, audits, *, override=None, allow_current=False):
    """Choose between the two causal prior rosters using already available audit replies."""
    old = book_index(old_orders, queries)
    audits_by_frame = {v['frame']: v for v in audits}
    remember = {m: {} for m in ARMS}
    masks = {m: retime.copy() for m in ARMS}
    for f, ix in gaze.by_frame(obs).items():
        if not any(remember.values()) and not audits_by_frame.get(f):
            continue
        where = {int(tr): int(i) for i, tr in zip(ix, obs[ix, 1], strict=True)}
        for m, state in remember.items():
            for key in old.get(f, ()):
                state.pop(key, None)
            for (q, tr), (old_f, label) in list(state.items()):
                if old_f != f-1 or tr not in where:
                    del state[q, tr]
                    continue
                i = where[tr]
                if hold[q, i] != retime[q, i]:
                    masks[m][q, i] = label
                state[q, tr] = (f, label)
        if f in audits_by_frame:
            for m, reply in audits_by_frame[f]['arms'].items():
                p = reply['answer']['yes_probability'] if override is None else override
                if p >= .8 or p <= .2:
                    q, tr = reply['query'], reply['track']
                    answer = p >= .8
                    remember[m][q, tr] = (f, answer)
                    if allow_current and hold[q, where[tr]] != retime[q, where[tr]]:
                        masks[m][q, where[tr]] = answer
    return masks


def contract():
    query = dict(query_id='q', query_text='the player in red', view='CROP')
    r = dict(frame_id=0, query_id='q', track_id=1)
    t = dict(status='expired', terminal=1, released=0, request=query)
    obs = np.array([[0,1],[0,2],[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    hold = np.zeros((1, len(obs)), dtype=bool)
    live = np.ones_like(hold)
    s = schedule(obs, hold, live, [query], [r], [t], 'test')
    assert len(s) == 1 and s[0]['frame'] == 1 and s[0]['novel_track']
    assert all(a['track']==2 and a['probability']==1 for a in s[0]['arms'].values())
    assert schedule(obs[:2], hold[:,:2], live[:,:2], [query], [r], [t], 'test') == []
    for arm in s[0]['arms'].values():
        arm['answer'] = dict(yes_probability=.05)
    result = emit(obs, hold, live, [query], [r], s)
    assert all(np.flatnonzero(~a[0]).tolist()==[5] for a in result.values())
    assert all(np.array_equal(m, live[:, :4]) for m in emit(obs[:4], hold[:,:4], live[:,:4], [query], [r], s).values())
    now = emit(obs, hold, live, [query], [r], s, allow_current=True)
    assert all(np.flatnonzero(~a[0]).tolist()==[3,5] for a in now.values())
    print('PASS terminated credit, count cap, equal support draw, both readout orders and gap reset', flush=True)


def inputs(job):
    seal, digest = job['retime']
    original = Path(seal)
    root = original.parent
    r = read(original)
    assert sha(original) == digest and not r['GT_open_attempts']
    assert all(sha(root/f)==h for f, h in r['files'].items())
    unit = base.OUT/'videos'/r['task']['pair']/r['task']['video']/'sealed.json'
    c = job['case']
    assert sha(unit)==job['hold_sha']
    local = read(unit)
    assert not local['GT_open_attempts'] and local['input_rows']==r['spent']
    local_path = Path(local['tasks']['HOLD']['folder'])
    assert sha(local_path/'predictions_seal.json')==local['files']['HOLD/predictions_seal.json']
    p = Path(c['temporal_queries'])
    assert sha(p)==c['temporal_queries_sha256']
    q = read(p)['queries']
    video, target = c['evaluated_video'],c['target']
    md = gaze.subset_metadata(target, video)
    assert [a['query_id'] for a in q]==[a['expression_id'] for a in md['episodes']]
    obs = np.asarray(md['videos'][video]['observations'])
    h = gaze.mask_from_seal(local_path, md)
    a = gaze.mask_from_seal(Path(r['task']['folder']), md)
    return r, md, obs, q, h, a, read(root/'actions.json'), read(root/'tickets.json')


def inventory(job):
    guard = gaze.generation_guard()
    rec, _, obs, queries, hold, active, paid, tickets = inputs(job)
    d,v = rec['task']['pair'],rec['task']['video']
    s = schedule(obs, hold, active, queries, paid, tickets, f'{d}/{v}')
    cut = (obs[:, 0] <= (int(obs[0, 0])+int(obs[-1, 0]))//2)
    short = schedule(obs[cut], hold[:,cut], active[:,cut], queries, paid, tickets, f'{d}/{v}')
    assert short == [t for t in s if t['frame'] <= obs[cut, 0].max()]
    assert len({t['serial'] for t in s}) == len(s) <= rec['unspent']
    _, original = base.prior.validated(job, 'DONOR')
    extended = sorted(paid+[dict(frame_id=x['frame']) for x in s], key=lambda x: x['frame_id'])
    unused, maximum = base.clock.compare_clocks(original, extended)
    assert unused == rec['unspent']-len(s) and not guard
    return dict(job, plan=s, cost=dict(original=len(original), original_spent=len(paid),
                  recovered=len(s), whole_track=sum(x['novel_track'] for x in s), still_unspent=unused))


def prepare():
    guard = gaze.generation_guard()
    source = base.OUT/'before_GT.json'
    marks = read(source)
    plan = base.OUT/'plan.json'
    assert marks['plan']==sha(plan) and not marks['GT_open_attempts']
    reference = read(PUBLIC/(base.NAME+'.json'))
    assert reference['seal']==sha(source)
    jobs = []
    for j in read(plan)['rows']:
        c = j['case']
        unit = base.OUT/'videos'/c['pair']/c['evaluated_video']/'sealed.json'
        jobs.append(dict(j, hold_sha=marks['units'][str(unit)]))
    with ProcessPoolExecutor(12) as pool:
        out = list(pool.map(inventory, jobs))
    assert len(out)==148 and sum(j['episodes'] for j in out)==3506 and not guard
    stamp = OUT/'plan.json'
    values = dict(source=sha(source), protocol=sha(PUBLIC/(NAME+'_PROTOCOL.md')), rows=out, GT_open_attempts=0)
    if stamp.exists():
        assert read(stamp)==values
    else:
        write(stamp, values)
    by = defaultdict(Counter)
    for j in out:
        by[j['case']['pair']].update(j['cost'])
    print({d:dict(x) for d,x in sorted(by.items())}, flush=True)


def fresh_replies(teacher, job, md, obs, queries, *, comparison=ARMS):
    from PIL import Image

    c = job['case']
    plan = {x['frame']: x for x in job['plan']}
    if not plan:
        return []
    video,target = c['evaluated_video'],c['target']
    b = md['videos'][video]
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    history = []
    inputs = dict(target=target, video_id=video, image_root=b['image_root'], observations=history,
                  image_offset=0, extension=extension, delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])
    boxes = np.asarray([row.split(',')[2:6] for row in b['lines']],dtype=float)
    root = Path(b['image_root'])
    teacher.start()
    ledger = []
    for f, ix in gaze.by_frame(obs).items():
        history.extend(dict(frame_id=f, track_id=int(obs[i, 1]), bbox_xywh=boxes[i].tolist()) for i in ix)
        if f not in plan:
            continue
        t = plan[f]
        with Image.open(root/f'{f:06d}{extension}') as a, Image.open(root/f'{t["released"]:06d}{extension}') as d:
            assert a.size==d.size
        result = {}
        for name in (comparison if t['serial']%2==0 else comparison[::-1]):
            choice = t['arms'][name]
            q = queries[choice['query']]
            request = dict(target=target, video_id=video, frame_id=f, track_id=choice['track'],
                           query_id=q['query_id'], query_text=q['query_text'], view=q['view'])
            answer, = teacher.ask(inputs, [request])
            assert not answer['cache_hit'] and answer['clip']['route']==t['route']
            assert max(answer['clip']['causal_frames'])<=f
            result[name] = dict(choice, request=request, answer=answer)
        assert result[comparison[0]]['answer']['visual_tokens']==result[comparison[1]]['answer']['visual_tokens']
        ledger.append(dict(t, arms=result))
    assert len(ledger)==len(plan) and teacher.usage['calls']==2*len(plan)
    return ledger


def generate_one(job, teacher):
    guard = gaze.generation_guard()
    d,v = job['case']['pair'],job['case']['evaluated_video']
    path = OUT/'videos'/d/v
    pin = path/'sealed.json'
    plan = sha(OUT/'plan.json')
    if pin.exists():
        rec=read(pin)
        assert rec['plan']==plan and not rec['GT_open_attempts']
        assert all(sha(path/f)==h for f,h in rec['files'].items())
        return str(pin),sha(pin)
    start = perf_counter()
    rec,meta,obs,queries,hold,active,paid,_ = inputs(job)
    ledger = fresh_replies(teacher,job,meta,obs,queries)
    path.mkdir(parents=True,exist_ok=True)
    write(path/'audits.json',ledger)
    masks = emit(obs,hold,active,queries,paid,ledger)
    cut = obs[:, 0]<=(int(obs[0, 0])+int(obs[-1, 0]))//2
    prefix = emit(obs[cut],hold[:,cut],active[:,cut],queries,paid,
                  [t for t in ledger if t['frame']<=obs[cut, 0].max()])
    files = {'audits.json':sha(path/'audits.json')}
    tasks = {}
    for arm, mask in masks.items():
        assert np.array_equal(mask[:,cut],prefix[arm])
        root = path/arm
        gaze.seal_mask(root,meta,mask.ravel(),target=job['case']['target'],model=gaze.PAIRS[d][0],
                       method=arm,GT_open_attempts=len(guard))
        gaze.verify_predictions(root)
        f = root/'predictions_seal.json'
        files[str(f.relative_to(path))]=sha(f)
        tasks[arm]=dict(pair=d,video=v,method=arm,folder=str(root))
    assert not guard
    write(pin,dict(plan=plan,episodes=job['episodes'],cost=job['cost'],fresh=dict(teacher.usage) if ledger else {},
                   files=files,tasks=tasks,reference=rec['task'],GT_open_attempts=0,wall=perf_counter()-start))
    print('SEALED',d,v,len(ledger),flush=True)
    return str(pin),sha(pin)


def worker(slot, smoke=False):
    from scripts.a800_face_causal_pareto_kd import configure
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA

    configure()
    guard = gaze.generation_guard()
    plan = OUT/'plan.json'
    rows=read(plan)['rows']
    admission=read(OUT/('smoke_admission.json' if smoke else 'admission.json'))
    assert sha(plan)==admission['plan']
    teacher=gaze.MeteredTeacher(OUT/f'{"smoke" if smoke else "worker"}_{slot}.sqlite')
    result=dict(generate_one(rows[i],teacher) for i in admission['units'][slot])
    proof=teacher.client.close() if teacher.client else None
    if proof is not None:
        assert proof['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and proof['backend_unmodified'] and not proof['cache_hits']
    assert not guard and (not smoke or proof)
    write(OUT/f'{"smoke" if smoke else "worker"}_{slot}.json',dict(units=result,teacher=proof,GT_open_attempts=0))


def launch(smoke=False):
    p=OUT/'plan.json'
    plan=read(p)
    cards,snapshot=gaze.admit()
    assert cards
    mode='smoke' if smoke else 'worker'
    schedule_path=OUT/('smoke_admission.json' if smoke else 'admission.json')
    rows=plan['rows']
    if not schedule_path.exists():
        loads=np.zeros(len(cards))
        units=[[] for _ in cards]
        if smoke:
            representatives={}
            for i,x in enumerate(rows):
                if x['plan']:
                    representatives.setdefault(x['case']['target'],i)
            assert representatives
            for i,j in enumerate(representatives.values()):
                units[i].append(j)
        else:
            for j in sorted(range(len(rows)),key=lambda i:-len(rows[i]['plan'])):
                i=int(loads.argmin())
                units[i].append(j)
                loads[i]+=len(rows[j]['plan'])+1
        write(schedule_path,dict(plan=sha(p),cards=cards,units=units,snapshot=snapshot))
    a=read(schedule_path)
    pending=[(i,g) for i,g in enumerate(a['cards']) if a['units'][i] and not (OUT/f'{mode}_{i}.json').exists()]
    assert all(g in cards for _,g in pending)
    start=perf_counter()

    def run(item):
        i,gpu=item
        with (OUT/f'{mode}_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_recovered_credit_audit','worker',
                            '--slot',str(i),*(['--smoke'] if smoke else [])],
               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)

    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    paths=[OUT/f'{mode}_{i}.json' for i,v in enumerate(a['units']) if v]
    results={}
    for f in paths:
        result=read(f)
        assert not result['GT_open_attempts']
        results.update(result['units'])
    if not smoke:
        assert len(results)==148
    write(OUT/('smoke.json' if smoke else 'before_GT.json'),dict(plan=sha(p),units=results,
        receipts={str(f):sha(f) for f in paths},wall=perf_counter()-start,GT_open_attempts=0))
    print(mode,len(results),flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording
    from scripts.a800_face_proxy_risk import truth

    path=OUT/'before_GT.json'
    master=read(path)
    plan=OUT/'plan.json'
    assert not master['GT_open_attempts'] and master['plan']==sha(plan) and len(master['units'])==148
    tasks=defaultdict(lambda: defaultdict(list))
    totals=defaultdict(Counter)
    costs=defaultdict(Counter)
    retired=defaultdict(list)
    audit=defaultdict(lambda: defaultdict(Counter))
    footprint=defaultdict(lambda: defaultdict(Counter))
    all_predictions=[]
    for f,h in master['units'].items():
        p=Path(f)
        r=read(p)
        assert sha(p)==h and not r['GT_open_attempts']
        assert all(sha(p.parent/k)==s for k,s in r['files'].items())
        d,video=r['reference']['pair'],r['reference']['video']
        tasks[d]['RETIME'].append(r['reference'])
        for arm,task in r['tasks'].items():
            tasks[d][arm].append(task)
            all_predictions.append(task)
        totals[d].update(r['cost'])
        totals[d]['episodes']+=r['episodes']
        for k, v in r['fresh'].items():
            if k=='peak':
                costs[d][k]=max(costs[d][k],v)
            else:
                costs[d][k]+=v
        retired[d].append((video, p.parent/'audits.json', r))
    assert sum(x['episodes'] for x in totals.values())==3506
    assert sum(x['original'] for x in totals.values())==14038
    assert sum(x['original_spent'] for x in totals.values())==13937
    assert sum(x['recovered'] for x in totals.values())*2==sum(x['calls'] for x in costs.values())
    official=OUT/'official.json'
    if not official.exists():
        record=evaluate_many(all_predictions,max_workers=22,use_cache=False)
        assert record['evaluated_tasks']==296 and not record['cache_hits']
        write(official,dict(seal=sha(path),outcome=record))
    evaluation=read(official)
    assert evaluation['seal']==sha(path)
    sources={(u['case']['pair'],u['case']['evaluated_video']):u for u in read(plan)['rows']}
    scores, stats = {}, {}
    for d,(_,target) in gaze.PAIRS.items():
        scores[d]={}
        clusters=defaultdict(dict)
        for k,t in tasks[d].items():
            value,videos,error=result(t)
            assert error==0
            scores[d][k]=value
            for v,s in videos.items():
                cluster=recording(v) if target=='SportsMOT' else v
                clusters[cluster][k]=clusters[cluster].get(k,0)+s
        stats[d]={r:intervals(clusters,'FOCUS',r,target=='KITTI-V2') for r in ('RETIME','UNIFORM')}
        for v,file,rec in retired[d]:
            records=read(file)
            if not records:
                continue
            _,md,observations,queries,hold,original,paid,_=inputs(sources[d,v])
            y=truth(md,target,v)
            obs={tuple(row):i for i,row in enumerate(observations)}
            false=emit(observations,hold,original,queries,paid,records,override=0.)
            true=emit(observations,hold,original,queries,paid,records,override=1.)
            for arm,task in rec['tasks'].items():
                measured=gaze.mask_from_seal(Path(task['folder']),md)
                plus,minus=measured & ~original,original & ~measured
                footprint[d][arm].update(add_true=int((plus & y).sum()),add_false=int((plus & ~y).sum()),
                    remove_true=int((minus & y).sum()),remove_false=int((minus & ~y).sum()))
                changed=plus | minus
                scope_bound=false[arm] != true[arm]
                assert not (changed & ~scope_bound).any()
                footprint[d][arm].update(potential_rows=int(scope_bound.sum()),
                                         potentially_correctable_rows=int((scope_bound & (original!=y)).sum()))
                for entry in records:
                    at=entry['arms'][arm]
                    scope=observations[:,1]==at['track']
                    effect=bool(changed[at['query'],scope].any())
                    footprint[d][arm]['changed_audits']+=int(effect)
                    footprint[d][arm]['potential_audits']+=int(scope_bound[at['query'],scope].any())
                    p=at['answer']['yes_probability']
                    footprint[d][arm]['strong_audits']+=int(p>=.8 or p<=.2)
            for t in records:
                audit[d]['common']['same_location']+=int(
                    base.prior.key(t['arms']['FOCUS']['request'])==base.prior.key(t['arms']['UNIFORM']['request']))
                for arm,value in t['arms'].items():
                    gt=bool(y[value['query'], obs[t['frame'],value['track']]])
                    p=value['answer']['yes_probability']
                    row=audit[d][arm]
                    row.update(samples=1,changed=int(value['disagreement']),correct=int(gt==(p>=.5)),
                               true_positive=int(gt),pred_pos=int(p>=.5),brier=(p-gt)**2)
                    if value['disagreement']:
                        direction='ADD' if value['base_vote'] else 'DROP'
                        audit[d][arm+'_'+direction].update(samples=1, correct=int(gt==value['base_vote']),
                            teacher=p if value['base_vote'] else 1-p)
    n=sum(z['recovered'] for z in totals.values())
    total_by_target=Counter()
    for d,(__,target) in gaze.PAIRS.items():
        total_by_target[target]+=totals[d]['recovered']
    coverage=n>=24 and sum(val>=4 for val in total_by_target.values())>=2
    macro={k:float(np.mean([m[k]['HOTA'] for m in scores.values()])) for k in ('RETIME',*ARMS)}
    expected=read(PUBLIC/(base.NAME+'.json'))['macro']['RETIME']
    assert abs(expected-macro['RETIME'])<1e-9
    gate=bool(coverage and all(macro['FOCUS']-macro[k]>=.10 for k in ('UNIFORM','RETIME'))
              and all(stats[d]['RETIME']['delta']>0 for d in ('C3','C4')))
    dst=PUBLIC/NAME
    write(dst.with_suffix('.json'),dict(seal=sha(path),scores=scores,macro=macro,effects=stats,totals=totals,
        costs=costs,audit=audit,footprint=footprint,coverage=coverage,gate=gate,official=evaluation['outcome'],wall=master['wall'],
        GT_open_attempts=0))
    dst.with_suffix('.md').write_text(
        '# 在已取消额度内实问下一次改判\n\n'
        f'全 148 个方向–视频、3,506 条表达。本轮配对实问 {n} 次，覆盖条件 {coverage}，晋级 {gate}。'
        '296 套预测封存后独立官评，复算差 0.0。生成 GT 打开 0 次。\n\n'
        +table(['方案','六方向宏 HOTA'],list(macro.items()))+'\n\n'
        +table(['方向','方案','HOTA','DetA','AssA','IDF1','TP50','FP50'],
            [[d,k,*[x[m] for m in ('HOTA','DetA','AssA','IDF1','TP50','FP50')]]
             for d,z in scores.items() for k,x in z.items()])+'\n\n'
        +table(['方向','FOCUS 相对','HOTA 差','95% 录像区间'],
            [[d,k,z['delta'],z['ci95']] for d,m in stats.items() for k,z in m.items()])+'\n\n'
        +table(['方向','原上限','原使用','每臂新增','整轨未问','仍未花','两臂真前向秒','两臂新视觉 token'],
            [[d,*[z[k] for k in ('original','original_spent','recovered','whole_track','still_unspent')],
              costs[d]['forward'],costs[d]['tokens']] for d,z in totals.items()])+'\n\n'
        +table(['方向','记录','观测','命中分歧','教师二值匹配/分歧方向真支持','真为正','教师判正',
                '实际 Brier 合计','分歧方向教师软支持合计','两臂同址'],
            [[d,k,*[z[a] for a in ('samples','changed','correct','true_positive','pred_pos','brier','teacher','same_location')]]
             for d,m in audit.items() for k,z in m.items()])+'\n\n'
        +table(['方向','方案','强答','可能改动','实际改动','可及行','可及错误','新增真候选','新增误候选','误删真候选','删除误选'],
            [[d,arm,*[m[k] for k in ('strong_audits','potential_audits','changed_audits','potential_rows',
                                     'potentially_correctable_rows','add_true','add_false','remove_true','remove_false')]]
             for d,v in footprint.items() for arm,m in v.items()])+'\n\n'
        +f'原 RETIME 问答完整保持。按真实语义路由匹配，新问答两臂实际视觉 token 逐项相等，'
        f'调度生成墙钟 {master["wall"]:.2f} 秒。时间含缓存问答重放及新增真实视觉请求，'
        '原图端到端性能须另测。本轮为验证集 DEV。比较中的真成员只在封存后核验。\n\n'
        f'[预登记]({NAME}_PROTOCOL.md)\n',encoding='utf-8')
    print(macro, coverage, gate, flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','evaluate'))
    parser.add_argument('--slot',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.slot,args.smoke)
    elif args.phase=='launch':
        launch(args.smoke)
    else:
        globals()[args.phase]()
