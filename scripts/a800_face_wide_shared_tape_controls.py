"""Compare ordinary causal 4,800-step KD and pooling on the identical wide tape."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_causal_pareto_kd as kd
from scripts import a800_face_kitti_identical_tape as tape
from scripts import a800_face_kitti_retained_fair as geo
from scripts import a800_face_packed_clock_full as clock
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table

NAME = 'face_wide_shared_tape_controls_20261204'
MODULE = 'scripts.a800_face_wide_shared_tape_controls'
OUT = Path('/dev/shm')/NAME
LIVE = OUT.with_name('face_wide_query_live_20261204_full')
PUBLIC = clock.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
gaze,official,archive = clock.gaze,clock.official,clock.archive
read,write,sha = clock.read,clock.write,clock.sha
ARMS = ('WIDE','KD','POOLED','WIDE_AT_KD','KD_AT_WIDE','WIDE_AT_POOLED','POOLED_AT_WIDE')
PROBES = {('C1','dancetrack0004'),('C6','dancetrack0004'),
          ('C3','v_00HRwkvvjtQ_c001'),('C4','v_00HRwkvvjtQ_c001')}


def fuse_tape(old, extras, episodes):
    by_slot = {int(r['slot']):r for r in extras}
    assert len(by_slot)==len(extras)
    result = []
    for i,parent in enumerate(old):
        result.append(parent)
        group = by_slot.get(i)
        if group is None:
            continue
        assert group['t']==parent['frame_id'] and group['track']==parent['track_id']
        assert group['frames']==parent['causal_frames']
        a = group['probabilities']
        assert a[0][:2]==[group['q'],parent['key']]
        for query,key,probability in a[1:]:
            assert query!=group['q'] and 0<=probability<=1
            info = episodes[query]
            result.append(dict(parent,query_id=info['expression_id'],query_text=info['query_text'],
                               key=key,probability=probability))
    unique = {(r['frame_id'],r['query_id'],r['track_id']) for r in result}
    assert len(unique)==len(result)
    return result


def fit(case,obs,texts,book,cutoff=None):
    import torch

    index = {r['query_id']:j for j,r in enumerate(texts)}
    frames = kd.batches_of(obs)
    at = defaultdict(list)
    saved = []
    cap = len(book)
    req = ('frame_id','query_id','query_text','track_id','view','target','video_id')
    for r in book:
        assert max(r['causal_frames'])<=r['frame_id']
        at[r['frame_id']].append((index[r['query_id']],r['track_id']))
        saved.append(dict(request={k:r[k] for k in req},answer={'yes_probability':r['probability']},
                          causal_frames=r['causal_frames']))
    diag = {}

    class MeasuredKD(kd.OnlineKD):
        def update(self,x,y,q):
            super().update(x,y,q)
            if self.steps==4800:
                self.net.eval()
                data = torch.cat(self.x)
                with torch.no_grad():
                    margin = torch.cat([self.net(s) for s in data.split(512)]).double().reshape(-1)
                    p = torch.tensor(self.y,device='cuda',dtype=torch.float64)
                    entropy = -(torch.special.xlogy(p,p)+torch.special.xlogy(1-p,1-p))
                    kl = torch.nn.functional.softplus(margin)-p*margin-entropy
                    weight = torch.as_tensor(1/np.bincount(self.q)[self.q],device='cuda')
                    diag['excess_kl'] = float((kl*weight).sum()/weight.sum())
                    diag['rows'] = len(p)

    def observed_capacity(groups,rows,nq,limit,tag):
        assert groups==frames and np.array_equal(obs,rows) and nq==len(texts) and limit==cap
        return sum(map(len,at.values()))

    with patch.object(kd,'make_schedule',lambda *args:tape.FixedTape(frames,at)), \
         patch.object(kd,'capacity',observed_capacity),patch.object(kd,'OnlineKD',MeasuredKD):
        soft,pooled,seen,state = kd.scores(case,'F25',cap,None,saved=saved,cutoff=cutoff,
                                          tape_uses_observed_view=True)
    assert len(seen)==sum(cutoff is None or r['frame_id']<=cutoff for r in book)
    if cutoff is None:
        assert state['steps']==4800 and diag['rows']==cap and np.isfinite(diag['excess_kl'])
    return (soft,pooled),state,diag


def wide_order(bits,raw,prob,obs):
    rank = np.empty(bits.shape,np.float32)
    for cols in gaze.by_frame(obs).values():
        track = np.broadcast_to(obs[cols,1],bits[:,cols].shape)
        order = np.lexsort((track,-raw[:,cols],-prob[:,cols],~bits[:,cols]),axis=-1)
        score = np.empty(order.shape,np.float32)
        np.put_along_axis(score,order,-np.arange(len(cols),dtype=np.float32),axis=1)
        rank[:,cols] = score
    return rank


def project(score,donor,lock,obs):
    prediction = np.empty_like(donor)
    for ix in gaze.by_frame(obs).values():
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        allowed = ~lock[:,ix]
        kept = donor[:,ix]
        prediction[:,ix] = choose(score[:,ix],kept,allowed,(kept&allowed).sum(1))
        np.testing.assert_array_equal(prediction[:,ix].sum(1),kept.sum(1))
    np.testing.assert_array_equal(prediction[lock],donor[lock])
    return prediction


def contract():
    tape.contract()
    clock.shared.contract()
    obs = np.array([(1,5),(1,4),(1,3),(2,5),(2,4)])
    base = np.array([[0,1,0,1,0]],bool)
    donor = np.array([[1,0,1,0,1]],bool)
    locks = np.array([[1,0,0,0,0]],bool)
    rank = wide_order(base,np.array([[2.,1.,3.,5.,0.]]),np.full(base.shape,.5),obs)
    expected = project(rank,base,locks,obs)
    np.testing.assert_array_equal(expected,base)
    np.testing.assert_array_equal(project(rank,donor,locks,obs),[[1,1,0,1,0]])
    print('PASS reciprocal counts, donor protected rows and exact self-projection',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    live_seal = LIVE/'before_GT.json'
    registered = kd.primary.OUT/'plan.json'
    pinned = read(live_seal)
    evidence_file = LIVE/'evidence_seal.json'
    evidence = read(evidence_file)
    assert len(pinned['units'])==148 and not pinned['GT_open_attempts']
    assert pinned['sources'][str(evidence_file)]==sha(evidence_file)
    assert evidence['passed'] and not evidence['GT_open_attempts']
    for root in (LIVE,LIVE.with_name('face_wide_query_live_20261204')):
        for file in (root/'workers').glob('*.json'):
            worker = read(file)
            f = worker['teacher']
            assert not worker['GT_open_attempts'] and not f['cache_hits'] and f['backend_unmodified']
            assert f['teacher_weight_sha256']==kd.EXPECTED_WEIGHT_SHA
    cases = {(r['case']['pair'],r['case']['evaluated_video']):r['case'] for r in read(registered)['units']}
    assert len(cases)==148
    units = {}
    for f,h in pinned['units'].items():
        path = Path(f)
        data = read(path)
        d,v = data['key'].split('/')
        assert sha(path)==h and not data['GT_open_attempts']
        plan = LIVE/'plans'/d/(v+'.json')
        e = LIVE/'evidence'/d/v/'sealed.json'
        assert evidence['units'][str(e)]==sha(e) and data['source']==sha(e) and read(e)['plan']==sha(plan)
        a = read(e)['cost']
        units[data['key']] = dict(case=cases[d,v],predictions=[f,h],plan=[str(plan),sha(plan)],
                                  evidence=[str(e),sha(e)],calls=data['calls'],tokens=data['tokens'],
                                  queries=data['queries'],additional=a['new_queries'],
                                  audit=(d in ('C2','C5') or (d,v) in PROBES))
    assert not guard and len(units)==148
    assert [sum(r[k] for r in units.values()) for k in ('calls','tokens','queries','additional')]==[14038,2422554,3506,132819]
    manifest = OUT/'registration.json'
    spec = dict(units=units,protocol=sha(PROTOCOL),predictions=sha(live_seal),
                evidence=sha(evidence_file),case_registry=sha(registered),GT_open_attempts=0)
    if manifest.exists():
        assert spec==read(manifest)
    else:
        write(manifest,spec)
    print('SHARED CONTROL TAPE REGISTERED',len(units),flush=True)


def record(root,unit,case,meta,obs,lock,raw,held,primary,scores,native,processing):
    tasks = {'BASE':unit['tasks']['BASE']}
    d,v = case['pair'],case['evaluated_video']
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=unit['pins']['BASE'])
    rank = wide_order(primary,raw,held,obs)
    np.testing.assert_array_equal(project(rank,primary,lock,obs),primary)
    masks = {'WIDE':primary}
    for arm,score,out in zip(('KD','POOLED'),scores,native,strict=True):
        ordering = operational_order(score,out,obs)
        np.testing.assert_array_equal(project(ordering,out,lock,obs),out)
        masks[arm] = out
        masks['WIDE_AT_'+arm] = project(rank,out,lock,obs)
        masks[arm+'_AT_WIDE'] = project(ordering,primary,lock,obs)
    for arm,mask in masks.items():
        if arm=='WIDE' and not processing:
            tasks[arm] = unit['tasks']['HOLD']
        else:
            tasks[arm] = official.compact.save_mask(root/arm,meta,mask.ravel(),card,arm,tasks['BASE'])
    return official.seal(root,dict(key=unit['key'],tasks=tasks,audit=dict(geometry=processing)))


def worker(key):
    import torch

    guard = gaze.generation_guard()
    kd.configure()
    manifest = OUT/'registration.json'
    parameters = read(manifest)['units'][key]
    d,v = key.split('/')
    marker = OUT/'worker'/d/v/'sealed.json'
    for ref,pin in (parameters[k] for k in ('predictions','plan','evidence')):
        assert sha(Path(ref))==pin
    if marker.exists():
        assert read(marker)['registration']==sha(manifest) and not guard
        return
    start = perf_counter()
    case = parameters['case']
    references = read(Path(parameters['predictions'][0]))
    plan = read(Path(parameters['plan'][0]))
    evidence = Path(parameters['evidence'][0])
    p = evidence.with_name('scores.json')
    assert read(evidence)['scores']==sha(p) and not read(evidence)['GT_open_attempts']
    src,h = plan['src']
    book,h0 = plan['book']
    assert sha(Path(src))==h and sha(Path(book))==h0
    origin = read(Path(src))
    *_,target,meta,obs,base,raw = archive.bank(origin['unit'])
    original = read(Path(book))
    suffix = read(p)
    events = fuse_tape(original,suffix,meta['episodes'])
    assert len(events)==parameters['calls']+parameters['additional']
    queries = Path(case['temporal_queries'])
    assert sha(queries)==case['temporal_queries_sha256']
    texts = read(queries)['queries']
    assert [q['query_id'] for q in texts]==[q['expression_id'] for q in meta['episodes']]
    before_fit = perf_counter()
    scores,state,diag = fit(case,obs,texts,events)
    elapsed = perf_counter()-before_fit
    peak = torch.cuda.max_memory_allocated()
    stop = plan['mid']
    half = obs[:,0]<=stop
    if parameters['audit']:
        prefix,audit,_ = fit(case,obs,texts,events,cutoff=stop)
        assert state['appearance_sha']==audit['appearance_sha']
        for one,other in zip(scores,prefix,strict=True):
            np.testing.assert_array_equal(one[:,half],other[:,half])
    held = np.empty(base.shape,dtype=np.float32)
    pred = clock.shared.replay(obs,raw,base,origin['paid'],suffix,ttl=archive.FPS[target],held_probabilities=held)
    published = official.fair.source_mask(references['tasks']['HOLD'],references['pins']['HOLD'],meta)
    np.testing.assert_array_equal(published,pred['HOLD'])
    lock = geo.fair.paid_mask(original,obs,{t['query_id']:i for i,t in enumerate(texts)})
    operands = [s>0 for s in scores]
    units = {'native':record(OUT/'native'/d/v,references,case,meta,obs,lock,raw,held,published,scores,operands,False)}
    if target=='KITTI-V2':
        ctx = geo.context
        side,kinds,moving,_ = ctx.spatial.witnesses(v,meta['videos'][v],obs)
        words = [t['query_text'] for t in texts]
        scope = [ctx.intent(t) for t in words]
        simple = ctx.spatial.half.scope(words)
        compound = ctx.spatial.clauses(words)
        def shared_geometry(mask):
            typed = ctx.type_decode(mask,lock,kinds,scope)['TYPE_GENERIC']
            return ctx.common(typed,lock,side,kinds,moving,simple,compound)
        fixed = list(map(shared_geometry,[published,*operands]))
        units['geometry'] = record(OUT/'geometry'/d/v,references,case,meta,obs,lock,raw,held,fixed[0],scores,fixed[1:],True)
    assert not guard
    write(marker,dict(key=key,units=units,registration=sha(manifest),source_tape=sha(p),
                     steps=state['steps'],features=9352,answers=len(events),fit=diag,
                     audit_prefix=parameters['audit'],peak_bytes=peak,seconds=perf_counter()-start,
                     fit_wall=elapsed,optimizer_seconds=state['cost']['fit_seconds'],
                     appearance=state['appearance_sha'],GT_open_attempts=0))
    print('MEASURED SHARED KD',key,len(events),round(elapsed,2),diag,flush=True)


def launch():
    guard = gaze.generation_guard()
    manifest = OUT/'registration.json'
    reg = read(manifest)
    units = reg['units']
    assert reg['protocol']==sha(PROTOCOL) and not reg['GT_open_attempts']
    from scripts.a800_face_causal_cold import snapshot

    def run_wave(keys):
        todo = [k for k in keys if not (OUT/'worker'/k/'sealed.json').exists()]
        if not todo:
            return
        usage = snapshot()
        safe = [g for g,s in sorted(usage.items(),key=lambda x:len(x[1]['jobs']))
                if 'A800' in s['name'] and int(s['memory.free'])>=24*1024]
        assert safe
        slots = [g for g in safe for _ in range(2 if not usage[g]['jobs'] and int(usage[g]['memory.free'])>=48*1024 else 1)]
        queue = [[] for _ in slots]
        loads = np.zeros(len(slots))
        for key in sorted(todo,key=lambda k:-units[k]['calls']):
            i = int(loads.argmin())
            queue[i].append(key)
            loads[i] += 600+units[key]['calls']
        write(OUT/('admission_'+str(len(keys))+'.json'),dict(usage=usage,slots=slots,queue=queue))
        def execute(pair):
            dev,batch = pair
            for key in batch:
                log = OUT/'logs'/(key.replace('/','_')+'.log')
                log.parent.mkdir(exist_ok=True,parents=True)
                with log.open('a') as f:
                    subprocess.run([sys.executable,'-u','-m',MODULE,'worker',key],check=True,stdout=f,stderr=subprocess.STDOUT,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=dev))
        active = [(g,q) for g,q in zip(slots,queue,strict=True) if q]
        print('SHARED KD ADMISSION',len(todo),len(active),len(set(g for g,_ in active)),flush=True)
        with ThreadPoolExecutor(len(active)) as pool:
            list(pool.map(execute,active))

    start = perf_counter()
    probes = [k for k,r in units.items() if r['audit']]
    run_wave(probes)
    for k in probes:
        seal = read(OUT/'worker'/k/'sealed.json')
        assert seal['audit_prefix'] and seal['steps']==4800 and not seal['GT_open_attempts']
    run_wave(list(units))
    per_scope = defaultdict(dict)
    per_worker = {}
    for key,request in units.items():
        f = OUT/'worker'/key/'sealed.json'
        record = read(f)
        assert record['steps']==4800 and record['features']==9352 and record['registration']==sha(manifest)
        assert not record['GT_open_attempts'] and record['answers']==request['calls']+request['additional']
        for scope,(p,h) in record['units'].items():
            assert sha(Path(p))==h
            per_scope[scope][p] = h
        per_worker[str(f)] = sha(f)
    assert not guard and len(per_scope['native'])==148 and len(per_scope['geometry'])==8
    for scope,units_ in per_scope.items():
        write(OUT/scope/'before_GT.json',dict(units=units_,sources={str(manifest):sha(manifest)},
                  totals={k:sum(r[k] for name,r in units.items() if scope=='native' or name[:2] in ('C2','C5'))
                          for k in ('calls','tokens','queries','additional')},
                  seconds=perf_counter()-start,GT_open_attempts=0))
    write(OUT/'workers.json',dict(units=per_worker,seconds=perf_counter()-start,GT_open_attempts=0))
    print('SHARED KD CONTROLS SEALED',len(per_worker),flush=True)


def evaluate():
    proof = sealed_workers()
    comparisons = [(x,y) for kind in ('KD','POOLED') for x,y in (
        ('WIDE',kind),('WIDE_AT_'+kind,kind),('WIDE',kind+'_AT_WIDE'))]
    scores = {scope:official.evaluate(OUT/scope,methods=ARMS,expected_units=n,comparisons=comparisons)
              for scope,n in (('native',148),('geometry',8))}
    report(scores,proof)


def sealed_workers():
    proof = read(OUT/'workers.json')
    assert len(proof['units'])==148 and not proof['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in proof['units'].items())
    return proof


def report(scores,proof):
    for scope,score in scores.items():
        path = OUT/scope/'official_receipts.json'
        receipt = read(path)
        assert sha(path)==score['receipt'] and not receipt['exact_recompute_error']
        assert sha(OUT/scope/'before_GT.json')==receipt['predictions']
        assert all(sha(Path(p))==h for p,h in receipt['files'].items())
    baseline = read(PUBLIC/'face_wide_query_live_20261204.json')['metrics']['native']
    main = scores['native']['metrics']['native']
    assert all(row['WIDE']['HOTA']==baseline[d]['HOLD']['HOTA'] for d,row in main.items())
    headings = ('HOTA','DetA','AssA','IDF1')
    macro = {a:{k:float(np.mean([row[a][k] for row in main.values()])) for k in headings}
             for a in ('WIDE','KD','POOLED')}
    summaries = {}
    lines = ['# 宽查询的完整同账本软蒸馏与池化',
             table(['六方向等权','HOTA','DetA','AssA','IDF1'],[[a,*x.values()] for a,x in macro.items()]),
             '宽查询原生在六个方向均领先。固定对照人数后，宽查询对软蒸馏只在 3/6 方向为正，'
             '对池化只在 1/6 方向为正。使用宽查询人数时两个对照均在 6/6 方向落后。'
             '这表明人数供方影响结论。KITTI 对称几何读出中 C5 的池化原生 HOTA 更高。'
             '双向排序验收未通过，正式版本保留。']
    for scope,z in scores.items():
        metrics = z['metrics']['native']
        rows = []
        contrasts = defaultdict(list)
        for d,x in metrics.items():
            for kind in ('KD','POOLED'):
                native,other,wide_count = (x[a]['HOTA']-x[b]['HOTA'] for a,b in (
                    ('WIDE',kind),('WIDE_AT_'+kind,kind),('WIDE',kind+'_AT_WIDE')))
                rows.append([d,kind,x['WIDE']['HOTA'],x[kind]['HOTA'],native,other,wide_count])
                contrasts[kind].append((native,other,wide_count))
        summaries[scope] = {k:np.asarray(v).mean(axis=0).tolist() for k,v in contrasts.items()}
        lines += ['## 原生读出' if scope=='native' else '## KITTI 对称几何读出',
                  table(['方向','对照','宽查询','对照 HOTA','原生差','对照人数排序差','宽查询人数排序差'],rows),
                  table(['对照','等权原生差','等权对照人数排序差','等权宽查询人数排序差'],
                        [[k,*v] for k,v in summaries[scope].items()])]
    fitted = [read(Path(f)) for f in proof['units']]
    residency = max(f['peak_bytes'] for f in fitted)
    kl = [r['fit']['excess_kl'] for r in fitted]
    convergence = []
    for d in main:
        rows = [r for r in fitted if r['key'].startswith(d+'/')]
        values = [r['fit']['excess_kl'] for r in rows]
        convergence.append([d,len(rows),sum(r['answers'] for r in rows),float(np.median(values)),
                            sum(x<.005 for x in values),sum(r['audit_prefix'] for r in rows)])
    from scripts import a800_face_visual_budget_dominance as prior

    baseline_file = prior.OUT/'before_score.json'
    baseline = read(baseline_file)
    assert baseline['opponents']==sha(kd.OUT/'before_GT.json') and not baseline['GT_open_attempts']
    current_units = read(OUT/'registration.json')['units']
    comparison = defaultdict(Counter)
    for old in baseline['units']:
        d,v = old['direction'],old['video']
        current = current_units[f'{d}/{v}']
        face = old['views']['FACE']
        calls,tokens = face['options'][face['tag']]
        exactly = (calls,tokens)==(current['calls'],current['tokens'])
        comparison[d].update(videos=1,visual_calls=calls,tokens=tokens,exact_visual=int(exactly),
                             wide_answers=current['calls']+current['additional'],
                             exact_both=int(exactly and calls==current['calls']+current['additional']))
    lines += [f'148 个方向–视频、3,506 条表达。逐视频两对照共享同一因果训练与全量 9,352 维特征，'
              f'均执行 4,800 步且没有新教师答复。教师账本共 146,857 条实际答复，'
              f'目标 GT 打开 0 次。训练步终点 excess KL 中位 {float(np.median(kl)):.6f}，'
              f'低于历史 .005 值的单元数 {sum(x<.005 for x in kl)}。峰值 {residency/2**30:.3f} GiB。',
              table(['方向','单元数','答复数','终点 KL 中位','KL 低于 .005','逐位前缀复验'],convergence),
              '两个 KITTI 方向的 8 个单元均未达到历史 KL 水平。应将本表理解为固定 4,800 步的对照。',
              f'全部 GPU 调度到封存的墙钟 {proof["seconds"]:.2f} 秒。并发的各 worker 累计时间'
              '单独记录。全部预测先封存再官评，精确复算误差 0.0。相同账本的比较隔离读出差异，'
              '独立均匀选址及原图端到端费用按其自身实验验收。',
              '## 已有独立均匀档的费用覆盖',
              '旧均匀双视野档每次视觉前向对应一条答复。以下按已封存的最接近视觉费用档汇总，'
              '逐视频同时精确配平主视觉调用、视觉 token 与文字答复的单元数为 0。',
              table(['方向','旧均匀视觉前向','旧均匀视觉 token','宽查询文字答复','视觉费用恰等单元','总单元'],
                    [[d,r['visual_calls'],r['tokens'],r['wide_answers'],r['exact_visual'],r['videos']]
                     for d,r in comparison.items()]),
              f'[预登记]({PROTOCOL.name}) · [完整指标与收据]({NAME}.json)']
    write(PUBLIC/(NAME+'.json'),dict(results=scores,contrasts=summaries,macro=macro,records=fitted,
                                    run_sha=sha(OUT/'workers.json'),result_exact_recompute_error=0.,
                                    prior_uniform_budget=comparison,prior_uniform_budget_sha=sha(baseline_file),
                                    new_teacher_calls=0,GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('SHARED TAPE OFFICIAL',summaries,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','prepare','launch','worker','evaluate','report'))
    cli.add_argument('key',nargs='?')
    args = cli.parse_args()
    if args.stage=='worker':
        worker(args.key)
    elif args.stage=='report':
        report(read(PUBLIC/(NAME+'.json'))['results'],sealed_workers())
    else:
        globals()[args.stage]()
