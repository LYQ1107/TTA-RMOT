"""Apply AGE10 to the formal causal tapes and measure fresh raw-image runs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import os

import numpy as np

from scripts import a800_face_raw_reuse as raw
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_causal_association_gain as official
from scripts.a800_face_measurement_tables import table

NAME = 'face_age10_pareto_20261204'
MODULE = 'a800_face_age10_pareto'
OUT = Path('/dev/shm') / NAME
COLD = OUT/'cold'
PROTOCOL = OUT/'PROTOCOL.md'
cold, gaze, read, write, sha = raw.cold,raw.gaze,raw.read,raw.write,raw.sha
primary = cold.primary
TAGS = primary.TAGS
CASES = cold.WATCH
COLD_ARMS = ('F15','F25','EARLY','AUXF15','FULL_SINGLE','FULL_FACE')
ADAPT = COLD_ARMS[:4]
AUX_COUNT = {'C1':2,'C2':64,'C3':1}
FPS = {'KITTI-V2':10,'Dance':20,'SportsMOT':25}
HIST = 33.81981876959


def pinned(path):
    return str(path),sha(path)


def verified(pair):
    path,h = pair
    path = Path(path)
    assert sha(path)==h
    return read(path)


def answers_book(rows, ids, *, independent=True):
    book = defaultdict(lambda:defaultdict(list))
    for row in rows:
        frame = int(row['frame_id'])
        assert max(row['causal_frames'])<=frame
        if independent:
            assert not row.get('cache_hit',False)
        book[frame][ids[row['query_id']],int(row['track_id'])].append(float(row['probability']))
    return book


def hold(obs,base,book,fps):
    horizon = 10*fps
    out = base.copy()
    latest = {}
    prior = None
    for t,cols in gaze.by_frame(obs).items():
        where = {int(obs[j,1]):int(j) for j in cols}
        if prior != t-1:
            latest.clear()
        prior = t
        latest = {c:f for c,f in latest.items() if c[1] in where and t-f<horizon}
        for cell,answers in book.get(t,{}).items():
            if float(np.mean(answers))>=.90:
                latest[cell] = t
            else:
                latest.pop(cell,None)
        for q,k in latest:
            out[q,where[k]] = True
    return out


def contract():
    x = np.asarray([[t,k] for t in (1,2,3,5,6) for k in range(1,3)])
    base = np.zeros((2,len(x)),bool)
    base[1,1] = True
    book = {1:{(0,2):[.95]},3:{(0,2):[.89]},5:{(0,1):[.94]}}
    y = hold(x,base,book,10)
    np.testing.assert_array_equal(y[0],np.array([0,1,0,1,0,0,1,0,1,0],bool))
    np.testing.assert_array_equal(y[1],base[1])
    take = x[:,0]<=3
    np.testing.assert_array_equal(hold(x[take],base[:,take],book,10),y[:,take])
    steps = np.asarray([[t,2] for t in range(22)])
    z = hold(steps,np.zeros((1,len(steps)),bool),{0:{(0,2):[.91]}},2)
    assert z.sum()==20 and not z[0,20:].any()
    print('PASS ROOT10 expiry, conflict handling, containment and causal prefix',flush=True)


def label_ids(meta):
    return {z['expression_id']:i for i,z in enumerate(meta['episodes'])}


def mask_from(task,meta):
    path = Path(task['folder'])
    return gaze.mask_from_seal(path,meta)


def patch_inputs():
    return patch.object(raw.joined,'OUT',COLD)


def arm_labels():
    return (patch.object(primary,'TAGS',(*TAGS,'AUXF15','CAPF15')),
            patch.dict(primary.RATIOS,{a:primary.RATIOS['F15'] for a in ('AUXF15','CAPF15')}))


def prepare_aux(d,backend,dest,*,n):
    """Run live frozen Qwen at the prescribed, previously sealed image addresses."""
    import a800_face_query_fanout as fan

    p = fan.OUT/'plan.json'
    v = dict(CASES)[d]
    key = f'{d}/{v}'
    manifest = read(p)
    old = verified(manifest['units'][key])
    measured = verified(old['evidence'])
    original_rows = verified(measured['rows'])
    assert old['key']==key and not old['GT_open_attempts'] and n<=len(original_rows)
    rows = original_rows[:n]
    aux = dest/'auxiliary'
    r = aux/'inputs'/'rows.json'
    write(r,rows)
    e = aux/'inputs'/'scoped_evidence.json'
    write(e,dict(measured,rows=pinned(r)))
    jobs = []
    for step in old['jobs'][:n]:
        jobs.append(dict(step,arms={'RANDOM':step['arms']['RANDOM']},exhaustive=[]))
    f = aux/'inputs'/'scoped_plan.json'
    write(f,dict(old,evidence=pinned(e),frames=n,jobs=jobs))
    guard = gaze.generation_guard()
    start = perf_counter()
    with patch.object(fan,'OUT',aux),patch.object(fan.panel.packed,'FP32_HEAD',True):
        measured_pin = fan.run_unit(pinned(f),backend,guard,False)
    record = verified(measured_pin)
    scores = verified(record['rows'])
    assert len(rows)==len(scores)==n and not record['GT_open_attempts'] and not guard
    assert record['cost']['BANK']['visual']==96*n and record['cost']['BANK']['forwards']==n
    result = defaultdict(lambda:defaultdict(list))
    for row,events in zip(rows,scores,strict=True):
        assert row['slot']==events['slot']
        for j,q,p in events['prob']:
            result[row['frame']][int(q),int(row['tracks'][j])].append(float(p))
    return result,dict(record['cost']['BANK'],receipt=measured_pin,wall_seconds=perf_counter()-start,
                        peak=record['peak'],frames=[x['frame'] for x in rows])


def readout(d,name,extra):
    def decode(meta,v,mode,dest,predicted,answers):
        assert mode==name and dict(CASES)[d]==v
        start = perf_counter()
        target = gaze.PAIRS[d][1]
        book = answers_book(answers,label_ids(meta))
        aux_cost = None
        if extra:
            fresh,aux_cost = extra[0]
            for t,cells in fresh.items():
                for c,p in cells.items():
                    book[t][c].extend(p)
        obs = np.asarray(meta['videos'][v]['observations'])
        taken = hold(obs,predicted,book,FPS[target])
        seconds = perf_counter()-start
        cut = int((obs[0,0]+obs[-1,0])//2)
        keep = obs[:,0]<=cut
        np.testing.assert_array_equal(taken[:,keep],hold(obs[keep],predicted[:,keep],
                                                        {t:r for t,r in book.items() if t<=cut},FPS[target]))
        source = dest/'native'
        base = gaze.seal_mask(source,meta,predicted.ravel(),target=target,model=gaze.PAIRS[d][0],
                              method=name+'_NATIVE',GT_open_attempts=0)
        task = dict(pair=d,video=v,folder=str(source),method=name+'_NATIVE')
        return taken,dict(hold_seconds=seconds,rows_added=int((taken & ~predicted).sum()),
                          prefix=True,native=task,native_sha=sha(source/'predictions_seal.json'),aux=aux_cost)
    return decode


def run_cold_arm(direction,mode,preload):
    with patch_inputs():
        if mode not in (*ADAPT,'CAPF15'):
            raw.arm(direction,mode,preload)
            return
        extra = []
        if mode in ('AUXF15','CAPF15'):
            n = (AUX_COUNT[direction] if mode=='AUXF15'
                 else read(COLD/'caps.json')['rows'][direction]['cap'])
            original = primary.replay_case

            def replay(u,tag,dest,teacher=None,**kwargs):
                value = original(u,tag,dest,teacher=teacher,**kwargs)
                extra.append(prepare_aux(direction,teacher.client.backend,dest,n=n))
                return value

            one,two = arm_labels()
            with one,two,patch.object(primary,'replay_case',replay):
                raw.arm(direction,mode,preload,readout=readout(direction,mode,extra))
        else:
            raw.arm(direction,mode,preload,readout=readout(direction,mode,extra))


def cold_appearance(direction,mode):
    one,two = arm_labels()
    with patch_inputs(),one,two:
        raw.canonical.appearance(direction,mode)


def cold_launch():
    guard = gaze.generation_guard()
    COLD.mkdir(parents=True,exist_ok=True)
    map_file = COLD/'admission.json'
    snapshot = cold.snapshot()
    candidates = [x for x in sorted(snapshot.values(),key=lambda r:(len(r['jobs']),int(r['utilization.gpu']),
                 -int(r['memory.free']),int(r['index']))) if not x['jobs'] and cold.admitted(x)
                  and int(x['memory.free'])>=45*1024]
    if map_file.exists():
        card = read(map_file)
        assert card['protocol']==sha(PROTOCOL)
        cards = card['cards']
    else:
        assert len(candidates)>=len(CASES)
        cards = {d:x['index'] for (d,_),x in zip(CASES,candidates[:len(CASES)],strict=True)}
        write(map_file,dict(cards=cards,snapshot=snapshot,plan=sha(primary.OUT/'plan.json'),protocol=sha(PROTOCOL)))
    print('COLD A800',cards,flush=True)
    args = ('--reuse-language','--graph-decode','--graph-visual')
    repo = Path(raw.__file__).resolve().parents[1]
    path = os.pathsep.join((str(Path(__file__).parent),'/dev/shm/face_query_fanout_20261204/runtime',str(repo)))
    def worker(job):
        return raw.joined.run_video(job,modes=COLD_ARMS,module=MODULE,source_args=args,
                                    process_env={'PYTHONPATH':path},overlap_model_load=True)
    with patch_inputs(),ThreadPoolExecutor(len(cards)) as pool:
        completed = {k:h for result in pool.map(worker,enumerate(cards.items())) for k,h in result.items()}
    assert len(completed)==18 and not guard
    tasks = []
    for k,h in completed.items():
        x = verified((Path(k)/'sealed.json',h))
        assert not x['GT_open_attempts'] and not x['teacher']['cache_hits']
        tasks.append(x['task'])
        if 'readout' in x:
            assert not x['readout']['aux'] or Path(k).name=='AUXF15'
            tasks.append(x['readout']['native'])
    write(COLD/'before_GT.json',dict(units=completed,tasks=tasks,GT_open_attempts=0,plan=pinned(map_file)))
    print('ALL COLD ARMS SEALED',len(tasks),flush=True)


def make_order(meta,target,v,source,obs,mask,base):
    from scripts.a800_face_causal_pareto_counts import operational_order

    all_meta = gaze.metadata(target)
    m = gaze.margin_bank(target,source)
    ep = [x for x in all_meta['episodes'] if x['video_id']==v]
    assert [x['expression_id'] for x in ep]==[x['expression_id'] for x in meta['episodes']]
    values = np.stack([m[x['start']:x['stop']] for x in ep])
    return operational_order(operational_order(values,base,obs),mask,obs)


def project_controls(job,meta,folder,obs,root,base,card,native,tasks):
    from scripts.a800_face_causal_pareto_counts import project_framewise

    source = verified(job['control'])
    equal = source['calls']==job['calls']
    if not equal:
        return False
    d,v = job['key'].split('/')
    teacher,target = gaze.PAIRS[d]
    ours = make_order(meta,target,v,teacher,obs,root,base)
    np.testing.assert_array_equal(project_framewise(ours,root,obs),root)
    for record in source['tasks']:
        name = record['method'].removeprefix('F25_')
        mask = mask_from(record,meta)
        their = np.load(Path(record['folder'])/'causal_scores.npy',mmap_mode='r')
        np.testing.assert_array_equal(their>0,mask)
        tasks[name] = record
        for label,value,count in ((f'ROOT_AT_{name}',ours,mask),(f'{name}_AT_ROOT',their,root)):
            chosen = project_framewise(value,count,obs)
            for ix in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(chosen[:,ix].sum(1),count[:,ix].sum(1))
            tasks[label] = (native if np.array_equal(chosen,base) else
                            official.compact.save_mask(folder/label,meta,chosen.ravel(),card,label,native))
    return True


def one(job):
    guard = gaze.generation_guard()
    begin = perf_counter()
    d,v = job['key'].split('/')
    teacher,target = gaze.PAIRS[d]
    tag = job['tag']
    meta = gaze.subset_metadata(target,v)
    obs = np.asarray(meta['videos'][v]['observations'])
    src = verified(job['source'])
    rows = verified(job['answers'])
    assert len(rows)==src['calls']==job['calls'] and not src['GT_open_attempts']
    fold = OUT/'pareto'/tag/'masks'/d/v
    saved = fold/'sealed.json'
    if saved.exists():
        z = read(saved)
        assert z['job']==job and not z['GT_open_attempts'] and not guard
        for a,t in z['tasks'].items():
            assert sha(official.stamp_for(t))==z['pins'][a]
        return tag,pinned(saved)
    native = dict(src['task'])
    if 'method' not in native:
        native['method'] = tag
    base = mask_from(native,meta)
    book = answers_book(rows,label_ids(meta))
    updated = hold(obs,base,book,FPS[target])
    split = int((obs[0,0]+obs[-1,0])//2)
    keep = obs[:,0]<=split
    np.testing.assert_array_equal(updated[:,keep],hold(obs[keep],base[:,keep],
                                               {t:s for t,s in book.items() if t<=split},FPS[target]))
    assert (updated>=base).all()
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=sha(official.stamp_for(native)))
    tasks = {'BASE':native}
    tasks['ROOT10'] = native if np.array_equal(updated,base) else official.compact.save_mask(
        fold/'ROOT10', meta, updated.ravel(),card,'ROOT10',native)
    equal = project_controls(job,meta,fold,obs,updated,base,card,native,tasks) if tag=='F25' else None
    assert not guard
    return tag,official.seal(fold,dict(key=job['key'],tasks=tasks,job=job,audit=dict(
        updates=int((updated!=base).sum()),queries=len(meta['episodes']),pairs=len({(q,k) for f in book.values() for q,k in f}),
        paid=job['calls'],visual=job['tokens'],forward=job['forward'],kd_equal=equal,
        seconds=perf_counter()-begin)))


def ledger_jobs():
    from scripts import a800_face_route1_fair_report as fair

    full_path = primary.OUT/'before_GT.json'
    f25_path = independent.OUT/'before_GT.json'
    kd_path = cold.kd.OUT/'before_GT.json'
    full,f25,kd = (read(f) for f in (full_path,f25_path,kd_path))
    assert len(full['units'])==740 and len(f25['units'])==148 and len(kd['units'])==888
    assert not any(x['GT_open_attempts'] for x in (full,f25,kd))
    jobs = []
    for key,h in full['units'].items():
        d,v = Path(key).parts[-2:]
        tag = Path(key).parts[-3]
        if tag=='F25':
            root = independent.OUT/'units'/d/v
            ledger = root/'sealed.json'
            r = verified((ledger,f25['units'][str(root)]))
            book = Path(r['book'])
            assert sha(book)==r['answers_sha']
            cost = fair.independent_cost(r,book)
            ctrl = cold.kd.OUT/'units'/tag/d/v
            control = (str(ctrl/'sealed.json'),kd['units'][str(ctrl)])
        else:
            root = Path(key)
            ledger = root/'sealed.json'
            r = verified((ledger,h))
            book = root/'actions.json'
            assert sha(book)==r['book']
            cost = r['cost']
            control = None
        assert r['calls']==cost['calls']
        jobs.append(dict(key=f'{d}/{v}',tag=tag,source=pinned(ledger),answers=pinned(book),control=control,
                         calls=r['calls'],tokens=cost['tokens'],forward=cost['forward']))
    return jobs,(full_path,f25_path,kd_path)


def pareto_generate():
    begin = perf_counter()
    guard = gaze.generation_guard()
    contract()
    jobs,parents = ledger_jobs()
    with ProcessPoolExecutor(20) as pool:
        receipts = list(pool.map(one,jobs))
    group = defaultdict(list)
    for tag,pin in receipts:
        group[tag].append(pin)
    for tag,items in group.items():
        rows = [verified(i) for i in items]
        assert len(rows)==148 and sum(r['audit']['queries'] for r in rows)==3506 and not guard
        if tag=='F25':
            assert all(r['audit']['kd_equal'] for r in rows), 'F25 calls disagree with archived low-budget controls'
        summary = defaultdict(Counter)
        for r in rows:
            x = r['audit']
            summary[r['key'].split('/')[0]].update(calls=x['paid'],tokens=x['visual'],seconds=x['forward'],new_rows=x['updates'])
        f = OUT/'pareto'/tag/'before_GT.json'
        write(f,dict(units=dict(items),sources={str(s):sha(s) for s in parents},seconds=perf_counter()-begin,
                       totals=dict(videos=148,queries=3506,VLM_calls=0,original_costs=summary),GT_open_attempts=0))
    print('SEALED FIVE COMPLETE BUDGETS',len(receipts),perf_counter()-begin,flush=True)


def pareto_evaluate():
    from scripts import a800_face_formal_reader_crossed as formal
    from scripts.a800_face_causal_pareto_counts import OPPONENTS

    refs = read(formal.previous.OUT/'before_GT.json')
    order = [verified(x)['key'] for x in refs['units'].items()]
    for tag in TAGS:
        root = OUT/'pareto'/tag
        compare = [('ROOT10','BASE')]
        methods = ['ROOT10']
        if tag=='F25':
            for o in OPPONENTS:
                compare.extend([('ROOT10',o),(f'ROOT_AT_{o}',o),('ROOT10',f'{o}_AT_ROOT')])
                methods.extend([o,f'ROOT_AT_{o}',f'{o}_AT_ROOT'])
        dest = root/'official.json'
        if dest.exists():
            x = read(dest)
            assert x['source']==sha(root/'before_GT.json')
            continue
        r = official.evaluate(root,methods=tuple(methods),expected_units=148,comparisons=compare,unit_order=order)
        write(dest,r)
        print('OFFICIAL ROOT10',tag,{d:x['ROOT10']['HOTA']-x['BASE']['HOTA']
                                   for d,x in r['metrics']['native'].items()},flush=True)


def pareto_report():
    from scripts.a800_face_causal_pareto_counts import OPPONENTS

    ref_path = primary.PUBLIC/'face_causal_pareto_direct_20261202.json'
    ref = read(ref_path)
    assert ref['exact_official_aggregation_error']==0.
    table_rows = []
    directional = []
    cost = []
    sources = {}
    for tag in TAGS:
        root = OUT/'pareto'/tag
        p = root/'official.json'
        z = read(p)
        data = z['metrics']['native']
        assert len(data)==6
        rows = []
        for d,r in sorted(data.items()):
            old = ref['directions'][f'{tag}/{d}']
            assert old['primary']['HOTA']==r['BASE']['HOTA']
            val = r['ROOT10']['HOTA']
            full = old['controls']['FULL']
            same = old['controls'][tag]
            au = max(m['HOTA'] for m in same.values())
            single = full['SINGLE_SOFT_KD']['HOTA']
            face = full['FACE_SOFT_KD']['HOTA']
            rows.append([val,r['BASE']['HOTA'],val-au,val-single,val-face])
            directional.append([tag,d,f"{r['BASE']['HOTA']:.6f}",f'{val:.6f}',f"{val-r['BASE']['HOTA']:+.6f}",
                                f'{val-au:+.6f}',f'{val-single:+.6f}',f'{val-face:+.6f}'])
            c = z['scope']['original_costs'][d]
            cost.append([tag,d,c['calls'],c['tokens'],c['seconds'],c['new_rows']])
        numbers = np.asarray(rows)
        table_rows.append([tag,*[f'{x:.6f}' for x in numbers.mean(0)],int((numbers[:,0]>numbers[:,1]).sum())])
        sources[tag] = pinned(p)
    f = read(OUT/'pareto/F25/official.json')['metrics']['native']
    swaps = [[d,o, f"{r['ROOT_AT_'+o]['HOTA']-r[o]['HOTA']:+.6f}",
                f"{r['ROOT10']['HOTA']-r[o+'_AT_ROOT']['HOTA']:+.6f}"]
             for d,r in sorted(f.items()) for o in OPPONENTS]
    report = ['# ROOT10 在原有正式教师账本上的迁移','',
              '各档 148 方向–视频、3,506 条表达。F25 取独立实答。教师账本、本来付费的视觉 token 和名单为基底。'
              '新增教师调用为 0，先封存后 TrackEval。官方聚合误差 0.0。','',
              table(['档','ROOT10 六向均值','原六向均值','减同调用数最强','减满额单框 KD','减满额双视野 KD','优于原方向数'],
                    table_rows),'',
              table(['档','方向','原 HOTA','ROOT10 HOTA','变化','减同调用数最强','减满额单框','减满额双视野'],directional),'',
              table(['档','方向','已付问答','视觉 token','原实际教师前向秒','新追加行'],cost),'',
              table(['F25 方向','匹配对照','对方人数时 ROOT 排序差','ROOT 人数时 ROOT 排序差'],swaps),'',
              '固定人数时，ROOT10 的排序先保持真实输出集合，再保持原名单相对其新追加行的位置，最后以同帧冻结 margin 排序。'
              '对照使用各自的原分数。五档都以相同原支出的账本衡量解码改善。视觉费用由封存的逐视频收据核对。','',
              '[协议](face_age10_pareto_20261204_PROTOCOL.md) · [机器结果](face_age10_pareto_20261204.json)']
    (OUT/'PARETO.md').write_text('\n'.join(report)+'\n')
    value = dict(summary=table_rows,details=directional,cost=cost,swaps=swaps,reports=sources,control=pinned(ref_path))
    write(OUT/'pareto_summary.json',value)
    print('PARETO COMPLETE',table_rows,flush=True)



def cold_report():
    f = COLD/'paired_before_GT.json'
    seal = read(f)
    assert len(seal['units'])>=18 and len(seal['tasks'])>=30 and not seal['GT_open_attempts']
    caps = verified(seal['caps'])['rows']
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    eval_status = evaluate_many(seal['tasks'],max_workers=18,use_cache=False)
    assert eval_status['status'] in ('PASS_FAST_BATCH_OFFICIAL_EVALUATION','ALL_ALREADY_DONE')
    write(COLD/'official.json',dict(predictions=pinned(f),official=eval_status,cache_enabled=False))
    main = read(COLD/'admission.json')
    report, speed, language, material = [],[],[],{}
    for d,v in CASES:
        by = {}
        arms = (*COLD_ARMS,'CAPF15') if caps[d]['selected']=='CAPF15' else COLD_ARMS
        for a in arms:
            root = COLD/'units'/d/a
            p = root/'sealed.json'
            info = verified((p,seal['units'][str(root)]))
            timing = read(root/'wall.json')
            assert timing['unit']==sha(p) and sha(root/'source'/'sealed.json')==timing['fresh_source']
            assert sha(root/'appearance.json')==timing['fresh_appearance']
            assert timing['before']['index']==timing['after']['index']==main['cards'][d]
            assert not info['GT_open_attempts'] and not info['teacher']['cache_hits']
            assert not timing['preload']['visual_inputs'] and not timing['preload']['GT_open_attempts']
            answers = root/'answers.json'
            assert sha(answers)==info['answers_sha']
            cost = info['cost']
            assert cost['max_batch']<=4
            score,_,error = cold.result([info['task']])
            assert error==0.
            native = None
            wall = timing['wall_seconds']
            if a in (*ADAPT,'CAPF15'):
                x = info['readout']
                native_task = x['native']
                assert official.stamp_for(native_task).is_file() and sha(official.stamp_for(native_task))==x['native_sha']
                native,_,error = cold.result([native_task])
                assert error==0.
                fit = info['observed']['adapt_and_emit_sec']
                held = x['hold_seconds']
                aux = x['aux'] or {}
                assert x['prefix']
                ids = [(r['frame_id'],r['query_id'],r['track_id'],r['key'],r['probability']) for r in read(answers)]
                visual = cost['tokens']+aux.get('visual',0)
                leaf = info['calls']+aux.get('answers',0)
                forwards = cost['batches']+aux.get('forwards',0)
            else:
                x = info['optimizer']
                assert x['width']==9352 and x['steps']==4800
                fit,held,aux = cost['fit_seconds'],0.,{}
                ids = [x['request'] for x in read(answers)]
                visual,leaf,forwards = cost['visual_tokens'],info['calls'],cost['batches']
            by[a] = dict(receipt=info,timing=timing,score=score,native=native,fit=fit,hold=held,
                         visual=visual,leaves=leaf,forwards=forwards,teacher_addresses=ids)
            report.append([d,v,main['cards'][d],a,info['calls'],forwards,visual,f'{fit:.3f}',
                           f'{held:.3f}',f'{wall:.3f}',f"{score['HOTA']:.6f}",
                           f"{score['HOTA']-native['HOTA']:+.6f}" if native else '—'])
            if aux:
                language.append([d,len(aux['frames']),aux['forwards'],aux['visual'],aux['answers'],
                                 aux['language'],aux['seconds'],aux['wall_seconds']])
        assert by['FULL_SINGLE']['teacher_addresses']==by['FULL_FACE']['teacher_addresses']
        assert by['F15']['teacher_addresses']==by['AUXF15']['teacher_addresses']
        if 'CAPF15' in by:
            assert by['F15']['teacher_addresses']==by['CAPF15']['teacher_addresses']
        for a in (*ADAPT,*(['CAPF15'] if 'CAPF15' in by else [])):
            t = by[a]['timing']['wall_seconds']
            s,p = [by[n]['timing']['wall_seconds']/t for n in ('FULL_SINGLE','FULL_FACE')]
            speed.append([d,a,f'{s:.4f}',f'{p:.4f}',s>=2 and p>=2])
        material[d] = by
    ratios = [float(x) for row in speed if row[1] in ('F15','F25','EARLY') for x in row[2:4]]
    limits = [s[:2] for s in speed if not s[-1]]
    budget = [[d,by['AUXF15']['visual'],by['F25']['visual'],by['AUXF15']['forwards'],by['F25']['forwards'],
               by['AUXF15']['leaves'],by['F25']['leaves']] for d,by in material.items()]
    cap_table = []
    for d,by in material.items():
        a = caps[d]['selected']
        m,b = by[a],by['F25']
        cap_table.append([d,a,caps[d]['cap'],m['forwards'],b['forwards'],m['visual'],b['visual'],
                          m['timing']['wall_seconds'],b['timing']['wall_seconds'],
                          f"{m['score']['HOTA']-b['score']['HOTA']:+.6f}"])
    write(OUT/'cold_results.json',dict(data=material,numerical_seal=pinned(f),official=eval_status,
                                      speedup=speed,ratio_min=min(ratios),ratio_max=max(ratios),
                                      under_2x=limits,aux_budget=budget,cap_table=cap_table,exact_recompute_error=0.,GT_open_attempts=0))
    lines = ['# AGE10 在真实原图流程的同硬件冷启动','',
             '三个预先固定的 DEV 视频，每视频各臂在同一空闲 A800。计入源模型、外观、冻结教师加载和从原图到封存；'
             '同视频单框与双视野对照实际跑满 4,800 步和 9,352 维。教师权重 SHA 相同，沿用最多四个样本的原批上限，'
             '无答复缓存。AUXF15 的多问题面板每次一张，单独记录语言叶子。全部预测均在读取 GT 前封存，关闭官评 SQLite 缓存，'
             '官方复算误差 0.0。','',
             table(['方向','视频','GPU','臂','根问题','教师前向','视觉 token','适配/拟合秒','持有秒','端到端秒','HOTA','持有变化'],report),'',
             table(['方向','臂','相对满单框','相对满双视野','两者均≥2×'],speed),'',
             table(['方向','AUX 面板','前向','视觉 token','问题','语言 token','累计前向秒','含渲染秒'],language),'',
             table(['方向','AUXF15 视觉','F25 视觉','AUXF15 前向','F25 前向','AUXF15 问题','F25 问题'],budget),'',
             table(['方向','双上限臂','面板','臂前向','F25 前向','臂视觉','F25 视觉','臂墙钟','F25 墙钟','HOTA 差'],
                    cap_table),'',
             f"F15/F25/EARLY 含 ROOT10 的 18 组端到端倍率范围 {min(ratios):.4f}×–{max(ratios):.4f}×。"
             '图像前向、语言调用和批次按上表逐项比较。AUXF15 的变化相对于当天实际 F15 原生方法。','',
             '[预登记](face_age10_pareto_20261204_PROTOCOL.md) · [全部收据与指标](face_age10_pareto_20261204_cold.json)']
    (OUT/'COLD.md').write_text('\n'.join(lines)+'\n')
    print('COLD COMPLETE',speed,budget,flush=True)



TRADE_METHODS = ('F15_ROOT','F25','F25_ROOT','AUX_COMMON','AUX_RANDOM')


def timed_batches(actions):
    sizes = Counter(r['frame_id'] for r in actions)
    assert max(sizes.values())<=4
    return len(sizes)


def trade_one(item):
    import a800_face_query_fanout as fan

    key,fifteen,twentyfive,teacher = item
    guard = gaze.generation_guard()
    a,b,fresh = map(verified,(fifteen,twentyfive,teacher))
    ja,jb = a['job'],b['job']
    j = verified(fresh['plan'])
    assert key==a['key']==b['key']==j['key']
    d,v,target,meta,obs,_,_,_,rows = fan.task_inputs(j['evidence'])
    old,ext = verified(ja['answers']),verified(jb['answers'])
    af,bf = timed_batches(old),timed_batches(ext)
    assert af==verified(ja['source'])['cost']['batches']
    # The one-batch-per-frame property holds for all three sealed provenance paths.
    p = verified(jb['source'])
    if p['cost']:
        assert bf==p['cost']['batches']
    if p['kind']=='COLD_REUSE':
        old_record = read(Path(p['book']).parent/'sealed.json')
        assert bf==old_record['cost']['batches'] and not old_record['GT_open_attempts']
    cap = max(0,min(len(rows),bf-af,(jb['tokens']-ja['tokens'])//96))
    base = mask_from(a['tasks']['BASE'],meta)
    cost = Counter()
    folder = OUT/'trade'/'masks'/key
    tasks = {'BASE':a['tasks']['BASE'],'F15_ROOT':a['tasks']['ROOT10'],
             'F25':b['tasks']['BASE'],'F25_ROOT':b['tasks']['ROOT10']}
    count = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=a['pins']['BASE'])
    board = verified(fresh['rows'])
    for method in ('AUX_COMMON','AUX_RANDOM'):
        book = answers_book(old,label_ids(meta))
        for r,z,p in zip(rows[:cap],j['jobs'][:cap],board[:cap],strict=True):
            assert r['slot']==z['slot']==p['slot']
            keep = {(k,q) for k,q,_ in r['arms']['K4']['answers']}
            if method=='AUX_RANDOM':
                keep.update(tuple(x) for x in z['arms']['RANDOM'])
            fetched = {(k,q):y for k,q,y in p['prob']}
            assert keep<=fetched.keys()
            for k,q in sorted(keep):
                book[r['frame']][q,int(r['tracks'][k])].append(float(fetched[k,q]))
            cost[method] += len(keep)
        value = hold(obs,base,book,FPS[target])
        split = int((obs[0,0]+obs[-1,0])//2)
        seen = obs[:,0]<=split
        np.testing.assert_array_equal(value[:,seen],hold(obs[seen],base[:,seen],book,FPS[target]))
        tasks[method] = tasks['F15_ROOT'] if not cap else official.compact.save_mask(
            folder/method,meta,value.ravel(),count,method,tasks['BASE'])
    assert not guard
    tf,tok = af+cap,ja['tokens']+96*cap
    matched = tf<=bf and tok<=jb['tokens']
    return official.seal(folder,dict(key=key,tasks=tasks,source=[fifteen,twentyfive,teacher],audit=dict(
          cap=cap,F15_calls=len(old),F25_calls=len(ext),F15_forwards=af,F25_forwards=bf,TRADE_forwards=tf,
          F15_visual=ja['tokens'],F25_visual=jb['tokens'],TRADE_visual=tok,within_both=matched,leaves=cost)))


def trade_generate():
    import a800_face_query_fanout as fan

    start = perf_counter()
    guard = gaze.generation_guard()
    q = fan.OUT/'evidence.json'
    p = OUT/'pareto'
    sources = [p/'F15'/'before_GT.json',p/'F25'/'before_GT.json',q]
    a,b,bank = map(read,sources)
    index = lambda x:{verified(k)['key']:k for k in x['units'].items()}
    aa,bb = index(a),index(b)
    assert aa.keys()==bb.keys()==bank['units'].keys() and len(aa)==148
    assert not any(z['GT_open_attempts'] for z in (a,b,bank))
    with ProcessPoolExecutor(16) as p:
        results = dict(p.map(trade_one,((k,x,bb[k],bank['units'][k]) for k,x in aa.items())))
    assert not guard
    write(OUT/'trade'/'before_GT.json',dict(units=results,sources={str(s):sha(s) for s in sources},
              totals=dict(videos=148,queries=3506,teacher_new_calls=0),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED FULL VISUAL TRADE',len(results),perf_counter()-start,flush=True)


def trade_evaluate():
    from scripts import a800_face_formal_reader_crossed as formal

    root = OUT/'trade'
    p = root/'before_GT.json'
    ext = read(formal.previous.OUT/'before_GT.json')
    order = [verified(k)['key'] for k in ext['units'].items()]
    pairs = [(a,b) for a in ('AUX_COMMON','AUX_RANDOM') for b in ('F15_ROOT','F25','F25_ROOT')]
    z = official.evaluate(root,methods=TRADE_METHODS,expected_units=148,comparisons=pairs,unit_order=order)
    n = z['metrics']['native']
    arms = ('BASE',*TRADE_METHODS)
    avg = {a:float(np.mean([r[a]['HOTA'] for r in n.values()])) for a in arms}
    audits = defaultdict(Counter)
    exceptions = []
    seen = read(p)
    for address in seen['units'].items():
        x = verified(address)
        a = dict(x['audit'])
        leaf = a.pop('leaves')
        audits[x['key'].split('/')[0]].update(a)
        audits[x['key'].split('/')[0]].update(leaf)
        if not a['within_both']:
            exceptions.append(x['key'])
    write(OUT/'trade_results.json',dict(official=z,macro=avg,audits=audits,budget_exceptions=exceptions))
    r = ['# F15 与稀疏面板的视觉预算交换','',
         '完整 148 方向–视频、3,506 条表达。以独立的既往 F25 账本为逐视频外部费用上限。'
         '所有观察复用既有封存实答。生成无 GT，无新教师调用，复算误差 0.0。','',
         table(['方向',*arms],[[d,*[f"{m[a]['HOTA']:.6f}" for a in arms]] for d,m in sorted(n.items())]
               +[['六向均值',*[f'{avg[a]:.6f}' for a in arms]]]),'',
         table(['方向','面板','F25 视觉','扩充视觉','F25 前向','扩充前向','随机新增问题','原问问题','同时满足的视频'],
               [[d,x['cap'],x['F25_visual'],x['TRADE_visual'],x['F25_forwards'],x['TRADE_forwards'],x['AUX_RANDOM'],x['AUX_COMMON'],
                 x['within_both']] for d,x in sorted(audits.items())]),'',
         f'逐视频预算超限项 {exceptions}。AUX_RANDOM 相对 ROOT_F15 的六向差 {avg["AUX_RANDOM"]-avg["F15_ROOT"]:+.6f}，'
         f'相对独立 F25 差 {avg["AUX_RANDOM"]-avg["F25"]:+.6f}。不同读出问句数和实际原图费用需各自计入。','',
         '[协议](face_age10_pareto_20261204_TRADE_PROTOCOL.md) · [封存读数与置信区间](face_age10_pareto_20261204_trade.json)']
    (OUT/'TRADE.md').write_text('\n'.join(r)+'\n')
    print('VISUAL BUDGET TRADE',avg,'exceptions',exceptions,flush=True)



def current_unit(job):
    key,ref,source=job
    guard = gaze.generation_guard()
    d,v=key.split('/')
    target=gaze.PAIRS[d][1]
    baseline = verified(ref)
    tape = verified(source)
    assert baseline['key']==key and not baseline['GT_open_attempts'] and not tape['GT_open_attempts']
    p = Path(tape['book'])
    assert sha(p)==tape['answers_sha']
    a = baseline['tasks']['BASE']
    assert sha(official.stamp_for(a))==baseline['pins']['BASE']
    md = gaze.subset_metadata(target,v)
    obs = np.asarray(md['videos'][v]['observations'])
    base = mask_from(a,md)
    book = answers_book(read(p),label_ids(md))
    mask = hold(obs,base,book,FPS[target])
    stop = int((obs[0,0]+obs[-1,0])//2)
    keep = obs[:,0]<=stop
    np.testing.assert_array_equal(mask[:,keep],hold(obs[keep],base[:,keep],{t:r for t,r in book.items() if t<=stop},
                                                    FPS[target]))
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=baseline['pins']['BASE'])
    path = OUT/'current'/'masks'/d/v
    task = a if np.array_equal(mask,base) else official.compact.save_mask(path/'ROOT10',md,mask.ravel(),card,'ROOT10',a)
    assert not guard
    return official.seal(path,dict(key=key,tasks={'BASE':a,'ROOT10':task},audit=dict(
            observations=len(obs),queries=len(md['episodes']),rows=int((mask!=base).sum()),root=source)))


def current_generate():
    from scripts import a800_face_formal_reader_crossed as formal

    guard = gaze.generation_guard()
    start = perf_counter()
    p = formal.OUT/'before_GT.json'
    q = independent.OUT/'before_GT.json'
    reserve,ledgers = read(p),read(q)
    assert not reserve['GT_open_attempts'] and not ledgers['GT_open_attempts'] and len(reserve['units'])==148
    job = []
    for ref in reserve['units'].items():
        key = verified(ref)['key']
        root = independent.OUT/'units'/key
        job.append((key,ref,(str(root/'sealed.json'),ledgers['units'][str(root)])))
    assert len(job)==len(ledgers['units'])==148
    with ProcessPoolExecutor(16) as pool:
        units = dict(pool.map(current_unit,job))
    assert not guard
    write(OUT/'current'/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(q):sha(q)},
          totals=dict(videos=148,queries=3506,teacher_new_calls=0),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED CURRENT FORMAL F25 READER',len(units),flush=True)


def current_evaluate():
    from scripts import a800_face_formal_reader_crossed as formal
    root = OUT/'current'
    old = read(formal.previous.OUT/'before_GT.json')
    order = [verified(x)['key'] for x in old['units'].items()]
    z = official.evaluate(root,methods=('ROOT10',),expected_units=148,unit_order=order,comparisons=[('ROOT10','BASE')])
    scores = z['metrics']['native']
    a,b = (float(np.mean([r[x]['HOTA'] for r in scores.values()])) for x in ('BASE','ROOT10'))
    assert abs(a-45.16985835044164)<1e-9
    write(OUT/'current_results.json',dict(official=z,baseline=a,root10=b,difference=b-a))
    print('CURRENT FORMAL',a,b,b-a,flush=True)



def cold_extend():
    guard = gaze.generation_guard()
    p = COLD/'before_GT.json'
    parent = read(p)
    assert len(parent['units'])==18 and not parent['GT_open_attempts']
    admission = read(COLD/'admission.json')
    caps = {}
    for d,_ in CASES:
        original = {}
        for a in ('F15','F25','AUXF15'):
            path = COLD/'units'/d/a
            x = verified((path/'sealed.json',parent['units'][str(path)]))
            aux = x['readout']['aux'] or {}
            original[a] = dict(visual=x['cost']['tokens'],forward=x['cost']['batches'],
                               auxviz=aux.get('visual',0),auxn=aux.get('forwards',0))
        f15,f25,aux = (original[a] for a in ('F15','F25','AUXF15'))
        assert f15['visual']==aux['visual'] and f15['forward']==aux['forward']
        n = max(0,min(AUX_COUNT[d],(f25['visual']-f15['visual'])//96,f25['forward']-f15['forward']))
        if n==AUX_COUNT[d]:
            selection = 'AUXF15'
        elif n==0:
            selection = 'F15'
        else:
            selection = 'CAPF15'
        caps[d] = dict(cap=n,selected=selection,tape=original,source=pinned(p))
    q = COLD/'caps.json'
    write(q,dict(rows=caps,protocol=sha(OUT/'CAP_PROTOCOL.md'),GT_open_attempts=0))
    cards = admission['cards']
    queue = [(0,(d,cards[d])) for d,row in caps.items() if row['selected']=='CAPF15']
    paths = dict(parent['units'])
    tasks = list(parent['tasks'])
    if queue:
        repo = Path(raw.__file__).resolve().parents[1]
        path = os.pathsep.join((str(Path(__file__).parent),'/dev/shm/face_query_fanout_20261204/runtime',str(repo)))
        flags = ('--reuse-language','--graph-decode','--graph-visual')

        def worker(job):
            return raw.joined.run_video(job,modes=('CAPF15',),module=MODULE,source_args=flags,
                                        process_env={'PYTHONPATH':path},overlap_model_load=True)

        with patch_inputs(),ThreadPoolExecutor(len(queue)) as pool:
            results = {k:h for result in pool.map(worker,queue) for k,h in result.items()}
        for k,h in results.items():
            ready = verified((Path(k)/'sealed.json',h))
            d = ready['task']['pair']
            x = ready['readout']['aux']
            baseline = caps[d]['tape']['F25']
            assert x['forwards']==caps[d]['cap']
            assert x['visual']+ready['cost']['tokens']<=baseline['visual']
            assert x['forwards']+ready['cost']['batches']<=baseline['forward']
            assert not ready['teacher']['cache_hits'] and not ready['GT_open_attempts']
            paths[k] = h
            tasks.extend((ready['task'],ready['readout']['native']))
    assert not guard
    write(COLD/'paired_before_GT.json',dict(units=paths,tasks=tasks,caps=pinned(q),
                                            parent=pinned(p),GT_open_attempts=0))
    print('SEALED BUDGET-CAPPED COLD ARMS',len(paths),{d:(z['cap'],z['selected']) for d,z in caps.items()},flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage')
    parser.add_argument('direction',nargs='?')
    parser.add_argument('mode',nargs='?')
    parser.add_argument('--preload',action='store_true')
    a=parser.parse_args()
    if a.stage=='arm':
        run_cold_arm(a.direction,a.mode,a.preload)
    elif a.stage=='appearance':
        cold_appearance(a.direction,a.mode)
    else:
        globals()[a.stage]()
