"""Extend verified archive-based refresh to both four-video KITTI F25 directions."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import os
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from flex_uda.active import observation_learning_inputs as pcd_inputs
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from scripts import a800_face_causal_pcd_refresh as run
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_prefix_pilot as stream
from scripts.a800_face_kitti_tracker_type import intent
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_raw_margin_replay import VideoMargins
from scripts.a800_face_route1_fair_report import independent_cost
from scripts.a800_face_student_refresh import schedule

NAME = 'face_pcd_refresh_kitti_full_20261202'
MOD = 'scripts.a800_face_pcd_refresh_kitti_full'
OUT = run.OUT.with_name(NAME)
PRIMARY = run.cold.primary
gaze,read,sha,write = run.gaze,run.read,run.sha,run.write


def location(u):
    c = u['case']
    d,v,t = c['pair'],c['evaluated_video'],c['target']
    return d,v,t,OUT/d/v


def publish_prediction(path, md, mask, pair, predicate):
    target = gaze.PAIRS[pair][1]
    gaze.seal_mask(path,md,mask.ravel(),target=target,model=gaze.PAIRS[pair][0],method=predicate,GT_open_attempts=0)
    gaze.verify_predictions(path)
    return dict(pair=pair,video=next(iter(md['videos'])),method=predicate,folder=str(path))


def prepare(u, independent_pins):
    guard = gaze.generation_guard()
    d,v,t,root = location(u)
    md = gaze.subset_metadata(t,v)
    pin = root/'inputs.json'
    if pin.exists():
        assert not read(pin)['GT_open_attempts']
        return str(pin),sha(pin)
    old = independent.OUT/'units'/d/v
    old_pin = old/'sealed.json'
    assert sha(old_pin)==independent_pins['units'][str(old)]
    baseline = read(old_pin)
    assert not baseline['GT_open_attempts'] and baseline['answers_sha']==sha(Path(baseline['book']))
    task = publish_prediction(root/'DENSE',md,gaze.mask_from_seal(Path(baseline['task']['folder']),md),d,'DENSE')
    cost = independent_cost(baseline,Path(baseline['book']))
    actual_dense = read(Path(baseline['task']['folder'])/'predictions_seal.json')['episodes']
    copied_dense = read(Path(task['folder'])/'predictions_seal.json')['episodes']
    assert [e['prediction_sha256'] for e in actual_dense]==[e['prediction_sha256'] for e in copied_dense]
    folder = gaze.INPUT/'student'/d/t/v
    reference = read(folder/'sealed.json')
    for name in ('features.npy','observations.npy','valid.npy'):
        assert sha(folder/name)==reference[name]
    obs = np.load(folder/'observations.npy')
    np.testing.assert_array_equal(obs,md['videos'][v]['observations'])
    times = schedule(obs)
    active = np.isin(obs[:,0],times)
    anchors = np.flatnonzero(active)[run.fill_indices(obs,obs[active])]
    mid = obs[:,0]<=(obs[0,0]+obs[-1,0])//2
    np.testing.assert_array_equal(anchors[mid],np.flatnonzero(active&mid)[run.fill_indices(obs[mid],obs[active&mid])])
    features = root/'student'/d/t/v
    features.mkdir(parents=True,exist_ok=True)
    ep = [e for e in gaze.metadata(t)['episodes'] if e['video_id']==v]
    assert [e['expression_id'] for e in ep]==[e['expression_id'] for e in md['episodes']]
    use_verified_local_features()
    source = pcd_inputs.HISTORY/'features'/t/gaze.PAIRS[d][0]/'videos'/v
    source_pin = read(source/'seal.json')
    for name in ('observations.npy','metadata.json','margin.npy'):
        assert sha(source/name)==source_pin['files_sha256'][name]
    np.testing.assert_array_equal(obs,np.load(source/'observations.npy'))
    assert [q['expression_id'] for q in read(source/'metadata.json')['queries']]==[e['expression_id'] for e in ep]
    native = np.load(source/'margin.npy',mmap_mode='r').reshape(len(ep),len(obs))
    released = gaze.margin_bank(t,gaze.PAIRS[d][0])
    original = np.stack([released[e['start']:e['stop']] for e in ep])
    discrepancy = dict(max_error=float(np.max(np.abs(native-original))),
                       changed=int(np.count_nonzero(native!=original)),
                       sign_flips=int(np.count_nonzero((native>0)!=(original>0))))
    staged = {'margin.npy':native[:,anchors].ravel(),'features.npy':np.load(folder/'features.npy')[anchors],
              'valid.npy':np.load(folder/'valid.npy')[anchors],'observations.npy':obs}
    for name,data in staged.items():
        np.save(features/name,data)
    assert not guard
    write(pin,dict(folder=str(features),files={k:sha(features/k) for k in staged},dense=task,
                   dense_source_sha256=sha(old_pin),archive_sha256=sha(folder/'sealed.json'),
                   live_margin_archive_sha256=sha(source/'seal.json'),released_margin_discrepancy=discrepancy,
                   dense_calls=baseline['calls'],dense_cost=cost,frame_count=len(np.unique(obs[:,0])),
                   refresh_frames=len(times),GT_open_attempts=0))
    return str(pin),sha(pin)


def operate(u, data, **kwargs):
    d,v,t,root = location(u)
    path = Path(data['folder'])
    assert not data['GT_open_attempts'] and all(sha(path/n)==h for n,h in data['files'].items())
    episodes = [e for e in gaze.metadata(t)['episodes'] if e['video_id']==v]
    overlay = VideoMargins(episodes,np.load(path/'margin.npy',mmap_mode='r'))

    def margin(target,model):
        assert (model,target)==gaze.PAIRS[d]
        return overlay

    with (patch.object(gaze,'INPUT',root),patch.object(gaze,'margin_bank',margin),
          patch.object(stream,'margin_bank',margin)):
        return PRIMARY.replay_case(u,'F25',root,**kwargs)


def one(u, inputs_sha, *, reference=False):
    guard = gaze.generation_guard()
    d,v,t,root = location(u)
    s = root/'sealed.json'
    if s.exists():
        assert read(s)['inputs_sha256']==inputs_sha and not read(s)['GT_open_attempts']
        gaze.verify_predictions(Path(read(s)['task']['folder']))
        return
    start = perf_counter()
    i = root/'inputs.json'
    assert sha(i)==inputs_sha
    data = read(i)
    md = gaze.subset_metadata(t,v)
    obs = np.array(md['videos'][v]['observations'])
    if reference:
        assert (d,v)==('C2','0005')
        base = run.OUT/'REFRESH/units/C2/F25'
        orig = read(base/'sealed.json')
        reg = read(run.OUT/'before_GT.json')
        assert not reg['GT_open_attempts'] and reg['units'][str(base)]==sha(base/'sealed.json')
        assert not orig['teacher']['cache_hits'] and orig['answers_sha']==sha(base/'answers.json')
        book = read(base/'answers.json')
        for left,right in ((Path(data['folder'])/'margin.npy',base/'held_margin.npy'),
                           (Path(data['folder'])/'features.npy',base/'appearance/features.npy')):
            np.testing.assert_array_equal(np.load(left),np.load(right))
        mask,paid,stats,_ = operate(u,data,journal=book)
        assert not paid
        np.testing.assert_array_equal(mask,gaze.mask_from_seal(Path(orig['task']['folder']),md))
        cost,model = orig['cost'],orig['teacher']
    else:
        cache = root/'untouched_answers.sqlite'
        if cache.exists():
            cache.rename(root/f'incomplete_answers_{cache.stat().st_mtime_ns}.sqlite')
        teacher = gaze.MeteredTeacher(cache)
        teacher.start()
        with patch.object(run.raw.visual,'PeripheralFovealTeacher',run.raw.IncrementalTeacher):
            mask,book,stats,_ = operate(u,data,teacher=teacher)
        model = teacher.client.close()
        assert model['backend_unmodified'] and model['teacher_weight_sha256']==run.raw.visual.EXPECTED_WEIGHT_SHA
        cost = dict(teacher.usage,max_batch=max(len(row['keys']) for row in teacher.batches))
        write(root/'batches.json',teacher.batches)
    assert stats['actual_calls']==len(book)==cost['calls']==data['dense_calls']
    assert cost['max_batch']<=4 and not model['cache_hits']
    assert all(not row['cache_hit'] and max(row['causal_frames'])<=row['frame_id'] for row in book)
    mid = int((obs[0,0]+obs[-1,0])//2)
    short,_,_,_ = operate(u,data,journal=book,cutoff=mid)
    np.testing.assert_array_equal(short,mask[:,obs[:,0]<=mid])
    assert not guard
    task = publish_prediction(root/'REFRESH',md,mask,d,'REFRESH')
    write(root/'answers.json',book)
    write(s,dict(task=task,cost=cost,teacher=model,observed=stats,inputs_sha256=inputs_sha,
                 actual_calls=len(book),fresh_calls=0 if reference else len(book),
                 answers_sha256=sha(root/'answers.json'),wall_seconds=perf_counter()-start,
                 reference=reference,GT_open_attempts=0))
    print('sealed',d,v,len(book),cost['tokens'],flush=True)


def plan():
    guard = gaze.generation_guard()
    assert read(run.PUBLIC/'face_pcd_refresh_archive_parity_20261202.json')['passed']
    p = independent.OUT/'before_GT.json'
    baseline = read(p)
    assert not baseline['GT_open_attempts']
    cases = [u for u in read(PRIMARY.OUT/'plan.json')['units'] if u['case']['target']=='KITTI-V2']
    blocks = dict(prepare(u,baseline) for u in cases)
    assert len(blocks)==len(cases)==8 and not guard
    write(OUT/'plan.json',dict(cases=cases,blocks=blocks,baseline=sha(p),GT_open_attempts=0))
    u = next(u for u in cases if location(u)[:2]==('C2','0005'))
    one(u,blocks[str(location(u)[3]/'inputs.json')],reference=True)


def worker(i):
    independent.configure()
    adm = read(OUT/'admission.json')
    p = OUT/'plan.json'
    assert adm['plan']==sha(p)
    data = read(p)
    for j in adm['shards'][i]:
        u = data['cases'][j]
        one(u,data['blocks'][str(location(u)[3]/'inputs.json')])


def launch():
    guard = gaze.generation_guard()
    p = OUT/'plan.json'
    data = read(p)
    todo = [(i,read(location(u)[3]/'inputs.json')['dense_calls']) for i,u in enumerate(data['cases'])
            if not (location(u)[3]/'sealed.json').exists()]
    if todo:
        snapshot = run.cold.snapshot()
        cards = [g for g in ('0','2','4','6','7') if run.cold.admitted(snapshot[g]) and not snapshot[g]['jobs']]
        assert cards
        shards,loads = [[] for _ in cards],[0 for _ in cards]
        for i,n in sorted(todo,key=lambda x:-x[1]):
            j = int(np.argmin(loads))
            shards[j].append(i)
            loads[j]+=n
        write(OUT/'admission.json',dict(cards=cards,shards=shards,snapshot=snapshot,plan=sha(p)))

        def execute(it):
            i,g = it
            if shards[i]:
                with (OUT/f'worker_gpu{g}.log').open('a') as log:
                    subprocess.run([sys.executable,'-u','-m',MOD,'worker',str(i)],check=True,
                                   env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(execute,enumerate(cards)))
    tasks, seals = [],{}
    for u in data['cases']:
        root = location(u)[3]
        i,s = (root/f for f in ('inputs.json','sealed.json'))
        cur = read(s)
        assert not cur['GT_open_attempts'] and cur['answers_sha256']==sha(root/'answers.json')
        assert cur['inputs_sha256']==sha(i)==data['blocks'][str(i)]
        for task in (read(i)['dense'],cur['task']):
            folder = Path(task['folder'])
            gaze.verify_predictions(folder)
            seals[str(folder)] = sha(folder/'predictions_seal.json')
            tasks.append(task)
    assert len(tasks)==16 and not guard
    write(OUT/'before_GT.json',dict(plan=sha(p),tasks=tasks,predictions=seals,GT_open_attempts=0))


def categories(tasks):
    rows = defaultdict(lambda:np.zeros((2,19)))
    for t in tasks:
        md = gaze.subset_metadata('KITTI-V2',t['video'])
        vocab = {f'{t["video"]}+{e["expression_id"]}':intent(e['query_text'])[0] for e in md['episodes']}
        with (Path(t['folder'])/'results/pedestrian_detailed.csv').open() as report:
            for r in csv.DictReader(report):
                if r['seq'] not in vocab:
                    continue
                label = {0:'其它',1:'车辆',2:'行人'}[vocab[r['seq']]]
                tp,fp,fn,assoc = (np.array([float(r[f'{key}___{i}']) for i in range(5,100,5)])
                                  for key in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA'))
                rows[label][0]+=tp*assoc
                rows[label][1]+=tp+fp+fn
    return {k:100*float(np.sqrt(v[0]/np.maximum(v[1],1)).mean()) for k,v in rows.items()}


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    reg = read(p)
    assert not reg['GT_open_attempts'] and reg['plan']==sha(OUT/'plan.json')
    for f,h in reg['predictions'].items():
        assert h==sha(Path(f)/'predictions_seal.json')
    official = evaluate_many(reg['tasks'],max_workers=16,use_cache=False)
    assert official['evaluated_tasks']==16 and not official['cache_hits']
    fields = ('HOTA','DetA','AssA','IDF1')
    per,rows,cut,cost,metrics,discrepancies = [],[],[],[],{},[]
    for d in ('C2','C5'):
        for mode in ('DENSE','REFRESH'):
            group = [t for t in reg['tasks'] if t['pair']==d and t['method']==mode]
            assert len(group)==4
            m,_,error = run.cold.result(group)
            assert error==0
            metrics.setdefault(d,{})[mode]=m
            rows.append([d,mode,*(m[x] for x in fields)])
            detail = categories(group)
            cut.append([d,mode,*(detail.get(k,'—') for k in ('车辆','行人','其它'))])
            for t in group:
                root = OUT/d/t['video']
                q = read(root/('inputs.json' if mode=='DENSE' else 'sealed.json'))
                data = q['dense_cost'] if mode=='DENSE' else q['cost']
                if mode=='DENSE':
                    delta = q['released_margin_discrepancy']
                    discrepancies.append([d,t['video'],delta['changed'],f'{delta["max_error"]:.7g}',delta['sign_flips']])
                a,_,_ = run.cold.result([t])
                per.append([d,t['video'],mode,*(a[x] for x in fields)])
                cost.append([d,t['video'],mode,data['calls'],data['tokens'],q.get('fresh_calls',0),
                             data['forward'],q.get('wall_seconds','—')])
    deltas = {d:m['REFRESH']['HOTA']-m['DENSE']['HOTA'] for d,m in metrics.items()}
    token_delta = {d:sum(r[4] for r in cost if r[0]==d and r[2]=='REFRESH')-
                   sum(r[4] for r in cost if r[0]==d and r[2]=='DENSE') for d in ('C2','C5')}
    passed = all(deltas[d]>0 and token_delta[d]<=0 for d in deltas)
    f = run.PUBLIC/NAME
    write(f.with_suffix('.json'),dict(official=official,before_GT=sha(p),metrics=metrics,cost=cost,
              deltas=deltas,token_delta=token_delta,passed=passed,per_video=per,categories=cut,
              source_archive_discrepancies=discrepancies))
    f.with_suffix('.md').write_text('\n\n'.join((
        '# 两个 KITTI 方向的完整 F25 原生比较',
        '覆盖官方四个 DEV 视频的两个源。DENSE 为独立已封存 F25，REFRESH 使用相同冻结模型及调用量。'
        '逐帧因果前缀复现后封存，16 套无缓存 TrackEval，聚合复算误差 0.0。',
        table(['方向','方式',*fields],rows),
        table(['方向','视频','方式',*fields],per),
        table(['方向','方式','车辆 HOTA','行人 HOTA','其它 HOTA'],cut),
        table(['方向','视频','方式','预算实际调用','视觉 token','本轮新调用','教师前向秒','缓存起点墙钟秒'],cost),
        '稀疏臂读取与真实解码逐值一致的 PCD 现场导出档。历史密集对照仍用封存的正式源分，以下列出两份底分的数值差。',
        table(['方向','视频','源分不同','最大绝对差','变号'],discrepancies),
        f'原生 HOTA 差 {deltas}，总视觉 token 差 {token_delta}，精度扩展门槛 {passed}。'
        '原图冷启动计时另列。本表给出点估计，固定人数贡献独立于此。',
        f'[预注册]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(deltas,token_delta,passed,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('plan','worker','launch','report'))
    cli.add_argument('shard',nargs='?',type=int)
    a = cli.parse_args()
    worker(a.shard) if a.phase=='worker' else globals()[a.phase]()
