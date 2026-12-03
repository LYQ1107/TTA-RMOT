"""Run the causal FACE F25 policy with whole or factored questions on Dance."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from scipy.special import softmax

from scripts import a800_face_causal_pareto as primary
from scripts import a800_face_dance_garment_parts as parts
from scripts import a800_face_dance_wardrobe_count as parent
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_garment_live_20261203'
OUT = parts.OUT.with_name(NAME)
ARMS = ('WHOLE','TEXT')
gaze, read, sha, write = primary.gaze, primary.read, primary.sha, primary.write


class LiveTeacher(gaze.MeteredTeacher):
    def __init__(self, path):
        super().__init__(path)
        from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher

        self.client = PeripheralFovealTeacher(parent.archive.ROOT, [], path, pf_mode='FACE_V6')
        assert self.client.backend.weight_sha == EXPECTED_WEIGHT_SHA
        tok = self.client.backend.processor.tokenizer
        labels = [tok.encode(c,add_special_tokens=False) for c in parts.CHOICES]
        assert all(len(z)==1 for z in labels)
        self.ids = [z[0] for z in labels]
        self.captured = []
        self.hook = self.client.backend.model.register_forward_hook(self.capture,with_kwargs=True)

    def capture(self,module,args,kwargs,output):
        if self.arm == 'TEXT':
            self.captured.extend(output.logits[:,-1,self.ids].detach().float().cpu().tolist())

    def begin(self,arm,episodes):
        self.arm = arm
        self.index = {e['expression_id']:i for i,e in enumerate(episodes)}
        self.start()

    def ask(self,spec,requests):
        started = perf_counter()
        self.client.set_videos([spec])
        t = requests[0]['frame_id']
        key = spec['target'],spec['video_id']
        assert spec['target']=='Dance' and 1<=len(requests)<=4
        assert all(r['frame_id']==t for r in requests)
        prepared = []
        for request in requests:
            identity,images,text,info = self.client.prepare(request)
            assert info['clip']['route']=='FOVEAL_CLEAN' and info['clip']['causal_frames']==[t]
            describe = parts.description(request['query_text']) if self.arm=='TEXT' else None
            permutation = None
            if describe is not None:
                track = request['track_id']
                q = self.index[request['query_id']]
                digest = sha256(f'{spec["video_id"]}:{t}:{q}:{track}:0'.encode()).digest()
                permutation = np.random.RandomState(int.from_bytes(digest[:4],'big')).permutation(4)
                obs = self.client.views.observations[key,t,track]
                x1,y1,x2,y2 = obs.bbox_xyxy
                frame = self.client.views.frame(key,t)[0]
                row = dict(box=(x1,y1,x2-x1,y2-y1),parts=describe,permutation=permutation,
                           text=request['query_text'])
                center = f'{(x1+x2)/2/frame.width:.3f} {(y1+y2)/2/frame.height:.3f}'
                whole,text = parts.prompts(row,frame.width,frame.height,self.client.prompts['official_single'],
                                           center=center)
                assert whole == info['input']['prompt']
                identity = sha256(f'{identity}\n{text}'.encode()).hexdigest()
            prepared.append((identity,images,text,info,permutation))
        keys,images,prompts,metadata,permutations = zip(*prepared,strict=True)
        self.captured.clear()
        raw = self.client.backend.forward(list(images),list(prompts))
        if self.arm=='TEXT':
            assert len(self.captured)==len(requests)
        answers = []
        for i,(key,item,info,sort) in enumerate(zip(keys,raw,metadata,permutations,strict=True)):
            assert item['frozen_weight_sha256']==self.client.backend.weight_sha and item['visual_tokens']==100
            if sort is not None:
                logits = np.array(self.captured[i])[np.argsort(sort)]
                item.update(yes_probability=float(softmax(logits)[3]),state_logits=logits.tolist())
            answers.append(dict(item,request_id=key,cache_hit=False,clip=info['clip']))
        stats = self.client.stats
        stats['new_calls']+=len(raw)
        stats['logical_calls']+=len(raw)
        stats['batches']+=1
        stats['forward_seconds']+=raw[0]['batch_forward_seconds']
        stats['equivalent_forward_seconds']+=raw[0]['batch_forward_seconds']
        self.usage.update(calls=len(raw),factored=sum(s is not None for s in permutations),
                          tokens=sum(a['visual_tokens'] for a in raw),
                          language=sum(a['language_tokens'] for a in raw),
                          forward=raw[0]['batch_forward_seconds'],teacher_wall=perf_counter()-started,batches=1)
        self.usage['peak'] = max(self.usage['peak'],raw[0]['allocated_peak_bytes'])
        self.batches.append(dict(frame=t,keys=keys,answers=answers,
                                 factored=[s is not None for s in permutations]))
        return answers


def harness():
    path = primary.OUT/'plan.json'
    data = read(path)
    assert not data['GT_open_attempts']
    cases = [u for u in data['units'] if u['case']['pair'] in parent.DIRECTIONS]
    prereq = parent.OUT/'before_GT.json'
    before = read(prereq)
    assert not before['GT_open_attempts'] and len(cases)==len(before['units'])==50
    watch = {(u['case']['pair'],u['case']['evaluated_video']) for u in cases}
    sealed = {(r['direction'],r['video']) for r in map(lambda p:read(Path(p)),before['units'])}
    assert watch == sealed
    return cases, sha(path)


def unit(u,t,arm,*,run_root=OUT,replay=primary.replay_case,teacher_arm=None):
    guard = gaze.generation_guard()
    c = u['case']
    d,v = c['pair'],c['evaluated_video']
    root = run_root/d/v/arm
    seal = root/'sealed.json'
    if seal.exists():
        old = read(seal)
        assert old['task']['method']==arm and not old['GT_open_attempts']
        for name,pin in old['files'].items():
            assert sha(root/name)==pin
        return str(seal),sha(seal)
    root.mkdir(exist_ok=True,parents=True)
    md = gaze.subset_metadata('Dance',v)
    obs = np.asarray(md['videos'][v]['observations'])
    assert sha(Path(c['temporal_queries']))==c['temporal_queries_sha256'] and len(md['episodes'])==17
    t.begin(arm if teacher_arm is None else teacher_arm,md['episodes'])
    start = perf_counter()
    mask,actions,cost,_ = replay(u,'F25',root,teacher=t)
    elapsed = perf_counter()-start
    assert len(actions)==cost['actual_calls']==t.usage['calls'] and t.usage['tokens']==len(actions)*100
    assert all(not a['cache_hit'] and a['causal_frames']==[a['frame_id']] for a in actions)
    assert max(len(b['keys']) for b in t.batches)<=4
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    shorter,*_ = replay(u,'F25',root,journal=actions,cutoff=cut)
    np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],shorter)
    dest = root/'predictions'
    gaze.seal_mask(dest,md,mask.ravel(),target='Dance',model=gaze.PAIRS[d][0],method=arm,GT_open_attempts=0)
    assert not guard
    write(root/'actions.json',actions)
    write(root/'batches.json',t.batches)
    paths = ['actions.json','batches.json','predictions/predictions_seal.json']
    if 'fixation_trace' in cost:
        write(root/'fixation.json',cost.pop('fixation_trace'))
        paths.append('fixation.json')
    write(seal,dict(task=dict(pair=d,video=v,method=arm,folder=str(dest)),calls=len(actions),
                    cost=dict(t.usage),stream_stats=cost,wall=elapsed,cut=cut,GT_open_attempts=0,
                    files={p:sha(root/p) for p in paths}))
    print(d,v,arm,len(actions),t.usage['factored'],round(elapsed,2),flush=True)
    return str(seal),sha(seal)


def worker(slot):
    guard = gaze.generation_guard()
    parts.configure_worker()
    cases,plan_sha = harness()
    p = OUT/'admission.json'
    assigned = read(p)
    assert assigned['source']==plan_sha and not assigned['GT_open_attempts']
    start = perf_counter()
    teacher = LiveTeacher(OUT/f'no_cache{slot}.sqlite')
    init = perf_counter()-start
    pins = {}
    for i in assigned['shards'][slot]:
        order = ARMS if i%2==0 else ARMS[::-1]
        for arm in order:
            path,digest = unit(cases[i],teacher,arm)
            pins[path] = digest
    teacher.hook.remove()
    proof = teacher.client.backend.seal_frozen()
    assert not guard and proof['frozen_parameters_unchanged'] and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(pins=pins,proof=proof,initialization_seconds=init,
                                       seconds=perf_counter()-start,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    parts.contract()
    cases,plan_sha = harness()
    devices,snapshot = parts.admit()
    assert devices
    path = OUT/'admission.json'
    if not path.exists():
        shards = [[] for _ in devices]
        load = np.zeros(len(devices),dtype=float)
        for i,u in sorted(enumerate(cases),key=lambda z:-z[1]['case']['logical_budget']):
            slot = load.argmin()
            shards[slot].append(i)
            load[slot] += 30+u['case']['logical_budget']
        write(path,dict(gpus=devices,shards=shards,snapshot=snapshot,source=plan_sha,GT_open_attempts=0))
    assigned = read(path)
    assert assigned['source']==plan_sha
    jobs = [(i,g) for i,g in enumerate(assigned['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(g in devices for _,g in jobs)
    begin = perf_counter()

    def run(pair):
        i,g = pair
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_garment_live','worker',str(i)],
                           stdout=log,stderr=subprocess.STDOUT,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    pins = {}
    workers = {}
    for i in range(len(assigned['gpus'])):
        workerfile = OUT/f'worker_{i}.json'
        result = read(workerfile)
        assert not result['GT_open_attempts']
        workers[str(workerfile)] = sha(workerfile)
        pins.update(result['pins'])
    assert not guard and len(pins)==100
    write(OUT/'before_GT.json',dict(sets=pins,workers=workers,admission=sha(path),
                                  GT_open_attempts=0,wall=perf_counter()-begin))
    print('SEALED',len(pins),'live prediction sets on',assigned['gpus'],flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    master = OUT/'before_GT.json'
    sealed = read(master)
    assert sealed['admission']==sha(OUT/'admission.json') and not sealed['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in (sealed['sets']|sealed['workers']).items())
    episodes = []
    for p in sealed['sets']:
        unit = read(Path(p))
        assert not unit['GT_open_attempts']
        for name,h in unit['files'].items():
            assert sha(Path(p).parent/name)==h
        gaze.verify_predictions(Path(unit['task']['folder']))
        episodes.append(unit)
    assert len(episodes)==100
    official = evaluate_many([u['task'] for u in episodes],max_workers=16,use_cache=False)
    official_pins = {}
    for u in episodes:
        dest = Path(u['task']['folder'])
        record = dest/'official_completion.json'
        seen = read(record)
        assert seen['status']=='PASS' and seen['prediction_seal_sha256']==sha(dest/'predictions_seal.json')
        assert seen['detailed_sha256']==sha(dest/'results/pedestrian_detailed.csv')
        official_pins[str(record)] = sha(record)
    write(OUT/'official_receipts.json',dict(source=sha(master),receipts=official_pins))

    scores, paired, costs, unequal, changes, gates = {},{},{},{},{},{}
    for d in parent.DIRECTIONS:
        seen = {(u['task']['method'],u['task']['video']):u for u in episodes if u['task']['pair']==d}
        videos = sorted({v for _,v in seen})
        assert len(videos)==25
        scores[d], costs[d], clusters, unequal[d], changes[d] = {},{},defaultdict(dict),{},{}
        for arm in ARMS:
            runs = [seen[arm,v] for v in videos]
            scores[d][arm],per_video,error = result([u['task'] for u in runs])
            assert error==0.
            for v,z in per_video.items():
                clusters[v][arm] = z
            keys = ('calls','tokens','language','forward','factored','batches')
            costs[d][arm] = {k:sum(u['cost'][k] for u in runs) for k in keys}
            costs[d][arm].update(wall=sum(u['wall'] for u in runs),
                                 peak_GiB=max(u['cost']['peak'] for u in runs)/1024**3)
        for v in videos:
            counts = {a:seen[a,v]['calls'] for a in ARMS}
            if counts['TEXT'] != counts['WHOLE']:
                unequal[d][v] = counts
            readouts = {a:read(Path(seen[a,v]['task']['folder']).parent/'actions.json') for a in ARMS}
            unique = {a:{(k['frame_id'],k['query_id'],k['track_id']) for k in z} for a,z in readouts.items()}
            changes[d][v] = len(unique['TEXT'] ^ unique['WHOLE'])
        paired[d] = parent.archive.intervals(clusters,'TEXT','WHOLE',False)
        gates[d] = dict(equivalent_paid_cost=not unequal[d],positive_ci=paired[d]['ci95'][0]>0.,
                        recall=scores[d]['TEXT']['DetRe']>=scores[d]['WHOLE']['DetRe']-1.)
    final = dict(scores=scores,comparisons=paired,costs=costs,unequal=unequal,action_changes=changes,
                 gates=gates,pass_gate=all(all(g.values()) for g in gates.values()),source=sha(master),
                 official_sha=sha(OUT/'official_receipts.json'),official=official,GT_open_attempts=0,
                 gpus=read(OUT/'admission.json')['gpus'],wall=sealed['wall'],max_recompute_error=0.)
    write(parts.PUBLIC/(NAME+'.json'),final)
    report(final)
    print('RESULT', {d:{a:z['HOTA'] for a,z in s.items()} for d,s in scores.items()},gates,flush=True)


def attribute_video(case):
    from scripts.a800_face_dance_scene_switch_report import label_presence

    (direction,video), folders = case
    md = gaze.subset_metadata('Dance',video)
    obs = np.asarray(md['videos'][video]['observations'])
    present,_,truth = label_presence(md,video)
    index = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    masks, gates, previously = {},{},{}
    for arm,p in folders.items():
        folder = Path(p)
        gaze.verify_predictions(folder)
        masks[arm] = gaze.mask_from_seal(folder,md)
        paid = [(r['frame_id'],index[r['query_id']],r['track_id'],r['view'],r['probability'])
                for r in read(folder.parent/'actions.json')]
        gates[arm],previously[arm] = parent.rejection_scope(obs,len(index),paid)
        assert not (masks[arm] & ~gates[arm]).any()
    changed = {}
    for a,b in [('TEXT','WHOLE'),('WHOLE','TEXT')]:
        lost = masks[b] & truth & ~masks[a]
        component = dict(before_yes=int((lost & ~previously[a]).sum()),
                         after_closed=int((lost & previously[a] & ~gates[a]).sum()),
                         open_mask=int((lost & gates[a]).sum()))
        component['total'] = int(lost.sum())
        left = present & masks[b].any(1) & ~masks[a].any(1)
        component['lost_full_query'] = int(left.sum())
        assert component['total'] == sum(component[k] for k in ('before_yes','after_closed','open_mask'))
        changed[a] = component
    empty = {a:int(m[~present].sum()) for a,m in masks.items()}
    return direction,video,dict(shift=changed,empty_rows=empty)


def attribute():
    mf = OUT/'before_GT.json'
    master = read(mf)
    completed = read(OUT/'official_receipts.json')
    assert completed['source'] == sha(mf) and len(completed['receipts'])==100
    assert all(sha(Path(z))==h for z,h in (master['sets']|completed['receipts']).items())
    cases = defaultdict(dict)
    for p in master['sets']:
        unit = read(Path(p))
        task = unit['task']
        path = Path(p).parent
        assert not unit['GT_open_attempts']
        assert sha(path/'actions.json') == unit['files']['actions.json']
        cases[task['pair'],task['video']][task['method']] = task['folder']
    assert len(cases)==50
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(attribute_video,cases.items()))
    checks = {}
    for d in parent.DIRECTIONS:
        rows = [r for k,_,r in results if d==k]
        shifts = {a:{k:sum(r['shift'][a][k] for r in rows) for k in rows[0]['shift'][a]} for a in ARMS}
        checks[d] = dict(shift=shifts,empty_rows={a:sum(r['empty_rows'][a] for r in rows) for a in ARMS})
    write(OUT/'offline_attribution.json',{d:{v:r for k,v,r in results if k==d} for d in parent.DIRECTIONS})
    jsonfile = parts.PUBLIC/(NAME+'.json')
    data = read(jsonfile)
    data.update(attribution=checks, attribution_sha=sha(OUT/'offline_attribution.json'))
    write(jsonfile,data)
    report(data)
    print('ATTRIBUTION',checks,flush=True)


def report(z):
    fields = ('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')
    cost = ('calls','tokens','language','forward','factored','batches','wall','peak_GiB')
    prior = read(parts.PUBLIC/(parent.NAME+'.json'))
    lines = [
        '# Dance 实时闭环配对',
        '两向各 25 个完整 DEV 视频及 425 个表达。WHOLE 和 TEXT 分别运行完整 F25，'
        + ('通过两向实时验收。' if z['pass_gate'] else '未同时满足两向实时验收。'),
        table(['方向','运行方式',*fields],
              [[d,a,*[r[k] for k in fields]] for d,s in z['scores'].items() for a,r in s.items()]),
        table(['方向','原正式 HOTA','TEXT 相对 WHOLE','95% 录像区间','费用不同视频',
               'DetRe 变化','成对不同地址总数'],
              [[d,prior['metrics'][d]['BASE']['HOTA'],z['comparisons'][d]['delta'],
                ci(z['comparisons'][d]['ci95']),len(z['unequal'][d]),s['TEXT']['DetRe']-s['WHOLE']['DetRe'],
                sum(z['action_changes'][d].values())] for d,s in z['scores'].items()]),
        table(['方向','运行方式',*cost],
              [[d,a,*[r[k] for k in cost]] for d,s in z['costs'].items() for a,r in s.items()]),
        f'GPU {z["gpus"]}，队列墙钟 {z["wall"]:.2f} 秒，含首次加载及 SHA 证明。'
        '各方向的 wall 是每视频在线运行时间之和，源域 PCD 与廉价视觉输入沿用封存特征。'
        '每个候选观测为一次真实前向样本，批最多 4，教师缓存命中、生成 GT 打开均为 0。',
        '100 套预测先封存，半片严格重放，官方复算误差 0。视频聚类成对 bootstrap 2,000 次，seed 0。',
        f'逐视频实际预算和完整日志位于 `{OUT}`。',
    ]
    if 'attribution' in z:
        lines.extend([
            '## 对真匹配变化的封存后归因',
            table(['方向','相对参照的丢失方','首次 Yes 前','曾开门后关闭','门开放时','总匹配损失',
                   '新增有目标无输出表达','空表达预测行'],
                  [[d,a,*[r['shift'][a][k] for k in ('before_yes','after_closed','open_mask',
                                                    'total','lost_full_query')],r['empty_rows'][a]]
                   for d,r in z['attribution'].items() for a in ('TEXT','WHOLE')]),
            '正向与反向各自与另一方案比较。匹配按固定候选 IoU 一对一，因此与实际 TrackEval 的 TP50 有差异。'
            '该统计在原有预测和官评封存之后运行，未更改阈值或晋级判据。',
        ])
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__ == '__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('launch','worker','evaluate','attribute'))
    cli.add_argument('slot',type=int,nargs='?')
    args = cli.parse_args()
    if args.stage=='worker':
        worker(args.slot)
    else:
        globals()[args.stage]()
