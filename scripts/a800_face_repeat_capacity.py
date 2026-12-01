"""Measure causal repeat eligibility and archived recheck value across all six directions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_generic_reassign import EDGE
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME = 'face_repeat_capacity_20261202'
OUT = EDGE.parent / NAME
FILTERS = ('EXACT','CONTIG','STRONG','STABLE')
KEYS = ('rep','frames','reassign','reassign_frames','same_route','flip','squared','crops','spatial','kinematic')
ROUTES = ('FOVEAL_CLEAN','DORSAL_SPATIAL','DORSAL_EGO_KINEMATIC')


def iou(a,b):
    lo = np.maximum(a[:2],b[:2])
    hi = np.minimum(a[:2]+a[2:],b[:2]+b[2:])
    overlap = float(np.prod(np.maximum(0,hi-lo)))
    return overlap / (float(np.prod(a[2:])+np.prod(b[2:]))-overlap)


def scan(obs,boxes,answers,routes):
    visible = defaultdict(set)
    prev,span = {},{}
    ix = {}
    for j,(t,k) in enumerate(obs):
        t,k = int(t),int(k)
        f,s = prev.get(k,(t-1,t))
        start = s if f==t-1 else t
        span[t,k] = start
        prev[k] = (t,start)
        visible[t].add(k)
        ix[t,k] = j
    batches = defaultdict(list)
    history = defaultdict(dict)
    for a in answers:
        batches[a['frame_id']].append(a)
    entries = []
    for t,records in sorted(batches.items()):
        busy = {a['query_id'] for a in records}
        receivers = [q for q,cache in history.items() if q not in busy and
                    max(p for _,p in cache.values()) <= .9 and visible[t]-cache.keys()]
        possible_routes = {routes[q] for q in receivers}
        for a in records:
            q,k = a['query_id'],a['track_id']
            cached = history.get(q,{}).get(k)
            if cached is None:
                continue
            t0,p = cached
            assert t0 < t
            contiguous = span[t,k]<=t0
            stable_shape = iou(boxes[ix[t,k]],boxes[ix[t0,k]])
            flags = [True,contiguous,contiguous and (p<=.15 or p>=.85),
                     contiguous and (p<=.15 or p>=.85) and stable_shape>=.5]
            entries.append(dict(at=t,last_frame=t0,prior=p,prob=a['probability'],q=q,track=k,route=routes[q],
                                eligible=flags,reassign=bool(receivers),same_route=routes[q] in possible_routes))
        for a in records:
            history[a['query_id']][a['track_id']] = (t,a['probability'])
    return entries


def one_generate(case):
    guard = generation_guard()
    d,v,t = case['pair'],case['evaluated_video'],case['target']
    path = EDGE/'RSI'/d/v
    h = read(EDGE/'full_before_eval.json')['units'][str(path)]
    assert file_sha(path/'sealed.json')==h
    old = read(path/'sealed.json')
    f = path/'actions.json'
    assert not old['GT_open_attempts'] and file_sha(f)==old['files']['actions.json']
    rows = read(f)
    assert old['calls']==len(rows) and all(max(a['causal_frames'])<=a['frame_id'] for a in rows)
    spec = Path(case['temporal_queries'])
    assert file_sha(spec)==case['temporal_queries_sha256']
    queries = read(spec)['queries']
    courses = {x['query_id']:classify_semantic_cortical_route(x['query_text'],x['view'])[0] for x in queries}
    md = subset_metadata(t,v)
    assert [a['expression_id'] for a in md['episodes']]==list(courses)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([l.split(',')[2:6] for l in bank['lines']],dtype=float)
    assert len(obs)==len(boxes)
    records = scan(obs,boxes,rows,courses)
    half = (obs[0,0]+obs[-1,0])//2
    use = obs[:,0]<=half
    correct = scan(obs[use],boxes[use],[x for x in rows if x['frame_id']<=half],courses)
    assert correct==[r for r in records if r['at']<=half]
    assert not guard
    out = OUT/d/(v+'.json')
    atomic_json(out,dict(video=v,target=t,pair=d,calls=len(rows),episodes=len(courses),
                  provenance=h,prefix=int(half),gt=0,rows=records))
    return str(out),file_sha(out)


def generate():
    guard = generation_guard()
    seqs = cohort('full')
    assert len(seqs)==148
    with ProcessPoolExecutor(12) as pool:
        files = dict(pool.map(one_generate,seqs))
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=files,source=file_sha(EDGE/'full_before_eval.json')))
    print('sealed repeats on',len(files),'units',flush=True)


def one_score(task):
    from scripts.a800_face_proxy_risk import truth

    (target,video),sources = task
    md = subset_metadata(target,video)
    obs = {tuple(x):i for i,x in enumerate(md['videos'][video]['observations'])}
    qs = {a['expression_id']:j for j,a in enumerate(md['episodes'])}
    labels = truth(md,target,video)
    outs = []
    for src in sources:
        flags = {}
        for index,method in enumerate(FILTERS):
            records = [r for r in src['rows'] if r['eligible'][index]]
            nums = Counter(rep=len(records),frames=len({r['at'] for r in records}),
                reassign=sum(r['reassign'] for r in records),
                reassign_frames=len({r['at'] for r in records if r['reassign']}),
                same_route=sum(r['same_route'] for r in records))
            for r in records:
                gt = bool(labels[qs[r['q']],obs[r['at'],r['track']]])
                older,current = r['prior']>.5,r['prob']>.5
                nums.update(flip=int(older!=current),squared=(r['prior']-r['prob'])**2,
                            correct_old=int(older==gt),correct_new=int(current==gt),
                            fix=int(older!=gt and current==gt),spoil=int(older==gt and current!=gt))
                route = ROUTES.index(r['route'])
                nums[KEYS[-3+route]] += 1
            flags[method] = nums
        outs.append(dict(pair=src['pair'],video=video,calls=src['calls'],episodes=src['episodes'],data=flags))
    return outs


def evaluate():
    path = OUT/'before_GT.json'
    pins = read(path)
    assert not pins['gt'] and pins['source']==file_sha(EDGE/'full_before_eval.json')
    grouped = defaultdict(list)
    for file,h in pins['units'].items():
        f = Path(file)
        assert file_sha(f)==h
        p = read(f)
        assert not p['gt']
        grouped[p['target'],p['video']].append(p)
    assert len(grouped)==74 and all(len(v)==2 for v in grouped.values())
    with ProcessPoolExecutor(10) as pool:
        results = [v for z in pool.map(one_score,grouped.items()) for v in z]
    assert len(results)==148 and sum(r['calls'] for r in results)==14038 and sum(r['episodes'] for r in results)==3506
    cost,table_rows,score_rows = Counter(),[],[]
    aggregate = defaultdict(Counter)
    for a in results:
        d = a['pair']
        cost[d]+=a['calls']
        for m,z in a['data'].items():
            aggregate[d,m].update(z)
    for (d,m),z in sorted(aggregate.items()):
        n = z['rep']
        assert z['correct_new']-z['correct_old']==z['fix']-z['spoil']
        table_rows.append([d,m,cost[d],n,n/cost[d],z['frames'],z['reassign'],z['reassign_frames'],
                           z['same_route'],z['crops'],z['spatial'],z['kinematic']])
        score_rows.append([d,m,n,z['flip'],z['flip']/n if n else None,z['squared']/n if n else None,
                           z['correct_old'],z['correct_new'],z['fix'],z['spoil'],z['fix']-z['spoil']])
    info = [
        '# 六方向重复观察覆盖与当帧作用',
        '148 个完整方向–视频、3,506 表达、14,038 笔既有付费。重复过滤只用历史答复和当前或历史 MOT 框。'
        '全部视频独立截半复现，生成 GT 打开为零。身份对错在封存后用官方 IoU .5 一对一匹配评估。'
        '所有结果为 DEV，新增 GPU 和教师调用为零。',
        table(['方向','过滤','原问题','可选重复','比例','占用的帧','可转新身份','每帧限一次','同路线可转','单凹','空间双视野','运动双视野'],table_rows),
        table(['方向','过滤','重复数','翻转数','翻转率','旧答对新答的 Brier','旧答正确','新答正确','重问改对','重问改错','净改对'],score_rows),
        '阈值过滤和语义渲染路线在结果前登记。容量来自原已付费策略，未包含改变购问后会出现的新地址。'
        '有合法替代查询只表示当前可见名单里有尚未问的人。没有用真值选目标，也没有重跑正式预测。',
        '[固定协议](face_repeat_capacity_protocol_20261202.md)',
    ]
    atomic_json(PUBLIC/(NAME+'.json'),dict(opportunities=table_rows,truth=score_rows,per_video=results,source=file_sha(path),
                            gt_open_attempts_during_generation=0,new_teacher_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(info)+'\n')
    print([x for x in table_rows if x[1]=='STRONG'],[x for x in score_rows if x[1]=='STRONG'],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
