"""Test a same-frame two-person view and a calibrated none response."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import softmax

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.structure_prompts import choice_forward
from scripts import a800_face_sports_colour_isolation as isolate
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_dance_pair_presence_20261203'
MODULE = 'scripts.a800_face_dance_pair_presence'
OUT = isolate.OUT.with_name(NAME)
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
bank, live = isolate.bank, isolate.live
read, write, sha = isolate.read, isolate.write, isolate.sha
TARGET = 'Dance'
ARMS = ('SINGLE_320', 'SINGLE_224', 'PAIR_224', 'PAIR_280')
DIRECTIONS = ('C1', 'C6')
PROMPT = ('The left and right portrait panels each center a different tracked person in the current frame. '
          'Judge the centered people separately. Who matches the description: "{text}"? '
          'A: left only. B: right only. C: both. D: neither. Answer with exactly one letter.')


def choose(observations, end=None, *, after=10):
    frames = np.asarray(observations)[:, 0]
    start = int(frames[0])
    for t in np.unique(frames):
        if t >= start + after and (end is None or t <= end):
            columns = np.flatnonzero(frames == t)
            if len(columns) >= 2:
                return int(t), columns
    return None


def panel(left, right, size):
    image = Image.new('RGB', (2 * size, size))
    for x, crop in ((0, left), (size, right)):
        image.paste(crop.resize((size, size), Image.Resampling.BICUBIC), (x, 0))
    return image


def pair_marginals(logits, swapped):
    p = softmax(logits)
    left, right = p[0]+p[2], p[1]+p[2]
    return ([right, left] if swapped else [left, right]), float(p[3])


def contract():
    red = Image.new('RGB', (320, 320), (255, 0, 0))
    green = Image.new('RGB', (320, 320), (0, 255, 0))
    out = panel(red, green, 224)
    assert out.size == (448, 224)
    assert out.getpixel((223, 120)) == (255, 0, 0) and out.getpixel((224, 120)) == (0, 255, 0)
    p, none = pair_marginals(np.log([.1,.2,.3,.4]), False)
    q, swapped = pair_marginals(np.log([.2,.1,.3,.4]), True)
    np.testing.assert_allclose([*p, none], [.4,.5,.4])
    np.testing.assert_allclose([*q, swapped], [*p, none])
    obs = [(1, 1), (11, 1), (13, 1), (13, 2), (20, 4), (20, 5)]
    assert choose(obs, end=11) is None
    t, indices = choose(obs)
    assert t == choose(obs, end=t)[0] == 13 and indices.tolist() == [2, 3]
    print('PASS equal-image packing, marginalization and anchor prefix', flush=True)


def plan(after=10, protocol=None):
    guard = bank.generation_guard()
    contract()
    src = isolate.archive.reference.heading.parent.source.official_parent.OUT/'comparison_plan.json'
    source = read(src)
    assert not source['GT_open_attempts']
    cases = {}
    for row in source['rows']:
        c = row['case']
        d,v = c['pair'], c['evaluated_video']
        if d not in DIRECTIONS:
            continue
        f = Path(c['temporal_queries'])
        assert sha(f) == c['temporal_queries_sha256']
        q = [{k: row[k] for k in ('query_id','query_text','view')} for row in read(f)['queries']]
        md = live.subset_metadata(TARGET,v)
        video = md['videos'][v]
        assert [x['query_id'] for x in q] == [x['expression_id'] for x in md['episodes']]
        assert len(q) == 17
        obs = np.asarray(video['observations'])
        t, ids = choose(obs, after=after)
        assert np.array_equal(choose(obs[obs[:,0] <= t], after=after)[1], ids)
        centers = {}
        for i in ids:
            x, y, w, h = map(float, video['lines'][i].split(',')[2:6])
            centers[int(i)] = (x+w/2, int(obs[i,1]))
        cols = sorted(centers, key=centers.__getitem__)
        ro = Path(row['formal']['folder'])
        assert sha(ro/'predictions_seal.json') == row['formal_sha']
        from scripts.a800_face_roster_choice import mask_from_seal
        counts = mask_from_seal(ro,md)[:,cols].sum(1).tolist()
        job = cases.setdefault(v, dict(video=v, frame=t, columns=cols, tracks=[centers[i][1] for i in cols],
                                       queries=q, route_sources={}, counts={}))
        assert job['queries'] == q and job['columns'] == cols
        job['route_sources'][d] = dict(queries=str(f), queries_sha=sha(f), prediction=str(ro),
                                       prediction_sha=row['formal_sha'])
        job['counts'][d] = counts
    assert len(cases) == 25 and all(set(u['counts']) == set(DIRECTIONS) for u in cases.values()) and not guard
    write(OUT/'plan.json', dict(cases=cases, manifest=sha(protocol or PROTOCOL), anchor_after=after,
                              source_sha=sha(src), GT_open_attempts=0))
    print('REGISTERED', len(cases), sum(len(u['tracks'])*17 for u in cases.values()), flush=True)


def binary(model, requests, stats):
    packed = []
    for i in range(0,len(requests),4):
        subset = requests[i:i+4]
        replies = model.forward([[im] for im,_ in subset], [p for _,p in subset])
        stats.update(calls=len(subset), forward=replies[0]['batch_forward_seconds'],
                     vision=sum(x['visual_tokens'] for x in replies), language=sum(x['language_tokens'] for x in replies))
        for x,(im,p) in zip(replies,subset,strict=True):
            packed.append(dict(p=x['yes_probability'], logits=[x['yes_logit'],x['no_logit']],
                               vision=x['visual_tokens'], image=images_sha([im])))
    return packed


def paired(model, inputs, prompts, stats):
    raw = []
    for i in range(0,len(inputs),4):
        images = inputs[i:i+4]
        scores, duration = choice_forward(model,images,prompts[i:i+4])
        stats.update(calls=len(images),forward=duration,vision=sum(x['visual_tokens'] for x in model.capture),
                     language=sum(x['language_tokens'] for x in model.capture))
        for scores_row, answer, image in zip(scores,model.capture,images,strict=True):
            raw.append(dict(logits=scores_row['option_logits'][:4], vision=answer['visual_tokens'],
                            image=images_sha([image]),
                            other_token=int(answer['top_token_id'] not in scores_row['option_token_ids'][:4])))
    return raw


def worker(slot, gpu):
    from scripts.active_run import video_spec

    bank.configure_worker()
    guard = bank.generation_guard()
    start = perf_counter()
    a = read(OUT/'allocation.json')
    p = OUT/'plan.json'
    assert a['plan'] == sha(p)
    plan = read(p)
    assert not plan['GT_open_attempts']
    teacher = bank.PeripheralFovealTeacher(bank.ROOT, [], OUT/f'teacher_{slot}.sqlite', pf_mode='FACE_V6')
    model = teacher.backend
    assert model.weight_sha == bank.EXPECTED_WEIGHT_SHA
    for v in a['shards'][slot]:
        path = OUT/'videos'/f'{v}.json'
        if path.exists():
            prev = read(path)
            assert prev['plan'] == a['plan'] and not prev['GT_open_attempts']
            continue
        t0 = perf_counter()
        u = plan['cases'][v]
        t, tracks = u['frame'], u['tracks']
        data = live.subset_metadata(TARGET,v)['videos'][v]
        spec = video_spec(TARGET,v,data)
        spec['observations'] = [obs for obs in spec['observations'] if obs['frame_id'] <= t]
        teacher.set_videos([spec])
        n = len(tracks)
        even = n - n%2
        rows = []
        costs = {k:Counter() for k in ARMS}
        odd = Counter()
        for q in u['queries']:
            first = []
            hints = []
            for tr in tracks:
                _, images, prompt, info = teacher.prepare(dict(target=TARGET,video_id=v,frame_id=t,track_id=tr,
                     query_text=q['query_text'],query_id=q['query_id'],view=q['view']))
                assert info['clip']['causal_frames'] == [t] and info['clip']['route'] == 'FOVEAL_CLEAN'
                first.append((images[0],prompt))
                hints.append(info['input']['image'])
            assert len(set(hints)) == 1
            swaps = [int(live.hash_order((v,t,q['query_id'],i))[:8],16)%2 for i in range(0,even,2)]
            align = [(first[i+flip][0], first[i+1-flip][0])
                     for i,flip in zip(range(0,even,2),swaps,strict=True)]
            prompt = PROMPT.format(text=q['query_text'])
            ballots = {}
            result = {}
            rotation = len(rows)%len(ARMS)
            for arm in ARMS[rotation:] + ARMS[:rotation]:
                if arm == 'SINGLE_320':
                    result[arm] = binary(model,first[:even],costs[arm])
                elif arm == 'SINGLE_224':
                    req = [(im.resize((224,224),Image.Resampling.BICUBIC),s) for im,s in first[:even]]
                    result[arm] = binary(model,req,costs[arm])
                else:
                    size = int(arm[-3:])
                    tiles = [panel(left,right,size) for left,right in align]
                    ballots[arm] = paired(model,tiles,[prompt]*len(tiles),costs[arm])
            tail = binary(model,first[even:],odd)
            rows.append(dict(query=q['query_id'], swapped=swaps, independent=result, joint=ballots,
                             tail=tail,image_sha=hints[0]))
        assert not guard and len(rows)==17
        assert all(costs[k]['calls']==17*(even if k.startswith('SINGLE') else even//2) for k in ARMS)
        assert odd['calls']==17*(n%2)
        write(path,dict(video=v, GPU=gpu, plan=a['plan'], frame=t, rows=rows, costs=costs,
                        shared=odd, wall=perf_counter()-t0, GT_open_attempts=0))
        print(v,n,flush=True)
    frozen = teacher.close()
    assert not guard and not frozen['cache_hits'] and frozen['backend_unmodified']
    write(OUT/f'worker_{slot}.json',dict(GPU=gpu, plan=a['plan'], frozen=frozen, wall=perf_counter()-start,
          GT_open_attempts=0))


def launch():
    guard = bank.generation_guard()
    start = perf_counter()
    p = OUT/'plan.json'
    cases = read(p)['cases']
    allocation = OUT/'allocation.json'
    cards, snapshot = bank.admit()
    if not allocation.exists():
        assert cards
        shards = [[] for _ in cards]
        load = [0]*len(cards)
        for v,u in sorted(cases.items(),key=lambda x:(-len(x[1]['tracks']),x[0])):
            k = min(range(len(cards)),key=load.__getitem__)
            shards[k].append(v)
            load[k] += len(u['tracks'])
        write(allocation,dict(shards=shards,admitted=cards,snapshot=snapshot,plan=sha(p)))
    a = read(allocation)
    assert a['plan']==sha(p)
    workers = [OUT/f'worker_{i}.json' for i in range(len(a['shards']))]
    pending = [i for i,f in enumerate(workers) if not f.exists()]
    assert len(cards)>=len(pending)

    def invoke(slot_gpu):
        slot,gpu = slot_gpu
        with (OUT/f'worker_{slot}.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',str(slot),gpu,'--output',str(OUT)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=stream,
                           stderr=subprocess.STDOUT,check=True)

    if pending:
        print('GPU ADMISSION',list(zip(pending,cards)),flush=True)
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(invoke,zip(pending,cards)))
    pins = workers + [OUT/'videos'/f'{v}.json' for v in cases]
    for f in pins:
        x = read(f)
        assert x['plan']==a['plan'] and not x['GT_open_attempts']
        if 'frozen' in x:
            assert x['frozen']['teacher_weight_sha256']==bank.EXPECTED_WEIGHT_SHA
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(p), allocation=sha(allocation),files={str(f):sha(f) for f in pins},
          wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(cases),flush=True)


def predictions(row, arm):
    guesses = []
    no = 1.
    if arm.startswith('SINGLE'):
        guesses = [x['p'] for x in row['independent'][arm]]
        no = float(np.prod(1-np.asarray(guesses)))
    else:
        for cell, swapped in zip(row['joint'][arm],row['swapped'],strict=True):
            p, none = pair_marginals(cell['logits'],swapped)
            guesses.extend(p)
            no *= none
    for item in row['tail']:
        guesses.append(item['p'])
        no *= 1-item['p']
    return np.asarray(guesses), 1-no


def classification(y,p,*, always=False):
    from scripts.a800_face_kitti_reference_line import auc
    from scripts.diag_pf_query_information import average_precision

    hard = p>=.5
    tp,fp,fn = (y & hard).sum(),(~y & hard).sum(),(y & ~hard).sum()
    group = dict(F1=float(2*tp/max(1,2*tp+fp+fn)),TP=int(tp), FP=int(fp),FN=int(fn),
                 recall=float(tp/max(1,tp+fn)),Brier=float(np.square(p-y).mean()),
                 accuracy=float((y==hard).mean()),AP=average_precision(p,y))
    if always:
        group['AUROC'] = auc(y,p)
    return group


def summarize(rows, arm):
    pframe, pbox = [], []
    label = []
    hits = Counter()
    mixed = []
    for y,p,counts,tracks in rows:
        cand, exist = p[arm]
        label.append(y)
        pframe.append(exist)
        pbox.append(cand)
        # Exact empirical AUROC in each mixed frame–query list.
        if 0<y.sum()<len(y):
            gap = cand[y,None]-cand[None,~y]
            mixed.append(float(((gap>0)+.5*(gap==0)).mean()))
        for d,k in counts.items():
            selected = np.lexsort((tracks,-cand))[:k]
            hits[d] += int(y[selected].sum())
    a,b = np.concatenate(label), np.concatenate(pbox)
    x,z = np.asarray([y.any() for y in label]),np.asarray(pframe)
    return dict(candidate=classification(a,b,always=True), presence=classification(x,z,always=True),
                same_frame_AUC=float(np.mean(mixed)), mixed=len(mixed), hits=hits,
                detected_frame_episodes=int(x.sum())), (a,b,x,z)


def intervals(packs, index, frame_index):
    source = packs['SINGLE_320']
    n = int(index.max()+1)
    weights = np.random.RandomState(0).multinomial(n,np.ones(n)/n,size=2000)
    result = {}
    for arm, data in packs.items():
        if arm == 'SINGLE_320':
            continue
        d = []
        for w in weights:
            ci = np.repeat(np.arange(len(index)),w[index])
            fi = np.repeat(np.arange(len(frame_index)),w[frame_index])
            a,b = (classification(v[0][ci],v[1][ci]) for v in (data,source))
            x,z = (classification(v[2][fi],v[3][fi]) for v in (data,source))
            d.append([a['F1']-b['F1'],a['Brier']-b['Brier'],x['AP']-z['AP']])
        result[arm] = dict(zip(('F1','Brier','presence_AP'),np.quantile(d,[.025,.975],axis=0).T.tolist(),strict=True))
    return result


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    seal = OUT/'before_GT.json'
    s = read(seal)
    assert s['plan']==sha(OUT/'plan.json') and not s['GT_open_attempts']
    plan = read(OUT/'plan.json')['cases']
    for file,h in s['files'].items():
        assert sha(Path(file))==h
    groups = []
    cost = {k:Counter() for k in ARMS}
    shared = Counter()
    sampled,lists,swaps,other = [],[],Counter(),Counter()
    for i,(v,u) in enumerate(sorted(plan.items())):
        packet = read(OUT/'videos'/f'{v}.json')
        md = live.subset_metadata(TARGET,v)
        data = truth(md,TARGET,v)
        y = data[:,u['columns']]
        assert packet['frame']==u['frame'] and len(packet['rows'])==len(y)
        sampled.extend([i]*y.size)
        lists.extend([i]*len(y))
        for j,row in enumerate(packet['rows']):
            assert row['query']==u['queries'][j]['query_id']
            pred = {arm:predictions(row,arm) for arm in ARMS}
            assert all(len(c)==len(y[j]) for c,_ in pred.values())
            groups.append((y[j],pred,{d:u['counts'][d][j] for d in DIRECTIONS},u['tracks']))
            swaps.update(row['swapped'])
            for k,rr in row['joint'].items():
                other[k] += sum(x['other_token'] for x in rr)
        for k,c in packet['costs'].items():
            cost[k].update(c)
        shared.update(packet['shared'])
    sums = {}
    packs = {}
    for arm in ARMS:
        sums[arm],packs[arm] = summarize(groups,arm)
        cost[arm].update(shared)
    ci = intervals(packs,np.asarray(sampled),np.asarray(lists))
    base, test = sums['SINGLE_320'], sums['PAIR_224']
    b,t = base['candidate'],test['candidate']
    gates = dict(F1= t['F1'] >= b['F1']-.02, recall=t['recall'] >= .90*b['recall'],
                 Brier=t['Brier'] <= b['Brier']+.015,
                 presence_AP=test['presence']['AP']>=.90*base['presence']['AP'],
                 vision=cost['PAIR_224']['vision']<=.70*cost['SINGLE_320']['vision'])
    assert len(groups)==425 and all(len(x[0])==len(packs['SINGLE_320'][0]) for x in packs.values())
    installed = [read(Path(f)) for f in s['files'] if Path(f).name.startswith('worker_')]
    actual = sum(c['calls'] for c in cost.values())-(len(ARMS)-1)*shared['calls']
    report = dict(seal=sha(seal), metrics=sums,costs=cost,shared_tail=shared, bootstrap=ci, gates=gates,
                  wall=s['wall'],actual=actual, candidates=len(sampled), videos=len(plan), groups=len(groups),
                  swaps=swaps, outside_options=other, GPU=installed,
                  evaluation_seconds=perf_counter()-start, GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),report)
    body = [
        '# Dance 同帧双候选核验与空查询覆盖',
        f'晋级 **{all(gates.values())}**。{len(plan)} 段录像、425 个查询，共 {len(sampled)} 个候选–查询。'
        f'该帧有可匹配候选的查询为 {base["detected_frame_episodes"]}，其余为空。'
        '使用同一早期因果帧，先封存概率再读固定候选 IoU 匹配，结果为 DEV。',
        table(['读出','候选 F1','候选召回','候选 Brier','候选 AUROC','同帧 AUROC','C1 固定人数真命中',
               'C6 固定人数真命中','可见查询 AP','查询 AUROC','查询 Brier','查询 F1'],
              [[arm,a['candidate']['F1'],a['candidate']['recall'],a['candidate']['Brier'],
                a['candidate']['AUROC'],a['same_frame_AUC'],a['hits']['C1'],a['hits']['C6'],
                a['presence']['AP'],a['presence']['AUROC'],a['presence']['Brier'],a['presence']['F1']]
               for arm,a in sums.items()]),
        table(['相对原 320 单图', '候选 F1 差 95% CI','Brier 差 95% CI','存在性 AP 差 95% CI'],
              [[arm,a['F1'],a['Brier'],a['presence_AP']] for arm,a in ci.items()]),
        table(['臂','每臂需付前向','视觉 token','语言 token','前向累积秒'],
              [[arm,c['calls'],c['vision'],c['language'],c['forward']] for arm,c in cost.items()]),
        table(['晋级检查','通过'],list(gates.items())),
        f'真实前向 {actual}，其中各臂共用的奇数尾项 {shared["calls"]} 次。'
        f'GPU {sorted(int(r["GPU"]) for r in installed)}，队列到封存 {s["wall"]:.2f} 秒。'
        f'单进程峰值 {max(r["frozen"]["peak_allocated_bytes"] for r in installed)/1024**3:.3f} GiB。'
        f'按哈希交换/不交换 {swaps[1]}/{swaps[0]} 对。四选一以外的原始词表最高值见机器报告。'
        '冻结模型 SHA 一致，生成 GT、未来帧和缓存均为 0。',
        '查询存在性指当前固定候选里至少一个真匹配，范围为同一帧的辨别诊断。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print(gates,all(gates.values()),cost,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','plan','worker','launch','evaluate'))
    parser.add_argument('slot',nargs='?',type=int)
    parser.add_argument('gpu',nargs='?')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.output is not None:
        OUT=args.output
    if args.phase=='worker':
        worker(args.slot,args.gpu)
    else:
        globals()[args.phase]()
