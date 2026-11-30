"""Replay one central verification per peripheral disagreement, with causal trust updates."""
import argparse
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_pair_visual_full import OUT as FULL
from scripts.a800_face_token_attention import OUT as ATT, PUBLIC, read, atomic_json, file_sha, generation_guard, subset_metadata
from scripts.a800_face_token_attention_report import MODELS, PAIRS, runtime, matched_pairs, load_eval_gt, overlaps, gt_root, table, ci
from scripts.a800_face_conditional_projection import mask_from_seal

OUT = ATT.parent / 'face_attention_fixation_20261201'
ARMS = ('SOURCE', 'EXCHANGE', 'CHALLENGER', 'INCUMBENT', 'FIXED', 'FEEDBACK')


def advance(source, peripheral, ids, k, alpha, ask):
    ids = np.asarray(ids)
    n = len(ids)
    base = np.lexsort((ids, -source))[:k]
    selected = set(base.tolist())
    swap = dict.fromkeys(ARMS, False)
    record = dict(base=base.tolist(), swap=swap)
    if k in (0, n):
        return record, None
    outside = np.array(sorted(set(range(n)) - selected))
    incumbent = base[np.lexsort((ids[base], peripheral[base]))[0]]
    challenger = outside[np.lexsort((ids[outside], -peripheral[outside]))[0]]
    if peripheral[challenger] <= peripheral[incumbent]:
        return record, None
    pair = np.array([incumbent, challenger])
    source_rank = (rankdata(source) - .5) / n
    periph_rank = (rankdata(peripheral) - .5) / n
    gap = periph_rank - source_rank
    def inspect(weight):
        distance = abs(source_rank[pair] + weight * gap[pair] - .5)
        return int(pair[np.lexsort((ids[pair], distance))[0]])
    actions = dict(CHALLENGER=int(challenger), INCUMBENT=int(incumbent), FIXED=inspect(.5), FEEDBACK=inspect(alpha))
    swap['EXCHANGE'] = True
    answers = {arm:ask(person) for arm,person in actions.items()}
    for arm, person in actions.items():
        value = answers[arm]
        swap[arm] = bool(value >= .5 if person == challenger else value < .5)
    chosen = actions['FEEDBACK']
    record.update(incumbent=int(incumbent), challenger=int(challenger), actions=actions, alpha=alpha)
    return record, (gap[chosen] * (answers['FEEDBACK'] - source_rank[chosen]), gap[chosen]**2)


def contract():
    scores = np.array([.9,.7,.1])
    rel = scores[::-1]
    def question(i): return [0.,0.,1.][i]
    record, addition = advance(scores, rel, [2,4,6], 1, .5, question)
    assert record['base'] == [0] and record['challenger'] == 2 and record['swap']['FEEDBACK'] and addition is not None
    assert advance(scores, rel, [2,4,6], 0, .5, question)[1] is None
    assert advance(scores, scores, [2,4,6], 1, .5, question)[1] is None


def generate():
    guard = generation_guard()
    contract()
    master = read(ATT / 'before_GT.json')
    assert all(file_sha(Path(f)) == h for f,h in master['files'].items())
    frames = read(ATT/'inputs.json')
    data = {r['list_id']:r for r in runtime()}
    records = []
    for (target, video), frame_group in groupby(enumerate(frames), lambda item:(item[1]['target'], item[1]['video'])):
        frame_group = list(frame_group)
        md = subset_metadata(target, video)
        observations = np.asarray(md['videos'][video]['observations'])
        query_index = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        assert all(a[1]['frame'] < b[1]['frame'] for a,b in zip(frame_group, frame_group[1:]))
        for direction, (_,dst) in PAIRS.items():
            if dst != target: continue
            mask = mask_from_seal(FULL/direction/video/'VISUAL', md)
            numerator, denominator = .5, 1.
            for i,frame in frame_group:
                rows = read(ATT/'frames'/f'{i}.json')['rows']
                neutral = np.asarray(rows[0]['scores']['selected'])
                observation_ids = np.flatnonzero(observations[:,0] == frame['t'])
                assert set(observations[observation_ids,1]) == set(frame['track_ids'])
                alpha = float(np.clip(numerator / denominator, 0, 1))
                for query, answer in zip(frame['queries'],rows[1:],strict=True):
                    r = data[query['id']]
                    source = np.asarray(r['margins'][MODELS[direction]])
                    periph = np.log(np.maximum(answer['scores']['selected'],1e-12)) - np.log(np.maximum(neutral,1e-12))
                    assert r['track_ids'] == frame['track_ids'] and r['query'] == query['query'] and r['frame'] == frame['frame']
                    k = int(mask[query_index[r['query']], observation_ids].sum())
                    # Only a requested person's paid crop value is exposed to an arm.
                    z, update = advance(source, periph, r['track_ids'], k, alpha, lambda j:r['probabilities']['TEACHER_CROP'][j])
                    records.append(dict(direction=direction, id=query['id'], k=k, **z))
                    if update is not None:
                        numerator += update[0]
                        denominator += update[1]
    assert len(records)==2*3706 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    path = OUT/'rank_decisions.json'
    atomic_json(path,records)
    atomic_json(OUT/'before_GT.json',dict(path=str(path),sha256=file_sha(path),records=len(records),attention_seal=file_sha(ATT/'before_GT.json'),
        counts_seal=file_sha(FULL/'before_GT.json'),GT_open_attempts=len(guard),new_physical_calls=0))


def report():
    seal = read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts'] and file_sha(Path(seal['path'])) == seal['sha256']
    data = {r['list_id']:r for r in runtime()}
    gt_cache = {}
    values = defaultdict(list)
    for z in read(Path(seal['path'])):
        r = data[z['id']]
        target,video,query = r['target'],r['video'],r['query']
        key = (target,video,query)
        if key not in gt_cache: gt_cache[key] = load_eval_gt(gt_root(target),video,query)
        gt = [b for _,b in gt_cache[key].get(r['frame'],[])]
        box = np.asarray(r['boxes'],float).copy()
        box[:,2:] += box[:,:2]
        labels = set(matched_pairs(overlaps(box,gt),list(range(len(box)))))
        baseline = len(labels.intersection(z['base']))
        opportunity = 'challenger' in z
        row = [baseline]*len(ARMS)
        for j,arm in enumerate(ARMS):
            if z['swap'][arm]:
                row[j] += int(z['challenger'] in labels) - int(z['incumbent'] in labels)
        cluster = video.split('_c')[0] if target=='SportsMOT' else video
        values[z['direction']].append((cluster,bool(gt),opportunity,z['k'],len(labels),row))
    main=[];comparisons=[];stats={}
    for p,group in sorted(values.items()):
        take=np.array([r[2] for r in group],bool)
        positive=np.array([r[1] for r in group],bool)
        k=np.array([r[3] for r in group])
        available=np.array([r[4] for r in group])
        hit=np.array([r[5] for r in group])
        clusters,idx=np.unique([r[0] for r in group],return_inverse=True)
        boot=np.random.RandomState(0).randint(len(clusters),size=(2000,len(clusters)))
        details={}
        for name,subset in [('all',np.ones(len(take),bool)),('present_frames',positive),('conflicts',take)]:
            hits=hit[subset].sum(0)
            details[name]=dict(lists=int(subset.sum()),selected=int(k[subset].sum()),matched_available=int(available[subset].sum()),TP=hits.tolist())
        intervals={}
        for a,b in [('EXCHANGE','SOURCE'),('CHALLENGER','SOURCE'),('FEEDBACK','SOURCE'),('FEEDBACK','FIXED'),('FEEDBACK','CHALLENGER'),('FEEDBACK','INCUMBENT')]:
            d=hit[:,ARMS.index(a)]-hit[:,ARMS.index(b)]
            sums=np.bincount(idx,weights=d,minlength=len(clusters));counts=np.bincount(idx,minlength=len(clusters))
            inter=np.percentile(100*sums[boot].sum(1)/counts[boot].sum(1),[2.5,97.5]).tolist() if p not in ('C2','C5') else None
            intervals[a+' minus '+b]=dict(gain=int((d>0).sum()),harm=int((d<0).sum()),net=int(d.sum()),per100=float(100*d.mean()),ci=inter)
            comparisons.append([p,a+' − '+b,int((d>0).sum()),int((d<0).sum()),int(d.sum()),100*d.mean(),ci(inter)])
        main.append([p,len(group),int(take.sum()),int(k.sum()),*hit.sum(0).tolist()])
        details['differences']=intervals
        details['full_scene_logical']=len(group)
        details['neutral_logical']=len({(data[z['id']]['video'],data[z['id']]['frame']) for z in read(Path(seal['path'])) if z['direction']==p})
        details['crop_logical_per_verification_arm']=int(take.sum())
        stats[p]=details
    atomic_json(PUBLIC/'face_attention_fixation_20261201.json',dict(results=stats,arms=ARMS,seal=seal))
    (PUBLIC/'face_attention_fixation_report_20261201.md').write_text('\n\n'.join([
        '# 看全景后问哪一个人：等人数、等复核费用的诊断',
        '每一行中的各臂均逐帧逐句保持 VISUAL 的人数，SOURCE 按源 margin 取人。下表六个方法栏为命中 GT 的观测数。EXCHANGE 无中央注视，四个实际复核臂在每个冲突上各付一次 CROP。所有动作封存后独立调用 GT 评测。',
        table(['方向','列表数','冲突/每臂复核数','选中数',*ARMS],main),
        table(['方向','对照','受益列表','受损列表','净命中','每100列表净命中','95% CI'],comparisons),
        '框架的专用模型给出名单；周边图提出挑战者；经典平方损失闭式权重用当前帧以前真实问过的中央框软回答，选择接下来要核查哪一个人。固定 0.5 与反馈自适应两臂问同样多次。逻辑部署中各臂另需全景及中性观察，逐域列在机器表。本次重放从独立封存的稠密 CROP 探针中取实际需问的答案，新增物理前向为零。指标只用于这些帧的身份归属；全视频跟踪和同机墙钟需另测。[预注册及论文](face_attention_fixation_protocol_20261201.md) · [按 GT 正帧及冲突拆分的机器表](face_attention_fixation_20261201.json)'])+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['contract','generate','report'])
    globals()[parser.parse_args().phase]()

