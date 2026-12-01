"""Test direct multi-object coordinates with the frozen FACE teacher and fixed MOT."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker, family
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_novel_live import OUT as PRIOR
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME = 'face_native_grounding_20261202'
OUT = PRIOR.parent / NAME
ARMS = ('COUNT_DUAL', 'BOX_DUAL', 'BOX_OVERVIEW')
MODES = (*ARMS, 'BOX_COUNT_SOURCE', 'NATIVE')
BOX_PROMPT = ('Locate every object matching the description {query} in the first image. '
              'The second image is supplementary and has no coordinates of its own. '
              'Use only evidence visible in the images. Return only a JSON array of objects with '
              'key "bbox_2d" and value [x1,y1,x2,y2], integer coordinates from 0 to 1000 '
              'relative to the first image. Return [] if there is no match.')
COUNT_PROMPT = ('Count every object matching the description {query} in the first image. '
                'The second image is supplementary. Use only evidence visible in the images. '
                'Return only the integer count. Return 0 if there is no match.')


def digest(key):
    return sha256(key.encode()).hexdigest()


def clip_xyxy(boxes, width, height):
    xywh = np.array(boxes, dtype=float).reshape(-1, 4)
    xywh[:, 2:] += xywh[:, :2]
    return np.clip(xywh, 0, [width, height, width, height])


def iou(a, b):
    low = np.maximum(a[:, None, :2], b[None, :, :2])
    high = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.maximum(high - low, 0).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def attach(boxes, candidate_xywh, size):
    if not boxes:
        return []
    width, height = size
    normalized = np.asarray(boxes) * np.array([width, height, width, height]) / 1000
    overlaps = iou(normalized, clip_xyxy(candidate_xywh, width, height))
    eligible = overlaps >= .30
    cost = np.where(eligible, -(min(overlaps.shape) + 1) - overlaps, 0.)
    query, idx = linear_sum_assignment(cost)
    return [[int(a), int(b), float(overlaps[a, b])] for a, b in zip(query, idx, strict=True) if eligible[a, b]]


def parse(raw, arm, count):
    raw = raw.strip()
    if raw.startswith('```'):
        lines = raw.splitlines()
        if len(lines) >= 3 and lines[0] in ('```', '```json') and lines[-1] == '```':
            raw = '\n'.join(lines[1:-1])
    value = json.loads(raw)
    if arm == 'COUNT_DUAL':
        if type(value) is not int or not 0 <= value <= count:
            raise ValueError('count outside candidate universe')
        return value
    if not isinstance(value, list):
        raise ValueError('box list required')
    boxes = []
    for item in value:
        coords = item.get('bbox_2d') if isinstance(item, dict) else None
        if (not isinstance(coords, list) or len(coords) != 4 or
                not all(type(v) is int and 0 <= v <= 1000 for v in coords) or
                not (coords[0] < coords[2] and coords[1] < coords[3])):
            raise ValueError('invalid box schema or coordinates')
        boxes.append(coords)
    return boxes


def contract():
    assert parse('```json\n[{"bbox_2d":[0,0,100,100]}]\n```', 'BOX_DUAL', 2) == [[0, 0, 100, 100]]
    assert parse('[]', 'BOX_DUAL', 2) == [] and parse('0', 'COUNT_DUAL', 2) == 0
    for raw, arm in (('5', 'COUNT_DUAL'), ('true', 'COUNT_DUAL'), ('[{"bbox_2d":[10,0,5,50]}]', 'BOX_DUAL'), ('[{', 'BOX_DUAL')):
        try:
            parse(raw, arm, 2)
        except ValueError:
            continue
        raise AssertionError(raw)
    matches = attach([[100, 100, 350, 350], [100, 100, 350, 350], [900, 900, 950, 950]],
                     [[10, 10, 25, 25], [11, 11, 25, 25], [50, 50, 10, 10]], (100, 100))
    assert len(matches) == 2 and {m[1] for m in matches} == {0, 1} and max(m[0] for m in matches) < 2
    print('strict output and unique maximum-cardinality candidate attachment verified')


def plan():
    guard = generation_guard()
    previous = PRIOR / 'before_GT.json'
    study = read(previous)
    assert not study['gt'] and study['episodes'] == 3506 and len(study['units']) == 148
    cases = {(c['pair'], c['evaluated_video']): c for c in cohort('full')}
    direction = defaultdict(list)
    for folder, pin in study['units'].items():
        seal = Path(folder) / 'sealed.json'
        assert file_sha(seal) == pin
        record = read(seal)
        assert not record['GT_open_attempts']
        d, v = seal.parts[-3:-1]
        if not record['changes']:
            continue
        model, target = PAIRS[d]
        original = metadata(target)
        bank = original['videos'][v]
        coords = np.asarray(bank['observations'], dtype=int)
        local = {ep['expression_id']: ep['start'] for ep in original['episodes'] if ep['video_id'] == v}
        frozen = margin_bank(target, model)
        query_file = Path(cases[d, v]['temporal_queries'])
        assert file_sha(query_file) == cases[d, v]['temporal_queries_sha256']
        sentences = {x['query_id']: x['query_text'] for x in read(query_file)['queries']}
        picked = {}
        for action in sorted(record['changes']['TARGETED_LOCAL']['actions'], key=lambda x: x['slot']):
            frame, query, track = (action['frame'], action['query'], action['track'])
            indices = np.flatnonzero(coords[:, 0] == frame)
            if len(indices) < 2 or (frame, query) in picked:
                continue
            order = np.lexsort((coords[indices, 1], -frozen[local[query] + indices]))
            idx = indices[order]
            tracks = coords[idx, 1].tolist()
            assert track in tracks
            suffix = '.jpg' if target == 'SportsMOT' else '.png'
            image = Path(bank['image_root']) / (f'{frame:06}' + suffix)
            picked[frame, query] = dict(direction=d,video=v,target=target,frame=frame,query=query,text=sentences[query],
                track=track,tracks=tracks,rows=idx.tolist(),source_count=int((frozen[local[query] + idx] > 0).sum()),
                boxes=[list(map(float,bank['lines'][i].split(',')[2:6])) for i in idx],image=str(image))
        rank = lambda a: digest(f"0/{d}/{v}/{a['frame']}/{a['query']}")
        direction[d].extend(sorted(picked.values(), key=rank)[:8] if target == 'KITTI-V2' else picked.values())
    samples = []
    for d, rows in sorted(direction.items()):
        if PAIRS[d][1] != 'KITTI-V2':
            rows = sorted(rows, key=lambda a: digest(f"0/{d}/{a['video']}/{a['frame']}/{a['query']}"))[:6]
        samples.extend(rows)
    assert set(direction) == set(PAIRS) and not guard
    samples.sort(key=lambda a:(a['direction'],a['video'],a['frame'],a['query']))
    for i, a in enumerate(samples):
        a.update(index=i,image_sha=file_sha(Path(a['image'])))
    atomic_json(OUT/'plan.json', dict(source=file_sha(previous),rows=samples,GT_open_attempts=0))
    print('fixed', dict(Counter(a['direction'] for a in samples)), flush=True)


def decode(backend, images, prompt, limit):
    import torch

    processor=backend.processor
    messages=[dict(role='user',content=[*[dict(type='image',image=im) for im in images],dict(type='text',text=prompt)])]
    data=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,return_dict=True,
                                       return_tensors='pt').to(backend.device)
    ids=data['input_ids']
    visual=int((ids==backend.model.config.image_token_id).sum().item())
    length=ids.shape[-1]
    torch.cuda.synchronize(backend.device)
    start=perf_counter()
    with torch.inference_mode():
        result=backend.model.generate(**data, do_sample=False, max_new_tokens=limit, use_cache=True)
    torch.cuda.synchronize(backend.device)
    elapsed=perf_counter()-start
    tokens=result[0,length:].tolist()
    raw=processor.tokenizer.decode(tokens, skip_special_tokens=True,clean_up_tokenization_spaces=False)
    return dict(raw=raw,visual_tokens=visual,input_language_tokens=length-visual,output_tokens=len(tokens),
                seconds=elapsed,allocated_peak_bytes=torch.cuda.max_memory_allocated(backend.device),
                max_new_tokens=limit)


def readout(observed, row):
    try:
        value=parse(observed['raw'], observed['arm'], len(row['tracks']))
    except ValueError as error:
        return dict(valid=False, failure=str(error),selected=list(range(row['source_count'])))
    if observed['arm']=='COUNT_DUAL':
        return dict(valid=True,selected=list(range(value)))
    assigned=attach(value,row['boxes'],observed['image_size'])
    return dict(valid=True, selected=sorted(x[1] for x in assigned), boxes=value, attachments=assigned,
                unmatched=len(value)-len(assigned))


def worker(index):
    configure_worker()
    guard=generation_guard()
    f=OUT/'plan.json'
    layout=read(OUT/'gpu.json')
    assert layout['plan']==file_sha(f)
    plan=read(f)
    assert not plan['GT_open_attempts']
    teacher=PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{index}_unused.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    assert backend.weight_sha==EXPECTED_WEIGHT_SHA
    backend.pre_hook.remove()
    backend.post_hook.remove()
    started=perf_counter()
    receipts={}
    for k in layout['jobs'][index]:
        a=plan['rows'][k]
        p=OUT/'answers'/f'{k:03}.json'
        image=Path(a['image'])
        assert a['image_sha']==file_sha(image)
        with Image.open(image) as raw:
            frame=raw.convert('RGB')
        overview=frame.copy()
        overview.thumbnail((672,672),Image.Resampling.BICUBIC)
        primary_box=a['boxes'][a['tracks'].index(a['track'])]
        focal=backend.upstream['crop_with_margin'](frame,primary_box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
        other=ImageOps.pad(overview,(320,320),method=Image.Resampling.BICUBIC,color='black')
        variants={arm:[overview, other if arm=='BOX_OVERVIEW' else focal] for arm in ARMS}
        prompt={m:(COUNT_PROMPT if m=='COUNT_DUAL' else BOX_PROMPT).format(query=json.dumps(a['text'])) for m in ARMS}
        results=read(p)['results'] if p.exists() else {}
        for arm in ARMS[k%3:]+ARMS[:k%3]:
            key=images_sha(variants[arm])
            prompt_sha=digest(prompt[arm])
            if arm in results:
                saved=results[arm]
                assert saved['image_sha']==key and saved['prompt_sha']==prompt_sha and saved['weight']==EXPECTED_WEIGHT_SHA
                continue
            answer=decode(backend,variants[arm],prompt[arm],8 if arm=='COUNT_DUAL' else 192)
            answer.update(arm=arm,image_size=frame.size,image_sha=key,prompt_sha=prompt_sha,weight=backend.weight_sha,
                          causal_frames=[a['frame']])
            results[arm]=dict(answer, **readout(answer,a))
            atomic_json(p,dict(index=k,results=results,GT_open_attempts=len(guard)))
        assert len({v['visual_tokens'] for v in results.values()})==1
        assert results['BOX_DUAL']['image_sha']==results['COUNT_DUAL']['image_sha']
        assert not guard
        receipts[str(p)]=file_sha(p)
        print(k,a['direction'],a['video'],[results[m]['valid'] for m in ARMS],flush=True)
    frozen=backend.seal_frozen()
    teacher.close()
    atomic_json(OUT/f'worker_{index}.json',dict(answers=receipts, frozen=frozen, started=started,
                                              elapsed=perf_counter()-started,GT_open_attempts=len(guard)))


def launch():
    guard=generation_guard()
    location=OUT/'gpu.json'
    source=OUT/'plan.json'
    n=len(read(source)['rows'])
    if not location.exists():
        choices,snapshot=admit()
        if not choices:
            raise RuntimeError('no A800 device has the reserved 25 GB free')
        gpus=choices[:2]
        atomic_json(location,dict(devices=gpus,jobs=[list(range(i,n,len(gpus))) for i in range(len(gpus))],
                                  plan=file_sha(source),admission=snapshot,limit=.16))
    layout=read(location)
    assert layout['plan']==file_sha(source)
    job=[(i,gpu) for i,gpu in enumerate(layout['devices']) if not (OUT/f'worker_{i}.json').exists()]
    if job:
        safe,_=admit()
        assert all(gpu in safe for _,gpu in job)

        def execute(task):
            i,gpu=task
            with (OUT/f'worker_{i}.log').open('a') as out:
                subprocess.run([sys.executable,'-m','scripts.a800_face_native_grounding','worker',str(i)],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=out,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(job)) as executor:
            list(executor.map(execute,job))
    paths=[OUT/f'worker_{i}.json' for i in range(len(layout['devices']))]
    workers=[read(x) for x in paths]
    answers={p:h for w in workers for p,h in w['answers'].items()}
    assert len(answers)==n and not guard and all(w['frozen']['frozen_parameters_unchanged'] and not w['GT_open_attempts'] for w in workers)
    atomic_json(OUT/'before_GT.json',dict(plan=file_sha(source),answers=answers,GT_open_attempts=0,
                worker_seals={str(x):file_sha(x) for x in paths},wall=max(p.stat().st_mtime for p in paths)-location.stat().st_mtime))
    print('sealed all',n,'paired lists',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'before_GT.json'
    seal=read(p)
    f=OUT/'plan.json'
    assert seal['plan']==file_sha(f) and not seal['GT_open_attempts']
    for w,h in seal['worker_seals'].items():
        assert file_sha(Path(w))==h
    counts=defaultdict(Counter)
    measures=defaultdict(Counter)
    errors=defaultdict(Counter)
    slices=defaultdict(Counter)
    details=[]
    labels={}
    for a in read(f)['rows']:
        d,v,t=a['direction'],a['video'],a['target']
        out=OUT/'answers'/f"{a['index']:03}.json"
        assert file_sha(out)==seal['answers'][str(out)]
        b=read(out)
        assert not b['GT_open_attempts']
        responses=b['results']
        assert set(responses)==set(ARMS)
        if (t,v) not in labels:
            meta=subset_metadata(t,v)
            labels[t,v]=({r['expression_id']:i for i,r in enumerate(meta['episodes'])},truth(meta,t,v))
        ids,gt=labels[t,v]
        gold=gt[ids[a['query']],a['rows']]
        match_count=int(gold.sum())
        predictions={m:responses[m]['selected'] for m in ARMS}
        predictions['NATIVE']=list(range(a['source_count']))
        predictions['BOX_COUNT_SOURCE']=list(range(len(predictions['BOX_DUAL'])))
        tags=(family(t,a['text']) or 'other',)
        if t=='KITTI-V2':
            group={0:'other',1:'car',2:'pedestrian'}[query_group(a['text'])[1]]
            tags=(*tags,'category/'+group)
        details.append(dict(direction=d,video=v,frame=a['frame'],query=a['query'],actual=match_count,predictions=predictions))
        for m,selected in predictions.items():
            n=len(selected)
            hits=int(gold[selected].sum())
            f1=2*hits/(n+match_count) if n+match_count else 1.
            x=counts[d,m]
            x.update(lists=1,target=match_count,pred=n,hits=hits,f1_sum=f1,
                     present=int(match_count>0),present_f1=f1 if match_count else 0.,
                     abs_err=abs(match_count-n),false_nonempty=int(not match_count and n>0))
            for tag in tags:
                slices[d,tag,m].update(lists=1, f1=f1, hits=hits, target=match_count, pred=n)
            if m in ARMS:
                r=responses[m]
                assert r['causal_frames']==[a['frame']] and r['weight']==EXPECTED_WEIGHT_SHA
                x.update(parse_ok=int(r['valid']),unattached=r.get('unmatched',0))
                if not r['valid']:
                    label='budget cap or malformed JSON' if r['output_tokens']==r['max_new_tokens'] else r['failure']
                    errors[d,m][label]+=1
                cost=measures[d,m]
                cost.update({k:r[k] for k in ('visual_tokens','input_language_tokens','output_tokens','seconds')})
                cost['peak_bytes']=max(cost['peak_bytes'],r['allocated_peak_bytes'])
    summary=[]
    direction={}
    for d in sorted(PAIRS):
        direction[d]={}
        for m in MODES:
            x=counts[d,m]
            f1=x['f1_sum']/x['lists']
            direction[d][m]=f1
            summary.append([d,m,x['lists'],x['present'],f1,x['present_f1']/max(1,x['present']),
                            x['hits']/max(1,x['pred']),x['hits']/max(1,x['target']),x['abs_err']/x['lists'],x['false_nonempty'],
                            f"{x['parse_ok']}/{x['lists']}" if m in ARMS else '—',x['unattached'] if m in ARMS else '—'])
    paired={d:[x['BOX_DUAL']-x[m] for m in ('COUNT_DUAL','BOX_COUNT_SOURCE','BOX_OVERVIEW')] for d,x in direction.items()}
    mean=np.mean(list(paired.values()),axis=0)
    passed_dirs=[d for d,x in paired.items() if min(x[:2])>0]
    rate=sum(counts[d,'BOX_DUAL']['parse_ok'] for d in PAIRS)/len(details)
    passed=bool(len(passed_dirs)>=4 and {'C2','C5'}.issubset(passed_dirs) and min(mean[:2])>=.05 and rate>=.95)
    resources=[[d,m,v['visual_tokens'],v['input_language_tokens'],v['output_tokens'],v['seconds'],v['peak_bytes']/2**30]
               for (d,m),v in sorted(measures.items())]
    by_slice=[[d,tag,m,x['lists'],x['f1']/x['lists'],x['hits'],x['target'],x['pred']]
              for (d,tag,m),x in sorted(slices.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(metrics=summary,paired=paired,delta=mean.tolist(),cost=resources,parse_rate=rate,
                by_slice=by_slice,
                errors={f'{d}/{m}':dict(e) for (d,m),e in errors.items()},path=str(p),seal=file_sha(p),wall=seal['wall'],
                selected=details,passed=passed,strict_wins=passed_dirs,GT_open_attempts=0))
    report=[
        '# 冻结教师的坐标集合能否改进同帧选人',
        f'全数 {len(details)} 个预登记开发列表。BOX_DUAL 相对同图数数、同人数源排序、等视觉 token 全景副图的六向 F1 分别变化 '
        f'{mean[0]:+.4f}、{mean[1]:+.4f}、{mean[2]:+.4f}。共同严格为正 {len(passed_dirs)}/6，'
        f'BOX_DUAL 解析率 {rate:.1%}，晋升门槛{"通过" if passed else "未通过"}。',
        table(['方向','臂','列表','有目标','F1','有目标F1','精度','召回','人数MAE','空列表误选','有效格式','未映射框'],summary),
        table(['方向','坐标−人数','坐标−等数量源排序','坐标−全景副图'],[[d,*x] for d,x in paired.items()]),
        '数量与身份均按候选固定匹配计分。无目标且无输出记 F1=1。合法空列表和格式失败分开统计。'
        '失败保留冻结源选择。经典分配不会增加或改变 MOT 框或 ID。这里只有单帧开发列表，尚无全视频 HOTA 或自适应反馈。',
        '## 表达切面\n'
        '句子族沿用旧规则。类别行与句子族行有重叠，样本量见每行。',
        table(['方向','分组','臂','列表','F1','命中','匹配真行','输出'],by_slice),
        table(['方向','臂','视觉 token','输入语言 token','输出 token','累计 GPU 秒','峰值 GiB'],resources),
        f'从调度清单到最后分片封存 {seal["wall"]:.1f} 秒。共享 A800 各方法解码开销单列。固定视觉费用不等于同端到端墙钟。'
        '生成 GT 打开为 0 次。只读取当前帧，全部输出封存后才读取目标评测标签。',
        '[预登记和论文](face_native_grounding_protocol_20261202.md) · [机器表](face_native_grounding_20261202.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('native grounding',len(details),mean,passed_dirs,rate,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('worker',type=int,nargs='?')
    args=parser.parse_args()
    worker(args.worker) if args.stage=='worker' else globals()[args.stage]()
