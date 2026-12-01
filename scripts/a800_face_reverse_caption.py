"""Compare candidate-to-expression likelihood and direct verification on the same imagery."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata
import torch

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_coordinate_likelihood import sequence_scores, unshared
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_temporal_coordinate import (
    INDEPENDENT, STATIC_OLD, OUT as PRIOR, ROOT, admit, clip_xyxy, configure_worker, family, groups, stable,
)
from scripts.a800_face_track_allocation import PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME = 'face_reverse_caption_20261202'
OUT = PRIOR.parent / NAME
CAPTION = ('The first image shows the scene with one object inside an orange box. The second image is a close-up '
           'of that same object. Describe the boxed object with a brief referring expression, specifying its visible attributes and role.')
QUESTION = ('The first image shows the scene with one object inside an orange box. The second image is a close-up '
            'of that same object. Does the boxed object match {query}? Answer Yes or No.')
BRANCHES = ('YESNO', 'REVERSE')


def common(rows):
    for i in range(min(map(len, rows)) - 1):
        if len({row[i] for row in rows}) != 1:
            return i
    return min(map(len, rows)) - 1


def indices(scores, ids, k):
    return sorted(np.lexsort((ids, -np.asarray(scores)))[:k].tolist())


def readout(binary, caption):
    binary, caption = np.asarray(binary), np.asarray(caption)
    center = caption - caption.mean(axis=1, keepdims=True)
    n = len(binary)
    rank = lambda a: rankdata(a, axis=0, method='average') / n
    return dict(YESNO=binary, REVERSE=caption, CENTERED=center, FUSED=(rank(binary)+rank(center))*.5,
                SHAM=(rank(binary)+rank(np.roll(center, 1, axis=1)))*.5)


def contract():
    assert common([[3, 6, 5], [3, 6, 5]]) == 2
    assert common([[1, 2, 3], [1, 4]]) == 1
    b = np.array([[3, 1], [1, 3]])
    c = np.array([[12, 10], [9, 11]])
    o = readout(b, c)
    np.testing.assert_allclose(o['CENTERED'].mean(axis=1), 0.)
    np.testing.assert_allclose(o['SHAM'], .75)
    assert indices(o['FUSED'][:, 0], [8, 7], 1) == [0]
    assert indices(o['SHAM'][:, 0], [8, 7], 1) == [1]
    assert indices(o['REVERSE'][:, 0], [8, 7], 0) == []
    print('verified shared-prefix split, within-candidate centering and physical-ID tie breaking', flush=True)


def plan_video(args):
    guard = generation_guard()
    pair, parents, exclusions = args
    t, v = pair[0]['target'], pair[0]['evaluated_video']
    dirs = sorted(c['pair'] for c in pair)
    assert len(dirs) == 2 and all(c['target'] == t and c['evaluated_video'] == v for c in pair)
    mf = Path(pair[0]['temporal_queries'])
    assert file_sha(mf) == pair[0]['temporal_queries_sha256']
    texts = {q['query_id']: q['query_text'] for q in read(mf)['queries']}
    md = subset_metadata(t, v)
    bank = md['videos'][v]
    ids = [e['expression_id'] for e in md['episodes']]
    assert all(q in texts for q in ids)
    masks = {d: mask_from_seal(Path(parents[d]['folder']), md) for d in dirs}
    proof = {d: file_sha(Path(parents[d]['folder'])/'predictions_seal.json') for d in dirs}
    obs = np.asarray(bank['observations'], int)
    frames = groups(obs)
    candidates = {f: ix for f, ix in frames.items() if len(ix) >= 3 and (t,v,f) not in exclusions}
    suffix = '.jpg' if t == 'SportsMOT' else '.png'
    chosen = set()
    records = []
    for frac in ((.2,.4,.6,.8) if t == 'KITTI-V2' else (.5,)):
        goal = min(frames) + frac * (max(frames)-min(frames))
        order = sorted(candidates, key=lambda f: (abs(f-goal),f))
        f = next(f for f in order if f not in chosen and (Path(bank['image_root'])/f'{f:06}{suffix}').is_file())
        chosen.add(f)
        ix = candidates[f]
        assert len(ix) == len(set(obs[ix,1]))
        counts = {d: masks[d][:,ix].sum(axis=1) for d in dirs}
        tags = [family(t,texts[q]) or 'other' for q in ids]
        priority = sorted(range(len(ids)), key=lambda i:(not any(0 < counts[d][i] < len(ix) for d in dirs),
                                                          stable((t,v,f,ids[i]))))
        specific = ('moving','still','direction','other') if t == 'KITTI-V2' else (
            ('goalkeeper','libero') if t == 'SportsMOT' else ())
        queries = [next((i for i in priority if tags[i] == tag),None) for tag in specific]
        queries = [i for i in queries if i is not None]
        queries = (queries + [i for i in priority if i not in queries])[:4]
        assert len(queries) > 1
        src = Path(bank['image_root'])/f'{f:06}{suffix}'
        r = [dict(q=ids[i], text=texts[ids[i]], family=tags[i],
                  parent={d:np.flatnonzero(masks[d][i,ix]).tolist() for d in dirs}) for i in queries]
        boxes = [list(map(float, bank['lines'][i].split(',')[2:6])) for i in ix]
        records.append(dict(target=t, video=v, directions=dirs, frame=f, goal=goal, candidate_rows=ix.tolist(),
                            track_ids=obs[ix,1].tolist(), boxes=boxes, image=str(src), image_sha=file_sha(src),
                            queries=r, providers=proof))
    assert not guard
    return records


def plan():
    guard = generation_guard()
    parents = adopted()
    inputs = {}
    excluded = set()
    for p in (STATIC_OLD,INDEPENDENT,PRIOR):
        f = p/'plan.json'
        seal = read(p/'before_GT.json')
        assert seal['plan'] == file_sha(f) and not seal['GT_open_attempts']
        inputs[str(f)] = file_sha(f)
        excluded.update((r['target'], r['video'], r['frame']) for r in read(f)['rows'])
    by = defaultdict(list)
    for a in cohort('full'):
        by[a['target'],a['evaluated_video']].append(a)
    jobs = [(v,{a['pair']:parents[a['pair'],a['evaluated_video']] for a in v},excluded) for _,v in sorted(by.items())]
    with ProcessPoolExecutor(8) as pool:
        frames = [r for p in pool.map(plan_video,jobs) for r in p]
    assert {(d,r['video']) for r in frames for d in r['directions']} == set(parents) and len(by)==74
    for i,r in enumerate(frames):
        r['i'] = i
    assert not guard
    atomic_json(OUT/'plan.json',dict(rows=frames, past_plans=inputs, GT_open_attempts=0))
    print('sealed prospective plan',len(frames),'frames',sum(len(q['boxes']) for q in frames),
          'candidate views',sum(len(q['queries'])*2 for q in frames),'direction-query lists',flush=True)


def render_frame(frame, boxes, crop):
    visual = frame.copy()
    visual.thumbnail((448,448),Image.Resampling.BICUBIC)
    scale = np.array([visual.width/frame.width,visual.height/frame.height]*2)
    clips = clip_xyxy(boxes,*frame.size)*scale
    for coords,box in zip(clips,boxes,strict=True):
        scene = visual.copy()
        ImageDraw.Draw(scene).rectangle(coords.tolist(),outline='#ffa043',width=2)
        fr = crop(frame,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
        yield [scene,fr]


def chat(proc, images, prompt):
    message = [dict(role='user',content=[*[dict(type='image',image=im) for im in images],dict(type='text',text=prompt)])]
    return proc.apply_chat_template(message,tokenize=False,add_generation_prompt=True)


def tokenize(backend, images, queries):
    proc=backend.processor
    tok=proc.tokenizer
    prompt = chat(proc,images,CAPTION)
    data = proc(text=[prompt], images=images, return_tensors='pt').to(backend.device)
    visuals = data['image_grid_thw'].prod(dim=1).cpu().tolist()
    lengths = [v // proc.image_processor.merge_size**2 for v in visuals]
    def encode(t):
        parts = t.split(proc.image_token)
        assert len(parts)==len(lengths)+1
        expanded = parts[0]+''.join(proc.image_token*n+p for n,p in zip(lengths,parts[1:],strict=True))
        return tok.encode(expanded,add_special_tokens=False)
    cap = encode(prompt)
    assert data['input_ids'][0].tolist() == cap
    descriptions = [encode(prompt+text) for text in queries]
    assert all(x[:len(cap)]==cap for x in descriptions)
    suffixes = [x[len(cap):] for x in descriptions]
    answers = [encode(chat(proc,images,QUESTION.format(query=json.dumps(text,ensure_ascii=False)))) for text in queries]
    k = common(answers)
    assert all(a[:k].count(backend.model.config.image_token_id)==sum(lengths) for a in answers)
    head = answers[0][:k]
    def align(ids):
        x = data['input_ids'].new_tensor(ids)[None,:]
        out = dict(data,input_ids=x,attention_mask=torch.ones_like(x))
        if 'mm_token_type_ids' in out:
            out['mm_token_type_ids'] = (x==backend.model.config.image_token_id).to(out['mm_token_type_ids'].dtype)
        return out
    return data,suffixes,align(head),[a[k:] for a in answers],align,sum(lengths)


def binary(backend, data, suffixes):
    model=backend.model
    p = data['input_ids'].shape[1]
    root = model(**data,use_cache=True,logits_to_keep=1)
    assert root.past_key_values.get_seq_length() == p
    n = len(suffixes)
    longest = max(map(len,suffixes))
    token = data['input_ids']
    suffix = token.new_full((n,longest),backend.processor.tokenizer.pad_token_id)
    for i,r in enumerate(suffixes):
        suffix[i,:len(r)] = token.new_tensor(r)
    root.past_key_values.batch_repeat_interleave(n)
    branch = model(input_ids=suffix,past_key_values=root.past_key_values,
                   attention_mask=token.new_ones((n,p+longest)),
                   cache_position=torch.arange(p,p+longest,device=token.device),use_cache=True)
    j = token.new_tensor([len(r)-1 for r in suffixes])
    vals = branch.logits[torch.arange(n,device=token.device),j][:,[backend.yes_id,backend.no_id]].float()
    return (vals[:,0]-vals[:,1]).tolist()


@torch.inference_mode()
def score(backend, images, queries, verify, order):
    cap, hints, ask, suffixes, align, visual = tokenize(backend,images,queries)
    timing, vals = {}, {}
    keep = [[True]*len(x) for x in hints]
    assert min(map(len,hints)) > 0 and max(map(len,hints)) > 1
    for method in order:
        torch.cuda.synchronize(backend.device)
        start=perf_counter()
        if method == 'YESNO':
            vals[method] = binary(backend,ask,suffixes)
        else:
            vals[method],actual = sequence_scores(backend.model,cap,hints,keep,backend.processor.tokenizer.pad_token_id)
        torch.cuda.synchronize(backend.device)
        timing[method] = perf_counter()-start
    eq = {}
    if verify:
        alternative = unshared(backend.model,cap,hints[0],keep[0])
        delta = np.abs(np.asarray(actual)-alternative)
        x = align(ask['input_ids'][0].tolist()+suffixes[0])
        z = backend.model(**x,use_cache=False,logits_to_keep=1).logits[0,0].float()
        binary_error = abs(float(z[backend.yes_id]-z[backend.no_id])-vals['YESNO'][0])
        eq=dict(max=float(delta.max()), mean=float(delta.mean()), binary=binary_error)
        assert eq['max']<=.25 and eq['mean']<=.10 and eq['binary']<=.30,eq
    assert np.isfinite(list(vals.values())).all()
    return dict(vals=vals, timing=timing, visual=visual, branches={m:len(queries) for m in BRANCHES},
                language={m:h+x for m,h,x in zip(BRANCHES,
                          (ask['input_ids'].shape[1]-visual,cap['input_ids'].shape[1]-visual),
                          (sum(map(len,suffixes)),sum(map(len,hints))),strict=True)},
                visible_sha=images_sha(images), verification=eq)


def worker(shard):
    configure_worker()
    guard=generation_guard()
    p = OUT/'plan.json'
    a = OUT/'admission.json'
    plan, job = read(p), read(a)
    assert not plan['GT_open_attempts'] and job['plan']==file_sha(p)
    teacher = PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    refs = {}
    check=True
    for ix in job['jobs'][shard]:
        row = plan['rows'][ix]
        assert row['i']==ix
        out = OUT/'answers'/f'{ix:03}.json'
        if out.exists():
            z=read(out)
            assert z['plan']==job['plan'] and z['i']==ix and not z['GT_open_attempts']
            refs[str(out)] = file_sha(out)
            continue
        source = Path(row['image'])
        assert file_sha(source)==row['image_sha']
        with Image.open(source) as img:
            frame = img.convert('RGB')
        texts = [q['text'] for q in row['queries']]
        results = []
        for j,images in enumerate(render_frame(frame,row['boxes'],backend.upstream['crop_with_margin'])):
            order = BRANCHES if (j+ix)%2==0 else BRANCHES[::-1]
            results.append(score(backend,images,texts,check,order))
            check=False
        compares = readout(*[[z['vals'][name] for z in results] for name in BRANCHES])
        selected = {}
        for d in row['directions']:
            selected[d]=[]
            for i,q in enumerate(row['queries']):
                k=len(q['parent'][d])
                selected[d].append(dict(PARENT=q['parent'][d],**{
                    m:indices(values[:,i],row['track_ids'],k) for m,values in compares.items()}))
                assert all(len(x)==k for x in selected[d][-1].values())
        assert not guard
        atomic_json(out,dict(i=ix,selected=selected,results=results,weight=backend.weight_sha,
                             plan=job['plan'],peak=torch.cuda.max_memory_allocated(backend.device),GT_open_attempts=0))
        refs[str(out)] = file_sha(out)
        print(ix,row['target'],row['video'],row['frame'],len(results),flush=True)
    proof=backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(files=refs,admission=file_sha(a),proof=proof,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    p = OUT/'plan.json'
    s = OUT/'admission.json'
    plan=read(p)
    assert not plan['GT_open_attempts']
    if not s.exists():
        cards,audit=admit()
        cards=cards[:6]
        if not cards:
            raise RuntimeError('no GPU with admitted headroom')
        groups=[[] for _ in cards]
        for i,r in sorted(enumerate(plan['rows']),key=lambda u:(-len(u[1]['track_ids']),u[0])):
            least=min(range(len(cards)),key=lambda k:sum(len(plan['rows'][x]['track_ids']) for x in groups[k]))
            groups[least].append(i)
        atomic_json(s,dict(cards=cards,jobs=groups,audit=audit,plan=file_sha(p)))
    a=read(s)
    assert a['plan']==file_sha(p)
    pending=[(i,c) for i,c in enumerate(a['cards']) if not (OUT/f'worker_{i}.json').exists()]
    if pending:
        current,_=admit()
        assert all(c in current for _,c in pending)
        def run(x):
            i,gpu=x
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_reverse_caption','worker',str(i)],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    receipts = [OUT/f'worker_{i}.json' for i in range(len(a['cards']))]
    rows = {}
    for f in receipts:
        z=read(f)
        assert not z['GT_open_attempts'] and z['proof']['frozen_parameters_unchanged'] and z['admission']==file_sha(s)
        rows.update(z['files'])
    assert not guard and len(rows)==len(plan['rows'])
    atomic_json(OUT/'before_GT.json',dict(answers=rows,plan=file_sha(p),admission=file_sha(s),
                wall=max(x.stat().st_mtime for x in receipts)-s.stat().st_mtime,GT_open_attempts=0))
    print('sealed',len(rows),'frame results',flush=True)


def clock():
    """Bound prefix reuse on the adopted prompt stream using its sealed addresses."""
    from scripts.a800_face_count_full_clock import OUT as CLOCK

    guard = generation_guard()
    p = CLOCK/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and z['calls']==14038 and len(z['units'])==148
    counts = defaultdict(Counter)
    for name, digest in z['units'].items():
        src=Path(name)
        assert file_sha(src)==digest
        item=read(src)
        journal=Path(item['journal'])
        assert not item['GT_open_attempts'] and file_sha(journal)==item['journal_sha']
        groups=defaultdict(set)
        entries=read(journal)
        for a in entries:
            key=(a['frame_id'],a['track_id'],a['view'],tuple(a['causal_frames']))
            assert max(key[-1])<=key[0]
            groups[key].add(a['query_id'])
        counts[item['direction']].update(calls=len(entries),groups=len(groups),reused=sum(len(x)>1 for x in groups.values()))
    assert not guard and sum(c['calls'] for c in counts.values())==z['calls']
    result=[[d,c['calls'],c['groups'],c['reused'],c['calls']-c['groups'],c['calls']/c['groups']]
            for d,c in sorted(counts.items())]
    atomic_json(OUT/'clock_sharing.json',dict(source=file_sha(p),result=result,GT_open_attempts=0))
    print('adopted clock sharing ceiling',result,flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p = OUT/'plan.json'
    f = OUT/'before_GT.json'
    seal=read(f)
    assert seal['plan']==file_sha(p) and not seal['GT_open_attempts']
    sharing=read(OUT/'clock_sharing.json')
    assert not sharing['GT_open_attempts']
    maps={}
    metrics=defaultdict(Counter)
    slices=defaultdict(Counter)
    costs=defaultdict(Counter)
    details,checks=[],[]
    for row in read(p)['rows']:
        path=OUT/'answers'/f"{row['i']:03}.json"
        assert seal['answers'][str(path)]==file_sha(path)
        z=read(path)
        assert z['i']==row['i'] and z['weight']==EXPECTED_WEIGHT_SHA and not z['GT_open_attempts']
        t,v=row['target'],row['video']
        for ev in z['results']:
            if ev['verification']:
                checks.append(ev['verification'])
            for m in BRANCHES:
                c=costs[t,m]
                c.update(views=1,branches=ev['branches'][m],visual=ev['visual'],language=ev['language'][m],
                         forward=ev['timing'][m])
                c['peak']=max(c['peak'],z['peak']/2**30)
        if (t,v) not in maps:
            md=subset_metadata(t,v)
            maps[t,v]=({q['expression_id']:i for i,q in enumerate(md['episodes'])},truth(md,t,v))
        mapping, labels=maps[t,v]
        for idx,q in enumerate(row['queries']):
            y=labels[mapping[q['q']],row['candidate_rows']]
            n=int(y.sum())
            for d, ds in z['selected'].items():
                k=len(q['parent'][d])
                middle=0<k<len(y)
                hits={}
                for m,picked in ds[idx].items():
                    assert len(picked)==k
                    h=int(y[picked].sum())
                    measure=dict(all=1,test=int(middle),tp_all=h,tp=h if middle else 0,GT=n,rows=k,
                                 F1=(2*h/(n+k)) if middle else 0, empty=int(n==0),FP_empty=k if n==0 else 0)
                    metrics[d,m].update(measure)
                    slices[d,q['family'],m].update(measure)
                    hits[m]=h
                details.append(dict(frame=row['i'],direction=d,query=q['q'],family=q['family'],n=len(y),k=k,gt=n,hits=hits))
    def formatted(c):
        return [[*key,n['all'],n['test'],n['tp'],n['tp_all'],n['GT'],n['rows'],n['F1']/n['test'] if n['test'] else None,
                 n['FP_empty']] for key,n in sorted(c.items())]
    raw=formatted(metrics)
    groups=formatted(slices)
    f1 = lambda d,m: metrics[d,m]['F1']/metrics[d,m]['test']
    delta={d:{base:f1(d,'FUSED')-f1(d,base) for base in ('YESNO','SHAM','PARENT')} for d in PAIRS}
    macro={b:mean(q[b] for q in delta.values()) for b in ('YESNO','SHAM','PARENT')}
    ratio=sum(c['forward'] for (_,m),c in costs.items() if m=='REVERSE')/sum(
        c['forward'] for (_,m),c in costs.items() if m=='YESNO')
    passed=min(macro['YESNO'],macro['SHAM'])>=.02 and all(delta[d]['YESNO']>0 for d in ('C2','C5')) and (
        sum(z['YESNO']>0 for z in delta.values())>=4 and ratio<=1.20)
    cost_fields=('views','branches','visual','language','forward','peak')
    consumption=[[t,m,*[c[k] for k in cost_fields]] for (t,m),c in sorted(costs.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(f),rows=raw,slices=groups,costs=consumption,
                deltas=delta,macro_delta=macro,passed=passed,time_ratio=ratio,wall=seal['wall'],
                details=details,numerical_checks=checks,clock_sharing=sharing,GT_open_attempts=0))
    cols=['列表','可换名单','可换真命中','全部真命中','可匹配真量','输出行','可换 F1','空列表 FP']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 正向核验与反向描述的等像素对照',
        f'完整 148 个方向–视频抽样，{len(details)} 个 DEV 帧–表达，晋升门槛{"通过" if passed else "未通过"}。'
        f'FUSED 相对二元核验及错配的六向等权 F1 分别 {macro["YESNO"]:+.5f}、{macro["SHAM"]:+.5f}。'
        f'反向与二元的实测模型阶段时长比 {ratio:.3f}。',
        table(['方向','读出',*cols],raw),
        table(['方向','句子族','读出',*cols],groups),
        table(['方向','FUSED − YESNO','FUSED − SHAM','FUSED − PARENT'],[[d,*a.values()] for d,a in delta.items()]),
        table(['目标','读出','视觉前缀','文本分支','视觉 token','语言 token','累计模型秒','峰值 GiB'],consumption),
        f'从 GPU 调度到全部封存 {seal["wall"]:.2f} 秒。两种方法依次处理相同候选双视野，'
        '耗时未把两臂并行当成单方法端到端。FUSED 需要两套已记录前向，两臂累计时间须相加。'
        '仅当前帧，生成 GT 打开 0，冻结权重 SHA 一致。',
        '附加成本分析检查旧 14,038 个问题的同帧同轨同视路分组。组内像素仅在完全一致时才能实际共享。'
        '分组因而给出既定问答地址下的乐观数量上限，不用目标 GT，也不参与本轮门槛。',
        table(['方向','原请求','不同地址组','含多句组','最多合并前缀','理想前缀数量倍率'],sharing['result']),
        '[登记](face_reverse_caption_protocol_20261202.md) · [机器结果](face_reverse_caption_20261202.json)',
    ])+'\n')
    print('gate',passed,'deltas',delta,'macro',macro,'cost ratio',ratio,flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','plan','launch','worker','clock','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
