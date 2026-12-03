"""Score a frozen Qwen visual prefix with independent query paths in a token trie."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask

from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_wide_query_scope as wide
from scripts.a800_face_measurement_tables import table

NAME, OUT, PROTOCOL = wide.NAME, wide.OUT, wide.PROTOCOL
PUBLIC = clock.PUBLIC
packed, gaze, archive = clock.packed, clock.gaze, clock.archive
read, write, sha = clock.read, clock.write, clock.sha
ARMS = ('INDEPENDENT','PACK','TREE','TREE_FLEX')
MODULE = 'scripts.a800_face_shared_query_tree'
joint = packed.regular.joint


def tree(rows, split):
    head = rows[0][:split]
    assert head and all(r[:split]==head for r in rows)
    flat = list(head)
    parents = list(range(-1,len(head)-1))
    depth = [0]*len(head)
    edges, endpoints = {}, {}
    for i in sorted(range(len(rows)),key=rows.__getitem__):
        parent = split-1
        for token in rows[i][split:]:
            key = (parent,token)
            if key not in edges:
                edges[key] = len(flat)
                flat.append(token)
                parents.append(parent)
                depth.append(depth[parent]+1)
            parent = edges[key]
        endpoints[i] = parent
    # Lexicographic insertion gives preorder. Each ancestor owns one contiguous range.
    count = np.ones(len(flat),dtype=np.int32)
    for j in reversed(range(1,len(flat))):
        count[parents[j]] += count[j]
    end = count+np.arange(len(flat),dtype=np.int32)
    return flat,depth,end,[endpoints[i] for i in range(len(rows))]


def active_blocks(end, width):
    n = len(end)
    grid = np.arange(0,n,width)
    keys = np.arange(n)
    touches = np.maximum(grid[:,None],keys) < np.minimum(grid[:,None]+width,end)
    kv = np.zeros((1,1,len(grid),len(grid)),dtype=np.int32)
    lengths = np.empty((1,1,len(grid)),dtype=np.int32)
    for i,row in enumerate(np.logical_or.reduceat(touches,grid,axis=1)):
        columns = np.flatnonzero(row)
        lengths[0,0,i] = len(columns)
        kv[0,0,i,:len(columns)] = columns
    return lengths,kv


def sparse_mask(end, device):
    width = 128
    n = len(end)
    lengths, blocks = active_blocks(end,width)
    stops = torch.from_numpy(end).to(device)
    def in_path(b,h,q,k):
        return (k<n) & (k<=q) & (q<stops[k.clamp(max=n-1)])
    return BlockMask.from_kv_blocks(torch.from_numpy(lengths).to(device),torch.from_numpy(blocks).to(device),
                                   BLOCK_SIZE=width,mask_mod=in_path,seq_lengths=(n,n))


def contract():
    rows = [[2,3,9,5,2],[2,3,9,4],[2,3,8,5,2],[2,3,9,5],[2,3,9,5]]
    flat,dep,end,ends = tree(rows,2)
    for r,j in zip(rows,ends,strict=True):
        path = [i for i,k in enumerate(end) if i<=j<k]
        assert [flat[i] for i in path]==r
        assert [dep[i] for i in path]==[0,0,*range(1,len(r)-1)]
    assert len(flat) < 2+sum(len(r)-2 for r in rows)
    n = len(flat)
    x = np.arange(n)
    dense = (x[None,:]<=x[:,None]) & (x[:,None]<end[None,:])
    sizes,cols = active_blocks(end,3)
    for q in range(len(sizes.ravel())):
        valid = [k for k in range((n+2)//3) if dense[q*3:q*3+3,k*3:k*3+3].any()]
        assert valid == cols[0,0,q,:sizes[0,0,q]].tolist()
    rng = np.random.default_rng(21)
    vectors = rng.normal(size=(n,8))
    logits = vectors@vectors.T
    for j in ends:
        ids = np.flatnonzero(dense[j])
        masked = np.where(dense[j],logits[j],-np.inf)
        weights = np.exp(masked-masked.max())
        ref = np.exp(logits[j,ids]-logits[j,ids].max())
        np.testing.assert_allclose(weights@vectors/weights.sum(),ref@vectors[ids]/ref.sum(),atol=1e-12)
    print('PASS prefix trie ancestor parity, position depths, block support, and masked attention',flush=True)


@torch.inference_mode()
def timed(backend, arm, images, prompts):
    torch.cuda.synchronize(backend.device)
    begin = perf_counter()
    if arm=='INDEPENDENT':
        probabilities = []
        vision, language = 0,0
        processor = backend.processor
        processor.tokenizer.padding_side = 'left'
        model = backend.model
        pictures = [dict(type='image',image=im) for im in images]
        for start in range(0,len(prompts),4):
            messages = [[dict(role='user',content=[*pictures,dict(type='text',text=text)])]
                        for text in prompts[start:start+4]]
            batch = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                     return_dict=True,return_tensors='pt',padding=True).to(backend.device)
            v = int((batch['input_ids']==model.config.image_token_id).sum())
            language += int(batch['attention_mask'].sum())-v
            hidden = model.model(**batch,use_cache=False).last_hidden_state[:,-1]
            probabilities.extend(packed.score_tokens(backend,hidden).cpu().tolist())
            vision += v
    else:
        vision,ids,bind = joint.encode_views(backend,images,prompts)
        model = backend.model
        tok = model.config.image_token_id
        common = joint.ref.common(ids)
        assert ids[0][:common].count(tok)==vision
        if arm=='PACK':
            batch, indices = packed.packed_inputs(model,ids,bind,backend.processor.tokenizer.pad_token_id)
            hidden = model.model(**batch,use_cache=False).last_hidden_state[0,indices]
        else:
            nodes,depth,end,final = tree(ids,common)
            batch = bind(nodes)
            first = bind(nodes[:common])
            pos,_ = model.model.get_rope_index(input_ids=first['input_ids'],image_grid_thw=batch['image_grid_thw'])
            tail = pos.new_tensor(depth[common:])+pos.amax()
            batch['position_ids'] = torch.cat((pos,tail.expand(3,1,-1)),dim=-1)
            cfg = model.model.language_model.config
            previous = cfg._attn_implementation
            if arm=='TREE_FLEX':
                batch['attention_mask'] = sparse_mask(end,backend.device)
                cfg._attn_implementation = 'flex_attention'
            else:
                idx = torch.arange(len(nodes),device=backend.device)
                visible = (idx[None,:]<=idx[:,None]) & (idx[:,None]<idx.new_tensor(end)[None,:])
                batch['attention_mask'] = torch.zeros_like(visible,dtype=model.dtype).masked_fill(
                    ~visible,torch.finfo(model.dtype).min)[None,None]
            try:
                hidden = model.model(**batch,use_cache=False).last_hidden_state[0,final]
            finally:
                cfg._attn_implementation = previous
        language = batch['input_ids'].shape[-1]-vision
        probabilities = packed.score_tokens(backend,hidden).cpu().tolist()
    torch.cuda.synchronize(backend.device)
    return dict(p=probabilities,visual_tokens=vision,language_tokens=language,seconds=perf_counter()-begin)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    original = OUT/'gpu_plan.json'
    admission = read(original)
    packed.FP32_HEAD = True
    root = OUT/'workers'
    teacher = clock.shared.parent.probe.full.run.raw.IncrementalTeacher(
        clock.shared.parent.probe.full.run.cold.kd.ROOT,[],root/f'{gpu}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    files = {}
    for key in admission['assignment'][gpu]:
        d,v = key.split('/')
        cap_plans = admission['units'][key]
        sample = {}
        for n, (f,h) in cap_plans.items():
            assert sha(Path(f))==h
            each = read(Path(f))
            sample[int(n)] = {int(i):questions for i,questions in each['sample'].items()}
        _,_,prior,z = wide.reach.inputs(*each['source'])
        assert all(sha(Path(p))==h for p,h in (prior['src'],prior['book']))
        book = read(Path(prior['book'][0]))
        _,_,_,target,md,obs,_,_ = archive.bank(z['unit'])
        data = md['videos'][v]
        bounds = np.asarray([r.split(',')[2:6] for r in data['lines']],float)
        history = []
        spec = dict(target=target,video_id=v,image_root=data['image_root'],observations=history,
                    image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',
                    delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
        teacher.set_videos([spec])
        old = 0
        measures = []
        repeats = set()
        for i in sorted(sample[16]):
            preparation = perf_counter()
            t,q,k,view,known = z['paid'][i]
            end = np.searchsorted(obs[:,0],t,side='right')
            history.extend(dict(frame_id=int(f),track_id=int(j),bbox_xywh=b.tolist())
                           for (f,j),b in zip(obs[old:end],bounds[old:end],strict=True))
            teacher.set_videos([spec])
            old = end
            key,images,text,info = clock.prepare_for(teacher,md,v,target,t,k,view,q)
            assert key==book[i]['key'] and info['clip']['causal_frames']==book[i]['causal_frames']
            prompts = {q:text}
            for phrase in set(sample[16][i]+sample[64][i]):
                _,_,following,peer = clock.prepare_for(teacher,md,v,target,t,k,view,phrase)
                if peer['input']['visual']==info['input']['visual']:
                    prompts[phrase] = following
            prep = perf_counter()-preparation
            for n,selected in sample.items():
                accepted = [q]+[other for other in selected[i] if other in prompts]
                if len(accepted)==1:
                    continue
                words = [prompts[j] for j in accepted]
                phase = (i+n)%len(ARMS)
                order = ARMS[phase:]+ARMS[:phase]
                observations = {}
                for arm in order:
                    try:
                        observations[arm] = timed(backend,arm,images,words)
                    except (RuntimeError,ValueError,NotImplementedError) as error:
                        if arm!='TREE_FLEX':
                            raise
                        observations[arm] = {'error':str(error)}
                control = {}
                if n not in repeats:
                    for arm in ('TREE','TREE_FLEX'):
                        if 'p' in observations[arm]:
                            back = timed(backend,arm,images,list(reversed(words)))
                            control[arm] = float(np.max(np.abs(np.asarray(back['p'][::-1])-observations[arm]['p'])))
                    repeats.add(n)
                measures.append(dict(slot=i,frame=t,queries=accepted,cap=n,picture=info['input']['visual'],
                                     baseline=known,frames=info['clip']['causal_frames'],parity_reverse=control,
                                     prepare_seconds=prep,measures=observations))
        f = root/d/(v+'.json')
        assert not guard
        write(f,dict(key=f'{d}/{v}',rows=measures,pilot=cap_plans,GT_open_attempts=0,
                     peak=torch.cuda.max_memory_allocated()))
        files[str(f)] = sha(f)
        print('SEALED REAL TREE BENCHMARK',d,v,len(measures),flush=True)
    frozen = teacher.close()
    assert frozen['backend_unmodified'] and not frozen['cache_hits'] and not guard
    write(root/(gpu+'.json'),dict(files=files,teacher=frozen,plan=sha(original),GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    contract()
    manifests = {str(n):OUT/f'W{n}'/'scope.json' for n in wide.LIMITS}
    units = defaultdict(dict)
    for n,p in manifests.items():
        manifest = read(p)
        assert not manifest['GT_open_attempts'] and manifest['protocol']==sha(PROTOCOL)
        for f,h in manifest['pilot'].items():
            assert sha(Path(f))==h
            units[read(Path(f))['key']][n] = [f,h]
    snapshot = clock.shared.parent.probe.full.run.cold.snapshot()
    cards = [g for g,z in sorted(snapshot.items(),key=lambda x:len(x[1]['jobs']))
             if 'A800' in z['name'] and int(z['memory.free'])>=30*1024]
    assert len(units)==10 and cards and not guard
    assignment = defaultdict(list)
    for i,key in enumerate(sorted(units)):
        assignment[cards[i%len(cards)]].append(key)
    plan = OUT/'gpu_plan.json'
    if plan.exists():
        fixed = read(plan)
        assert fixed['units']==units and all(g in cards for g in fixed['assignment'])
    else:
        write(plan,dict(units=units,assignment=assignment,snapshot=snapshot,
                        scopes={k:sha(v) for k,v in manifests.items()},GT_open_attempts=0))
    logs = OUT/'logs'
    logs.mkdir(exist_ok=True)
    (OUT/'workers').mkdir(exist_ok=True)
    started = perf_counter()

    def execute(gpu):
        receipt = OUT/'workers'/(gpu+'.json')
        if receipt.exists():
            known = read(receipt)
            assert known['plan']==sha(plan) and all(sha(Path(f))==h for f,h in known['files'].items())
            return
        with (logs/(gpu+'.log')).open('a') as out:
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,TORCHINDUCTOR_CACHE_DIR=str(OUT/'inductor'),
                       TORCHINDUCTOR_COMPILE_THREADS='1',TRITON_CACHE_DIR=str(OUT/'triton'))
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',gpu],check=True,stdout=out,stderr=subprocess.STDOUT,env=env)

    devices = list(read(plan)['assignment'])
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(execute,devices))
    runs = {}
    for g in devices:
        signed = read(OUT/'workers'/(g+'.json'))
        assert signed['plan']==sha(plan) and not signed['GT_open_attempts']
        assert all(sha(Path(f))==h for f,h in signed['files'].items())
        runs.update(signed['files'])
    assert len(runs)==10 and not guard
    write(OUT/'gpu_seal.json',dict(units=runs,devices=devices,seconds=perf_counter()-started,
                                 plan=sha(plan),GT_open_attempts=0))
    print('GPU BENCHMARK SEALED',len(runs),flush=True)


def report():
    gpu_file = OUT/'gpu_seal.json'
    gpu = read(gpu_file)
    plan = read(OUT/'gpu_plan.json')
    assert gpu['plan']==sha(OUT/'gpu_plan.json') and not gpu['GT_open_attempts']
    scopes = {n:read(PUBLIC/(f'{NAME}_W{n}_REACH.json')) for n in wide.LIMITS}
    for n,item in scopes.items():
        assert item['scope_seal']==sha(OUT/f'W{n}'/'scope.json') and item['exact_recompute_error']==0.
    rows = defaultdict(list)
    errors = Counter()
    gpu_time = {}
    peaks = []
    by_video = {read(Path(f))['key']:f for f in gpu['units']}
    for card,units in plan['assignment'].items():
        first = set()
        cpu = Counter()
        for key in units:
            file = Path(by_video[key])
            assert sha(file)==gpu['units'][str(file)]
            record = read(file)
            assert not record['GT_open_attempts']
            peaks.append(record['peak'])
            for row in record['rows']:
                assert max(row['frames'])<=row['frame']
                baseline = row['measures']['INDEPENDENT']
                n = row['cap']
                for arm,obs in row['measures'].items():
                    if 'error' in obs:
                        errors[arm,obs['error'].splitlines()[0][:400]] += 1
                        continue
                    assert len(obs['p'])==len(baseline['p'])==len(row['queries'])
                    err = np.abs(np.asarray(obs['p'])-baseline['p'])
                    if arm!='INDEPENDENT':
                        assert obs['visual_tokens']*len(row['queries'])==baseline['visual_tokens']
                    rows[n,arm].append(dict(video=key, questions=len(row['queries']), first=arm not in first,
                                             error=err.tolist(),seconds=obs['seconds'],visual=obs['visual_tokens'],
                                             language=obs['language_tokens'],paired_seconds=baseline['seconds'],
                                             reverse=row['parity_reverse'].get(arm)))
                    first.add(arm)
                    cpu[arm] += obs['seconds']
        gpu_time[card] = cpu
    totals = {}
    timing = []
    for (n,arm),data in sorted(rows.items()):
        err = np.concatenate([x['error'] for x in data])
        continuing = [x for x in data if not x['first']]
        first = [x for x in data if x['first']]
        reverse = [x['reverse'] for x in data if x['reverse'] is not None]
        total = dict(cases=len(data), questions=sum(x['questions'] for x in data),
                     large=sum(x['questions']>17 for x in data), mean=float(err.mean()),
                     p99=float(np.quantile(err,.99)), max=float(err.max()),
                     reverse=max(reverse,default=None),
                     firsts=[x['seconds'] for x in first],
                     ongoing_seconds=sum(x['seconds'] for x in continuing),
                     ongoing_independent_seconds=sum(x['paired_seconds'] for x in continuing),
                     visual=sum(x['visual'] for x in data),language=sum(x['language'] for x in data))
        total['passes_parity'] = total['mean']<=.015 and total['p99']<=.075
        totals[f'W{n}_{arm}'] = total
        timing.append([n,arm,total['cases'],total['questions'],total['large'],total['visual'],total['language'],
                       total['mean'],total['p99'],total['reverse'],total['ongoing_seconds'],
                       total['ongoing_independent_seconds'],sum(total['firsts'])])
    summaries = defaultdict(dict)
    for n,item in scopes.items():
        stats = read(OUT/f'W{n}'/'scope.json')['totals']
        for direction,vals in sorted(item['metrics'].items()):
            summaries[direction][n] = [stats[direction]['planned'],vals['base']['HOTA'],
                                       vals['task']['HOTA']-vals['base']['HOTA']]
    names = ['方向','16 句新增位置','16 句理想增益','64 句新增位置','64 句理想增益']
    layout = [[d,x[16][0],x[16][2],x[64][0],x[64][2]] for d,x in summaries.items()]
    delta = {n:item['summary']['task']-item['summary']['base'] for n,item in scopes.items()}
    if max(delta.values())<3.650:
        conclusion = '封存计划中最大理想增益仍低于首档差距。仅在当前付费焦点上扩充这套问句计划，容量不足以单独完成首档。'
    else:
        conclusion = '封存计划的理想增益达到首档差距的量级。要用实际冻结答复和公平计时验证其中可兑现的份额。'
    samples = {f'W{n}_{arm}':cases for (n,arm),cases in rows.items()}
    write(PUBLIC/(NAME+'.json'),dict(metrics=totals,scope=delta,coverage=summaries,sample_stats=samples,
          errors=[dict(arm=a,message=m,count=c) for (a,m),c in errors.items()],worker_seconds=gpu_time,
          benchmark=sha(gpu_file),group_wall=gpu['seconds'],devices=gpu['devices'],peak_bytes=max(peaks)))
    limits = ', '.join(f'上限 {n} 句为 {d:+.6f}' for n,d in delta.items())
    lines = ['# 共享查询前缀树的精确性、费用和范围',
             f'覆盖六方向、148 个方向–视频与 3,506 条表达的计划诊断。相同 14,038 个原始付费焦点。'
             f'事后理想增益分别为 {limits}。{conclusion}',
             table(names,layout),
             '真实图像计时取各四个 KITTI 视频的两个方向，另取 Dance 和 SportsMOT 各一个样例。'
             '同一句前后顺序与答复分支隔离在 CPU 和 GPU 检验。独立批处理最多 4 句。'
             '首次使用单独列出，后续秒仍包含可能的形状重编译。此处为图文输入至冻结教师答复的组件测量。',
             table(['上限','方法','组数','答复数','实问超过17组','视觉 token','语言 token','平均差',
                    'p99 差','倒序最大差','后续秒','同组独立秒','首次秒'],timing),
             f'8 卡分派中实际使用 {len(gpu["devices"])} 张 A800，队列墙钟 {gpu["seconds"]:.2f} 秒。'
             f'最大分配 {max(peaks)/2**30:.3f} GiB。生成 GT 打开 0 次，因果帧按原图像与调用 key 验证。',
             f'TREE_FLEX 失败次数合计 {sum(errors.values())}。失败保留在机器记录，其他路径实际单独执行。',
             f'[预登记]({PROTOCOL.name}) · [16 句容量]({NAME}_W16_REACH.md) · [64 句容量]({NAME}_W64_REACH.md)'
             f' · [机器记录]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print('WIDE QUERY TREE',delta,'arms',totals.keys(),flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','launch','worker','report'))
    parser.add_argument('gpu',nargs='?')
    args = parser.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
