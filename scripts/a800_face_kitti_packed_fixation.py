"""Evaluate a single decoder forward with isolated text suffixes after one visual prefix."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
import torch

from scripts import a800_face_kitti_shared_fixation as regular
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_packed_fixation_20261204'
MODULE = 'scripts.a800_face_kitti_packed_fixation'
OUT = Path('/dev/shm') / NAME
PUBLIC = regular.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
gaze, read, write, sha = regular.gaze, regular.read, regular.write, regular.sha
BASE_OUT = OUT
FP32_HEAD = False
PADDED = False
CANONICAL = False
RESERVE = 64
MODES = ('SINGLE','BATCH','CACHE','PACK')


def attention_layout(prefix, suffix_lengths, device='cpu', padding=0):
    owners = torch.repeat_interleave(torch.arange(len(suffix_lengths)+1,device=device),
                                     torch.tensor([prefix,*suffix_lengths],device=device))
    causal = torch.ones((len(owners),len(owners)),device=device,dtype=torch.bool).tril()
    live = causal & ((owners[None,:]==0)|(owners[:,None]==owners[None,:]))
    if not padding:
        return live
    mask = torch.eye(len(owners)+padding,device=device,dtype=torch.bool)
    mask[:len(owners),:len(owners)] = live
    return mask


def brick_positions(head, lengths):
    start = int(head.amax())+1
    tails = [torch.arange(start,start+n,device=head.device).expand(3,1,-1) for n in lengths]
    return torch.cat((head,*tails),dim=-1)


def canonical_order(ids, original):
    return sorted(range(original),key=ids.__getitem__)+list(range(original,len(ids)))


def contract():
    prompts = [[1,3,6],[1,2,4],[1,2,4],[1,0,8]]
    assert canonical_order(prompts,3)==[1,2,0,3]
    assert canonical_order(prompts,4)==[3,1,2,0]
    layout = attention_layout(2,[2,1,3])
    for i,cols in enumerate([[0],[0,1],[0,1,2],[0,1,2,3],[0,1,4],[0,1,5],[0,1,5,6],[0,1,5,6,7]]):
        assert layout[i].nonzero().flatten().tolist()==cols
    x = torch.tensor([[[0,1]],[[0,2]],[[0,3]]])
    p = brick_positions(x,[2,1,3])
    torch.testing.assert_close(p[:,0,2:],torch.tensor([[4,5,4,4,5,6]]).expand(3,-1))
    reserved = attention_layout(2,[2,1,3],padding=5)
    with_intruder = attention_layout(2,[2,1,3,4],padding=1)
    assert reserved.shape==with_intruder.shape==(13,13)
    torch.testing.assert_close(reserved[:8],with_intruder[:8])
    # Dense masked attention exactly equals a standalone forward for each branch.
    z = torch.randn(8,8,generator=torch.Generator().manual_seed(0),dtype=torch.float64)
    values = torch.randn(8,3,generator=torch.Generator().manual_seed(1),dtype=torch.float64)
    merged = torch.softmax(z.masked_fill(~layout,-torch.inf),dim=1)@values
    for lo,hi in ((2,4),(4,5),(5,8)):
        keep = [0,1,*range(lo,hi)]
        sub = z[keep][:,keep].tril().masked_fill(~torch.ones((len(keep),len(keep)),dtype=torch.bool).tril(),-torch.inf)
        independent = torch.softmax(sub,dim=1)@values[keep]
        torch.testing.assert_close(merged[lo:hi],independent[2:])
    print('PASS independent masked attention, causal isolation and reset multimodal position indices',flush=True)


def packed_inputs(model, ids, bind, pad_id, reference_count=None):
    if PADDED:
        image = model.config.image_token_id
        split = max(i for i,value in enumerate(ids[0]) if value==image)+1
        assert all(row[:split]==ids[0][:split] for row in ids)
    else:
        split = regular.joint.ref.common(ids)
    head = ids[0][:split]
    suffixes = [row[split:] for row in ids]
    sizes = [len(x) for x in suffixes]
    hidden_reserve = 0
    if PADDED:
        hidden_reserve = RESERVE - sum(sizes[(reference_count or len(sizes)):])
        assert hidden_reserve>=0
    batch = bind(head+[a for suffix in suffixes for a in suffix]+[pad_id]*hidden_reserve)
    assert batch['input_ids'].shape[-1]==split+sum(sizes)+hidden_reserve
    core = model.model
    head_ids = batch['input_ids'][:,:split]
    pos, _ = core.get_rope_index(input_ids=head_ids,image_grid_thw=batch['image_grid_thw'])
    positions = brick_positions(pos,sizes)
    if hidden_reserve:
        positions = torch.nn.functional.pad(positions,(0,hidden_reserve),value=0)
    mask = attention_layout(split,sizes,head_ids.device,padding=hidden_reserve)
    batch['attention_mask'] = torch.zeros_like(mask,dtype=model.dtype).masked_fill(~mask,torch.finfo(model.dtype).min)[None,None]
    batch['position_ids'] = positions
    output_indices = head_ids.new_tensor(np.cumsum(sizes)+split-1)
    return batch,output_indices


def score_tokens(backend, hidden):
    ids = (backend.yes_id,backend.no_id)
    head = backend.model.get_output_embeddings()
    bias = None if head.bias is None else head.bias[list(ids)]
    weight = head.weight[list(ids)]
    if FP32_HEAD:
        hidden,weight = hidden.float(),weight.float()
        bias = None if bias is None else bias.float()
    logits = torch.nn.functional.linear(hidden,weight,bias)
    return torch.softmax(logits,dim=-1)[:,0].float()


@torch.inference_mode()
def score(backend, arm, images, prompts, reference_count=None):
    model = backend.model
    if arm in ('BATCH','SINGLE'):
        used = prompts[:1] if arm=='SINGLE' else prompts
        messages = [[dict(role='user',content=[*[dict(type='image',image=x) for x in images],
                                                dict(type='text',text=text)])] for text in used]
        processor = backend.processor
        processor.tokenizer.padding_side='left'
        batch = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                   return_dict=True,return_tensors='pt',padding=True).to(backend.device)
        visual = int((batch['input_ids']==model.config.image_token_id).sum())
        fused = model.model(**batch,use_cache=False).last_hidden_state[:,-1]
        answer = score_tokens(backend,fused).cpu().tolist()
    else:
        visual, ids, bind = regular.joint.encode_views(backend,images,prompts)
        if arm=='CACHE':
            split = regular.joint.ref.common(ids)
            assert ids[0][:split].count(model.config.image_token_id)==visual
            answer = regular.expit(regular.joint.ref.binary(backend,bind(ids[0][:split]),[a[split:] for a in ids])).tolist()
        else:
            order = canonical_order(ids,reference_count or len(ids)) if CANONICAL else list(range(len(ids)))
            batch, indices = packed_inputs(model,[ids[i] for i in order],bind,
                                          backend.processor.tokenizer.pad_token_id,reference_count)
            inverse = indices.new_tensor(np.argsort(order))
            hidden = model.model(**batch,use_cache=False).last_hidden_state[0,indices[inverse]]
            answer = score_tokens(backend,hidden).cpu().tolist()
    return answer,visual


def timed(backend, arm, images, texts):
    torch.cuda.synchronize(backend.device)
    a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start = perf_counter()
    a.record()
    probabilities,visual = score(backend,arm,images,texts)
    b.record()
    torch.cuda.synchronize(backend.device)
    return dict(p=probabilities,visual=visual,seconds=perf_counter()-start,stream_seconds=a.elapsed_time(b)/1000)


def worker(item):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    start = perf_counter()
    manifest = read(regular.OUT/'evidence_seal.json')
    d,v = item.parent.parent.name,item.parent.name
    pin = manifest['units'][str(item)]
    assert sha(item)==pin and not manifest['GT_open_attempts'] and manifest['parity']
    maker = read(item)
    proof = item.with_name('scores.json')
    assert sha(proof)==maker['scores']
    groups = {r['source']:r for r in read(proof)}
    plan = regular.OUT/'plans'/d/(v+'.json')
    assert sha(plan)==maker['plan']
    record = read(plan)
    f,h = record['source']
    assert sha(Path(f))==h
    source = read(Path(f))
    _,_,_,target,md,obs,_,_ = regular.archive.bank(source['unit'])
    folder = OUT/d/v
    folder.mkdir(parents=True,exist_ok=True)
    result_file = folder/'timing.json'
    receipt = folder/'sealed.json'
    if receipt.exists():
        r = read(receipt)
        assert r['source']==pin and r['timing_sha']==sha(result_file) and not r['GT_open_attempts']
        return
    video = md['videos'][v]
    boxes = np.asarray([row.split(',')[2:6] for row in video['lines']],float)
    queries = md['episodes']
    history = []
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    teacher = regular.parent.probe.full.run.raw.IncrementalTeacher(regular.parent.probe.full.run.cold.kd.ROOT,
                                               [],folder/'teacher.sqlite',pf_mode='FACE_V6')
    teacher.set_videos([spec])
    backend = teacher.backend
    rows = []
    previous = 0
    for i,(slot,_) in enumerate(record['selected']):
        if i%16 or slot not in groups:
            continue
        x = groups[slot]
        frame,q,k,view,_ = source['paid'][slot]
        assert (frame,q,k)==(x['t'],x['q'],x['track'])
        current = np.searchsorted(obs[:,0],frame,side='right')
        history.extend(dict(frame_id=int(t),track_id=int(tid),bbox_xywh=box.tolist())
                       for (t,tid),box in zip(obs[previous:current],boxes[previous:current],strict=True))
        previous = current
        teacher.set_videos([spec])
        begin = perf_counter()
        images, prompts = None, []
        for j,identifier,_ in x['probabilities']:
            e = queries[j]
            key,px,prompt,info = teacher.prepare(dict(target=target,video_id=v,frame_id=frame,track_id=k,view=view,
                                              query_id=e['expression_id'],query_text=e['query_text']))
            assert identifier==key and info['input']['visual']==x['visual'] and max(info['clip']['causal_frames'])<=frame
            if images is None:
                images=px
            prompts.append(prompt)
        prepare_seconds = perf_counter()-begin
        probes = {}
        if not rows:
            baseline,_ = score(backend,'PACK',images,prompts)
            permuted,_ = score(backend,'PACK',images,prompts[::-1])
            unrelated,_ = score(backend,'PACK',images,[*prompts,'Is the highlighted object a giraffe? Answer Yes or No.'],
                                 reference_count=len(prompts))
            independent = backend.forward([images]*len(prompts),prompts)
            probes = dict(reverse=np.abs(np.array(baseline)-permuted[::-1]).tolist(),
                          appended=np.abs(np.array(baseline)-unrelated[:-1]).tolist(),
                          exact_model=np.abs(np.array(baseline)-[a['yes_probability'] for a in independent]).tolist())
            if CANONICAL:
                foil,_ = score(backend,'PACK',images,[*prompts,'Is the highlighted object a bus? Answer Yes or No.'],
                               reference_count=len(prompts))
                probes['reserved_text_swap'] = np.abs(np.array(foil[:-1])-unrelated[:-1]).tolist()
            probes['passes_025'] = max(probes['reverse']+probes['appended']+probes.get('reserved_text_swap',[]))<=.025
            print('FIRST_GROUP_CHECKS',probes,flush=True)
            # Finish setup for each timed arm before taking the first recorded sample.
            for arm in MODES:
                score(backend,arm,images,prompts)
        timings = {a:[] for a in MODES}
        for j in range(2):
            pivot = (len(rows)+j+i//16)%len(MODES)
            order = MODES[pivot:]+MODES[:pivot]
            if j:
                order = order[::-1]
            for arm in order:
                timings[arm].append(timed(backend,arm,images,prompts))
        assert all(m['visual']==timings['SINGLE'][0]['visual']*(len(prompts) if a=='BATCH' else 1)
                   for a,ms in timings.items() for m in ms)
        readings = [s[-1] for s in x['probabilities']]
        errors = {a:np.abs(np.asarray(ms[0]['p'])-readings[:len(ms[0]['p'])]).tolist() for a,ms in timings.items()}
        rows.append(dict(slot=slot,frame=frame,track=k,n=len(prompts),timings=timings,
                         prepare_seconds=prepare_seconds,original_diff=errors,causal_probes=probes))
        backend.check_versions()
    assert len(rows)==len(maker['measurement']) and not guard
    frozen = teacher.close()
    assert frozen['backend_unmodified'] and not frozen['cache_hits']
    write(result_file,rows)
    write(receipt,dict(source=pin,rows=len(rows),timing_sha=sha(result_file),protocol=sha(PROTOCOL),
                GT_open_attempts=0,device=os.environ['CUDA_VISIBLE_DEVICES'],teacher=frozen,
                wall_seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(backend.device)))
    print('SEALED',d,v,len(rows),flush=True)


def launch():
    guard = gaze.generation_guard()
    contract()
    source = regular.OUT/'evidence_seal.json'
    manifest = read(source)
    assert not manifest['GT_open_attempts'] and manifest['parity']
    cases = [Path(f) for f,h in manifest['units'].items() if sha(Path(f))==h]
    assert len(cases)==8
    snap = regular.parent.probe.full.run.cold.snapshot()
    available = [g for g,z in sorted(snap.items(),key=lambda x:len(x[1]['jobs']))
                 if 'A800' in z['name'] and int(z['memory.free'])>=30*1024]
    assert available
    assigned = {a:cases[i::len(available)] for i,a in enumerate(available)}
    write(OUT/'admission.json',dict(snapshot=snap,assignment={g:list(map(str,files)) for g,files in assigned.items()}))
    log_root = OUT/'logs'
    log_root.mkdir(exist_ok=True)

    def execute(job):
        gpu,files = job
        for file in files:
            d,v = file.parent.parent.name,file.parent.name
            assert int(regular.parent.probe.full.run.cold.snapshot()[gpu]['memory.free'])>=30*1024
            with (log_root/f'{d}_{v}.log').open('a') as log:
                extra = ['--canonical'] if CANONICAL else ['--padded'] if PADDED else ['--fp32'] if FP32_HEAD else []
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',str(file),*extra],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)
    start = perf_counter()
    with ThreadPoolExecutor(len(available)) as pool:
        list(pool.map(execute,assigned.items()))
    units = {}
    for p in cases:
        f = OUT/p.parent.parent.name/p.parent.name/'sealed.json'
        z = read(f)
        assert (z['source']==manifest['units'][str(p)] and z['protocol']==sha(PROTOCOL) and not z['GT_open_attempts']
                and z['timing_sha']==sha(f.with_name('timing.json')))
        units[str(f)] = sha(f)
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),GT_open_attempts=0,wall_seconds=perf_counter()-start))


def report():
    guard = gaze.generation_guard()
    s = OUT/'before_GT.json'
    master = read(s)
    assert not master['GT_open_attempts']
    rows, units, repairs = [], {}, []
    for f,h in master['units'].items():
        p = Path(f)
        assert sha(p)==h
        z = read(p)
        file = p.with_name('timing.json')
        assert not z['GT_open_attempts'] and z['timing_sha']==sha(file)
        records = read(file)
        rows.extend(records)
        if FP32_HEAD:
            old = BASE_OUT/p.parent.parent.name/p.parent.name/'timing.json'
            old_receipt = read(old.with_name('sealed.json'))
            assert old_receipt['timing_sha']==sha(old)
            for before,after in zip(read(old),records,strict=True):
                assert before['slot']==after['slot']
                repairs.extend(zip(before['timings']['PACK'][0]['p'],after['timings']['PACK'][0]['p'],strict=True))
        units[z['device']] = z
    assert len(rows)==59 and not guard
    p = np.array([v for r in rows for v in np.abs(np.asarray(r['timings']['PACK'][0]['p'])-r['timings']['BATCH'][0]['p'])])
    check = dict(n=len(p),mean=float(p.mean()),p99=float(np.quantile(p,.99)),max=float(p.max()))
    summary = {}
    for a in MODES:
        r = [x for q in rows for x in q['timings'][a]]
        wall = [y['seconds'] for y in r]
        prep = mean(q['prepare_seconds'] for q in rows)
        summary[a] = dict(visual=mean(x['visual'] for x in r),wall=mean(wall),median_wall=median(wall),
                          stream_seconds=mean(y['stream_seconds'] for y in r),with_prepare=mean(wall)+prep)
    ratio = summary['BATCH']['with_prepare']/summary['PACK']['with_prepare']
    single = summary['PACK']['with_prepare']/summary['SINGLE']['with_prepare']
    isolation = [dict(reverse=max(x['reverse']),appended=max(x['appended']),
                      reserved_text_swap=max(x.get('reserved_text_swap',[0.])),passes=x['passes_025']
                            if 'passes_025' in x else max(x['reverse']+x['appended'])<=.025)
                 for row in rows if (x := row['causal_probes'])]
    assert len(isolation)==8
    isolation_passes = sum(r['passes'] for r in isolation)
    pack_valid = check['mean']<=.015 and check['p99']<=.075 and isolation_passes==8
    status = dict(parity=pack_valid,speedup=ratio,ratio_single=single,admit=pack_valid and ratio>=1.2,near_single=single<=1.15)
    result = dict(seal=sha(s),gpu_units=units,answers=len(p),groups=len(rows),timing=summary,
                  probability_diff=check,isolation=isolation,status=status,wall=master['wall_seconds'],GT_open_attempts=0,
                  future_frames=0,max_peak_bytes=max(u['peak_bytes'] for u in units.values()))
    if repairs:
        a,b = np.asarray(repairs).T
        result['readout_repair'] = dict(mean_diff=float(np.abs(a-b).mean()),max_diff=float(np.abs(a-b).max()),
                    decision_changes={str(k):int(((a>=k)!=(b>=k)).sum()) for k in (.1,.5,.9)})
    write(PUBLIC/(NAME+'.json'),result)
    text = [
        '# 同视觉注视的独立后缀打包',
        f'八个 KITTI 方向–视频单元，共 {len(rows)} 个原注视点和 {len(p)} 个独立答复。'
        f'普通独立批处理与打包的概率绝对差均值 {check["mean"]:.5f}，p99 {check["p99"]:.5f}。'
        f'问题倒序和增加干扰问题的逐单元复核通过 {isolation_passes}/8。'
        f'计入共用画面准备后，普通批处理相对打包的耗时比为 **{ratio:.3f}×**，打包耗时为单个问题的 **{single:.3f}×**。',
        table(['方案','平均视觉 token','平均评分秒','评分中位秒','GPU 流时间秒','含共用画面准备秒'],
              [[a,*m.values()] for a,m in summary.items()]),
        f'等预算开销准入 {status["admit"]}，接近单槽成本 {status["near_single"]}。'
        f'峰值显存 {result["max_peak_bytes"]/2**30:.3f} GiB。每组每臂两次独立计时，加载和 warm-up 单独记录。'
        '冻结权重哈希一致，目标 GT 打开为 0，未使用未来帧。官方 HOTA 维持此前结果。',
        f'[预登记]({NAME}_PROTOCOL.md) · [结果与封存散列]({NAME}.json)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print(status,check,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','worker','launch','report'))
    cli.add_argument('case',type=Path,nargs='?')
    cli.add_argument('--fp32',action='store_true')
    cli.add_argument('--padded',action='store_true')
    cli.add_argument('--canonical',action='store_true')
    args = cli.parse_args()
    if args.fp32 or args.padded or args.canonical:
        FP32_HEAD=True
        CANONICAL=args.canonical
        PADDED=args.padded or CANONICAL
        variant = 'canonical' if CANONICAL else 'padded' if PADDED else 'fp32'
        NAME = f'face_kitti_packed_fixation_{variant}_20261204'
        OUT = Path('/dev/shm')/NAME
        PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
    if args.stage=='worker':
        worker(args.case)
    else:
        globals()[args.stage]()
