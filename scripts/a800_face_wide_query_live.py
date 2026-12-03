"""Run the sealed wide query schedule with frozen, independent tree answers."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os

import numpy as np
import torch

from flex_uda.teacher import peripheral_foveal_views as views
from flex_uda.teacher.teacher_cache import request_key
from scripts import a800_face_packed_clock_full as clock
from scripts import a800_face_shared_query_tree as tree
from scripts import a800_face_wide_query_scope as wide
from scripts.a800_face_measurement_tables import table

NAME = 'face_wide_query_live_20261204'
MODULE = 'scripts.a800_face_wide_query_live'
OUT = Path('/dev/shm')/NAME
PREVIOUS = clock.OUT
PUBLIC = clock.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
read, write, sha = clock.read, clock.write, clock.sha
archive, gaze, packed = clock.archive, clock.gaze, clock.packed


def prompt_for(request, episode, frame_size, original_template):
    """Reproduce the original renderer's text conditional on its verified pixel route."""
    text = episode['query_text']
    view, metadata, inputs = request['view'], request['clip'], request['input']
    route, tags = views.classify_semantic_cortical_route(text,view)
    assert route==metadata['route']
    x0,y0,x1,y1 = inputs['bbox']
    cx,cy = (x0+x1)/2/frame_size[0], (y0+y1)/2/frame_size[1]
    if route=='FOVEAL_CLEAN':
        prompt = original_template.format(coord=f'{cx:.3f} {cy:.3f}',sentence=text)
    elif route=='DORSAL_SPATIAL':
        court = bool(views._query_word_set(text) & views._COURT_PARTICIPANT_WORDS)
        if court:
            pos = 'left half of court/field' if cx<.45 else ('right half of court/field' if cx>.55 else 'center of court/field')
            template = views.PF_SPORTS_DUAL_PROMPT
        else:
            pos = 'left side of scene' if cx<.45 else ('right side of scene' if cx>.55 else 'center of scene')
            template = views.PF_SPATIAL_DUAL_PROMPT
        prompt = template.format(pos_cue=f'{pos} ({cx:.2f}, {cy:.2f})',expression=text)
    else:
        assert route=='DORSAL_EGO_KINEMATIC' and (tags['ent']>0)==(metadata['entity_sign']>0)
        prompt = views.PF_EGO_ROUTED_PROMPT.format(causal_cue=metadata['ego_info']['text'],expression=text)
    return request_key(dict(inputs,query=episode['expression_id'],prompt=prompt)),prompt


def plan(full):
    guard = gaze.generation_guard()
    ref = wide.OUT/'W64'/'scope.json'
    source = read(ref)
    assert len(source['units'])==148 and not source['GT_open_attempts']
    diagnostics = read(PUBLIC/(wide.NAME+'_W64_REACH.json'))
    assert diagnostics['scope_seal']==sha(ref)
    units,totals = {},Counter()
    reused = {}
    pilot_dir = OUT.with_name(NAME)
    pilot = read(pilot_dir/'evidence_seal.json') if full else None
    for f,h in source['units'].items():
        row = read(Path(f))
        d,v = row['key'].split('/')
        if not full and d not in ('C2','C5') and (d,v) not in wide.PILOT:
            continue
        assert sha(Path(f))==h and not row['GT_open_attempts']
        prior_f,prior_h = row['source']
        assert sha(Path(prior_f))==prior_h
        previous = PREVIOUS/'plans'/d/(v+'.json')
        assert sha(previous)==read(Path(prior_f))['plan']
        prior = read(previous)
        path = OUT/'plans'/d/(v+'.json')
        payload = {k:prior[k] for k in ('key','book','src','mid','calls','tokens','queries','GT_open_attempts')}
        write(path,dict(payload,prior=[str(previous),sha(previous)],scope=[f,h]))
        units[str(path)] = sha(path)
        totals.update({k:payload[k] for k in ('calls','tokens','queries')})
        original = pilot_dir/'evidence'/d/v/'sealed.json'
        if full and str(original) in pilot['units']:
            assert sha(original)==pilot['units'][str(original)]
            record = read(original)
            assert not record['GT_open_attempts'] and record['plan']==units[str(path)]
            assert record['scores']==sha(original.with_name('scores.json'))
            link = OUT/'evidence'/d/v
            link.parent.mkdir(parents=True,exist_ok=True)
            if not link.exists():
                link.symlink_to(original.parent,target_is_directory=True)
            assert sha(link/'sealed.json')==sha(original)
            reused[str(link/'sealed.json')] = sha(original)
    assert len(units)==(148 if full else 10) and not guard
    if full:
        assert pilot['passed'] and len(reused)==10
    write(OUT/'plan.json',dict(units=units,totals=totals,protocol=sha(PROTOCOL),source=sha(ref),
                              reused_pilot=reused,GT_open_attempts=0))
    print('ACTUAL W64 PLAN SEALED',len(units),dict(totals),'reused',len(reused),flush=True)


def acquire(file, proof, teacher, guard):
    begin = perf_counter()
    assert sha(file)==proof
    plan = read(file)
    d,v = plan['key'].split('/')
    root = OUT/'evidence'/d/v
    receipt = root/'sealed.json'
    scores = root/'scores.json'
    if receipt.exists():
        saved = read(receipt)
        assert saved['plan']==proof and saved['scores']==sha(scores) and not saved['GT_open_attempts']
        return
    paths = ('book','src','prior','scope')
    assert all(sha(Path(plan[x][0]))==plan[x][1] for x in paths) and not plan['GT_open_attempts']
    scope = Path(plan['scope'][0])
    spec = read(scope)
    address = scope.with_name('addresses.json')
    assert spec['address']==sha(address)
    selected = dict(read(address))
    z = read(Path(plan['src'][0]))
    paid = z['paid']
    book = read(Path(plan['book'][0]))
    _,_,_,target,md,obs,base,_ = archive.bank(z['unit'])
    video = md['videos'][v]
    boxes = np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    idx = {tuple(x):i for i,x in enumerate(obs)}
    history = []
    definition = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,image_offset=0,
                      extension='.jpg' if target=='SportsMOT' else '.png',
                      delta={'KITTI-V2':1,'Dance':2,'SportsMOT':3}[target])
    teacher.set_videos([definition])
    backend = teacher.backend
    replies,errors,timing = [],[],[]
    audited = {}
    cost = Counter()
    old = 0
    for i,(frame,q,track,view,answer) in enumerate(paid):
        begin_prepare = perf_counter()
        end = np.searchsorted(obs[:,0],frame,side='right')
        if end!=old:
            history.extend(dict(frame_id=int(t),track_id=int(k),bbox_xywh=b.tolist())
                           for (t,k),b in zip(obs[old:end],boxes[old:end],strict=True))
            teacher.set_videos([definition])
            old = end
        key,images,prompt,info = clock.prepare_for(teacher,md,v,target,frame,track,view,q)
        assert key==book[i]['key'] and info['clip']['causal_frames']==book[i]['causal_frames']
        shape = teacher.views.frame((target,v),frame)[0].size
        original = teacher.prompts['official_single']
        assert prompt_for(info,md['episodes'][q],shape,original)==(key,prompt)
        options = selected.get(i,[])
        pairs = [prompt_for(info,md['episodes'][p],shape,original) for p in options]
        route = info['clip']['route']
        if pairs and route not in audited:
            key_test,_,prompt_test,extra = clock.prepare_for(teacher,md,v,target,frame,track,view,options[0])
            assert (key_test,prompt_test)==pairs[0] and extra['input']['visual']==info['input']['visual']
            assert extra['clip']['causal_frames']==info['clip']['causal_frames']
            audited[route] = dict(frame=frame,slot=i,key=key_test)
        ready = perf_counter()
        if pairs:
            a = tree.timed(backend,'TREE',images,[prompt,*[p for _,p in pairs]])
        else:
            a = tree.timed(backend,'TREE',images,[prompt])
        errors.append(abs(a['p'][0]-answer))
        cost.update(calls=1,tokens=a['visual_tokens'],language=a['language_tokens'],packed=int(bool(pairs)),
                    new_queries=len(pairs),prepare_seconds=ready-begin_prepare,score_seconds=a['seconds'])
        if pairs:
            col = idx[frame,track]
            roles = [['REMOVE' if base[other,col] else 'ADD',0.] for other in options]
            replies.append(dict(t=frame,q=q,track=track,slot=i,roles=roles,frames=info['clip']['causal_frames'],
                                 probabilities=[[q,key,a['p'][0]],*[[other,k,ans] for other,(k,_),ans in
                                     zip(options,pairs,a['p'][1:],strict=True)]]))
        if i%64==0:
            control = tree.timed(backend,'TREE',images,[prompt])
            assert a['visual_tokens']==control['visual_tokens']
            cost.update(audit_forwards=1,audit_queries=1,audit_visual_tokens=control['visual_tokens'])
            timing.append(dict(slot=i,group=a['seconds'],single=control['seconds'],questions=len(a['p'])))
    backend.check_versions()
    assert not guard and cost['calls']==plan['calls'] and cost['tokens']==plan['tokens']
    assert cost['new_queries']==spec['planned']
    root.mkdir(parents=True,exist_ok=True)
    write(scores,replies)
    write(receipt,dict(plan=proof,scores=sha(scores),errors=errors,cost=cost,dispatch=timing,rendered_routes=audited,
                      seconds=perf_counter()-begin,peak=torch.cuda.max_memory_allocated(),
                      device=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))
    print('ACTUAL WIDE ANSWERS SEALED',d,v,cost['new_queries'],flush=True)


def evaluate(full):
    sealed = read(OUT/'evidence_seal.json')
    result = clock.official.evaluate(OUT,methods=clock.METHODS,expected_units=148 if full else 10,
                                     comparisons=[(arm,'BASE') for arm in clock.METHODS])
    with ProcessPoolExecutor(8) as pool:
        probes = list(pool.map(clock.verify_answers,sealed['units'].items()))
    quality = defaultdict(lambda:defaultdict(Counter))
    for d,record in probes:
        for role,row in record.items():
            quality[d][role].update(row)
    observations = [read(Path(f)) for f in sealed['units']]
    times = [i for x in observations for i in x['dispatch']]
    vals = result['metrics']['native']
    delta = {d:{arm:m['HOTA']-row['BASE']['HOTA'] for arm,m in row.items()} for d,row in vals.items()}
    gate = all(delta[d]['HOLD']>=.3 and delta[d]['HOLD_AT_BASE']>0 for d in ('C2','C5'))
    result.update(delta=delta,passed=gate,quality=quality,cost=sealed['cost'],parity=sealed['parity'],
                  prefix_inputs=[x['rendered_routes'] for x in observations],
                  timings=times,benchmark_wall=sealed['wall'],future_frames=0)
    suffix = NAME if full else NAME+'_PILOT'
    if full:
        result['earlier_pilot_seconds'] = read(OUT.with_name(NAME)/'evidence_seal.json')['wall']
        result['reused_pilot_units'] = len(read(OUT/'plan.json')['reused_pilot'])
    write(PUBLIC/(suffix+'.json'),result)
    metrics = [[d,*[row[arm]['HOTA'] for arm in ('BASE',*clock.METHODS)],delta[d]['HOLD']]
               for d,row in vals.items()]
    costs = [[d,x['calls'],x['tokens'],x['new_queries'],x['language'],x['prepare_seconds'],x['score_seconds']]
             for d,x in sorted(sealed['cost'].items())]
    tp = [[d,role,n['n'],n['positive'],n['high'],n['high_true'],n['low'],n['low_correct']]
          for d,r in quality.items() for role,n in r.items()]
    opening = (f'覆盖 {len(observations)} 个方向–视频，复用 {result["reused_pilot_units"]} 个已封存先导单元。'
               if full else f'覆盖 {len(observations)} 个方向–视频。继续全量的 KITTI 门槛{"通过" if gate else "未通过"}。')
    md = ['# 宽查询树的真实冻结答复与官方跟踪评测',opening,
          table(['方向','BASE',*clock.METHODS,'HOLD 减 BASE'],metrics),
          table(['方向','原视觉前向','视觉 token','额外答复','处理语言节点','准备秒','评分秒'],costs),
          table(['方向','提名','候选','GT 正','高置信肯定','真肯定','高置信否定','真否定'],tp),
          f'逐 64 个原付费槽取同卡对照。{len(times)} 个配对的组评分与单问时间分别为 '
          f'{sum(t["group"] for t in times):.3f} 与 {sum(t["single"] for t in times):.3f} 秒。'
          f'本阶段调度到封存墙钟 {sealed["wall"]:.2f} 秒，额外单问审计计入调度时间。'
          +(f'先导的独立调度壁钟 {result["earlier_pilot_seconds"]:.2f} 秒。' if full else '')+
          '原预算每个位置一份视觉输入。实际文本答复计算、额外审计及完整端到端速度分别计算。',
          '生成 GT 打开 0 次，0 未来帧。官评之前先封存全部输出。原付费答复保持，'
          '额外答复只在前缀树独立祖先路径上推理。权重前后 SHA 一致。',
          f'[预登记]({PROTOCOL.name}) · [完整指标]({suffix}.json)']
    (PUBLIC/(suffix+'.md')).write_text('\n\n'.join(md)+'\n')
    print('WIDE ACTUAL OFFICIAL',delta,'kit gate',gate,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','plan','launch','worker','predict','evaluate'))
    parser.add_argument('gpu',nargs='?')
    parser.add_argument('--full',action='store_true')
    args = parser.parse_args()
    full = args.full or bool(os.environ.get('FACE_WIDE_FULL'))
    if full:
        os.environ['FACE_WIDE_FULL'] = '1'
        OUT = OUT.with_name(OUT.name+'_full')
        PROTOCOL = PUBLIC/'face_wide_query_pair_20261204_FULL_PROTOCOL.md'
    expected = 148 if full else 10
    clock.NAME,clock.MODULE,clock.OUT,clock.PROTOCOL = NAME,MODULE,OUT,PROTOCOL
    clock.acquire = acquire
    if args.stage=='worker':
        clock.worker(args.gpu)
    elif args.stage=='launch':
        clock.launch(expected_units=expected)
    elif args.stage=='predict':
        clock.predict(expected_units=expected,use_video_ttl=True)
    elif args.stage=='plan':
        tree.contract()
        plan(full)
    elif args.stage=='evaluate':
        evaluate(full)
    else:
        tree.contract()
