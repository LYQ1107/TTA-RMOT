"""Buy two frozen responses for each sealed paid-slot substitution pair."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_residual_paid_support as plan
from scripts.a800_face_causal_cold import snapshot
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_visual_credit_validation import recording

NAME = 'face_residual_paid_witness_20261203'
OUT = plan.OUT.with_name(NAME)
MODULE = 'scripts.a800_face_residual_paid_witness'
gaze,read,sha,write = plan.gaze, plan.read, plan.sha, plan.write
FPS_STEP = {'KITTI-V2': 1, 'Dance': 2, 'SportsMOT': 3}
KEYS = ('matched','strong_yes','true_confirmed','false_confirmed','Brier')


def request(target,video,frame,q,track):
    return dict(target=target,video_id=video,frame_id=frame,track_id=track,
                **{k:q[k] for k in ('query_text','query_id','view')})


def acquire(source, digest, teacher):
    guard = gaze.generation_guard()
    begin = perf_counter()
    source=Path(source)
    assert sha(source)==digest
    spec=read(source)
    assert not spec['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in spec['sealed_plan'].items())
    d,v,target=(spec[k] for k in ('direction','video','target'))
    out=OUT/d/v
    seal=out/'sealed.json'
    if seal.exists():
        cached=read(seal)
        assert cached['plan']==digest and sha(seal.with_name('answers.json'))==cached['answers']
        assert not cached['GT_open_attempts']
        return str(seal),sha(seal)
    answers=[]
    usage=defaultdict(float)
    bank=gaze.subset_metadata(target,v)['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=[[float(z) for z in line.split(',')[2:6]] for line in bank['lines']]
    book=read(Path(spec['clock']))
    history=[]
    video=dict(target=target,video_id=v,image_root=bank['image_root'],observations=history,
               image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',delta=FPS_STEP[target])
    start=0
    for job in spec['nominees']:
        frame=job['frame']
        last=int(np.searchsorted(obs[:,0],frame,side='right'))
        history.extend(dict(frame_id=int(t),track_id=int(k),bbox_xywh=boxes[j])
                       for j,(t,k) in enumerate(obs[start:last],start))
        start=last
        teacher.set_videos([video])
        old=book[job['cost_donor']]
        old_id,old_images,_,old_info=teacher.prepare(old)
        pair=[request(target,v,frame,job['query'],track) for track in job['candidate_ids']]
        prepared=[teacher.prepare(a) for a in pair]
        prepared_ids=[u[0] for u in prepared]
        sizes=[im.size for im in old_images]
        assert plan.route(old)==(job['view'],job['route']) and old['frame_id']==frame
        assert max(old_info['clip']['causal_frames'])<=frame
        for meta in prepared:
            _,images,_,info=meta
            assert [im.size for im in images]==sizes and info['clip']['route']==job['route']
            assert max(info['clip']['causal_frames'])<=frame
        images,prompts=map(list,zip(*[(p[1],p[2]) for p in prepared],strict=True))
        scored=teacher.backend.forward(images,prompts)
        assert len(scored)==2 and scored[0]['visual_tokens']==scored[1]['visual_tokens']
        assert all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in scored)
        usage['samples']+=len(scored)
        usage['visual_tokens']+=sum(a['visual_tokens'] for a in scored)
        usage['language_tokens']+=sum(a['language_tokens'] for a in scored)
        usage['forward_seconds']+=scored[0]['batch_forward_seconds']
        usage['peak_allocated_bytes']=max(usage['peak_allocated_bytes'],scored[0]['allocated_peak_bytes'])
        usage['exact_donor_request']+=old_id==old['key']
        answers.append(dict(job,probability=[a['yes_probability'] for a in scored],
                            forward_seconds=scored[0]['batch_forward_seconds'],
                            vision_tokens=[a['visual_tokens'] for a in scored],
                            language_tokens=[a['language_tokens'] for a in scored],
                            image_dims=sizes,original_key=old['key'],donor_exact=old_id==old['key'],
                            donors_visual=images_sha(old_images),request_keys=prepared_ids,
                            image_sha=[images_sha(batch) for batch in images],
                            causal_frames=[a[3]['clip']['causal_frames'] for a in prepared]))
    assert not guard and len(answers)==len(spec['nominees'])
    write(seal.with_name('answers.json'),answers)
    write(seal,dict(plan=digest,answers=sha(seal.with_name('answers.json')),cost=dict(usage),
                    pairs=len(answers),gpu=os.environ['CUDA_VISIBLE_DEVICES'],wall=perf_counter()-begin,
                    GT_open_attempts=0))
    return str(seal),sha(seal)


def worker(lane, *, output=OUT, source=None, acquire_unit=acquire):
    from scripts.a800_face_causal_pareto_kd import configure, ROOT
    from scripts.a800_face_raw_reuse import IncrementalTeacher

    configure()
    guard=gaze.generation_guard()
    source=source or plan.OUT/'before_GT.json'
    admission=read(output/'admission.json')
    assert admission['plan']==sha(source)
    work=admission['lanes'][lane]
    teacher=IncrementalTeacher(ROOT,[],output/f'lane_{lane}_observations.sqlite',pf_mode='FACE_V6')
    receipts=dict(acquire_unit(f,h,teacher) for f,h in work)
    frozen=teacher.backend.seal_frozen()
    close=teacher.close()
    assert frozen['final_parameter_sha256']==close['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    assert close['backend_unmodified'] and not close['cache_hits'] and not guard
    write(output/f'lane_{lane}.json',dict(receipts=receipts,proof=frozen,engine=close,
                                       source=sha(output/'admission.json'),GT_open_attempts=0))
    print('SEALED LANE',lane,len(receipts),flush=True)


def launch(*, output=OUT, source=None, module=MODULE, expected_pairs=532):
    guard=gaze.generation_guard()
    source=source or plan.OUT/'before_GT.json'
    manifest=read(source)
    assert not manifest['GT_open_attempts'] and len(manifest['units'])==148
    if (output/'before_GT.json').exists():
        return
    todo=[]
    all_units={}
    for f,h in manifest['units'].items():
        assert sha(Path(f))==h
        a=read(Path(f))
        n=len(a['nominees'])
        if n:
            todo.append((n,f,h))
        all_units[f] = n
    assert sum(all_units.values())==expected_pairs
    if not todo:
        assert not guard
        write(output/'before_GT.json',dict(plan=sha(source),proofs={},units={},coverage=all_units,
                                          wall=0.,GT_open_attempts=0))
        return
    census=snapshot()
    candidates=[gpu for gpu,z in census.items() if 'A800' in z['name'] and int(z['memory.free'])>=24*1024]
    candidates.sort(key=lambda gpu:(len(census[gpu]['jobs']),int(census[gpu]['utilization.gpu']),
                                    -int(census[gpu]['memory.free']),int(gpu)))
    assert candidates
    lanes={gpu:[] for gpu in candidates}
    count=dict.fromkeys(candidates,0)
    for n,f,h in sorted(todo,reverse=True):
        lane=min(candidates,key=lambda g:count[g])
        lanes[lane].append((f,h))
        count[lane]+=n
    lanes={gpu:jobs for gpu,jobs in lanes.items() if jobs}
    admission=output/'admission.json'
    if not admission.exists():
        write(admission,dict(lanes=lanes,snapshot=census,plan=sha(source),memory_fraction=.14))
    admission_data=read(admission)
    assert admission_data['plan']==sha(source)
    clock=perf_counter()

    def execute(lane):
        with (output/f'lane_{lane}.log').open('a') as handle:
            subprocess.run([sys.executable,'-u','-m',module,'worker',lane],check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=lane),
                           stdout=handle,stderr=subprocess.STDOUT)

    outstanding=[gpu for gpu in admission_data['lanes'] if not (output/f'lane_{gpu}.json').exists()]
    if outstanding:
        assert all(gpu in candidates for gpu in outstanding)
        with ThreadPoolExecutor(len(outstanding)) as pool:
            list(pool.map(execute,outstanding))
    pins={}
    proofs={}
    for gpu in admission_data['lanes']:
        receipt=output/f'lane_{gpu}.json'
        got=read(receipt)
        assert not got['GT_open_attempts'] and got['source']==sha(admission)
        proofs[str(receipt)]=sha(receipt)
        pins.update(got['receipts'])
    assert not guard and len(pins)==len(todo)
    assert sum(read(Path(f))['pairs'] for f in pins)==expected_pairs
    write(output/'before_GT.json',dict(plan=sha(source),proofs=proofs,units=pins,coverage=all_units,
                                   wall=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED',len(pins),'videos and',expected_pairs,'pairs',flush=True)


def outcome(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    path=Path(f)
    assert sha(path)==h
    seal=read(path)
    payload=path.with_name('answers.json')
    assert not seal['GT_open_attempts'] and sha(payload)==seal['answers']
    d,v=path.parent.parts[-2:]
    target=gaze.PAIRS[d][1]
    meta=gaze.subset_metadata(target,v)
    y=truth(meta,target,v)
    o={tuple(a):i for i,a in enumerate(meta['videos'][v]['observations'])}
    q={e['expression_id']:i for i,e in enumerate(meta['episodes'])}
    rows=[]
    for a in read(payload):
        track=a['candidate_ids']
        target_q=q[a['query']['query_id']]
        true=np.array([y[target_q,o[a['frame'],tr]] for tr in track],bool)
        p=np.asarray(a['probability'])
        yes=p>=.8
        groups=np.array([true,yes,true&yes,~true&yes,(p-true)**2]).T
        rows.append(dict(true=true.tolist(),teacher=p.tolist(),metrics=groups.tolist(),frame=a['frame'],
                         query=a['query']['query_id'],track=track,same_query=a['same_query'],route=a['route']))
    return f'{d}/{v}',dict(rows=rows,cost=seal['cost'],seal=h,wall=seal['wall'],gpu=seal['gpu'])


def evaluate():
    before=OUT/'before_GT.json'
    roster=read(before)
    assert not roster['GT_open_attempts'] and roster['plan']==sha(plan.OUT/'before_GT.json')
    assert all(sha(Path(f))==h for f,h in roster['proofs'].items())
    with ThreadPoolExecutor(8) as pool:
        all_rows=dict(pool.map(outcome,roster['units'].items()))
    data={}
    for d,(_,target) in gaze.PAIRS.items():
        result=defaultdict(list)
        for address,z in all_rows.items():
            group,v=address.split('/')
            if group!=d:
                continue
            result[recording(v) if target=='SportsMOT' else v].extend(z['rows'])
        per_cluster=np.array([np.sum([a['metrics'] for a in rows],axis=0) for rows in result.values()])
        groups_n=np.array([len(rows) for rows in result.values()])
        point=per_cluster.sum(0)/groups_n.sum()
        delta=point[1]-point[0]
        interval=None
        if target!='KITTI-V2':
            n=len(groups_n)
            draws=np.random.RandomState(0).randint(n,size=(2000,n))
            sampled=per_cluster[draws].sum(1)/groups_n[draws].sum(1)[:,None,None]
            interval=dict(zip(KEYS,np.quantile(sampled[:,1]-sampled[:,0],[.025,.975],axis=0).T.tolist(),strict=True))
        data[d]=dict(clusters=len(groups_n),pairs=int(groups_n.sum()),prior=dict(zip(KEYS,point[0].tolist(),strict=True)),
                     residual=dict(zip(KEYS,point[1].tolist(),strict=True)),
                     delta=dict(zip(KEYS,delta.tolist(),strict=True)),ci95=interval)
    gates={d:dict(matched=data[d]['ci95']['matched'][0]>0,
                  confirmed=data[d]['ci95']['true_confirmed'][0]>0,
                  false_confirmed=data[d]['delta']['false_confirmed']<=0) for d in ('C3','C4')}
    gate=all(all(x.values()) for x in gates.values())
    prices=defaultdict(lambda:defaultdict(float))
    for address,z in all_rows.items():
        d=address.split('/')[0]
        for k,n in z['cost'].items():
            if k=='peak_allocated_bytes':
                prices[d][k]=max(prices[d][k],n)
            else:
                prices[d][k]+=n
    assert sum(q['pairs'] for q in data.values())==532 and sum(z['samples'] for z in prices.values())==1064
    rows=[[d,a,z['pairs'],z['clusters'],*[z[a][k] for k in KEYS]] for d,z in data.items() for a in ('prior','residual')]
    ci=[[d,k,z['delta'][k],z['ci95'][k] if z['ci95'] is not None else None] for d,z in data.items() for k in KEYS]
    report=['# 同付费时钟的榜外候选实测核验',
            f'准入 {gate}。全 148 单元和 3,506 表达纳入计划，其中 532 个配对可核验。两候选各做一次冻结前向，共 1,064 次。',
            table(['方向','提名','对','物理录像簇','真匹配','强肯定','确认且真','确认但假','Brier'],rows),
            table(['方向','指标','榜外检索减原先','95% 配对录像区间'],ci),
            f"两臂视路、尺寸及实测视觉 token 逐对相同。答复先封存，GT 只用于离线匹配。并行核验阶段 {roster['wall']:.2f} 秒，原名单保持。",
            table(['方向','前向','视觉 token','语言 token','前向秒','峰值 GiB','旧输入 key 可复现'],
                  [[d,p['samples'],p['visual_tokens'],p['language_tokens'],p['forward_seconds'],p['peak_allocated_bytes']/2**30,
                    p['exact_donor_request']] for d,p in sorted(prices.items())]),
            f'[实验规程]({NAME}_PROTOCOL.md) · [逐对答复、正式区间和确认门槛]({NAME}.json)']
    write(plan.retrieval.PUBLIC/(NAME+'.json'),dict(available=roster['coverage'],source=sha(before),metrics=data,units=all_rows,
                 gates=gates,pass_gate=gate,cost={d:dict(a) for d,a in prices.items()},GT_open_attempts=0))
    (plan.retrieval.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print('RESULT',gates,data,flush=True)


def quota():
    """Compare paired measured candidates with the same video-level acceptance count."""
    source=plan.retrieval.PUBLIC/(NAME+'.json')
    funded=read(source)
    assert funded['source']==sha(OUT/'before_GT.json')
    by_direction=defaultdict(lambda:defaultdict(list))
    reciprocal=('prior_count','residual_count')
    scoped=defaultdict(lambda:defaultdict(list))
    for address,video in funded['units'].items():
        d,v=address.split('/')
        target=gaze.PAIRS[d][1]
        group=recording(v) if target=='SportsMOT' else v
        measured=video['rows']
        p=np.array([r['teacher'] for r in measured])
        keys=[(r['frame'],r['query'],r['track']) for r in measured]
        y=np.array([r['true'] for r in measured])
        n=(p>=.8).sum(axis=0)
        result=np.zeros((2,3),int)
        for mode,m in enumerate(n):
            result[mode,0]=m
            for arm in (0,1):
                order=sorted(range(len(y)),key=lambda j:(-p[j,arm],*keys[j][:2],keys[j][2][arm]))
                result[mode,1+arm]=int(y[order[:m],arm].sum())
        by_direction[d][group].append(result)
        for pair in measured:
            label='same_query' if pair['same_query'] else 'other_query_same_route'
            scoped[d][label].append(pair)
    quota_stats={}
    for d,groups in by_direction.items():
        values=np.asarray([np.sum(rows,axis=0) for rows in groups.values()])
        total=values.sum(0)
        bounds={}
        if gaze.PAIRS[d][1]!='KITTI-V2':
            count=len(values)
            draws=np.random.RandomState(0).randint(count, size=(2000,count))
            sampled=values[draws].sum(axis=1)
            rate=np.divide(sampled[:,:,2]-sampled[:,:,1],np.maximum(1,sampled[:,:,0]))
            bounds=dict(zip(reciprocal,np.quantile(rate,[.025,.975],axis=0).T.tolist(),strict=True))
        quota_stats[d]={arm:dict(shared_count=int(n),prior_TP=int(a),residual_TP=int(b),
                                prior_FP=int(n-a),residual_FP=int(n-b),
                                tp_rate_diff_ci95=bounds.get(arm))
                        for arm,(n,a,b) in zip(reciprocal,total,strict=True)}
    scopes={}
    for d,kinds in scoped.items():
        scopes[d]={}
        for group,rows in kinds.items():
            # Columns match those from the main sealed paired evaluation.
            z=np.sum([p['metrics'] for p in rows],axis=0)
            scopes[d][group]=dict(pairs=len(rows),matched=z[:,0].astype(int).tolist(),
                                  true_confirmed=z[:,2].astype(int).tolist(),
                                  false_confirmed=z[:,3].astype(int).tolist())
    result=dict(source=sha(source),shared_video_counts=quota_stats,query_scopes=scopes)
    write(plan.retrieval.PUBLIC/(NAME+'_QUOTA.json'),result)
    a=[[d,k,*[r[f] for f in ('shared_count','prior_TP','residual_TP','prior_FP','residual_FP','tp_rate_diff_ci95')]]
       for d,z in sorted(quota_stats.items()) for k,r in z.items()]
    b=[[d,k,*[r[f] for f in ('pairs','matched','true_confirmed','false_confirmed')]]
       for d,z in sorted(scopes.items()) for k,r in z.items()]
    text=['# 核验反馈的固定人数归因',
          '事后校验。每个视频分别以原提名和新提名的 Yes≥.8 数量作为共同名额，按两边各自的真实答复概率填充。匹配标签仅用于计算最后的真确认和假确认。名额和视频排序使用完整封存结果。',
          table(['方向','人数捐赠','名额','原提名 TP','新提名 TP','原提名 FP','新提名 FP','真确认率差95%区间'],a),
          table(['方向','改问类型','配对数','可匹配 原/新','强确认真 原/新','强确认假 原/新'],b),
          f'[主实验及全部原始准入判据]({NAME}.md) · [机器输出]({NAME}_QUOTA.json)']
    (plan.retrieval.PUBLIC/(NAME+'_QUOTA.md')).write_text('\n\n'.join(text)+'\n')
    print('QUOTA',quota_stats,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('launch','worker','evaluate','quota'))
    parser.add_argument('lane',nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.lane)
    else:
        globals()[args.phase]()
