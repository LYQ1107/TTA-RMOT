"""Matched real fixation pilot for persistent versus instantaneous roster inversions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os

import numpy as np
from scipy.stats import rankdata

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts import a800_face_entry_budget as archive
from scripts import a800_face_verdict_code as render
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_persistent_pair_fixation_20261203'
OUT = archive.OUT.with_name(NAME)
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
pilot = render.pilot
ARMS = ('DONOR','INSTANT','PERSISTENT')
EXTRA = {'C1':'dancetrack0004','C3':'v_00HRwkvvjtQ_c001'}


def pair_target(ids, ranks, history, q, blocked):
    """Compare each incumbency to each challenger on the same scores and track IDs."""
    first,second=np.where(history[-1][:,None]&~history[-1][None,:])
    if not len(first):
        return None
    allowed=np.array([(q,int(ids[i])) not in blocked and (q,int(ids[j])) not in blocked for i,j in zip(first,second,strict=True)])
    gap=(ranks[:,second]-ranks[:,first])
    latest=allowed & (gap[-1]>0)
    persistent=latest & np.all(gap>0,axis=0) & history[:,first].all(0) & (~history[:,second]).all(0)
    if not persistent.any():
        return None
    def pick(mask,values):
        subset=np.flatnonzero(mask)
        i=subset[np.lexsort((ids[second[subset]],ids[first[subset]],-values[subset]))[0]]
        return [int(ids[first[i]]),int(ids[second[i]])],float(values[i])
    immediate,ig=pick(latest,gap[-1]); intended,pg=pick(persistent,gap.min(0))
    if immediate==intended:
        return None
    return immediate,intended,ig,pg


def nominate(obs,base,margin, paid,queries,types,max_frame):
    book=defaultdict(list)
    for f,q,tr,view in paid:
        if f<=max_frame:
            book[f].append((q,tr,view))
    route={}
    for _,q,_,view in paid:
        route[q,view]=classify_semantic_cortical_route(queries[q]['query_text'],view)[0]
    frames=gaze.by_frame(obs)
    index={f:{int(obs[i,1]):int(i) for i in ix} for f,ix in frames.items() if f<=max_frame}
    selected=[]
    stages=Counter()
    prior_stamp=-10
    for f,m in sorted(book.items()):
        stages['paid_frames']+=1
        groups=defaultdict(list)
        for q,tr,view in m:
            groups[view,route[q,view]].append((q,tr))
        groups={key:vals for key,vals in groups.items() if len(vals)>=2}
        if not groups:
            continue
        stages['two_same_view_slots']+=1
        time = (f-3,f-2,f-1,f)
        common=sorted(set.intersection(*(set(index.get(t,{})) for t in time)))
        if len(common)<2:
            continue
        stages['continuous_candidates']+=1
        original={(q,tr) for q,tr,_ in m}
        possibilities=[]
        for (view,family), donors in sorted(groups.items()):
            for q in sorted({j for j,_ in donors}):
                category,_=intent(queries[q]['query_text']) if types is not None else (0,None)
                ids=np.array([k for k in common if not category or types[index[f][k]]==category],dtype=int)
                if len(ids)<2:
                    continue
                spans=np.array([[index[t][k] for k in ids] for t in time])
                # Rank on the full class-compatible current frame before extracting shared tracks.
                ranks=[]
                for i,t in enumerate(time):
                    relevant=frames[t] if not category else frames[t][types[frames[t]]==category]
                    score=(rankdata(margin[q,relevant])-.5)/len(relevant)
                    mapped=dict(zip(relevant,score,strict=True))
                    ranks.append([mapped[col] for col in spans[i]])
                marks=base[q,spans[:3]]
                proposal=pair_target(ids,np.array(ranks),marks,q,original)
                if proposal is None:
                    continue
                now,persist,ig,pg=proposal
                possibilities.append((-pg,q,persist,view,family,now,ig,donors[:2]))
        if not possibilities:
            continue
        stages['different_pairs']+=1
        if f-prior_stamp<5 or len(selected)>=16:
            continue
        risk,q,persist,view,family,now,ig,donors=min(possibilities)
        new={'DONOR':donors,'INSTANT':[(q,k) for k in now],'PERSISTENT':[(q,k) for k in persist]}
        selected.append(dict(frame=f,view=view,family=family,arms=new,instant_gap=ig,persistent_gap=-risk))
        prior_stamp=f
    return selected,dict(stages)


def contract():
    ids=np.array([2,4,10,20])
    s=np.array([[.15,.45,.7,.2],[.15,.45,.7,.2],[.15,.45,.7,.2],[.15,.45,.7,.9]])
    bits=np.tile([True,True,False,False],(3,1))
    assert pair_target(ids,s,bits,4,set())[:2]==([2,20],[2,10])
    assert pair_target(ids,s,bits,4,{(4,20)}) is None
    assert pair_target(ids,s,bits,4,{(4,2)})[:2]==([4,20],[4,10])
    print('PASS causal role persistence, minimum inversion, paid address exclusion and ties',flush=True)


def plan_one(item):
    name,pin=item
    guard=gaze.generation_guard()
    path=Path(name)
    assert sha(path)==pin
    z=read(path)
    assert not z['GT_open_attempts']
    d,v,_,target,md,obs,base,margin=archive.bank(z['unit'])
    types=typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else None
    paid=[(f,q,tr,view) for f,q,tr,view,_ in z['paid']]
    plan,scan=nominate(obs,base,margin,paid,md['episodes'],types,int(obs[:,0].max()))
    prefix,_=nominate(obs,base,margin,paid,md['episodes'],types,z['cut'])
    assert prefix==[r for r in plan if r['frame']<=z['cut']] and not guard
    return f'{d}/{v}',plan,dict(source=pin,path=name,scan=scan,expressions=len(md['episodes']),calls=len(paid))


def prepare():
    contract()
    guard=gaze.generation_guard()
    source=archive.OUT/'before_GT.json'
    z=read(source)
    rows=[]
    for p,h in z['plans'].items():
        path=Path(p)
        d,v=path.parent.name,path.stem
        if d in ('C2','C5') or EXTRA.get(d)==v:
            rows.append((p,h))
    assert len(rows)==10 and not z['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        candidates=list(pool.map(plan_one,sorted(rows)))
    units={key:plan for key,plan,_ in candidates if plan}
    assert not guard and units
    write(OUT/'plan.json',dict(units=units,inventory={k:r for k,_,r in candidates},source=sha(source),GT_open_attempts=0))
    print('SEALED nomination counts', {key:len(rows) for key,rows in units.items()},flush=True)


def score(name,requests,ref,teacher,pin):
    guard=gaze.generation_guard()
    root=OUT/'answers'/name
    receipt,output=root/'sealed.json',root/'answers.json'
    if receipt.exists():
        z=read(receipt)
        assert z['plan']==pin and sha(output)==z['answers'] and not z['GT_open_attempts']
        return str(receipt),sha(receipt)
    assert sha(Path(ref['path']))==ref['source']
    d,v=name.split('/')
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    data=md['videos'][v]
    obs=np.asarray(data['observations'])
    boxes=np.array([line.split(',')[2:6] for line in data['lines']],float)
    episodes=md['episodes']
    parent=archive.full.independent.OUT/'before_GT.json'
    original_root=archive.full.independent.OUT/'units'/d/v
    before=read(archive.OUT/'before_GT.json')
    assert sha(parent)==before['source'][str(parent)]
    parent_pin=read(parent)['units'][str(original_root)]
    assert sha(original_root/'sealed.json')==parent_pin
    orig=read(original_root/'sealed.json')
    original=Path(orig['book'])
    assert not orig['GT_open_attempts'] and sha(original)==orig['answers_sha']
    original_asks={(r['frame_id'],r['query_id'],r['track_id']):r for r in read(original)}
    prev=0
    history=[]
    spec=dict(target=target,video_id=v,image_root=data['image_root'],observations=history,
              image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',delta=1)
    results=[]
    started=perf_counter()
    for n,row in enumerate(requests):
        frame=row['frame']
        end=int(np.searchsorted(obs[:,0],frame,side='right'))
        history.extend(dict(frame_id=int(t),track_id=int(k),bbox_xywh=b.tolist())
                       for (t,k),b in zip(obs[prev:end],boxes[prev:end],strict=True))
        prev=end
        teacher.set_videos([spec])
        parts={}
        arms=ARMS[n%3:]+ARMS[:n%3]
        for arm in arms:
            prepared=[]
            for q,k in row['arms'][arm]:
                ep=episodes[q]
                request=dict(target=target,video_id=v,frame_id=frame,track_id=k,view=row['view'],
                             query_text=ep['query_text'],query_id=ep['expression_id'])
                key,images,prompt,info=teacher.prepare(request)
                frames=info['clip']['causal_frames']
                assert max(frames)<=frame and info['clip']['route']==row['family']
                if arm=='DONOR':
                    donor=original_asks[frame,ep['expression_id'],k]
                    assert key==donor['key'] and frames==donor['causal_frames']
                prepared.append((dict(key=key,frames=frames,sha_visual=images_sha(images)),images,prompt))
            answers=teacher.backend.forward([i[1] for i in prepared],[i[2] for i in prepared])
            assert len(answers)==2 and all(a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for a in answers)
            parts[arm]=[dict(a,**i[0]) for a,i in zip(answers,prepared,strict=True)]
        bills={tuple(sorted(r['visual_tokens'] for r in a)) for a in parts.values()}
        results.append(dict(row,direction=d,video=v,answers=parts,equal_vision=len(bills)==1))
    assert not guard and len(results)==len(requests)
    write(output,results)
    write(receipt,dict(plan=pin,answers=sha(output),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                       wall=perf_counter()-started,GT_open_attempts=len(guard),teacher_cache_hits=0,
                       original_book={str(original):orig['answers_sha']}))
    return str(receipt),sha(receipt)


def worker(index):
    guard=gaze.generation_guard()
    pilot.configure_worker()
    master=OUT/'plan.json'
    z=read(master)
    pin=sha(master)
    admission=read(OUT/'admission.json')
    assert admission['plan']==pin and not z['GT_open_attempts']
    root=OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    teacher=render.parent.main.raw.IncrementalTeacher(pilot.ROOT,[],root/'unused.sqlite',pf_mode='FACE_V6')
    units={}
    for key in admission['groups'][index]:
        p,h=score(key,z['units'][key],z['inventory'][key],teacher,pin)
        units[p]=h
    proof=teacher.backend.seal_frozen()
    teacher.close()
    assert not guard and proof['frozen_parameters_unchanged'] and proof['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    write(root/'receipt.json',dict(units=units,weights=proof,GT_open_attempts=len(guard)))


def judge(item):
    from scripts.a800_face_proxy_risk import truth

    name,digest,plan=item
    f=Path(name)
    assert sha(f)==digest
    rec=read(f)
    answers=f.with_name('answers.json')
    assert rec['plan']==plan and not rec['GT_open_attempts'] and not rec['teacher_cache_hits']
    assert sha(answers)==rec['answers']
    d,v=f.parts[-3:-1]
    target=gaze.PAIRS[d][1]
    md=gaze.subset_metadata(target,v)
    idx={tuple(row):i for i,row in enumerate(md['videos'][v]['observations'])}
    labels=truth(md,target,v)
    counts={a:Counter() for a in ARMS}
    cases=[]
    for row in read(answers):
        flag=row['equal_vision']
        qtruth={}
        for arm, addresses in row['arms'].items():
            p=row['answers'][arm]
            ts=[bool(labels[q,idx[row['frame'],tr]]) for q,tr in addresses]
            qtruth[arm]=ts
            assert len(p)==len(ts)==2 and all(max(x['frames'])<=row['frame'] for x in p)
            yes=[x['yes_probability'] for x in p]
            c=counts[arm]
            c.update(calls=2,vision=sum(a['visual_tokens'] for a in p),language=sum(a['language_tokens'] for a in p),
                     gpu_sec=p[0]['batch_forward_seconds'],cost_mismatch=int(not flag))
            c['peak_bytes']=max(c['peak_bytes'],p[0]['allocated_peak_bytes'])
            if not flag:
                continue
            c.update(pairs=1,true=sum(ts),true_yes=sum(t and prob>=.8 for t,prob in zip(ts,yes,strict=True)),
                     false_yes=sum(not t and prob>=.8 for t,prob in zip(ts,yes,strict=True)))
            if arm=='DONOR':
                continue
            good=not ts[0] and ts[1]
            bad=ts[0] and not ts[1]
            accepted=yes[0]<=.2 and yes[1]>=.8
            ordered = ts[0]!=ts[1] and yes[0]!=yes[1]
            rank_correct = ordered and ((yes[0]>yes[1])==ts[0])
            c.update(good=int(good),bad=int(bad),tied=int(not (good or bad)),accept=int(accepted),
                     correct=int(good and accepted),wrong=int(bad and accepted),zero_change=int(ts[0]==ts[1] and accepted),
                     no_target=int(not any(ts)),two_targets=int(all(ts)),
                     mixed_rank_correct=int(rank_correct),mixed_rank_ties=int((good or bad) and not ordered))
        cases.append(dict(frame=row['frame'],truth=qtruth,equal_vision=flag))
    return d,v,counts,cases


def report():
    source=OUT/'before_GT.json'
    z=read(source)
    plan=OUT/'plan.json'
    p=read(plan)
    assert not z['GT_open_attempts'] and z['plan']==sha(plan) and z['admission']==sha(OUT/'admission.json')
    assert not p['GT_open_attempts'] and p['source']==sha(archive.OUT/'before_GT.json')
    assert all(sha(Path(f))==h for f,h in (z['workers']|z['units']).items())
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(judge,[(f,h,z['plan']) for f,h in sorted(z['units'].items())]))
    counts=defaultdict(lambda:{a:Counter() for a in ARMS})
    per_video={}
    for d,v,m,cases in rows:
        per_video[f'{d}/{v}']=dict(counts=m,pairs=cases)
        for arm,c in m.items():
            dest=counts[d][arm]
            peak=dest['peak_bytes']
            dest.update(c)
            dest['peak_bytes']=max(peak,c['peak_bytes'])
    tests={}
    for d in ('C2','C5'):
        a,b=(counts[d][k] for k in ('PERSISTENT','INSTANT'))
        net=a['correct']-a['wrong']
        tests[d]=dict(support=a['pairs']>=12,good=a['good']-b['good']>=3 and 2*a['good']>=3*b['good'],
                      net=net>=3 and net>b['correct']-b['wrong'],harm=a['accept']>0 and 5*a['wrong']<=a['accept'])
    specs=[(d,a,[c[k] for k in ('pairs','good','bad','tied','accept','correct','wrong','zero_change',
                              'true','true_yes','false_yes','cost_mismatch')]) for d,m in sorted(counts.items()) for a,c in m.items()]
    rank=[[d,a,c['no_target'],c['two_targets'],c['good']+c['bad'],c['mixed_rank_correct'],c['mixed_rank_ties']]
          for d,m in sorted(counts.items()) for a,c in m.items() if a!='DONOR']
    costs=[[d,a,c['calls'],c['vision'],c['language'],f"{c['gpu_sec']:.3f}",f"{c['peak_bytes']/2**30:.3f}"]
           for d,m in sorted(counts.items()) for a,c in m.items()]
    scan=[[k,x['calls'],len(p['units'].get(k,[])),*[x['scan'].get(l,0) for l in ('paid_frames','two_same_view_slots',
                                                                              'continuous_candidates','different_pairs')]]
          for k,x in sorted(p['inventory'].items())]
    success=all(all(x.values()) for x in tests.values())
    bill=read(OUT/'admission.json')
    write(PUBLIC/f'{NAME}.json',dict(counts=counts,tests=tests,stage_passed=success,by_video=per_video,coverage=scan,
                  sources_sha=sha(plan),seal=str(source),seal_sha=sha(source),gpu=bill['devices'],wall=z['wall'],GT_open_attempts=0))
    (PUBLIC/f'{NAME}.md').write_text('\n\n'.join((
        '# 同费定向注视持续冲突的入选者和候补',
        f"C2、C5 各盘点四视频，另外盘点 C1/dancetrack0004、C3/v_00HRwkvvjtQ_c001。"
        f"每个有效配对的三臂共用原付费帧与视野预算。预登记门槛{'通过' if success else '未通过'}。",
        table(['方向/视频','原调用','实测对','付费帧','同视野双槽帧','连续候选帧','两提名不同帧'],scan),
        table(['方向','臂','有效对','有益对','有害对','同真值','答复支持','正确换','错误换','同真值换','地址真匹配',
               '真肯定','误肯定','费用不配平'],[[d,a,*m] for d,a,m in specs]),
        '封存后补报成对候选的真值构成及教师的无阈值排序。硬换位门槛保持预登记定义。',
        table(['方向','臂','两者均假','两者均真','一真一假','教师正确排序','教师并列'],rank),
        table(['方向','臂','实际调用','视觉 token','语言 token','累计前向秒','峰值 GiB'],costs),
        f"GPU 实测队列墙钟 {z['wall']:.3f} 秒，实际卡 {bill['devices']}。全部地址和答复先封存后评价，"
        '生成 GT 打开为 0，冻结 Qwen SHA 校验通过。真值分析只比较该 DEV 探针的配对，正式全任务 HOTA 单列。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器表及封存]({NAME}.json)',
    ))+'\n')
    print(dict(tests=tests,counts=counts),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','prepare','launch','worker','report'))
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.stage=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.stage=='worker':
        worker(args.index)
    else:
        globals()[args.stage]()
