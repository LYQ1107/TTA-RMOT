"""Validate causal less-overlapped foveal views at the same paid color slots."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os
import re
from time import perf_counter

import numpy as np

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_residual_paid_witness as witness
from scripts.a800_face_measurement_tables import table

NAME='face_paid_clean_history_20261203'
OUT=witness.OUT.with_name(NAME)
PLAN=OUT/'plan.json'
MODULE='scripts.a800_face_paid_clean_history'
gaze,read,sha,write=witness.gaze,witness.read,witness.sha,witness.write
ARMS=('CURRENT','RECENT','OWNED')
BUDGETS=('prior_count','residual_count')
FPS={'KITTI-V2':10,'Dance':20,'SportsMOT':25}
COLOURS=set('red orange yellow green teal cyan blue white black pink grey gray purple violet brown silver gold beige dark light'.split())
TOP=set('top tops shirt shirts tshirt tshirts jersey jerseys suit suits clothing clothes coat jacket sweater'.split())
BOTTOM=set('pants short shorts trousers jeans leggings skirt skirts'.split())
OTHER=set('hair hat hats helmet helmets glasses cap caps socks shoes boots tie ball balls bib armband'.split())


def body_parts(q, family):
    if family!='FOVEAL_CLEAN':
        return ()
    words=set(re.findall(r'[a-z]+',q.lower()))
    if not words&COLOURS or (words&OTHER and not words&(TOP|BOTTOM)):
        return ()
    if 'short' in words and 'sleeve' in words:
        words.discard('short')
    if words&BOTTOM:
        return ('upper','lower') if words&TOP else ('lower',)
    return ('upper',)


def area(box):
    return max(0,float(box[2]))*max(0,float(box[3]))


def visible_fraction(box,neighbors,parts):
    x,y,w,h=box
    columns=x+(np.arange(16)+.5)*w*.70/16+.15*w
    by_col=(neighbors[:,0,None]<=columns)&(columns<neighbors[:,0,None]+neighbors[:,2,None])
    fractions=[]
    for part in parts:
        a,b=(.15,.52) if part=='upper' else (.52,.85)
        rows=y+(np.arange(16)+.5)*h*(b-a)/16+a*h
        by_row=(neighbors[:,1,None]<=rows)&(rows<neighbors[:,1,None]+neighbors[:,3,None])
        fractions.append(1.-np.any(by_col[:,None,:]&by_row[:,:,None],axis=0).mean())
    return float(min(fractions))


def pick(frame,track,parts,bank,boxes,fps):
    if not parts:
        return None
    ix=bank[frame][track]
    previous=[]
    for f in range(frame-1,frame-fps-1,-1):
        if track not in bank.get(f,{}):
            break
        earlier=bank[f][track]
        if area(boxes[earlier])>=.75*area(boxes[ix]):
            previous.append((f,earlier))
    if len(previous)<2:
        return None

    def quality(t,j):
        other=np.asarray([i for i in bank[t].values() if i!=j],int)
        return visible_fraction(boxes[j],boxes[other],parts)

    baseline=quality(frame,ix)
    history=[(quality(t,j),t) for t,j in previous]
    score,selected=max(history)
    if score-baseline<.1:
        return None
    recent_score,recent=history[0]
    assert selected<frame and recent<frame
    return dict(recent=recent,owned=selected,visibility=[baseline,recent_score,score],parts=parts)


def contract():
    simple=np.array([[0.,0.,20.,20.],[0.,0.,13.,17.],[30.,0.,10.,10.]])
    p=('upper',)
    assert visible_fraction(simple[0],simple[1:2],p)<.5
    assert visible_fraction(simple[0],simple[2:],p)==1
    assert body_parts('volleyball player in white and blue','FOVEAL_CLEAN')==p
    assert body_parts('player with green shorts','FOVEAL_CLEAN')==('lower',)
    assert not body_parts('the libero of the left-side team','DORSAL_SPATIAL')
    book={0:{1:0,2:2},1:{1:0,2:1},2:{1:0,2:1}}
    z=pick(2,1,p,book,simple,4)
    assert z['owned']==0 and z['recent']==1 and z['visibility'][2]==1
    assert pick(2,1,p,{0:book[0],2:book[2]},simple,4) is None
    print('PASS causal continuous-ID history, peer-union visibility, and unchanged control eligibility',flush=True)


def unit(item):
    f,h,proof=item
    guard=gaze.generation_guard()
    p=Path(f)
    assert sha(p)==h
    q=read(p)
    assert not q['GT_open_attempts']
    d,v,target=(q[k] for k in ('direction','video','target'))
    selected=[]
    stats=Counter(pairs=len(q['nominees']))
    if q['nominees']:
        assert proof is not None
        file,digest=proof
        pin=Path(file)
        raw=pin.with_name('answers.json')
        state=read(pin)
        assert sha(pin)==digest and state['plan']==h and sha(raw)==state['answers'] and not state['GT_open_attempts']
        answers=read(raw)
        md=gaze.subset_metadata(target,v)['videos'][v]
        obs=np.asarray(md['observations'])
        boxes=np.asarray([row.split(',')[2:6] for row in md['lines']],float)
        frames={f:{int(obs[j,1]):int(j) for j in ix} for f,ix in gaze.by_frame(obs).items()}
        assert len(q['nominees'])==len(answers)
        for a,r in zip(q['nominees'],answers,strict=True):
            assert all(a[k]==r[k] for k in ('frame','query','candidate_ids','route'))
            parts=body_parts(a['query']['query_text'],a['route'])
            stats['static_pairs']+=bool(parts)
            views=[pick(a['frame'],tr,parts,frames,boxes,FPS[target]) for tr in a['candidate_ids']]
            n=sum(p is not None for p in views)
            if n:
                stats.update(changed_addresses=n,different_history=sum(p['recent']!=p['owned'] for p in views if p))
                selected.append(dict(r,history=views))
        sources={str(p):h,str(pin):digest}
    else:
        sources={str(p):h}
    assert not guard
    receipt=OUT/'inputs'/d/(v+'.json')
    write(receipt,dict(direction=d,video=v,target=target,source=sources,nominees=selected,stats=dict(stats),
                       GT_open_attempts=0))
    return str(receipt),sha(receipt)


def prepare():
    start=perf_counter()
    guard=gaze.generation_guard()
    contract()
    source=witness.OUT/'before_GT.json'
    clock=witness.plan.OUT/'before_GT.json'
    origin,policy=read(source),read(clock)
    assert not origin['GT_open_attempts'] and not policy['GT_open_attempts'] and origin['plan']==sha(clock)
    uses={tuple(Path(f).parts[-3:-1]):(f,h) for f,h in origin['units'].items()}
    inputs=[]
    for f,h in policy['units'].items():
        d,v=Path(f).parts[-2:]
        inputs.append((f,h,uses.get((d,Path(v).stem))))
    with ProcessPoolExecutor(12) as pool:
        specs=dict(pool.map(unit,inputs))
    counts=defaultdict(Counter)
    for f,h in specs.items():
        assert sha(Path(f))==h
        z=read(Path(f))
        counts[z['direction']].update(z['stats'])
        counts[z['direction']]['changed_pairs']+=len(z['nominees'])
    pairs=sum(z['pairs'] for z in counts.values())
    assert not guard and len(specs)==148 and pairs==532
    write(PLAN,dict(units=specs,previous=sha(source),clock=sha(clock),scope=dict(counts),seconds=perf_counter()-start,
                    GT_open_attempts=0))
    print('GEOMETRY SEALED',dict(counts),flush=True)


def acquire(f,h,teacher):
    guard=gaze.generation_guard()
    clock=perf_counter()
    p=Path(f)
    job=read(p)
    assert sha(p)==h and not job['GT_open_attempts'] and all(sha(Path(f))==h for f,h in job['source'].items())
    d,v,target=(job[k] for k in ('direction','video','target'))
    dst=OUT/d/v/'sealed.json'
    if dst.exists():
        seen=read(dst)
        assert seen['plan']==h and sha(dst.with_name('answers.json'))==seen['answers'] and not seen['GT_open_attempts']
        return str(dst),sha(dst)
    md=gaze.subset_metadata(target,v)['videos'][v]
    obs=np.asarray(md['observations'])
    boxes=[[float(z) for z in row.split(',')[2:6]] for row in md['lines']]
    history=[]
    key=(target,v)
    spec=dict(target=target,video_id=v,image_root=md['image_root'],observations=history,image_offset=0,
              extension='.jpg' if target=='SportsMOT' else '.png',delta=witness.FPS_STEP[target])
    answers=[]
    paid=Counter()
    cursor=0
    for a in job['nominees']:
        t=a['frame']
        end=int(np.searchsorted(obs[:,0],t,side='right'))
        history.extend(dict(frame_id=int(f),track_id=int(tr),bbox_xywh=boxes[i])
                       for i,(f,tr) in enumerate(obs[cursor:end],cursor))
        cursor=end
        teacher.set_videos([spec])
        scores={name:list(a['probability']) for name in ARMS}
        renders=[]
        labels=[]
        for j,(tr,old) in enumerate(zip(a['candidate_ids'],a['history'],strict=True)):
            if old is None:
                continue
            ide,images,prompt,info=teacher.prepare(witness.request(target,v,t,a['query'],tr))
            assert (ide,images_sha(images))==(a['request_keys'][j],a['image_sha'][j])
            assert len(images)==1 and info['clip']['route']=='FOVEAL_CLEAN'
            for name in ('RECENT','OWNED'):
                f=old[name.lower()]
                assert f<t
                view=teacher.views.patch(key,teacher.views.observations[key,f,tr])
                assert images[0].size==view.size
                renders.append(([view],prompt))
                labels.append((j,name,f,images_sha([view])))
        image_batch,prompts=map(list,zip(*renders,strict=True))
        predicted=teacher.backend.forward(image_batch,prompts)
        records=[]
        assert len(predicted)==len(labels)
        for row,(j,name,f,sha_image) in zip(predicted,labels,strict=True):
            assert row['visual_tokens']==a['vision_tokens'][j] and row['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
            scores[name][j]=row['yes_probability']
            records.append(dict(slot=j,arm=name,frame=f,visual_sha=sha_image,tokens=row['visual_tokens'],
                                language=row['language_tokens']))
            paid.update(calls=1,visual_tokens=row['visual_tokens'],language_tokens=row['language_tokens'])
        paid['seconds']+=predicted[0]['batch_forward_seconds']
        paid['peak']=max(paid['peak'],predicted[0]['allocated_peak_bytes'])
        answers.append(dict(frame=t,query=a['query']['query_id'],ids=a['candidate_ids'],
                            history=a['history'],arms=scores,measured=records))
    assert len(answers)==len(job['nominees']) and not guard
    payload=dst.with_name('answers.json')
    write(payload,answers)
    write(dst,dict(plan=h,answers=sha(payload),pairs=len(answers),cost=dict(paid),
                   GT_open_attempts=0,wall=perf_counter()-clock,gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    return str(dst),sha(dst)


def evaluate():
    before=OUT/'before_GT.json'
    run=read(before)
    inputs=read(PLAN)
    original=witness.OUT/'before_GT.json'
    assert run['plan']==sha(PLAN) and inputs['previous']==sha(original) and not run['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in (run['units']|run['proofs']|inputs['units']).items())
    original_results=read(witness.plan.retrieval.PUBLIC/(witness.NAME+'.json'))
    assert original_results['source']==sha(original)
    by_video={}
    costs=defaultdict(Counter)
    use=defaultdict(Counter)
    for f,h in run['units'].items():
        p=Path(f)
        d,v=p.parts[-3:-1]
        x=read(p)
        data=p.with_name('answers.json')
        assert sha(data)==x['answers'] and not x['GT_open_attempts']
        costs[d].update({k:n for k,n in x['cost'].items() if k!='peak'})
        costs[d]['peak']=max(costs[d]['peak'],x['cost']['peak'])
        by_video[d,v]={(a['frame'],a['query'],*a['ids']):a for a in read(data)}
    grouped=defaultdict(lambda:defaultdict(list))
    direct=defaultdict(Counter)
    for file,z in original_results['units'].items():
        d,v=file.split('/')
        changed=by_video.get((d,v),{})
        rows=z['rows']
        probs=np.array([[r['teacher'] for r in rows] for _ in ARMS])
        truth=np.array([r['true'] for r in rows],bool)
        keys=[(r['frame'],r['query'],*r['track']) for r in rows]
        for j,k in enumerate(keys):
            if k not in changed:
                continue
            entry=changed[k]
            np.testing.assert_array_equal(entry['arms']['CURRENT'],probs[0,j])
            for a in (1,2):
                probs[a,j]=entry['arms'][ARMS[a]]
            use[d]['changed_addresses']+=sum(x is not None for x in entry['history'])
        assert set(changed).issubset(set(keys))
        budgets=(probs[0]>=.8).sum(0)
        # Foreseeable ranking changes come only from the same alternate view.
        outcomes=np.zeros((len(ARMS),2,3),int)
        for a,prob in enumerate(probs):
            positives=prob[:,1]>=.8
            direct[d].update({(ARMS[a],'true'):int((positives&truth[:,1]).sum()),
                              (ARMS[a],'false'):int((positives&~truth[:,1]).sum())})
            for b,n in enumerate(budgets):
                hits=[]
                for col in (0,1):
                    order=sorted(range(len(rows)),key=lambda j:(-prob[j,col],*keys[j][:2],keys[j][2+col]))
                    hits.append(int(truth[order[:n],col].sum()))
                outcomes[a,b]=[int(n),*hits]
        g=witness.recording(v) if gaze.PAIRS[d][1]=='SportsMOT' else v
        grouped[d][g].append(outcomes)
    score={}
    intervals={}
    gates={}
    for d,groups in grouped.items():
        stats=np.array([np.sum(x,axis=0) for x in groups.values()])
        total=stats.sum(0)
        score[d]={tag:dict(zip(ARMS,total[:,i].tolist(),strict=True)) for i,tag in enumerate(BUDGETS)}
        intervals[d]={}
        if gaze.PAIRS[d][1]!='KITTI-V2':
            n=len(stats)
            draws=np.random.RandomState(0).randint(n,size=(2000,n))
            x=stats[draws].sum(1)
            for j,tag in enumerate(BUDGETS):
                delta=(x[:,2,j,2][:,None]-x[:,:2,j,2])/np.maximum(1,x[:,0,j,0])[:,None]
                intervals[d][tag]=dict(zip(ARMS[:2],np.quantile(delta,[.025,.975],axis=0).T.tolist(),strict=True))
        if d in ('C3','C4'):
            own=total[2,0,2]
            gates[d]=dict(nominal_gt_vs_current=bool(own>total[0,0,2]),nominal_gt_vs_recent=bool(own>total[1,0,2]),
                          false_yes_bounded=direct[d]['OWNED','false']<=direct[d]['CURRENT','false'])
    passed=all(all(q.values()) for q in gates.values())
    cost_rows=[[d,*[x[k] for k in ('calls','visual_tokens','language_tokens','seconds','peak')]]
               for d,x in sorted(costs.items())]
    rows=[[d,tag,a,*value,direct[d][a,'true'],direct[d][a,'false']]
          for d,items in sorted(score.items()) for tag,group in items.items() for a,value in group.items()]
    counts=[[d,*[q.get(k,0) for k in ('pairs','static_pairs','changed_pairs','changed_addresses','different_history')]]
            for d,q in sorted(inputs['scope'].items())]
    doc=['# 同费服饰核验的因果历史裁剪',
         f'晋级 {passed}。全 532 对纳入固定人数分析。历史只有更少候选框重叠时才替换，对无支持地址精确复用原分数。',
         table(['方向','原配对','服饰配对','有改动配对','实际改动地址','两历史选帧不同'],counts),
         table(['方向','人数提供者','读出','固定名额','旧提名真确认','新提名真确认','新提名阈值真','新提名阈值假'],rows),
         table(['方向','前向','视觉 token','语言 token','前向秒','峰值字节'],cost_rows),
         '原当前视图请求 key 与图片哈希逐地址复现。新增答复封存前未读取 GT。历史两臂同图像维度，固定队列调用量和视觉 token。',
         f'[预登记]({NAME}_PROTOCOL.md) · [完整区间和运行收据]({NAME}.json)']
    direct_json={d:{a:{k:c[a,k] for k in ('true','false')} for a in ARMS} for d,c in direct.items()}
    write(witness.plan.retrieval.PUBLIC/(NAME+'.json'),dict(source=sha(before),plan=sha(PLAN),metrics=score,support=inputs['scope'],
          intervals=intervals,strong_confirmation=direct_json,cost={d:dict(x) for d,x in costs.items()},
          GT_open_attempts=0,gates=gates,pass_gate=passed,wall=run['wall']))
    (witness.plan.retrieval.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('RESULT',gates,score,flush=True)


def capacity():
    """Tight post-hoc match ceilings for three preset acceptance-budget groupings."""
    reports=witness.plan.retrieval.PUBLIC
    source=reports/(witness.NAME+'.json')
    archive=read(source)
    assert archive['source']==sha(witness.OUT/'before_GT.json')
    old_scores=read(reports/(witness.NAME+'_QUOTA.json'))
    clean=read(reports/(NAME+'.json'))
    assert clean['source']==sha(OUT/'before_GT.json')
    buckets=defaultdict(dict)
    false_coverage=defaultdict(Counter)
    for address,unit in archive['units'].items():
        d,v=address.split('/')
        items=unit['rows']
        truth=np.asarray([p['true'] for p in items],bool)
        conf=np.asarray([p['teacher'] for p in items])>=.8
        k=conf.sum(0)
        n=truth.sum(0)
        buckets[d][v]=np.array([*k,*n])
        p=OUT/d/v/'answers.json'
        edited=read(p) if p.exists() else []
        lookup={(a['frame'],a['query'],*a['ids']):a for a in edited}
        for row in items:
            private=lookup.get((row['frame'],row['query'],*row['track']))
            active=private is not None and private['history'][1] is not None
            if row['teacher'][1]>=.8 and not row['true'][1]:
                false_coverage[d]['old_false_yes']+=1
                false_coverage[d]['revisitable_false']+=int(active)
                if active:
                    false_coverage[d]['removed_false']+=int(private['arms']['OWNED'][1]<.8)
    detail={}
    for d,videos in buckets.items():
        groups=defaultdict(list)
        for v,x in videos.items():
            r=witness.recording(v) if gaze.PAIRS[d][1]=='SportsMOT' else v
            groups[r].append(x)
        footprints={
            'per_clip':np.array(list(videos.values())),
            'per_recording':np.array([np.sum(x,axis=0) for x in groups.values()]),
            'pooled':np.sum(list(videos.values()),axis=0)[None,:],
        }
        caps={}
        for group,m in footprints.items():
            k,truth=m[:,:2],m[:,2:]
            caps[group]={a:np.minimum(k[:,i,None],truth).sum(0).tolist() for i,a in enumerate(BUDGETS)}
        metrics={}
        for a in BUDGETS:
            baseline=old_scores['shared_video_counts'][d][a]
            measured=np.array([baseline['prior_TP'],baseline['residual_TP']])
            upper=np.array(caps['per_clip'][a])
            assert (upper>=measured).all()
            metrics[a]=dict(shared_count=baseline['shared_count'],observed=measured.tolist(),
                            per_clip=upper.tolist(),per_recording=caps['per_recording'][a],
                            pooled=caps['pooled'][a],
                            ranking_headroom=(upper-measured).tolist())
        detail[d]=dict(metrics=metrics,videos={v:x.tolist() for v,x in videos.items()},
                      false_coverage=dict(false_coverage[d]))
    result=dict(oracle_only=True,source=sha(source),history=clean['source'],scope=detail)
    write(reports/(NAME+'_CAPACITY.json'),result)
    rows=[[d,a,x['shared_count'],x['observed'],x['per_clip'],x['per_recording'],x['pooled'],x['ranking_headroom']]
           for d,r in sorted(detail.items()) for a,x in r['metrics'].items()]
    coverage=[[d,*[f.get(k,0) for k in ('old_false_yes','revisitable_false','removed_false')]]
              for d,r in sorted(detail.items()) for f in (r['false_coverage'],)]
    doc=['# 同槽候选固定名额的容量上界',
         '【ORACLE，仅诊断】配对和视频名额已封存后计算。任意一个预算集合内的最大真确认数为 min(名额, 该组已测可匹配候选数)。按剪辑、原录像和整个方向分别计算。所有对都是旧探针中的付费候选。没有训练或生成新名单。',
         table(['方向','共同名额来源','确认名额','已测真 原/新','剪辑上界 原/新','原录像上界 原/新',
                '方向总量上界 原/新','仅排序剩余容量 原/新'],rows),
         table(['方向','新提名原强假确认','有符合规则历史','替换后消除'],coverage),
         '原始名额下 C4 的两种榜外提名的剪辑级上界均为 40。这批已测候选上，重排至多补回新提名落后的两个确认。改变候选支持，或调整名额落在什么时刻和视频，才有可能超过旧的 40。',
         f'[实际历史裁剪结果]({NAME}.md) · [机器输出]({NAME}_CAPACITY.json)']
    (reports/(NAME+'_CAPACITY.md')).write_text('\n\n'.join(doc)+'\n')
    print('CAPACITY', {d:z['metrics']['prior_count'] for d,z in detail.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','worker','launch','evaluate','capacity'))
    parser.add_argument('lane',nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        witness.worker(args.lane,output=OUT,source=PLAN,acquire_unit=acquire)
    elif args.phase=='launch':
        expected=sum(s['changed_pairs'] for s in read(PLAN)['scope'].values())
        witness.launch(output=OUT,source=PLAN,module=MODULE,expected_pairs=expected)
    else:
        globals()[args.phase]()
