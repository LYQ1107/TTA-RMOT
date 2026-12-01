"""Reuse observations through scene-conditioned query equivalence on fixed physical IDs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from flex_uda.active.query_entailment import SPORTS, describe
from scripts.a800_face_track_allocation import (
    OUT as PRIOR, PAIRS, atomic_json, cohort, file_sha, generation_guard, input_data, live_masks,
    read, subset_metadata, seal_mask, verify_predictions,
)
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_shared_scene_report import CONTROLS, KD, metrics, task
from scripts.a800_face_full_budget_fixed4800 import OUT as KD100
from scripts.a800_face_stream25_report import official

OUT=PRIOR.parent/'face_scene_alias_20261201'
NAME='face_scene_alias_20261201'
ARMS=('UNION','INTERSECTION','VOTE','CAUSAL','SHUFFLED')
ACTIVE=('C3','C4')


def sport_of(token):
    return 'football' if token=='soccer' else token


def context(phrases):
    scene={sport_of(w) for text in phrases for w in re.findall('[a-z]+',text.lower()) if w in SPORTS}
    if len(scene)!=1:
        return None, []
    kind=next(iter(scene))
    groups=defaultdict(list)
    for i,text in enumerate(phrases):
        tags=describe(text)
        if tags is None or 'player' not in tags:
            continue
        mark=bool(tags&SPORTS)
        groups[tags-SPORTS].append((i,mark))
    keep=[[(i,b) for i,b in g] for g in groups.values() if {s for _,s in g}=={True,False}]
    indices=[[i for i,_ in g] for g in keep]
    assert len({i for g in indices for i in g})==sum(map(len,indices))
    return kind,keep


def shuffle(groups, n,video):
    if not groups:
        return []
    seed=int(sha256(f'0/{video}'.encode()).hexdigest()[:8],16)
    order=np.random.RandomState(seed).permutation(n)
    mapping=np.empty(n,int)
    mapping[order]=np.roll(order,-1)
    return [[int(mapping[q]) for q in g] for g in groups]


def observations(paid):
    by=defaultdict(list)
    for (q,tr),answers in paid.items():
        for time,p in answers:
            by[time].append((q,tr,p))
    return dict(by)


def transfer(parent, protected, obs, paid, groups_raw, shuffled, cut=None):
    v={m:parent.copy() for m in ARMS}
    frames=by_frame(obs)
    seen=observations(paid)
    last={}
    store=Counter()
    def experts(groups):
        return [(np.asarray(members,int),np.full(len(members),.25),
                 np.ones(len(members)),np.zeros(len(members),int)) for members in groups]
    claimed=experts(groups_raw)
    control=experts(shuffled)
    for f,ix in frames.items():
        if cut is not None and f>cut:
            break
        gt_free=[a for a in seen.get(f,()) if a[1] in last]
        for group,fake in ((claimed,False),(control,True)):
            for members,err,n,visits in group:
                sub=np.ix_(members,ix)
                p=parent[sub]
                fixed=protected[sub]
                if not fake:
                    for name,desired in [('UNION',p.any(0)),('INTERSECTION',p.all(0)),('VOTE',p.mean(0))]:
                        output=np.where(desired==.5,p,desired>.5)
                        v[name][sub]=np.where(fixed,p,output)
                if visits.sum():
                    weight=np.exp(-4*err/n)
                    support=(weight@p)/weight.sum()
                    name='SHUFFLED' if fake else 'CAUSAL'
                    v[name][sub]=np.where(fixed|np.isclose(support,.5,atol=1e-14,rtol=0),p,support>.5)
                # Verify on independent future teacher responses relative to each recorded forecast.
                # All proposals from the current frame already exist before these updates happen.
                for q,tr,z in gt_free:
                    if q not in members:
                        continue
                    others=members!=q
                    pred=np.where(parent[members,last[tr]],.9,.1)
                    err[others]+=(pred[others]-z)**2
                    n[others]+=1
                    visits[others]+=1
                    store['false_tests' if fake else 'tests']+=int(others.sum())
                    store['false_abs_error' if fake else 'abs_error']+=float(abs(pred[others]-z).sum())
        last.update((int(tr),int(j)) for tr,j in zip(obs[ix,1],ix,strict=True))
    for m in v:
        np.testing.assert_array_equal(parent[protected],v[m][protected])
    return v,store


def contract():
    scene, g=context(['basketball player in red clothes','player in red clothes','referee',
                      'soccer player','player'])
    assert scene is None and not g
    scene,g=context(['player','basketball player','basketball player in red clothes','player in red clothes','referee'])
    assert scene=='basketball' and g==[[(0,False),(1,True)],[(2,True),(3,False)]]
    p=np.array([[1,0,1,0],[0,1,0,1]],bool)
    mask=np.zeros_like(p);mask[1,2:]=True
    obs=np.array([[1,4],[2,4],[3,4],[4,4]])
    paid={(1,4):[(3,.9)]}
    y,z=transfer(p,mask,obs,paid,[[0,1]],[[1,0]])
    np.testing.assert_array_equal(y['CAUSAL'][:,:3],p[:,:3])
    assert z['tests']==1 and not np.array_equal(y['UNION'],p)
    assert y['CAUSAL'][1,3]==p[1,3]
    assert y['CAUSAL'][0,3]
    reverse={(1,4):[(3,.1)]}
    y,_=transfer(p,mask,obs,reverse,[[0,1]],[[1,0]])
    assert not y['CAUSAL'][0,3] and not y['CAUSAL'][0,1]
    print('literal contexts, before-answer weights and protected positions: PASS',flush=True)


def generate(c):
    guard=generation_guard()
    start=perf_counter()
    d,v=c['pair'],c['evaluated_video']
    model,target=PAIRS[d]
    md,obs,base,paid,cols=input_data(c)
    pd=PRIOR/'live'/d/v
    assert read(PRIOR/'before_GT.json')['units'][str(pd)]==file_sha(pd/'sealed.json')
    pin=read(pd/'sealed.json')
    value,cover=live_masks(base,obs,paid,cols)
    parent=value['LAST']
    np.testing.assert_array_equal(parent,mask_from_seal(pd/'LAST',md))
    assert file_sha(pd/'coverage.npz')==pin['coverage']
    with np.load(pd/'coverage.npz') as z:
        np.testing.assert_array_equal(cover,z['cover'])
    text=Path(c['temporal_queries'])
    assert file_sha(text)==c['temporal_queries_sha256']
    queries=read(text)['queries']
    assert [q['query_id'] for q in queries]==[q['expression_id'] for q in md['episodes']]
    scene,groups=context([x['query_text'] for x in queries])
    ids=[[q for q,_ in a] for a in groups]
    fake=shuffle(ids,len(queries),v)
    masks,statistics=transfer(parent,cover,obs,paid,ids,fake)
    cut=(int(obs[:,0].max())+int(obs[:,0].min()))//2
    prefix,stats=transfer(parent,cover,obs,paid,ids,fake,cut=cut)
    root=OUT/'outputs'/d/v
    root.mkdir(parents=True,exist_ok=True)
    tasks=[next(t for t in pin['tasks'] if t['method']=='LAST')]
    for m,bits in masks.items():
        np.testing.assert_array_equal(bits[:,obs[:,0]<=cut],prefix[m][:,obs[:,0]<=cut])
        qmask=np.zeros(len(parent),bool)
        qmask[np.concatenate(fake if m=='SHUFFLED' else ids).astype(int) if ids else np.empty(0,int)]=True
        np.testing.assert_array_equal(bits[~qmask],parent[~qmask])
        path=root/m
        seal_mask(path,md,bits.ravel(),target=target,model=model,method=m,GT_open_attempts=len(guard))
        verify_predictions(path)
        tasks.append(dict(pair=d,video=v,method=m,folder=str(path)))
    assert not guard
    atomic_json(root/'sealed.json',dict(
        tasks=tasks,gt=len(guard),qhash=file_sha(text),scene=scene,groups=groups,shuffle=fake,
        queries=len(queries),calls=pin['paid'],tests=statistics,cut=cut,
        hold=file_sha(pd/'sealed.json'),wall=perf_counter()-start,
        inputs={x['method']:file_sha(Path(x['folder'])/'predictions_seal.json') for x in tasks}))
    return str(root),file_sha(root/'sealed.json'),tasks


def seal():
    contract()
    items=[c for c in cohort('full') if c['pair'] in ACTIVE]
    with ProcessPoolExecutor(10) as pool:
        res=list(pool.map(generate,items))
    assert len(res)==90
    parent=PRIOR/'before_GT.json'
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={w:h for w,h,_ in res},parent=file_sha(parent),
        tasks=[k for _,_,maps in res for k in maps]))


def compare(item):
    from scripts.a800_face_proxy_risk import truth
    location,h=item
    root=Path(location)
    s=read(root/'sealed.json')
    assert s['gt']==0 and file_sha(root/'sealed.json')==h
    d,v=root.parent.name,root.name
    target=PAIRS[d][1]
    md=subset_metadata(target,v)
    gold=truth(md,target,v)
    tasks={t['method']:t for t in s['tasks']}
    for m,t in tasks.items():
        assert file_sha(Path(t['folder'])/'predictions_seal.json')==s['inputs'][m]
    parent=mask_from_seal(Path(tasks['LAST']['folder']),md)
    original=PRIOR/'live'/d/v/'coverage.npz'
    assert file_sha(original)==read(original.with_name('sealed.json'))['coverage']
    with np.load(original) as f:
        covered=f['cover']
    obs=np.array(md['videos'][v]['observations'])
    frames=by_frame(obs)
    pairs=Counter()
    for g in s['groups']:
        for (i,a),(j,b) in combinations(g,2):
            if a==b:
                continue
            if a:
                i,j=j,i
            ix=gold[i]
            iy=gold[j]
            pairs.update(
                pairs=1, cells=len(ix), intersection=int((ix&iy).sum()),
                broad_only=int((ix&~iy).sum()),specific_only=int((~ix&iy).sum()),
            )
            for indexes in frames.values():
                u,w=ix[indexes],iy[indexes]
                if not u.any() and not w.any():
                    continue
                pairs.update(active_lists=1,broad_present_only=int(u.any() and not w.any()),
                             specific_present_only=int(w.any() and not u.any()),
                             identical_active_lists=int(np.array_equal(u,w)))
    errors={}
    for m in ARMS:
        t=tasks[m]
        new=mask_from_seal(Path(t['folder']),md)
        assert not np.any(covered&(new!=parent))
        errors[m]=dict(
            changes=int((new!=parent).sum()),added=int((new&~parent).sum()),
            removed=int((~new&parent).sum()),fixed=int(((new==gold)&(parent!=gold)).sum()),
            damage=int(((new!=gold)&(parent==gold)).sum()),
            support=int((new!=parent).any(1).sum()),
        )
    return d,v,dict(tasks=tasks,errors=errors,labels=pairs,tests=s['tests'],groups=len(s['groups']),
                    queries=sum(map(len,s['groups'])),what=s['scene'],wall=s['wall'])


def report():
    base=PRIOR/'before_GT.json'
    p=OUT/'before_GT.json'
    g=read(p)
    assert g['gt']==0 and g['parent']==file_sha(base) and read(OUT/'official.json')['seal']==file_sha(p)
    old=read(base)
    actual=[x for x in old['tasks'] if x['method']=='LAST']
    paid=sum(read(Path(x)/'sealed.json')['paid'] for x in old['units'])
    assert paid==14038 and len(actual)==148
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(compare,g['units'].items()))
    groups=defaultdict(dict)
    for d,v,u in rows:
        groups[d][v]=u
    result={};main=[];interval_rows=[];name_rows=[];recovery=[];reject={}
    for d in PAIRS:
        task_list=[x for x in actual if x['pair']==d]
        vids=sorted(q['video'] for q in task_list)
        old_metrics=metrics(task_list)
        methods={'LAST':old_metrics}
        if d in ACTIVE:
            for m in ARMS:
                methods[m]=metrics([groups[d][v]['tasks'][m] for v in vids])
        else:
            methods.update({m:old_metrics for m in ARMS})
        same={k:metrics([task(KD/'units'/d/v,'FIXED4800_'+val+'_MATCH25') for v in vids])['HOTA']
              for k,val in CONTROLS.items()}
        full={k:metrics([task(KD100/'units'/d/v,'FIXED4800_'+val+'_FULL') for v in vids])['HOTA']
              for k,val in CONTROLS.items() if k in ('SINGLE','FACE','POOLED')}
        hd={k:v['HOTA'] for k,v in methods.items()}
        hi=max(same.values())
        main.append([d,hd['LAST'],*[hd[m] for m in ARMS],hi,full['SINGLE'],max(full.values()),
                     hd['CAUSAL']-hd['LAST'],hd['CAUSAL']-hi,hd['CAUSAL']-full['SINGLE']])
        data=dict(metrics=methods,matched=same,full=full,graph_videos=len(groups[d]))
        if d in ACTIVE:
            per={v:{m:official([r]) for m,r in u['tasks'].items()} for v,u in groups[d].items()}
            delta={m:intervals(per,m,'LAST',False) for m in ARMS}
            diff=intervals(per,'CAUSAL','SHUFFLED',False)
            interval_rows.extend([d,m,val['delta'],ci(val['ci95'])] for m,val in delta.items())
            interval_rows.append([d,'CAUSAL−SHUFFLED',diff['delta'],ci(diff['ci95'])])
            label=Counter();tests=Counter()
            for v in vids:
                label.update(groups[d][v]['labels'])
                tests.update(groups[d][v]['tests'])
            info=[d,len(vids),sum(groups[d][v]['groups'] for v in vids),sum(groups[d][v]['queries'] for v in vids),
                  label['pairs'],label['active_lists'],label['identical_active_lists'],label['broad_present_only'],
                  label['specific_present_only'],label['intersection'],label['broad_only'],label['specific_only'],tests['tests']]
            name_rows.append(info)
            for m in ARMS:
                s=Counter()
                for v in vids:
                    s.update(groups[d][v]['errors'][m])
                recovery.append([d,m,*[s[n] for n in ('changes','added','removed','fixed','damage','support')]])
            reject[d]=dict(above_half=delta['CAUSAL']['delta']>.5,interval=delta['CAUSAL']['ci95'][0]>0,above_shuffled=diff['delta']>0)
            data.update(delta=delta,paired_control=diff,label=label,cross_answer_tests=tests,by_video={
                v:{k:val for k,val in r.items() if k!='tasks'} for v,r in groups[d].items()})
        result[d]=data
    passed=(all(v['above_half'] and v['above_shuffled'] for v in reject.values())
            and any(v['interval'] for v in reject.values()))
    macro=['六向平均',*np.asarray([r[1:] for r in main]).mean(0).tolist()]
    summary=PUBLIC/(NAME+'.json')
    compact={d:{k:v for k,v in val.items() if k!='by_video'} for d,val in result.items()}
    atom=OUT/'diagnosis_by_video.json'
    atomic_json(atom,{d:result[d]['by_video'] for d in ACTIVE})
    atomic_json(summary,dict(results=compact,macro=macro,accept=passed,gates=reject,calls=paid,new_calls=0,GT_open_attempts=0,
                             per_video=str(atom),sha=file_sha(atom),prediction_seal=file_sha(p)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 比赛场景限定的查询共享',
        'C3/C4 各 45 个完整视频，沿用相同 14,038 个已封存真实问题及原 HOLD。'
        '使用视频原查询词表构造条件组。没有读取未来图像，没有新增模型或教师调用，所有已直接问过的预测位保持不变。'
        '其余四个方向复用原预测。用两条官方 TP 加权汇总路径复算。',
        '预定扩展条件 '+('通过' if passed else '未通过')+'。CAUSAL 是事前指定的主方案。',
        table(['方向','HOLD',*ARMS,'最强同费','满费单框','最强满费','主减父','主减同费','主减满单框'],main+[macro]),
        '## 组内实际语义和答复覆盖',
        table(['方向','视频','组','组内表达','宽/具体对','任一有目标的帧对','正集合完全相同','仅宽有目标',
               '仅具体有目标','共同正行','仅宽正行','仅具体正行','过去预测对新教师的核查次数'],name_rows),
        '固定候选的 IoU≥0.5 一对一匹配只在封存后使用。即使能用相同场景解析，也要用这张表核对标注对象集合。',
        table(['方向','读出','改动','添加','删除','改正确','改错误','改动表达'],recovery),
        table(['方向','读出','差值','95% CI'],interval_rows),
        'bootstrap 为按原视频配对重采样 2,000 次、seed 0。多数比较以 HOLD 为参照。'
        '旧满预算训练参照允许使用完整视频特征。生成 GT 打开为零，全部是开发集。',
        '[事前条件](face_scene_alias_protocol_20261201.md) · [数值及逐视频文件哈希](face_scene_alias_20261201.json)',
    ))+'\n')
    print(dict(gates=reject,passed=passed,macro=macro),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('command',choices=('contract','seal','official','report'))
    cmd=cli.parse_args().command
    if cmd=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[cmd]()
