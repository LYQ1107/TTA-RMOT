"""Evaluate frozen trial predictions and whether witness decisions transfer to unasked identities."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import time
from pathlib import Path
import numpy as np
from scripts.a800_face_count_witness import OUT, FULL, PAIRS, MODES, PUBLIC, cases, read, file_sha, atomic_json, verify
from scripts.a800_face_shared_scene_report import KD,KD100,CONTROLS,task,metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_measurement_tables import table


def audit(c):
    p,v=c['pair'],c['evaluated_video'];d=OUT/p/v
    s=verify(d);truth=Truth(c['target'],v);seen={}
    count=Counter({k:s[k] for k in ('supports','unwitnessed','witnessed','admits','calls','seconds','episodes')})
    detailed=[]
    for e in read(d/'validations.json'):
        t,i=e['frame'],e['q'];cachekey=(i,t)
        if cachekey not in seen:seen[cachekey]=truth.matches(i,t)
        g=seen[cachekey]
        forecasts=read(d/'forecasts'/(str(t)+'.json'))
        orig=next(r for r in forecasts if r['q']==i)
        assert all(orig[k]==e[k] for k in orig)
        truth_delta=0;strict_delta=0
        for r in e['other']:
            true=r['track'] in g
            net=int(r['new']==true)-int(r['old']==true)
            truth_delta+=net;strict_delta+=net*int(r['global_new'])
            count['unasked_changed']+=1
        yes=e['admit']
        wg=sum(int(r['new']==(r['track'] in g))-int(r['old']==(r['track'] in g)) for r in e['witnesses'])
        fresh=[(r,a) for r,a in zip(e['witnesses'],e['answers'],strict=True) if r['global_new']]
        sg=sum((r['old']-a)**2-(r['new']-a)**2 for r,a in fresh)
        count.update(witness_tracks=len(e['witnesses']),strict_witness_tracks=len(fresh),
            witness_gt_all=wg,witness_gt_accept=wg*int(yes),hard_disagree=int(e['gain']!=0),
            unasked_always=truth_delta,unasked_accept=truth_delta*int(yes),witness_tie=int(e['gain']==0),
            strict_opportunities=int(bool(fresh)),strict_informative=int(sg!=0),strict_unasked= strict_delta*int(sg>0),
            informative_with_GT_net=int(e['gain']*truth_delta!=0),correct_sign=int(e['gain']*truth_delta>0),
            strict_with_GT_net=int(sg*strict_delta!=0),strict_correct_sign=int(sg*strict_delta>0),
            gt_best=max(0,truth_delta))
        detailed.append(dict(frame=t,q=i,start=e['start'],witness_gain=e['gain'],witness_GT_net=wg,
            unasked_net=truth_delta,strict_witness_gain=sg,strict_unasked_net=strict_delta))
    return p,v,dict(count),detailed


def aggregate_control(p,vids,root,method):
    return [task(root/'units'/p/v,method) for v in vids]


def main():
    start=time.perf_counter();index=read(OUT/'before_eval.json')
    assert len(index['units'])==148 and len(index['tasks'])==592
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in index['units'].items())
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    jobs=evaluate_many(index['tasks'],max_workers=14)
    atomic_json(OUT/'official_eval.json',jobs)
    units={};by=defaultdict(Counter);rows=[];controls=[];points={};cis={};witness_rows=[];nat={}
    with ProcessPoolExecutor(10) as pool:
        for p,v,c,data in pool.map(audit,cases()):
            units[p+'/'+v]=c;by[p].update(c)
            atomic_json(OUT/p/v/'offline_witness_outcomes.json',data)
    for p in PAIRS:
        vids=sorted(k.split('/',1)[1] for k in units if k.startswith(p+'/'))
        groups={m:[task(OUT/p/v,m) for v in vids] for m in MODES}
        for tag,kind in CONTROLS.items():
            groups['25_'+tag]=aggregate_control(p,vids,KD,'FIXED4800_'+kind+'_MATCH25')
        for tag in ('SINGLE','FACE'):
            groups['100_'+tag]=aggregate_control(p,vids,KD100,'FIXED4800_'+CONTROLS[tag]+'_FULL')
        m={k:metrics(ts) for k,ts in groups.items()}
        base=metrics([task(FULL/'ORIGINAL'/p/v,'VISUAL') for v in vids])
        for k in base:assert abs(base[k]-m['BASE'][k])<1e-8
        points[p]=m
        z=m['VALIDATED'];score=z['HOTA']
        rows.append([p,*[m[k]['HOTA'] for k in MODES],score-m['BASE']['HOTA'],score-m['DELAY']['HOTA'],z['DetA'],z['AssA'],z['IDF1']])
        controls.append([p,score,*[score-m[t]['HOTA'] for t in ('25_SINGLE','25_FACE','25_POOLED','100_SINGLE','100_FACE')]])
        a=by[p]
        witness_rows.append([p,a['supports'],a['unwitnessed'],a['witnessed'],a['admits'],a['witness_tie'],a['witness_tracks'],
            a['strict_witness_tracks'],a['unasked_always'],a['unasked_accept'],a['correct_sign'],a['informative_with_GT_net']])
        names=[v.split('_c')[0] if p in ('C3','C4') else v for v in vids]
        clusters,idx=np.unique(names,return_inverse=True)
        nat[p]=len(clusters)
        if len(vids)>4:
            w=np.eye(len(clusters))[np.random.RandomState(0).randint(len(clusters),size=(2000,len(clusters)))].sum(1)[:,idx]
            draws={}
            for k,ts in groups.items():
                stats=np.stack([official([t]) for t in ts])
                assert abs(float(hota(stats.sum(0)))-m[k]['HOTA'])<1e-8
                draws[k]=hota(np.einsum('uv,vij->uij',w,stats))
            cis[p]={k:np.quantile(draws['VALIDATED']-v,[.025,.975]).tolist() for k,v in draws.items() if k!='VALIDATED'}
        else:cis[p]=None
    mean=np.mean([r[1:] for r in rows],axis=0).tolist()
    a=Counter()
    for counts in by.values():a.update(counts)
    name='face_count_witness_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=points,mean=mean,subset=by,units=units,total=a,bootstrap=cis,clusters=nat,
        archive=str(OUT),gt_free_seal=file_sha(OUT/'before_eval.json'),offline_wall_seconds=time.perf_counter()-start))
    cirows=[[p,*['点估计' if cis[p] is None else '[%.3f, %.3f]'%tuple(cis[p][m]) for m in ('BASE','DELAY','100_SINGLE','100_FACE')],
             nat[p]] for p in PAIRS]
    lines=['# 两条不同物理轨迹能否共同支持整句人数更新',
        f'25% 已购真实注视流，全 148 单元、3,506 条查询、14,038 个逻辑调用。验证采纳后的宏平均 HOTA 为 {mean[3]:.3f}，原视觉为 {mean[0]:.3f}，延迟后无条件采纳为 {mean[2]:.3f}。完整原视觉在每个候选上逐行复现，四个读出均独立封存。生成进程 GT 打开数、新增 VLM 调用均为零。',
        table(['方向','原视觉','立即采纳','等见证后均采纳','见证改善才采纳','较原视觉','较光等待','DetA','AssA','IDF1'],rows+[['宏平均',*mean]]),
        '固定同一原支付策略、强原排序与共用外观输入，这一比较归因于采用新人数的规则。下表为验证读出相对于三种 25% 及两种 100% 的 9,352 维、4,800 步蒸馏对照的 HOTA 差。',table(['方向','验证读出','同费单框','同费双视野','同费池化','满费单框','满费双视野'],controls+[['宏平均',*np.mean([r[1:] for r in controls],axis=0).tolist()]]),
        '## 另一个人的回答提供了多少证据',
        '同句、不同帧、不同物理身份。每一支持批在第一次遇到新的验证身份后结束。表中未问人数净值比较验证帧答复到来前，在同句其他尚未问过的身份上更改人数与沿用已采纳人数。符号命中只对验证软答和他人实际净值都严格非零的批次计算。两次受控实验所处的学习器状态和候选更新方式不同。',
        table(['方向','提出更新','无见证','见证批','采纳','平局','验证身份','其中任一句均未问过','全采纳对他人净值','门控对他人净值','符号命中','符号可判'],witness_rows),
        f'支持批共 {a["supports"]:,} 个，{a["witnessed"]:,} 个取得另一身份的验证，其中 {a["hard_disagree"]:,} 个验证批能区分两份名单。全部提议在未问对象上的净值 {a["unasked_always"]:+,}，按下一身份采纳为 {a["unasked_accept"]:+,} 行。更严格的所有查询均从未付费身份子集，其验证与同样严格的其他对象真值符号都可区分的批次为 {a["strict_with_GT_net"]}，吻合 {a["strict_correct_sign"]}。同一教师、相近帧上的不同身份回答仍可能相关。持续时间会影响行数指标。',
        '## 配对不确定性与成本',table(['方向','较原视觉','较光等待','较满费单框','较满费双视野','原视频数'],cirows),
        f'使用原视频聚类重采样 2,000 次、seed 0；KITTI 仅列点估计。各生成单元的墙钟之和为 {a["seconds"]:.1f} 秒（并行）。这项归因复用了完整 DINO 外观输入与既有教师测量。它不构成无额外外观主干或从原图启动的速度证据。全部目标验证集已用于开发。',
        '[预注册](face_count_witness_protocol_20261201.md) · [逐方向指标、全部区间、逐视频统计](face_count_witness_20261201.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(lines)+'\n')
    print(mean,dict(a),flush=True)


if __name__=='__main__':main()
