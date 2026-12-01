"""Independent post-seal TrackEval and physical-ID audit of the purchased observations."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.a800_face_count_gaze import OUT,HISTORY,ARMS,PAIRS,cohort,read,file_sha,atomic_json
from scripts.a800_face_shared_scene_report import task,metrics,KD,KD100,CONTROLS,PUBLIC
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_stream25_report import official,hota


def diagnose(d,truth):
    s=read(d/'sealed.json')
    counts=Counter(calls=s['actual_calls'],recoveries=s['recovered_calls'],wall=s['wall'],
                   forward=s['gpu_forward_seconds'],fit=s['stats']['adapt_and_emit_sec'])
    receipts=read(d/'forecasts.json')
    for b in receipts:
        chosen=b['chosen']
        counts['batches']+=1
        counts['recursive_changes']+=int(b['fixed']!=b['learned'])
        counts['retargets']+=int(b['original']!=chosen)
        last=b['predictions'][-1]
        matches=truth.matches(last['q'],b['frame'])
        error=len(matches)-b['before_count']
        counts['wrong_count']+=int(error!=0)
        counts['outside_count_hypotheses']+=int(abs(error)>1)
        if b['original']!=chosen:
            counts['old_could_fix']+=int(b['original_member']!=(b['original'] in matches))
            counts['old_GT_member']+=int(b['original'] in matches)
            counts['new_GT_member']+=int(chosen in matches)
            counts['new_could_fix']+=int(last['member']!=(chosen in matches))
            counts['new_teacher_right']+=int((last['answer']>.5)==(chosen in matches))
        if b['reserved']:
            for r in b['predictions']:
                if r['first']:
                    counts['verified']+=1
                    for key in ('fixed','learned','source'):
                        counts[key+'_sse']+=(r['answer']-r[key])**2
    return counts


def make(full):
    scope='full' if full else 'pilot'
    seal=OUT/(scope+'_before_GT.json')
    data=read(seal)
    assert (OUT/(scope+'_eval.json')).exists() and all(file_sha(Path(d)/'sealed.json')==h for d,h in data['units'].items())
    results={};rows=[];kdrows=[];cost=[];detail=[];opportunity=[];comparisons={}
    for pair in PAIRS:
        sample=cohort(pair,full)
        vids=[c['evaluated_video'] for c in sample]
        tasks={'ORIGINAL':[task(HISTORY/'online'/'B0'/pair/v,'VISUAL') for v in vids]}
        for arm in ARMS:
            tasks[arm]=[task(OUT/arm/pair/v,'VISUAL') for v in vids]
        for tag,kind in CONTROLS.items():
            for prefix,root,suffix in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                tasks[prefix+'/'+tag]=[task(root/'units'/pair/v,'FIXED4800_'+kind+'_'+suffix) for v in vids]
        m={k:metrics(t) for k,t in tasks.items()}
        h={k:x['HOTA'] for k,x in m.items()}
        best=max(h[k] for k in h if k.startswith('25/'))
        fullbest=max(h[k] for k in h if k.startswith('100/'))
        rows.append([pair,*[h[k] for k in ['ORIGINAL',*ARMS]],h['RECURSIVE']-h['ORIGINAL'],
                     h['RECURSIVE']-h['FIXED'],h['RECURSIVE']-best,h['RECURSIVE']-fullbest])
        kdrows.append([pair,*[h[p+'/'+k] for p in ('25','100') for k in CONTROLS]])
        diag={a:Counter() for a in ARMS}
        for c in sample:
            v=c['evaluated_video'];truth=Truth(c['target'],v)
            for a in ARMS:diag[a].update(diagnose(OUT/a/pair/v,truth))
        for a,z in diag.items():
            assert z['verified']>0
            opportunity.append([pair,a,z['batches'],z['wrong_count'],z['outside_count_hypotheses'],z['retargets'],z['old_could_fix'],z['new_could_fix']])
            cost.append([pair,a,z['calls'],z['recoveries'],z['retargets'],z['recursive_changes'],
                         z['forward'],z['wall'],z['fit']])
            detail.append([pair,a,z['verified'],z['fixed_sse']/z['verified'],z['learned_sse']/z['verified'],
                           z['old_GT_member'],z['new_GT_member'],z['new_could_fix'],z['new_teacher_right']])
        if full and pair not in ('C2','C5'):
            names=[v.rsplit('_c',1)[0] if pair in ('C3','C4') else v for v in vids]
            clusters,idx=np.unique(names,return_inverse=True)
            weights=np.eye(len(clusters))[np.random.RandomState(0).randint(len(clusters),size=(2000,len(clusters)))].sum(1)[:,idx]
            boot={}
            for label,t in tasks.items():
                stats=np.stack([official([v]) for v in t])
                boot[label]=hota(np.einsum('ij,jkl->ikl',weights,stats))
            comparisons[pair]={k:np.percentile(boot['RECURSIVE']-boot[k],[2.5,97.5]).tolist() for k in boot if k!='RECURSIVE'}
        results[pair]=dict(metrics=m,diagnostics={k:dict(v) for k,v in diag.items()},videos=vids)
    means=np.mean([row[1:] for row in rows],axis=0)
    positive=sum(row[4]>0 for row in rows)
    disagreements=sum(results[p]['diagnostics']['RECURSIVE'].get('recursive_changes',0) for p in results)
    gate=bool(means[3]>0 and positive>=3 and disagreements>0)
    rows.append(['六方向等权',*means.tolist()])
    payload=dict(seal=file_sha(seal),scope=scope,results=results,bootstrap=comparisons,means=means.tolist(),
                 positive=positive,decisions_changed=disagreements,pilot_expansion_gate=gate)
    stem=PUBLIC/('face_count_gaze_'+scope+'_20261201')
    atomic_json(stem.with_suffix('.json'),payload)
    verdict='达到先导扩展条件' if gate else '未达到先导扩展条件'
    sections=['# 按人数不确定性选择真实注视对象',
        f'{len(data["units"])//2} 个方向–视频，25% 预算。递归注视相对原注视 {means[3]:+.3f} HOTA，{positive}/6 个方向提高；相对固定注视 {means[4]:+.3f}。相同历史上递归权重改变 {disagreements} 次选题。{verdict}。',
        table(['方向','原注视','固定方差规则','付费复核递归','递归−原','递归−固定','递归−同费最强','递归−满费最强'],rows),
        table(['方向',*[p+'/'+k for p in ('25','100') for k in CONTROLS]],kdrows),
        '实验沿用实际在线教师反馈和相同 VISUAL 读出。每一问的时间与原流核实，单批最多四问。原注视、两种新注视均按 HOTA 的 TP 加权官方口径聚合。机器文件另含 DetA、AssA、IDF1、IDSW。先导每方向两个既有开发视频，仅报点估计。',
        '## 递归是否真的改变了下一次注视',
        table(['方向','臂','真实问题','本臂断点读回','替换原选题','本历史固定/递归异选','前向秒','各视频墙钟秒之和','适配及输出秒'],cost),
        '前向耗时为批次实测和，墙钟包含特征读取、教师前处理与输出生成。严格同硬件零缓存冷启动的两倍提速目标需单独验证。',
        '## 哪些预测通过了真实回答的校验',
        table(['方向','臂','首次保留验证','固定均方误差','递归均方误差','换前GT正','换后GT正','换后原成员判断错','换后教师判断对'],detail),
        table(['方向','臂','付费批','该句付费前人数错','差距大于一人','换注视','原位置成员错','新位置成员错'],opportunity),
        '人数以当帧 IoU≥0.5 一对一可匹配的真实候选数计算。这项事后分析检验三个人数假设是否覆盖了真正错误，末两列使用相同历史、同帧和同句。逐视频墙钟是最后一次成功执行的时间，断点读回的批次仍按原始实测前向计入累计成本。',
        '均方误差以预报与冻结教师软回答之差计算，使用每个保留批内此前从未问过的对。末四列只在真实替换位置、预测封存后读取官方 GT；“可纠错”指付费前名单中该人的成员判断与 GT 不同。双视野与教师全程固定，所有验证使用官方 Val 开发数据。',
        '[预注册与文献](face_count_gaze_protocol_20261201.md) · [上一轮 148 单元](face_delayed_findings_20261201.md)']
    stem.with_suffix('.md').write_text('\n\n'.join(sections)+'\n')
    return payload


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--all',action='store_true')
    r=make(ap.parse_args().all)
    print(r['means'],r['positive'],r['decisions_changed'],r['pilot_expansion_gate'])

