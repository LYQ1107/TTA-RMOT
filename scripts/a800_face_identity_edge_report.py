"""Independent TrackEval and offline accounting for the preregistered paired observations."""
from collections import Counter
from itertools import groupby
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from scripts.a800_face_identity_edge import OUT, PRIOR, MODES, PAIRS, panel, sample, study, sports_cases, teacher_files, read, file_sha, atomic_json, verify
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC, KD, KD100, CONTROLS, metrics, task
from scripts.a800_face_stream25_report import official, hota
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_delayed_diagnose import Truth

NAME = 'face_identity_edge_20261201'


def visual_cost(folder,actions=None,with_time=False):
    arm,p,v=folder.parts[-3:]
    prior=PRIOR/'ORIGINAL'/p/v
    parent=OUT/'PARENT'/p/v
    if (prior/'sealed.json').exists():
        fallback, hashes=teacher_files(prior)
        parent_actions=prior/'actions.json'
    else:
        fallback=parent/'fresh/batches'
        hashes=read(parent/'sealed.json')['fresh_files']
        parent_actions=parent/'actions.json'
    if actions is None:
        actions=read(parent_actions if arm=='PARENT' else folder/'actions.json')
    total=peak=0
    forward=0.
    for frame,group in groupby(actions,key=lambda r:r['frame_id']):
        rows=list(group)
        name=str(frame)+'.json'
        path=folder/'fresh/batches'/name
        if not path.exists():
            path=fallback/name
            assert file_sha(path)==hashes[name]
        batch=read(path)
        assert [(x['query_id'],x['track_id']) for x in batch['reqs']]==[(r['query_id'],r['track_id']) for r in rows]
        assert len(batch['tokens'])==len(rows)
        total+=sum(batch['tokens'])
        peak=max(peak,batch['peak'])
        forward+=batch['seconds']
    return (total,peak,forward) if with_time else (total,peak)


def audit(c):
    p,v = c['pair'],c['evaluated_video']
    truth = Truth(c['target'],v)
    observations = truth.obs
    result = {}
    reference = OUT/'PARENT'/p/v
    ref = read(reference/'sealed.json')
    actions = read(Path(ref.get('reference',reference))/'actions.json')
    def indexed(records):
        return {(r['frame_id'],r['query_id'],r['track_id']):r['probability'] for r in records}
    original = indexed(actions)
    cache = {}
    def matched(q,frame):
        key = (q,int(frame))
        if key not in cache:
            cache[key] = set(truth.matches(*key))
        return cache[key]
    per_arm = {}
    for arm in ('EDGE','RSI'):
        d = OUT/arm/p/v
        s = read(d/'sealed.json')
        records = read(d/'actions.json')
        actual = indexed(records)
        per_arm[arm] = actual
        counts = Counter(s['counts'])
        counts.pop('weight')
        counts['visual_tokens'],_ = visual_cost(d,records)
        counts.update(s['cost'])
        counts.update(calls=s['calls'],wall=s['wall'],fit=s['fit'],displaced=len(original.keys()-actual.keys()))
        assert len(original)==len(actual)==s['calls']
        events = read(d/'events.json')
        sealed_forecasts = read(d/'repeat_forecasts.json')
        forecast_by_start = {(r['frame'],tuple(r['key'])):r for r in sealed_forecasts}
        for e in events:
            q,a,b = e['key']
            target = matched(q,e['end'])
            y = np.asarray([a in target,b in target],dtype=int)
            counts['distinct_frame'] += e['start']!=e['end']
            counts['different_GT'] += int(y[0]!=y[1])
            product = (e['answers'][0]-e['answers'][1])*(y[0]-y[1])
            counts['ordered_right'] += int(product>0)
            counts['ordered_wrong'] += int(product<0)
            counts['both_GT'] += int(y.sum()==2)
            counts['neither_GT'] += int(y.sum()==0)
            if e['repeat']:
                forecast = forecast_by_start[e['start'],tuple(e['key'])]
                assert forecast['student']==e['student'] and forecast['previous']==e['previous']
                assert read(d/'forecasts'/(str(e['start'])+'.json'))==forecast
                old = np.asarray(e['previous'])
                st = np.asarray(e['student'])
                mix = st+e['before']*(old-st)
                new = np.asarray(e['answers'])
                for label,other in [('teacher',new),('GT',y)]:
                    for method,est in [('previous',old),('student',st),('learned',mix),('fixed',(old+st)/2)]:
                        counts[label+'_sse_'+method] += float(np.square(est-other).sum())
        base = mask_from_seal(d/'BASE',truth.md)
        learned = mask_from_seal(d/'LEARNED',truth.md)
        rank = mask_from_seal(d/'RANK',truth.md)
        for name,mat in [('rank',rank),('learned',learned)]:
            changes = np.argwhere(mat!=base)
            for q,j in changes:
                frame,tr = observations[j]
                direction = 'added' if mat[q,j] else 'dropped'
                outcome = 'match' if tr in matched(int(q),frame) else 'other'
                counts[name+'_'+direction+'_'+outcome] += 1
        result[arm] = dict(counts)
    a,b = per_arm.values()
    keys = a.keys()&b.keys()
    result['parent_cost'] = dict(visual_tokens=visual_cost(reference,actions)[0])
    result['shared'] = dict(calls=len(keys),different_answer=sum(a[k]!=b[k] for k in keys),
                  different_vote=sum((a[k]>.5)!=(b[k]>.5) for k in keys))
    return p+'/'+v,result


def main():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    start = time.perf_counter()
    seal = read(OUT/'before_eval.json')
    for path,h in seal['units'].items():
        d = Path(path)
        assert file_sha(d/'sealed.json')==h
        s = verify(d)
        if 'reference' in s:
            assert file_sha(Path(s['reference'])/'sealed.json')==s['reference_sha']
    jobs = evaluate_many(seal['tasks'],max_workers=14)
    atomic_json(OUT/'official.json',jobs)
    with ProcessPoolExecutor(10) as pool:
        details = dict(pool.map(audit,panel()))
    scopes = [('先导',sample(),PAIRS),('KITTI全四视频',study(),('C2','C5')),('Sports原视频首段',sports_cases(),('C3','C4'))]
    rows,ablation,behavior,quality,cost = [],[],[],[],[]
    results = {}
    for name,cases,dirs in scopes:
        for p in dirs:
            vids = sorted(c['evaluated_video'] for c in cases if c['pair']==p)
            all_tasks = {'PARENT':[task(OUT/'PARENT'/p/v,'BASE') for v in vids]}
            for a in ('EDGE','RSI'):
                for m in MODES:
                    all_tasks[a+'/'+m] = [task(OUT/a/p/v,m) for v in vids]
            for label,k in CONTROLS.items():
                all_tasks['25_'+label] = [task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
                if label!='POOLED':
                    all_tasks['100_'+label] = [task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
            all_metrics = {k:metrics(tasks) for k,tasks in all_tasks.items()}
            h = {k:m['HOTA'] for k,m in all_metrics.items()}
            primary = h['RSI/LEARNED']
            matched = max(h['25_'+k] for k in CONTROLS)
            rows.append([name,p,len(vids),h['PARENT'],primary,primary-h['PARENT'],primary-matched,
                         primary-h['100_SINGLE'],primary-h['100_FACE']])
            intervals = {}
            groups = sorted(set(v.rsplit('_c',1)[0] for v in vids))
            if len(groups)>1 and p not in ('C2','C5'):
                idx = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
                def draws(key):
                    grouped = np.stack([sum(official([t]) for t in all_tasks[key] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                    return hota(grouped[idx].sum(1))
                keys = ['PARENT','EDGE/LEARNED','RSI/BASE','RSI/FIXED','100_SINGLE','100_FACE']
                score = draws('RSI/LEARNED')
                for k in keys:
                    intervals[k] = np.percentile(score-draws(k),[2.5,97.5]).tolist()
            totals = {}
            for arm in ('EDGE','RSI'):
                total = Counter()
                for v in vids:
                    total.update(details[p+'/'+v][arm])
                totals[arm] = dict(total)
                ablation.append([name,p,arm,*[h[arm+'/'+m] for m in MODES]])
                behavior.append([name,p,arm,*[total[k] for k in ('calls','displaced','complete','distinct_frame','cancelled','unfinished','repeat','ordered_right','ordered_wrong','both_GT','neither_GT')]])
                cost.append([name,p,arm,*[total[k] for k in ('calls','visual_tokens','borrowed_full_batch','restored','new_physical','common_fixed','forward_s','fit','wall')]])
                quality.append([name,p,arm,*[total[k] for k in ('rank_added_match','rank_added_other','rank_dropped_match','rank_dropped_other','learned_added_match','learned_added_other','learned_dropped_match','learned_dropped_other')]])
            results[name+'/'+p] = dict(videos=vids,original_video_groups=groups,metrics=all_metrics,intervals=intervals,totals=totals)
    primary_rows = [r for r in rows if r[0]=='先导']
    mean = np.mean([r[3:] for r in primary_rows],axis=0).tolist()
    overall = {a:Counter() for a in ('EDGE','RSI','shared','parent_cost')}
    for s in details.values():
        for a,total in overall.items():
            total.update(s[a])
    interval_rows = [[k,b,*interval] for k,z in results.items() for b,interval in z['intervals'].items()]
    r = overall['RSI']
    doc = ['# 主动比较名单边界的两个身份',
           f'六方向同费先导：原 PCD 学生 {mean[0]:.3f} HOTA，主动比较并使用回访学权 {mean[1]:.3f}；差 {mean[2]:+.3f}。相对最强同费蒸馏 {mean[3]:+.3f}，相对满费单框 {mean[4]:+.3f}，相对满费双视野 {mean[5]:+.3f}。完整四视频 KITTI 与独立 Sports 原视频片段另列。',
           table(['范围','方向','视频段','原选题','主动+回访','相对原选题','相对最强同费','相对满费单框','相对满费双视野'],rows+[['先导','六向等权',12,*mean]]),
           '## 同一实际问题流下的读出',table(['范围','方向','选题','原读出','保数交换','直接成员','固定半权','回访学权成员','回访学权排序'],ablation),
           'EDGE 为只购新对，权重恒等于 0.5。RSI 优先回访与学生冲突的旧对。读出比较固定实际问答；两种选题在同一帧购买同一问题时，涉及其他改动的批仍可能产生不同软概率。机器表报告交集问题、概率不同及二值回答不同的次数。',
           '## 正式结算之前的观察与离线误差来源',table(['范围','方向','选题','逻辑问数','替换问题','完整对','跨帧完成','中断','片尾未完','真实回访','偏好正确','偏好错误','两人均匹配','两人均不匹配'],behavior),
           '偏好在完成帧的两个物理 ID 与离线一对一 IoU≥0.5 标签比较；只在一正一负且教师未给相同概率时计正确或错误。跨帧两个输入可能对应不同姿态。',
           table(['范围','方向','选题','排名增匹配','排名增非匹配','排名删匹配','排名删非匹配','成员增匹配','成员增非匹配','成员删匹配','成员删非匹配'],quality),
           f"不重复计面板：RSI 完成 {r['complete']} 对，其中 {r['repeat']} 次是真正的稍后回访。权重比较使用第一次回答前固定的旧教师预报和学生预报，机器表同时提供相对下一次教师回答与相对 GT 的平方误差和。",
           '## 配对区间',table(['范围','参照（主动回访学权减参照）','2.5%','97.5%'],interval_rows),
           'Sports 按原视频、Dance 按视频重采样 2,000 次，seed 0。先导 Sports 的两段同源，KITTI 仅四视频，均只报点估计。所有目标均已用于开发。',
           '## 成本与复现',table(['范围','方向','选题','逻辑调用','视觉 token','整批借用','本轮恢复','新增实测样本','其中沿用相同原答','教师前向秒','适配与输出秒','累计各视频墙秒'],cost),
           f"40 单元原注视 / EDGE / RSI 视觉 token 分别为 {overall['parent_cost']['visual_tokens']:,} / {overall['EDGE']['visual_tokens']:,} / {overall['RSI']['visual_tokens']:,}，按真实输入逐批读取。三臂逐帧逻辑调用和付费帧相同。成本行有重叠样本，不直接跨范围累加。PCD 为冻结学生，实际询问冻结 2B。整批复用和跨卡并行使这些耗时只反映本次实验；冷启动端到端速度仍需在候选方法上另测。先导生成 GT 打开为零、因果帧逐问核查，预测封存后启动独立官方 TrackEval。",
           '[预注册与论文动机](face_identity_edge_protocol_20261201.md) · [逐单元归因、全部官方指标、成本与 SHA](face_identity_edge_20261201.json)']
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=results,units=details,means=mean,totals=overall,archive=str(OUT),
                selection='preregistered',master=file_sha(OUT/'before_eval.json'),official=jobs,seconds=time.perf_counter()-start))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print(mean,flush=True)


if __name__=='__main__':
    main()
