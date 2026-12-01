"""Evaluate sealed paid-confirmation streams and their readouts."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_peer_fixation import DEST,EDGE,PAIRS,MODES,cohort,cases,read,file_sha,atomic_json
from scripts.a800_face_shared_scene_report import PUBLIC,metrics,task,KD,KD100,CONTROLS
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_delayed_diagnose import Truth


def report(scope):
    data = cohort() if scope=='panel' else cases()
    seal = DEST/(scope+'_seal.json')
    official_part(seal,DEST/(scope+'_official.json'))
    rows,cirows,checks,metricrows = [],[],[],[]
    result = {}
    for p in PAIRS:
        vids = [c['evaluated_video'] for c in data if c['pair']==p]
        tasks = {m:[task(DEST/p/v,m) for v in vids] for m in MODES}
        tasks['PARENT'] = [task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for m,k in CONTROLS.items():
            tasks['25_'+m] = [task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if m!='POOLED':
                tasks['100_'+m] = [task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        vals = {a:metrics(ts) for a,ts in tasks.items()}
        h = {a:z['HOTA'] for a,z in vals.items()}
        rows.append([p,len(vids),h['PARENT'],*[h[m] for m in MODES],h['FLOW']-h['PARENT'],h['HOLD']-h['BLIND'],
                     h['SAFE']-h['HOLD'],h['SAFE']-h['PARENT'],h['SAFE']-max(h['25_'+m] for m in CONTROLS),h['SAFE']-h['100_SINGLE'],h['SAFE']-h['100_FACE']])
        for m,z in vals.items():
            metricrows.append([p,m,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        z = Counter()
        for v in vids:
            d = DEST/p/v
            stamp = read(d/'sealed.json')
            truth = Truth(PAIRS[p][1],v)
            z.update(stamp['cost'])
            z.update({k:stamp[k] for k in ('calls','wall','fit','new_checks')})
            for e in read(d/'events.json'):
                r = read(d/'nominations'/f"{e['frame']}.json")
                assert all(e[k]==v for k,v in r.items())
                g = e['track'] in truth.matches(e['q'],e['frame'])
                new = e['opinion']>.5
                actual = e['answer']>.5
                assert new!=e['previous'] and (actual==new)==e['accepted']
                z.update(previous_correct=int(bool(g)==e['previous']),guess_correct=int(new==g),teacher_correct=int(actual==g),
                         confirms=int(e['accepted']),safe=int(e['accepted'] and e['allow']))
        checks.append([p,*[z[k] for k in ('calls','new_checks','previous_correct','guess_correct','teacher_correct','confirms','safe',
                     'borrowed','fresh','restored','tokens','forward_s','fit','wall')]])
        ci = {}
        groups = sorted({v.rsplit('_c',1)[0] for v in vids})
        if p not in ('C2','C5') and len(groups)>1:
            idx = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(m):
                a = np.stack([sum(official([t]) for t in tasks[m] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(a[idx].sum(1))
            stored = {m:draws(m) for m in ('PARENT',*MODES)}
            for l,r in [('FLOW','PARENT'),('NOW','FLOW'),('HOLD','BLIND'),('HOLD','FLOW'),('SAFE','HOLD'),('SAFE','PARENT')]:
                interval = np.percentile(stored[l]-stored[r],(2.5,97.5)).tolist()
                ci[l+'-'+r] = interval
                cirows.append([p,l+' − '+r,*interval])
        result[p] = dict(metrics=vals,cost=dict(z),ci=ci)
    mean = np.mean([r[2:] for r in rows],axis=0).tolist()
    gate = bool(mean[-5]>0 and mean[-4]>0 and all(result[p]['metrics']['SAFE']['HOTA']>result[p]['metrics']['PARENT']['HOTA'] for p in ('C3','C4')))
    name = 'face_peer_fixation_'+scope+'_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=result,mean=mean,gate=gate,archive=str(DEST),seal=file_sha(seal)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 把初次外观复核纳入既有预算后的正式跟踪',
        f'{len(data)} 个方向–视频。SAFE 相对原主动方案 {mean[-4]:+.3f} HOTA，相对全部已确认意见都持续生效的 HOLD {mean[-5]:+.3f}。预定扩展条件{"满足" if gate else "未达到"}。',
        table(['方向','视频','原主动',*MODES,'只换流−原','确认−盲信','递归−确认','递归−原','较强同费','较满单框','较满双视野'],rows+[['宏平均',len(data),*mean]]),
        table(['方向','逻辑问数','新复核','旧判断正确','猜测正确','教师正确','教师确认','允许持续','复用原批','新前向样本','恢复','视觉token','记录前向秒','适配输出秒','各单元墙秒和'],checks),
        table(['方向','比较','2.5%','97.5%'],cirows),
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],metricrows),
        '新流和原流逐帧付费名额相同，首次替换前逐行比对强学生原预测。真实不同问题触发教师前向，并检查实际帧历史。读出共享同一条新流。生成 GT 打开为零，全部预测封存后进行官方评测。Sports 按原视频聚类，只有一个原视频的方向与 KITTI 只给点估计。开发集先导；共享卡与缓存下的计时不代表无缓存端到端提速。',
        '[运行前规则](face_peer_fixation_protocol_20261201.md) · [机器结果](%s.json)'%name])+'\n')
    print(dict(mean=mean,gate=gate),flush=True)


if __name__=='__main__':
    report(sys.argv[1])
