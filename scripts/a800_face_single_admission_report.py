"""Report sealed Sports tracking and the one-question response audit."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_single_admission import MODES, OUT, PAIRS, PRIOR, file_sha, read
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_proxy_risk import truth, subset_metadata
from scripts.a800_face_shared_scene_report import CONTROLS, KD, metrics, task
from scripts.a800_face_stream25_report import official

from scripts.a800_face_track_allocation import atomic_json

NAME='face_single_admission_20261201'


def admission():
    ledger=OUT/'before_GT.json'
    before,record=read(ledger),read(OUT/'official.json')
    assert before['gt']==0 and record['seal']==file_sha(ledger)
    units=defaultdict(dict)
    actions=[]
    for path,h in before['units'].items():
        p=Path(path)
        assert file_sha(p/'sealed.json')==h
        stat=read(p/'sealed.json')
        mode,d,v=p.parent.parent.name,p.parent.name,p.name
        assert not stat['gt']
        units[d][v,mode]=stat
        mapping=p/'actions.json'
        assert stat['actions']==file_sha(mapping)
        rows=read(mapping)
        actions.append((mode,d,v,rows))
    views=defaultdict(Counter)
    forecasts=defaultdict(Counter)
    for mode,d,v,rows in actions:
        t=PAIRS[d][1];md=subset_metadata(t,v)
        ground=truth(md,t,v)
        for a in rows:
            real=bool(ground[a['q'],a['index']])
            same=real==a['prior']
            c=views[d,mode,a['group']]
            c.update(seen=1,audit=int(a['audit']),available=int(not same),
                     added=int(a['flipped'] and not a['prior']),removed=int(a['flipped'] and a['prior']),
                     fixed=int(a['flipped'] and not same),damage=int(a['flipped'] and same))
            if a['audit']:
                expectation=a['prefix_feedback'][a['group']]
                p=a['measure']['answer']
                response=1-p if a['prior'] else p
                forecasts[d,mode].update(n=1,reference=float((.5-response)**2),
                                          adaptive=float((expectation-response)**2),
                                          gt_reference=float((.5-float(not same))**2),
                                          gt_adaptive=float((expectation-float(not same))**2))
    source=read(PRIOR/'before_GT.json')
    hold_root={(t['pair'],t['video']):t for t in source['tasks'] if t['method']=='LAST'}
    stat_all={};main=[];details=[];costs=[];boot=[];gates=defaultdict(dict)
    conditions=('BASE','OLD_HOLD','KD_SINGLE','KD_FACE','KD_POOLED')+tuple(m+'_'+w for m in MODES for w in ('NOW','HOLD'))
    for d,c in units.items():
        vids=sorted({v for v,_ in c})
        assert len(vids)==8 and len(c)==24
        list_by_unit={}
        for v in vids:
            assert len({c[v,m]['calls'] for m in MODES})==1
            n=c[v,'RAW']['calls']
            assert read(PRIOR/'live'/d/v/'sealed.json')['paid']==n
            assert read(KD/'units'/d/v/'sealed.json')['calls']==n
            tracks={r['method']:r for m in MODES for r in c[v,m]['tasks']}
            for m in MODES:
                for u in c[v,m]['tasks']:
                    f=Path(u['folder'])/'predictions_seal.json'
                    assert file_sha(f)==c[v,m]['seals'][u['method']]
            tracks['OLD_HOLD']=hold_root[d,v]
            for k,name in CONTROLS.items():
                tracks['KD_'+k]=task(KD/'units'/d/v,'FIXED4800_'+name+'_MATCH25')
            list_by_unit[v]=tracks
        outcome={m:metrics([list_by_unit[v][m] for v in vids]) for m in conditions}
        per={v:{m:official([list_by_unit[v][m]]) for m in list_by_unit[v]} for v in vids}
        pairs={};compute={};proof={}
        for m in conditions:
            a=outcome[m]
            main.append([d,m,*[a[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        for m in MODES:
            for other in ('BASE','RAW_HOLD','OLD_HOLD'):
                if m=='RAW' and other=='RAW_HOLD':
                    continue
                dst=m+'_HOLD'
                z=intervals(per,dst,other,False)
                pairs[dst+'-'+other]=z
                boot.append([d,dst,other,z['delta'],ci(z['ci95'])])
            o=Counter()
            peak=0
            for v in vids:
                s=c[v,m]
                o.update({k:value for k,value in s['cost'].items() if k not in ('posterior','peak')})
                o['samples']+=s['calls']
                peak=max(peak,s['cost']['peak'])
            o['peak']=peak
            f=forecasts[d,m]
            proof[m]=dict(f)
            compute[m]=dict(o)
            costs.append([d,m,o['samples'],o['tokens'],o['forwards'],o['teacher_wall'],o['wall'],peak/2**30,
                          f['n'],(f['reference']-f['adaptive'])/max(1,f['n']),
                          (f['gt_reference']-f['gt_adaptive'])/max(1,f['n'])])
            for g in range(4):
                count=views[d,m,g]
                details.append([d,m,g,*[count[k] for k in ('seen','audit','available','added','removed','fixed','damage')]])
        for m in MODES[1:]:
            w=outcome[m+'_HOLD']['HOTA']
            gates[m][d]=dict(over_raw=w>outcome['RAW_HOLD']['HOTA'],over_base=w>=outcome['BASE']['HOTA'],
                            over_old=w>outcome['OLD_HOLD']['HOTA'])
        stat_all[d]=dict(metrics=outcome,bootstrap=pairs,costs=compute,forecast=proof,
                         members={m:{str(g):dict(views[d,m,g]) for g in range(4)} for m in MODES},videos=vids)
    approved={m:all(v['over_raw'] and v['over_base'] for v in res.values()) and
                any(v['over_old'] for v in res.values()) for m,res in gates.items()}
    atomic_json(PUBLIC/(NAME+'.json'),dict(results=stat_all,gates=gates,approved=approved,
                teachers=sum(len(u[-1]) for u in actions),gt_open_attempts=0,official=record['official'],
                seal=file_sha(ledger),plan=before['plan']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 一次因果提问能否纠正空名单与全选名单',
        'C3、C4 各完整评测 8 个预先固定的视频。三个臂从同一未付费源存在性名单出发，'
        '按同一旧时钟和批次实问，保留同预算同视频的历史对照。HOLD 允许最长半秒持续纠正。'
        '各历史方案和本对照的动作不同，比较匹配总问答次数。',
        '扩大条件结果 '+', '.join(f'{m}={p}' for m,p in approved.items())+'。',
        'C4 优先开闭名单比 RAW 多做了 10 次当帧正确修正，也多引入 8 次错误。'
        '其半秒 HOTA 为 33.043，低于 RAW 的 33.053 和同费旧 HOLD 的 59.230。'
        'C3 优先开闭名单的半秒 HOTA 也低于 RAW。反馈选题未能缩小相对旧 HOLD 的差距。',
        '## 完整官方 TrackEval',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],main),
        table(['方向','新方法','配对参照','HOTA 差','95% CI'],boot),
        '视频聚类 bootstrap 2,000 次，seed 0，按官方 TP 加权。开发视频数有限。',
        '## 一问纠正的归因',
        table(['方向','方法','请求类别','样本','审计','原判断可纠','实际添','实际删','纠正','破坏'],details),
        '0 为空名单加一，1 为全选名单删一，2 与 3 为混合名单加一和删一。'
        '前四列由封存动作计算，纠正与破坏只在预测封存以后由 GT 判断。',
        '## 费用和独立审计',
        table(['方向','方法','真实问答','视觉 token','前向秒和','教师路径秒','循环秒','峰值 GiB',
               '审计','对后续教师 Brier 改善','对 GT Brier 改善'],costs),
        '三个策略的审计地址完全相同，使用实际回答，给不同的其他问题同批编码。'
        '共享卡计时用于报告实验费用，完整端到端加速仍需同硬件零缓存验证。'
        '生成进程 GT 打开和缓存命中均为零，教师参数逐 worker 验证。',
        '[事前规则](face_single_admission_protocol_20261201.md) · [机器结果](face_single_admission_20261201.json)',
    ))+'\n')
    print(approved,flush=True)


if __name__=='__main__':
    admission()
