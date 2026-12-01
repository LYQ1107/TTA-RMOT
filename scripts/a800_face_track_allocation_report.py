"""Compare actually deployable streams and separate hindsight constructions."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_track_allocation import OUT,PAIRS,LIVE,IDEAL,STRICT,task,cohort,read,file_sha,atomic_json
from scripts.a800_face_measurement_tables import PUBLIC,table,ci
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_predicate_ceiling import matrices
from scripts.a800_face_stream25_report import hota


def main():
    live_root=OUT/'before_GT.json';ideal_root=OUT/'oracle_seal.json'
    active=read(live_root);oracle=read(ideal_root)
    done=read(OUT/'live_official.json');off=read(OUT/'oracle_official.json')
    assert done['seal']==file_sha(live_root) and off['source']==file_sha(ideal_root)
    refs=read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    directions={};online=[];ideal_rows=[];efficiency=[];cluster_rows=[]
    for d,(model,target) in PAIRS.items():
        groups=defaultdict(lambda:defaultdict(lambda:np.zeros((2,19))))
        totals=Counter();bound=np.zeros((2,19));tasks=defaultdict(list)
        for c in cohort('full'):
            if c['pair']!=d:continue
            v=c['evaluated_video'];l=OUT/'live'/d/v;o=OUT/'oracle'/d/v
            assert file_sha(l/'sealed.json')==active['units'][str(l)] and file_sha(o/'sealed.json')==oracle['units'][str(o)]
            s=read(l/'sealed.json');z=read(o/'sealed.json')
            assert not s['gt'] and z['source']==file_sha(l/'sealed.json')
            k=v.rsplit('_c',1)[0]
            totals.update({i:s[i] for i in ('rows','covered','pairs','all_pairs','paid','seconds')})
            totals['initial']+=z['initial'];bound+=np.array(z['upper'])
            for m,vv in z['stats'].items():
                totals[m+'_changes']+=vv['reduction'];totals[m+'_starts']+=vv['switches']
            for t in [dict(task(STRICT/d/v,'STRICT'),method='PARENT'),*s['tasks'],*z['tasks']]:
                name=t['method'];f=Path(t['folder'])
                if name in IDEAL:
                    assert off['official'][str(f)]==file_sha(f/'official_completion.json')
                    assert z['stats'][name]['sha']==file_sha(f/'predictions_seal.json')
                    assert int(read(f/'official_completion.json')['metrics']['GT_Dets'])==z['GT']
                tasks[name].append(t)
                groups[name][k]+=sum(matrices(f).values())
        values={m:full_metrics(ts) for m,ts in tasks.items()}
        names=('PARENT',*LIVE,*IDEAL)
        data={m:np.stack([groups[m][k] for k in sorted(groups[m])]) for m in names}
        h={m:float(hota(data[m].sum(0))) for m in names}
        for m in names:assert abs(h[m]-values[m]['HOTA'])<1e-7
        upper=float(hota(bound));assert max(h[m] for m in ('PARENT',*LIVE,'PAID'))<=upper+1e-7
        comparisons=[(m,'PARENT') for m in LIVE]+[('LAST','FIRST'),('ANY_TIME','PAID'),('ANY_TIME','ENTRY')]
        intervals={};n=len(groups['PARENT'])
        if target!='KITTI-V2':
            draws=np.random.RandomState(0).randint(0,n,size=(2000,n))
            scores={m:hota(data[m][draws].sum(1)) for m in names}
            intervals={m+'-'+b:np.quantile(scores[m]-scores[b],[.025,.975]).tolist() for m,b in comparisons}
        ref=refs[d]['reference'];full=ref['100_SINGLE']['HOTA'];same=max(ref[x]['HOTA'] for x in ('25_SINGLE','25_FACE','25_POOLED'))
        online.append([d,*[h[m] for m in ('PARENT',*LIVE)],h['LAST']-h['PARENT'],h['LAST']-same,h['LAST']-full])
        ideal_rows.append([d,h['PAID'],upper,h['ENTRY'],h['ANY_TIME'],full,upper-full,h['ANY_TIME']-full])
        efficiency.append([d,totals['paid'],totals['pairs'],totals['all_pairs'],totals['rows'],totals['covered']/totals['rows'],totals['initial'],
            *[totals[m+'_changes'] for m in IDEAL],*[totals[m+'_starts'] for m in IDEAL]])
        cluster_rows.append([d,n,*[ci(intervals.get(a+'-'+b)) for a,b in comparisons]])
        directions[d]=dict(metrics=values,upper=upper,same=same,full=full,intervals=intervals,counts=dict(totals))
    for rows in (online,ideal_rows):rows.append(['六向等权',*np.mean([r[1:] for r in rows],axis=0).tolist()])
    name='face_track_allocation_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=directions,seal=file_sha(live_root),live_official=file_sha(OUT/'live_official.json'),
               oracle=file_sha(ideal_root),oracle_official=file_sha(OUT/'oracle_official.json'),online=online,oracle_rows=ideal_rows))
    m=online[-1];z=ideal_rows[-1]
    report=['# 同一物理身份的直接核查：已实现成绩、可达范围和排程损失',
       f'开发集全 148 个方向–视频、3,506 条表达。逐次刷新同身份的实际 25% 教师证据得到 {m[4]:.3f} HOTA，较父名单 {m[5]:+.3f}，较同费最强 {m[6]:+.3f}，较满预算单框 {m[7]:+.3f}。三个在线读出均用同一 14,038 个已购教师软答，新增教师调用为零。先封存全部预测，再作官方 TrackEval。',
       table(['方向','父名单','只改当帧','保持第一次','随重问刷新','刷新减父','刷新减最强同费','刷新减满费单框'],online),
       f'【GT，仅诊断】固定原先问谁和何时首次问后，即使能任意修改这个身份的所有后续观测，六向 HOTA 的宽松上界为 {z[2]:.3f}。允许在同视频重新分配原总名额、提前知道完整真值时，按每对至多写一个后缀选择出的可构造 HOTA 为 {z[4]:.3f}。两列优化的对象分别是 HOTA 上界与固定候选成员错误。后者没有逐帧额度限制，故不能用来预测上线成绩。',
       table(['方向','原实问对最优一位','原实问对任意改上界','重新选人/首现写','重新选人/任选时刻写','满费单框','原位置上界减满费','自由构造减满费'],ideal_rows),
       table(['方向','实付名额','问过对数','总句–身份对','总候选行','首次问后覆盖率','原成员错误','原位置减错','首现重排减错','自由重排减错','原位置写入','首现写入','自由写入'],efficiency),
       table(['方向','原视频数','当帧−父','首次−父','刷新−父','刷新−首次','自由−原位置诊断','自由−首现诊断'],cluster_rows),
       '区间按原视频聚类（2,000 次，seed 0）。每一格用官方 19 阈值充分统计量复核，硬标签仅在离线构造/评价时用。完整数据与各臂 DetA、AssA、IDF1、IDSW、费用、预测收据路径见机器结果。方法复用原问题，关于主动选题与同硬件冷启动的新收益仍需独立实测。[机器表](face_track_allocation_20261201.json) · [登记与数学核验](face_track_allocation_protocol_20261201.md)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(report)+'\n')


if __name__=='__main__':main()
