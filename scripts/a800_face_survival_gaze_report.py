"""Independently evaluate the paired survival-weighted gaze pilot."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_survival_gaze import OUT,POLICIES,PAIRS,read,file_sha,atomic_json,subset_metadata
from scripts.a800_face_track_allocation import OUT as TRACK
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_measurement_tables import PUBLIC,table
from scripts.a800_face_pair_visual_full import KD,CONTROLS
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_full_budget_fixed4800 import OUT as KDFULL
from scripts.a800_face_entailment import mask_from_seal


def drift(task,base,y,md):
    rival=mask_from_seal(Path(task['folder']),md)
    add=~base & rival
    remove=base & ~rival
    return dict(recovered=int((add & y).sum()),lost=int((remove & y).sum()),
                removed_fp=int((remove & ~y).sum()),new_fp=int((add & ~y).sum()))


def main():
    master=read(OUT/'before_GT.json');receipt=read(OUT/'official.json')
    assert receipt['seal']==file_sha(OUT/'before_GT.json') and master['gt']==0 and len(master['units'])==36
    all_results={};results=[];edits=[];costs=[];forecast=[];maximum=0.
    for p,(_,target) in PAIRS.items():
        vids=sorted(Path(k).name for k in master['units'] if Path(k).parents[1].name=='ORIGINAL' and Path(k).parent.name==p)
        assert len(vids)==2
        tasks=defaultdict(list);timing=defaultdict(Counter);summary=defaultdict(Counter);cases=defaultdict(Counter)
        for v in vids:
            md=subset_metadata(target,v)
            y=truth(md,target,v);seal=read(OUT/'ORIGINAL'/p/v/'sealed.json')
            originals={t['method'].split('/')[1]:t for t in seal['tasks']}
            reference=mask_from_seal(Path(originals['LAST']['folder']),md)
            for m in POLICIES:
                unit=OUT/m/p/v;s=read(unit/'sealed.json')
                assert file_sha(unit/'sealed.json')==master['units'][str(unit)] and s['gt']==0 and s['clock']==seal['clock']
                assert all(file_sha(unit/f)==h for f,h in s['files'].items())
                assert s['cost']['paid']==seal['cost']['paid'] and s['cost']['restored']==0
                for t in s['tasks']:tasks[t['method']].append(t)
                s_last=next(t for t in s['tasks'] if t['method']==m+'/LAST')
                summary[m].update(drift(s_last,reference,y,md))
                timing[m].update({k:n for k,n in s['cost'].items() if k!='peak'})
                timing[m]['peak']=max(timing[m]['peak'],s['cost']['peak'])
                timing[m].update({k:s[k] for k in ('audit','prefix','q','pairs','covered','total')})
                events=read(unit/'forecasts.json')
                timing[m]['switches']+=sum(e['selected']!=e['original'] for e in events)
                by_frame={tuple(k):j for j,k in enumerate(md['videos'][v]['observations'])}
                for e in events:
                    q,tr=e['selected'];z=y[q,by_frame[e['frame'],tr]]
                    a=float(1-e['answer'] if e['base'] else e['answer'])
                    label=(e['base']!=z)
                    cases[m]['n']+=1
                    cases[m]['teacher_error']+=(e['forecast']-a)**2
                    cases[m]['gt_error']+=(e['forecast']-label)**2
                    cases[m]['risk_teacher_error']+=(e['risk']-a)**2
                    cases[m]['risk_gt_error']+=(e['risk']-label)**2
                    cases[m]['gt_opposed']+=int(label)
            tasks['STRICT_LAST'].append(next(t for t in read(TRACK/'live'/p/v/'sealed.json')['tasks'] if t['method']=='LAST'))
            for budget,root,part in [('25',KD,'MATCH25'),('100',KDFULL,'FULL')]:
                kd=read(root/'units'/p/v/'sealed.json')['tasks']
                for tag,kind in CONTROLS.items():
                    tasks[budget+'/'+tag].append(next(t for t in kd if t['method']=='FIXED4800_'+kind+'_'+part))
        metrics={m:full_metrics(ts) for m,ts in tasks.items()}
        for m,ts in tasks.items():
            error=abs(metrics[m]['HOTA']-aggregates(ts));maximum=max(maximum,error)
            assert error<1e-7
        h={m:values['HOTA'] for m,values in metrics.items()}
        same=max(h['25/'+tag] for tag in CONTROLS)
        h0,hs,hf=[h[m+'/LAST'] for m in POLICIES]
        results.append([p,h0,hs,hf,hf-h0,hf-hs,h['STRICT_LAST'],same,h['100/SINGLE'],hf-same,hf-h['100/SINGLE']])
        for m in POLICIES:
            cost=timing[m];r=cases[m]
            edits.append([p,m,*[summary[m][k] for k in ('recovered','lost','removed_fp','new_fp')]])
            costs.append([p,m,cost['paid'],cost['switches'],cost['q'],cost['pairs'],cost['covered']/cost['total'],
                          cost['audit'],cost['tokens'],cost['forward'],cost['adapt'],cost['wall'],cost['peak']/2**30])
            forecast.append([p,m,r['n'],r['gt_opposed'],*[r[k]/r['n'] for k in
                            ('teacher_error','risk_teacher_error','gt_error','risk_gt_error')]])
        all_results[p]=dict(metrics=metrics,timing=timing,edits=summary,feedback=cases,videos=vids)
    count=sum(r[4]>0 for r in results)
    m=np.mean([r[1:] for r in results],axis=0).tolist()
    passed=count>=4 and m[3]>=1 and m[4]>0
    results.append(['六向均值',*m]);name='face_survival_gaze_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=results,directions=all_results,official=file_sha(OUT/'official.json'),
        seal=file_sha(OUT/'before_GT.json'),gate=passed,positive=count,official_recompute_max_abs=maximum,
        cards=read(OUT/'plan.json')['cards']))
    report=[
        '# 用预计可见寿命分配中央凹核查的真实在线先导',
        f'36 条独立在线流，12 个方向–视频。反馈方案平均 HOTA {m[2]:.3f}，原注视 {m[0]:.3f}，差值 {m[3]:+.3f}。在 {count}/6 方向提升，较同结构且不更新反证率的选题差值 {m[4]:+.3f}。预注册扩展门槛'+('通过。' if passed else '未通过。'),
        table(['方向','原眼跳','生存风险','加教师递归','递归减原','递归减生存','既有 STRICT+LAST','最强同费','满预算单框','递归减同费','递归减满费'],results),
        table(['方向','策略','恢复 GT','损失 GT','删除 FP','新增 FP'],edits),
        table(['方向','策略','实问次数','末槽改选','核查过表达','核查过身份–表达','首问后覆盖','随机核查','视觉 token','前向秒','适配秒','流式耗时秒','峰值 GiB'],costs),
        table(['方向','策略','末槽样本','GT 反证','反馈预测对教师 Brier','源风险对教师 Brier','反馈预测对 GT Brier','源风险对 GT Brier'],forecast),
        f'每视频三个策略问答数和付费帧完全对应。每种策略使用自身真实教师流，缓存命中 0，所有源特征沿用封存的逐帧冻结特征。流式耗时含首次加载分摊，使用共享卡，包含实际视觉调用和适配，但未测冷启动全部前端。输出和提问在每个视频以截半前缀重放复核。TrackEval 的 HOTA 复算最大绝对差为 {maximum:.3g}。硬匹配变化和预测误差均在封存后计数。所有结果限于开发集抽样，逐方向只有两个视频。'
    ]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(report)+'\n')


if __name__=='__main__':main()
