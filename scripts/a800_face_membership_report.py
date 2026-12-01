"""Aggregate the risk-based gaze, true reassignments and two-way count controls."""
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.a800_face_membership_value import OUT,METHODS,cases,PAIRS,read,file_sha,atomic_json
from scripts.a800_face_membership_countmatch import OUT as COUNT
from scripts.a800_face_pair_visual_full import PUBLIC,KD,CONTROLS
from scripts.a800_face_full_budget_fixed4800 import OUT as KD100
from scripts.a800_face_shared_scene_report import task,metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_measurement_tables import table,ci

POLICIES=('ORIGINAL','VALUE')
VALUE='VALUE/RSI'; BASE='ORIGINAL/VISUAL'


def main():
    for root,count in ((OUT,296),(COUNT,148)):
        s=read(root/'before_GT.json');assert len(s['units'])==count and read(root/'official_eval.json')['total_tasks']==888
        assert all(file_sha(Path(f)/'sealed.json')==h for f,h in s['units'].items())
    errors=read(PUBLIC/'face_membership_errors_20261201.json')['total']
    results={};rows=[];exchange=[];signals=[];costs=[];row_errors=[];core=[];perf=[];repro=0.
    for p in sorted(PAIRS):
        videos=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        stats={};met={};all_tasks={}
        def add(name,tasks):
            nonlocal repro
            all_tasks[name]=tasks
            stats[name]=np.stack([official([t]) for t in tasks])
            x=full_metrics(tasks);exact=float(hota(stats[name].sum(0)));independent=aggregates(tasks)
            error=max(abs(x['HOTA']-independent),abs(x['HOTA']-exact))
            assert error<1e-9;repro=max(error,repro)
            met[name]=x
        trace=Counter();per_video={}
        for pol in POLICIES:
            for m in METHODS:add(pol+'/'+m,[task(OUT/pol/p/v,m) for v in videos])
        for tag,kind in CONTROLS.items():
            for budget,root,part in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                add(budget+'/'+tag,[task(root/'units'/p/v,'FIXED4800_'+kind+'_'+part) for v in videos])
            for key in ('P_AT_'+tag,tag+'_AT_P'):add(key,[task(COUNT/p/v,key) for v in videos])
        a={k:x['HOTA'] for k,x in met.items()}
        best=max(('25/'+k for k in CONTROLS),key=a.get);full=max(('100/'+k for k in CONTROLS),key=a.get)
        comp=[(VALUE,'100/SINGLE'),(VALUE,'100/FACE'),(VALUE,'25/SINGLE'),(VALUE,'25/FACE'),(VALUE,BASE),(VALUE,'VALUE/VISUAL'),('VALUE/VISUAL',BASE),(VALUE,'ORIGINAL/RSI'),(VALUE,'VALUE/POSTERIOR'),
              (VALUE,best),(VALUE,full)]
        for tag in CONTROLS:comp+=[('P_AT_'+tag,'25/'+tag),(VALUE,tag+'_AT_P')]
        boot={}
        for name,clusters in [('video',videos)]+([('competition',[v.split('_c')[0] for v in videos])] if p in ('C3','C4') else []):
            unique,idx=np.unique(clusters,return_inverse=True)
            w=np.eye(len(unique))[np.random.RandomState(0).randint(len(unique),size=(2000,len(unique)))].sum(1)[:,idx]
            bs={k:hota(np.einsum('ij,jkl->ikl',w,x,optimize=True)) for k,x in stats.items()} if p not in ('C2','C5') else {}
            boot[name]={x+' minus '+y:dict(delta=a[x]-a[y],ci=np.percentile(bs[x]-bs[y],[2.5,97.5]).tolist() if bs else None) for x,y in comp}
        for j,v in enumerate(videos):
            source=OUT/'ORIGINAL'/p/v;dest=OUT/'VALUE'/p/v
            ref,r=read(source/'sealed.json'),read(dest/'sealed.json')
            before,after=read(source/'actions.json'),read(dest/'actions.json')
            assert [i['frame_id'] for i in before]==[i['frame_id'] for i in after] and r['calls']==ref['calls']
            keys=lambda acts:{(i['frame_id'],i['query_id'],i['track_id']) for i in acts}
            overlap=len(keys(before)&keys(after))
            # Marked gain is a predicted reduction of Hamming risk, not observed correctness.
            evidence=read(dest/'forecasts.json')
            trusted=sum(1 for z in evidence if z['gain']>1e-10 and z['fresh'])
            sampled=set(z['q'] for z in evidence)
            kd=read(KD/'units'/p/v/'sealed.json')
            assert kd['calls']==r['calls']
            full_receipt=read(KD100/'units'/p/v/'sealed.json')
            for tag, paths, calls_paid in [('25',kd['fit_receipts'],r['calls']),
                ('100',[full_receipt['heads'][view]['path'] for view in ('SINGLE','FACE')],full_receipt['budget'])]:
                assert len(paths)==2
                for view,path in zip(('SINGLE','FACE'),paths,strict=True):
                    f=Path(path);record=read(f)
                    if tag=='100':assert file_sha(f)==full_receipt['heads'][view]['sha256']
                    assert record['steps']==record['fit']['fit']['steps']==4800
                    assert record['input_dims']==9352 and record['logical_budget']==record['fit']['events']==calls_paid
                    trace['KD_'+tag+'_'+view+'_calls']+=calls_paid
                    trace['KD_'+tag+'_'+view+'_fit_s']+=record['fit']['wall_seconds']
            c=Counter(calls=r['calls'],new=r['cost']['new'],batch_reuse=r['cost']['reused'],queries=r['queries'],
                  paid_q=len(sampled),positive_gain=trusted,overlap=overlap,within_batch_switch=r['changed'],
                  tokens=r['cost']['tokens'],seconds=r['seconds'],forward=r['cost']['forward_s'],
                  old_seconds=ref['cost']['source_loop_s'],old_forward=ref['cost']['forward_s'])
            trace.update(c)
            per_video[v]=dict(cost=c,trust=r['trust'],hota={k:float(hota(x[j])) for k,x in stats.items()})
        expected=read(PUBLIC/'face_pair_visual_full_20261201.json')['results'][p]['metrics']['VISUAL']['HOTA']
        assert abs(expected-a[BASE])<1e-9
        rows.append([p,a[BASE],a['ORIGINAL/RSI'],a['VALUE/VISUAL'],a['VALUE/POSTERIOR'],a[VALUE],
                     a['25/SINGLE'],a['25/FACE'],a['25/POOLED'],a[full],a[VALUE]-a[best],a[VALUE]-a[full]])
        cost=trace
        costs.append([p,cost['calls'],cost['new'],cost['overlap'],cost['positive_gain'],f"{cost['paid_q']}/{cost['queries']}",
                      cost['tokens'],cost['forward'],cost['seconds'],cost['old_seconds']])
        perf.append([p,*[met[VALUE][k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')],ci(boot['video'][VALUE+' minus '+best]['ci'])])
        for tag in CONTROLS:
            exchange.append([p,tag,a['P_AT_'+tag],a['25/'+tag],a['P_AT_'+tag]-a['25/'+tag],a[VALUE],a[tag+'_AT_P'],a[VALUE]-a[tag+'_AT_P']])
        for edge,ct in errors[p].items():
            row_errors.append([p,edge,*[ct.get(k,0) for k in ('recovered_gt','lost_gt','added_fp','removed_fp','reallocated_new_fp','reallocated_removed_fp')]])
        results[p]=dict(metrics=met,bootstrap=boot,cost=trace,per_video=per_video,best=best,full_best=full)
    means=np.mean([r[1:] for r in rows],axis=0)
    rows.append(['六方向等权',*means])
    wins=sum(d['metrics'][VALUE]['HOTA']>d['metrics'][d['best']]['HOTA'] for d in results.values())
    sec=sum(d['cost']['seconds'] for d in results.values())
    logdir=OUT/'logs';done=sorted(logdir.glob('*_done.json'));span=None
    if done:
        z=read(done[-1]);span=(z['end_ns']-z['start_ns'])/1e9
    atomic_json(PUBLIC/'face_membership_value_20261201.json',dict(results=results,all_video_clock_matches=True,
              reference_VISUAL_reproduced=True,reproduction_max_delta=repro,launcher_seconds_through_primary_evaluation=span,
              primary_seal=file_sha(OUT/'before_GT.json'),count_seal=file_sha(COUNT/'before_GT.json'),wins=wins))
    clauses=[
        '# 核查能够改变名单的分歧：全 148 个方向–视频',
        f"25% 配额，3,506 条表达。新策略在六方向平均 HOTA 为 {means[4]:.3f}，原 VISUAL 为 {means[0]:.3f}。同预算三种强蒸馏逐方向取强后，平均差 {means[-2]:+.3f}，胜 {wins}/6；对满预算逐方向最强的平均差为 {means[-1]:+.3f}。本轮是已开发过的官方验证集。",
        table(['方向','旧注视+VISUAL','旧注视+融合','新注视+VISUAL','新注视+后验','新注视+融合','25%单框','25%双视野','25%双视野pooled','100%最强','新减25%最强','新减100%最强'],rows),
        table(['方向','HOTA','DetA','AssA','IDF1','IDSW','新减25%最强视频95% CI'],perf),
        '前两列与第三、五列给出了换动作的单因素比较。第三至第五列固定了实际问答与像素，分别比较核更新、名单后验与递归融合。每个原 VISUAL 单元均逐行复现。所有强对照采用原 9,352 维表示与满 4,800 步。教师与强对照使用原注册输入接口；被选择的表达及视图分布可以随策略改变。',
        '## 保持同一人数，看谁更能选中对的人',
        table(['方向','对照','本方法排序配对照人数','对照原生','排序差','本方法原生','对照排序配本方法人数','排序差'],exchange),
        '## 每一步实际纠正了多少 GT',
        table(['方向','比较','恢复 GT','丢失 GT','新增行属 FP','删除行属 FP','保留行新变 FP','保留行解除 FP'],row_errors),
        'GT 以原始 MOT 文件帧号、mark/class 过滤、IoU≥0.5 一对一匹配。每个改变的名单独立重新匹配。恢复/丢失以帧中 GT 身份为单位，表中明确列出仍然输出的候选因匹配重新分配而产生的两项。官方 HOTA 独立使用全部 19 个阈值。[逐视频错误明细](face_membership_errors_20261201.json)',
        '## 问题、成本与反馈',
        table(['方向','调用','新问','与原相同时刻人句','新对上正预期收益','问过句/全部','视觉token','VLM前向秒','新真实循环秒','原真实循环秒'],costs),
        f'两种策略的完整付款时刻和每帧问数相同。每列墙钟均为各视频对应循环累计；新臂合计 {sec:.1f} 秒。循环包括读取封存特征、教师提问及更新，不含离线 TrackEval。原策略复用已封存的真实付款。共享 A800 上的本轮时间不能直接用来验收零缓存同机 2–5 倍。主队列从准入到官方评测终止的实际墙钟为 {span} 秒。',
        f'生成 GT 打开数为零。主预测 888 项，人数交换 888 项，各自先封存全部预测。TrackEval 汇总与独立 TP 加权复算的最大 HOTA 数值差 {repro:.3g}。机器表含同预算、满预算的全部逐方向结果、按视频重采样的 2,000 组配对区间及 Sports 比赛分组敏感性。KITTI 只有四个视频，另列点估计。[全部数据](face_membership_value_20261201.json) · [设计与论文](face_membership_value_protocol_20261201.md) · [交换规则](face_membership_countmatch_protocol_20261201.md)'
    ]
    clauses.append('设计依据、论文及失败归因见[三种创新如何连接](face_membership_design_20261201.md)。另有[每次付费实际问到了什么](face_membership_coverage_20261201.md)。')
    (PUBLIC/'face_membership_value_report_20261201.md').write_text('\n\n'.join(clauses)+'\n')
    print(rows,flush=True)


if __name__=='__main__':main()

