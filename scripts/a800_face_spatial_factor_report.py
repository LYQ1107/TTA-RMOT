"""Summarize sealed official spatial-factor results and offline IoU matches."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts.a800_face_spatial_factor import ROOT,MODES,PAIRS,EDGE,cohort,read,file_sha,atomic_json,subset_metadata,mask_from_seal,task
from scripts.a800_face_stream25_report import hota,official
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_measurement_tables import PUBLIC,table,ci


def counts(mask,base,truth):
    return dict(recovered=int((mask&~base&truth).sum()),lost=int((~mask&base&truth).sum()),
                added_unmatched=int((mask&~base&~truth).sum()),removed_unmatched=int((~mask&base&~truth).sum()))


def video(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    unit=read(ROOT/p/v/'sealed.json')
    md=subset_metadata(t,v)
    paid=unit['calibration']
    receipt=dict(questions=unit['calls'],evaluated_queries=len(md['episodes']),eligible=len(unit['eligible']),
                 paired=unit['opposites'],spatial_paid=sum(z['questions'] for z in paid),cpu_wall=unit['wall'],
                 prior_Brier_sum=sum(z['base_loss'] for z in paid),factor_Brier_sum=sum(z['factor_loss'] for z in paid),
                 last_trust=(paid[-1]['next'] if paid else None),GT_generation=unit['gt'])
    if unit['alias']:
        return p,v,receipt,{}
    categories={}
    if t=='KITTI-V2':
        with Path('results/multidomain_generality/source_query_categories.csv').open() as f:
            categories={a['expression']:a['category'] for a in csv.DictReader(f) if a['video']==v}
    source=EDGE/'RSI'/p/v/'LEARNED'
    assert file_sha(source/'predictions_seal.json')==unit['parent']
    base=mask_from_seal(source,md)
    obs,truth=labels(md,t,v)
    qs={q['query_id']:q['query_text'] for q in read(Path(c['temporal_queries']))['queries']}
    types=defaultdict(list)
    for i,e in enumerate(md['episodes']):
        q=e['expression_id']
        if q in unit['eligible']:
            side,kind,_=unit['eligible'][q]
            mot=parse_v4_query_semantics([qs[q]])[0]['mot']
            for key in ('all','kind/'+kind,'side/'+side,'motion/'+str(mot),'class/'+categories.get(q,'unclassified')):
                types[key].append(i)
    use=np.isin(np.arange(len(md['episodes'])),types['all'])
    ordered=np.argsort(obs[:,0],kind='stable')
    starts=np.r_[0,np.flatnonzero(np.diff(obs[ordered,0]))+1]
    def frame_counts(m):
        return np.add.reduceat(m[:,ordered],starts,axis=1,dtype=np.int64)
    adapt=mask_from_seal(ROOT/p/v/'ADAPT',md)
    detail={}
    for mode in MODES:
        m=adapt if mode=='ADAPT' else mask_from_seal(ROOT/p/v/mode,md)
        assert np.array_equal(m[~use],base[~use])
        if mode in ('ADAPT_AT_PARENT','PARENT_AT_ADAPT'):
            assert np.array_equal(frame_counts(m[use]),frame_counts((base if mode=='ADAPT_AT_PARENT' else adapt)[use]))
        detail[mode]={name:counts(m[inds],base[inds],truth[inds]) for name,inds in types.items()
                      if mode=='ADAPT' or name=='all'}
    return p,v,receipt,detail


def main():
    master=read(ROOT/'full_seal.json')
    assert read(ROOT/'work_seal.json')['full']==file_sha(ROOT/'full_seal.json')
    assert read(ROOT/'official.json')['seal']==file_sha(ROOT/'work_seal.json')
    cases=cohort('full')
    assert len(cases)==148 and len(master['tasks'])==len(cases)*len(MODES)
    with ProcessPoolExecutor(10) as ex:
        meta=list(ex.map(video,cases))
    assert sum(s['evaluated_queries'] for _,_,s,_ in meta)==3506
    assert sum(s['questions'] for _,_,s,_ in meta)==14038
    rows=[]
    costs=[]
    audit=[]
    alldata={}
    reference=read(PUBLIC/'face_stream_rectangle_20261201.json')
    for p in PAIRS:
        prior=reference['directions'][p]['metrics']
        records={v:(s,r) for pair,v,s,r in meta if pair==p}
        vids=sorted(records)
        methods={'PARENT':[task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]}
        for mode in MODES:
            methods[mode]=[next(t for t in read(ROOT/p/v/'sealed.json')['tasks'] if t['method']==mode) for v in vids]
        metrics={m:full_metrics(tasks) for m,tasks in methods.items()}
        assert abs(metrics['PARENT']['HOTA']-prior['PARENT']['HOTA'])<1e-8
        bycluster={}
        for m,tasks in methods.items():
            agg=defaultdict(lambda:np.zeros((2,19)))
            for v,t in zip(vids,tasks,strict=True):
                result=official([t])
                assert abs(float(hota(result))-read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded'])<1e-8
                original=v.rsplit('_c',1)[0] if PAIRS[p][1]=='SportsMOT' else v
                agg[original]+=result
            bycluster[m]=np.stack([agg[k] for k in sorted(agg)])
            assert abs(float(hota(bycluster[m].sum(0)))-metrics[m]['HOTA'])<1e-8
        n=len(bycluster['PARENT'])
        assert n>=1
        intervals={}
        if PAIRS[p][1]!='KITTI-V2':
            draw=np.random.RandomState(0).randint(0,n,(2000,n))
            baseline=hota(bycluster['PARENT'][draw].sum(1))
            intervals={m:np.quantile(hota(bycluster[m][draw].sum(1))-baseline,[.025,.975]).tolist() for m in MODES}
        scores=[metrics[m]['HOTA'] for m in methods]
        main=metrics['ADAPT']['HOTA']
        rows.append([p,*scores,main-scores[0],main-max(prior['25_'+k]['HOTA'] for k in ('SINGLE','FACE','POOLED')),
                     main-prior['100_SINGLE']['HOTA'],main-prior['100_FACE']['HOTA']])
        total={k:sum(s[k] for s,_ in records.values()) for k in ('eligible','paired','questions','spatial_paid','cpu_wall','prior_Brier_sum','factor_Brier_sum')}
        costs.append([p,total['eligible'],total['paired'],total['spatial_paid'],total['questions'],total['cpu_wall'],ci(intervals.get('ADAPT'))])
        diag=defaultdict(lambda:defaultdict(Counter))
        for s,r in records.values():
            for m,groups in r.items():
                for name,val in groups.items():
                    diag[m][name].update(val)
        for name,z in sorted(diag['ADAPT'].items()):
            audit.append([p,name,*[z[k] for k in ('recovered','lost','added_unmatched','removed_unmatched')]])
        alldata[p]=dict(metrics=metrics,reference=prior,ci95=intervals,original_video_clusters=n,cost=total,
                        diagnostics=diag,video_receipts={v:s for v,(s,_) in records.items()})
    rows.append(['六方向等权',*np.mean([row[1:] for row in rows],axis=0)])
    name='face_spatial_factor_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,directions=alldata,seals={k:file_sha(ROOT/k) for k in ('full_seal.json','official.json','work_seal.json')}))
    mean=rows[-1]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同帧位置与语义分开估计的全量结果',
        f'25% 实际配额，148 个方向–视频、3,506 条表达。以过去的付费视觉回答在线校准几何权重，六方向等权 HOTA 为 {mean[6]:.5f}，较原强学生 {mean[9]:+.5f}，较各方向最强同费对照 {mean[10]:+.3f}，较满费单框 {mean[11]:+.3f}、双视野 {mean[12]:+.3f}。',
        table(['方向','父模型','方位赔率','反转坐标','对侧分解','固定半权','自适应','自适应排序/父人数','父排序/自适应人数','自适应减父','减最强同费','减满费单框','减满费双视野'],rows),
        table(['方向','空间表达','有相反句','参与权重更新的真实问题','全问题','各视频生成墙钟之和/秒','自适应减父 95% CI'],costs),
        '原时钟共 14,038 次教师问答，本实验额外调用为零。空间表达使用固定规则提取，Dance 两方向通过 SHA 引用原预测。镜像对照反转框中心的位置证据。教师权重在同帧输出后更新，只影响后续帧。各视频生成时间含 CPU 写盘，无法据此换算冷启动 GPU 墙钟提速。',
        table(['方向','预先确定的语义分组','新增匹配','删去匹配','新增无匹配','删去无匹配'],audit),
        '一对一 IoU≥0.5 候选行归因在全部预测封存后计算，表中各分组互有重叠。motion 的 +1、−1、0 分别为冻结词表的运动、静止、未区分。两个人数固定对照另逐帧核对。区间按原视频聚类重采样 2,000 次，seed 0；KITTI 仅四个视频。数据均在官方开发验证集。[预登记](face_spatial_factor_protocol_20261201.md) · [完整指标、误差归因与收据](face_spatial_factor_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
