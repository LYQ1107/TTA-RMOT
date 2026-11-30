"""Summarize the frame-local appearance cohort and the exact same-cost controls."""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from scripts.a800_face_stream25 import PAIRS, PUBLIC, cases, read
from scripts.a800_face_stream25_counts import KD, FRESH, RAW, RAW_COUNTS, CONTROLS
from scripts.a800_face_stream25_report import hota, journal_rows, official
from scripts.a800_face_v6_verify_trackeval import pool


def full_metrics(tasks):
    acc = np.zeros((4, 19))
    ids = np.zeros(4)
    for t in tasks:
        with (Path(t['folder'])/'results/pedestrian_detailed.csv').open() as f:
            for row in csv.DictReader(f):
                if row['seq'] == 'COMBINED':
                    continue
                tp,fp,fn,ass = np.array([[float(row[f'{k}___{n}']) for n in range(5,100,5)]
                                          for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
                acc += np.stack((tp,fp,fn,ass*tp))
                ids += np.array([float(row[k]) for k in ('IDTP','IDFP','IDFN','IDSW')])
    tp,fp,fn,atp = acc
    da = tp/np.maximum(tp+fp+fn,1)
    aa = atp/np.maximum(tp,1)
    return dict(HOTA=float(100*np.sqrt(da*aa).mean()),DetA=float(100*da.mean()),AssA=float(100*aa.mean()),
                IDF1=float(200*ids[0]/max(1,2*ids[0]+ids[1]+ids[2])),IDSW=int(ids[3]))


def comparisons():
    results = {}
    cohort = read(PUBLIC/'face_stream25_raw_frame_20261201.json')
    costs = cohort['cost']
    controls = ['FIXED4800_'+k+'_MATCH25' for k in CONTROLS.values()]
    for pair in PAIRS:
        vids = sorted(c['evaluated_video'] for c in cases() if c['pair']==pair)
        stats = defaultdict(list)
        diffs = []
        fit_seconds = defaultdict(float)
        direct_tasks = []
        for v in vids:
            raw, old = RAW/pair/v, FRESH/pair/v
            a,b = read(raw/'sealed.json'),read(old/'sealed.json')
            cached = read(KD/'units'/pair/v/'sealed.json')
            for view, path in zip(('single','face'),cached['fit_receipts']):
                fit_seconds[view]+=read(Path(path))['fit']['wall_seconds']
            assert a['stats']['actual_calls']==b['stats']['actual_calls']==cached['calls']
            assert not a['GT_open_attempts'] and a['frame_appearance']
            scores,prior = (np.load(p/'scores.npy',mmap_mode='r') for p in (raw,old))
            ka,kb = ([r['key'] for r in journal_rows(p)] for p in (raw,old))
            diffs.append(dict(changed_output=int(np.count_nonzero((scores>0)!=(prior>0))),
                              changed_sequence=sum(x!=y for x,y in zip(ka,kb)),logical=len(ka),
                              new=a['cost']['new_calls'],full_batch_hits=a['cost']['cache_hits'],
                              added=int(np.count_nonzero((scores>0)&(prior<=0))),
                              removed=int(np.count_nonzero((scores<=0)&(prior>0)))))
            raw_direct=next(t for t in a['tasks'] if t['method']=='DIRECT')
            direct_tasks.append(raw_direct)
            refs=read(RAW_COUNTS/pair/v/'sealed.json')['tasks']
            for t in a['tasks']+refs+cached['tasks']:
                stats[t['method']].append(official([t]))
        arrays={k:np.array(val) for k,val in stats.items()}
        summary={k:float(hota(x.sum(0))) for k,x in arrays.items()}
        direct=full_metrics(direct_tasks)
        pooled=next(iter(pool(direct_tasks).values()))['HOTA']
        assert abs(direct['HOTA']-pooled) < 1e-10
        assert abs(pooled-cohort['results'][pair+'/DIRECT']['HOTA']) < 1e-10
        n=len(vids)
        draws=np.random.RandomState(0).randint(0,n,(2000,n)) if n>4 else []
        def delta(a,b):
            lohi=None
            if len(draws):
                sample=hota(arrays[a][draws].sum(1))-hota(arrays[b][draws].sum(1))
                lohi=np.quantile(sample,[.025,.975]).tolist()
            return dict(difference=summary[a]-summary[b],ci95=lohi,
                        videos_improved=int(np.count_nonzero(hota(arrays[a])>hota(arrays[b]))),videos=n)
        pairs=[('DIRECT','NATIVE'),('PREFIX_MEAN','DIRECT')]
        for tag, ref in zip(CONTROLS,controls):
            pairs.extend([('DIRECT',ref),('MAIN_AT_'+tag,ref),('DIRECT',tag+'_AT_MAIN')])
        results[pair]=dict(raw_metrics=direct,HOTA=summary,paired={a+' minus '+b:delta(a,b) for a,b in pairs},
                           changes={k:sum(row[k] for row in diffs) for k in diffs[0]},
                           videos=dict(zip(vids,diffs)),cost=dict(costs[pair],kd_fit_seconds=fit_seconds))
    return results


def main():
    data=comparisons()
    features=read(PUBLIC/'face_raw_frame_features_20261201.json')
    assert len(features['videos'])==74 and sum(row['cost']['episodes'] for row in data.values())==3506
    primary=read(PUBLIC/'face_stream25_raw_frame_20261201.json')
    atomic_json(PUBLIC/'face_raw_comparisons_20261201.json',
        dict(by_direction=data,bootstrap=dict(seed=0,draws=2000,unit='video',KITTI='point estimate'),
             primary_seal_sha=primary['seal_sha'],
             counts_seal_sha=file_sha(RAW_COUNTS/'all_sealed_before_GT.json'),
             controls_seal_sha=file_sha(KD/'all_sealed_before_GT.json')))
    control_names=['FIXED4800_'+v+'_MATCH25' for v in CONTROLS.values()]
    cols=['NATIVE','DIRECT','PREFIX_MEAN',*control_names]
    matrix=np.array([[d['HOTA'][k] for k in cols] for d in data.values()])
    lines=['# 从当前帧图像重提外观后的六方向同费用比较','',
        '在 74 个物理视频上逐帧重提冻结 ViT-B/14 描述子，并独立生成 148 个方向–视频单元、3506 个表达序列的输出。整帧有序教师输入键完全相同时复用同一批次，分歧时整批重新前向。源模型 margin、首帧 PCD 和固定 MOT 复用已核验档案。所有新预测在独立官方评测前封存。','',
        '|方向|原生|主方法|因果均值|单框 KD|同视野 KD|同视野 pooled KD|主方法减最强对照|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    delta=matrix[:,1]-matrix[:,3:].max(axis=1)
    for key, row, dif in zip(data,matrix,delta):
        lines.append('|'+key+'|'+'|'.join(f'{x:.3f}' for x in row)+f'|{dif:+.3f}|')
    lines+=['|六方向等权均值|'+'|'.join(f'{x:.3f}' for x in matrix.mean(0))+f'|{delta.mean():+.3f}|','',
        '三种强对照保留原整视频上下文、均匀采样与同目标辅助事件，单框及双视野普通头各用 9352 维、4800 步，pooled 复用模型。每个视频以实际教师调用数匹配。最强对照按方向取三者最高值，均值为配对差的六方向均值。','',
        '|方向|DetA|AssA|IDF1|IDSW|调用数|整批命中条数|新前向条数|提问位置变化|新增／删去预测行|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p,d in data.items():
        m,c=d['raw_metrics'],d['changes']
        lines.append(f"|{p}|{m['DetA']:.3f}|{m['AssA']:.3f}|{m['IDF1']:.3f}|{m['IDSW']}|{c['logical']}|{c['full_batch_hits']}|{c['new']}|{c['changed_sequence']}|{c['added']}／{c['removed']}|")
    lines += ['','以下在每帧每句固定输出数，比较模型的排序。每格前项是主排序在对照数量下相对对照的差，后项是主方法相对对照排序在主方法数量下的差。','',
              '|方向|单框|同视野|同视野 pooled|','|---|---:|---:|---:|']
    for p,d in data.items():
        vals=[]
        for tag,ref in zip(CONTROLS,control_names):
            a=d['paired']['MAIN_AT_'+tag+' minus '+ref]['difference']
            b=d['paired']['DIRECT minus '+tag+'_AT_MAIN']['difference']
            vals.append(f'{a:+.3f}／{b:+.3f}')
        lines.append('|'+p+'|'+'|'.join(vals)+'|')
    lines+=['','HOTA 按官方各序列的 19 个阈值计数和关联 TP 聚合。各对照的 2000 次视频聚类重采样区间在机器文件中，KITTI 四个视频仅报点估计。本次复用整批回答和上游封存输入，独占原图端到端墙钟仍待实测。开发持续使用相同官方验证集。','',
            '[逐视频差异、调用及配对区间](face_raw_comparisons_20261201.json) · [原图提取收据](face_raw_frame_features_20261201.json) · [上游文件核验](face_stream25_upstream_integrity_20261201.json)']
    lines+=['','## 实际运行时间和解释范围','',
        '|方向|逐视频流墙钟之和，秒|其中适配及输出，秒|单框 4800 步拟合，秒|同视野 4800 步拟合，秒|',
        '|---|---:|---:|---:|---:|']
    for pair,d in data.items():
        c=d['cost']
        lines.append(f"|{pair}|{c['stream_wall_sum']:.1f}|{c['adapt_and_emit_sec']:.1f}|{c['kd_fit_seconds']['single']:.1f}|{c['kd_fit_seconds']['face']:.1f}|")
    feature_hours=sum(v['seconds_from_model_load'] for v in features['videos'])/3600
    lines+=['',f'74 个物理视频的当前帧 DINO 重提从模型加载开始，实测逐视频墙钟之和 {feature_hours:.3f} 小时，两个源方向共享其输出。主方法的逐视频墙钟包含生成期间发生的真实教师前向及整批缓存复用。两类 KD 时间来自原始拟合收据，均匀问答已经封存。共享卡上各作业的时间边界不同，不能据此计算零缓存生图端到端加速比。']
    audit=PUBLIC/'face_raw_metric_audit_20261201.json'
    if audit.is_file():
        a=read(audit)
        lines+=['',f"78 组预测的同公式重复聚合最大差 {a['max_same_formula_error']}；另用官方 HOTA.combine_sequences 从每条序列重新合并，最大绝对差 {a['max_vendor_error']:.3g} HOTA。[聚合核查](face_raw_metric_audit_20261201.json)"]
    lines+=['','[视觉干预、反馈归因及后续设计](face_visual_feedback_report_20261201.md)']
    (PUBLIC/'face_raw_report_20261201.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
