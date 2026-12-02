"""Audit and report the completed strictly causal main budget curve."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_causal_pareto as run
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

read, sha, write = run.read, run.sha, run.write


def ci(x):
    return np.quantile(x,[.025,.975]).tolist()


def main():
    p=run.OUT/'before_GT.json'
    s=read(p)
    h=sha(p)
    old=read(run.PUBLIC/(run.NAME+'.json'))
    eval_record=read(run.OUT/'official.json')
    assert not s['GT_open_attempts'] and not old['GT_open_attempts']
    assert old['seal']==eval_record['seal']==h and len(s['units'])==len(s['tasks'])==740
    assert eval_record['official']['status']=='PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    workers=[read(f) for f in sorted(run.OUT.glob('worker*_done.json'))]
    assert len(workers)==8 and {g['gpu'] for g in workers}==set(map(str,range(8)))
    assert all(g['teacher']['backend_unmodified'] and g['teacher']['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA for g in workers)
    costs=defaultdict(Counter)
    prev=read(run.PUBLIC/'face_team_six_direction_20261202.json')
    for k,h0 in s['units'].items():
        folder=Path(k)
        f=folder/'sealed.json'
        assert sha(f)==h0
        r=read(f)
        assert not r['GT_open_attempts']
        tag,d,v=folder.parts[-3:]
        agg=costs[tag,d]
        agg.update(calls=r['calls'],new_calls=r['new_calls'],videos=1,queries=r['queries'])
        if tag=='F25':
            assert r['reference']
            agg.update(archived_replay_seconds=r['wall_seconds'])
        else:
            assert not r['reference'] and r['calls']==r['new_calls']==r['cost']['calls']
            assert r['book']==sha(folder/'actions.json') and r['batches_sha']==sha(folder/'batches.json')
            agg.update(tokens=r['cost']['tokens'],forward=r['cost']['forward'],teacher_path=r['cost']['wall'],
                       adapt_emit=r['observed']['adapt_and_emit_sec'],wall_and_replay=r['wall_seconds'],
                       paused=r['skipped_frames'])
            agg['peak']=max(agg['peak'],r['cost']['peak'])
    for d in run.gaze.PAIRS:
        z=prev['data'][d]['cost']
        assert z['calls']==costs['F25',d]['calls']
        costs['F25',d].update(tokens=z['tokens'],forward=z['qwen_forward'],
                             mixed_historical_wall=z['old_stream']+z.get('new_cpu',0))
    by_dir=defaultdict(dict)
    paired=defaultdict(list)
    pilot=[]
    for d,(_,target) in run.gaze.PAIRS.items():
        groups=defaultdict(dict)
        for tag in run.TAGS:
            tasks=[x for x in s['tasks'] if x['pair']==d and x['method']==tag]
            metric,video,error=result(tasks)
            assert error==old['results'][tag][d]['exact_error']==0.
            assert metric==old['results'][tag][d]['metrics']
            for v,a in video.items():
                g=recording(v) if target=='SportsMOT' else v
                groups[g][tag]=groups[g].get(tag,0)+a
        a=np.stack([np.stack([j[m] for m in run.TAGS]) for _,j in sorted(groups.items())])
        n=len(a)
        scores=hota(a.sum(0))
        boot=hota(a[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1)) if n>4 else np.repeat(scores[None],2000,axis=0)
        base=run.TAGS.index('F25')
        for i,tag in enumerate(run.TAGS):
            z=boot[:,i]-boot[:,base]
            effect=dict(point=float(scores[i]-scores[base]),ci=ci(z) if n>4 else None)
            paired[tag].append(z)
            by_dir[tag][d]=dict(metrics=old['results'][tag][d]['metrics'],cost=costs[tag,d],effect=effect,clusters=n)
            if tag!='F25':
                bounds=effect['ci']
                pilot.append([tag,d,f"{scores[i]:.4f}",f"{effect['point']:+.4f}",
                              f'[{bounds[0]:+.4f}, {bounds[1]:+.4f}]' if bounds else '点估计'])
    macro={}
    for tag in run.TAGS:
        rows=by_dir[tag]
        calls=sum(z['cost']['calls'] for z in rows.values())
        assert calls==old['coverage'][tag]['calls']
        macro[tag]=dict(HOTA=old['macro'][tag],calls=calls,
                        effect=dict(point=old['macro'][tag]-old['macro']['F25'],ci=ci(np.mean(paired[tag],axis=0))),
                        visual_tokens=sum(z['cost']['tokens'] for z in rows.values()),
                        forward_seconds=sum(z['cost']['forward'] for z in rows.values()),
                        trigger_frames=sum(z['cost']['paused'] for z in rows.values()))
    core=sum(x['seconds'] for x in workers)/3600
    summary=dict(methods=macro,settings=by_dir,workers=workers,allocated_worker_hours=core,
                 official=eval_record['official'],sealed_predictions=h,GT_open_attempts=0)
    write(run.PUBLIC/(run.NAME+'_audit.json'),summary)
    table_rows=[]
    for tag,z in macro.items():
        delta=z['effect']
        table_rows.append([tag,z['calls'],f"{z['HOTA']:.6f}",f"{delta['point']:+.6f}",
                           f"[{delta['ci'][0]:+.6f}, {delta['ci'][1]:+.6f}]",
                           f"{z['visual_tokens']:,}",f"{z['forward_seconds']:.2f}"])
    drows=[[d,*[f"{by_dir[m][d]['metrics']['HOTA']:.5f}" for m in run.TAGS]] for d in run.gaze.PAIRS]
    mrows=[[tag,d,*[f"{x['metrics'][k]:.5f}" for k in ('DetA','AssA','IDF1')]]
           for tag,values in by_dir.items() for d,x in values.items()]
    z=macro['EARLY'];lo=macro['F10'];f25=macro['F25']
    early_cut=f25['calls']-z['calls']
    text=[
        '# 现行严格逐帧 FACE 的五档全量预算曲线',
        f"148 个方向–视频、3,506 条表达。25% 档 HOTA 为 **{f25['HOTA']:.6f}**，完全复现原正式结果。"
        f"10% 档为 **{lo['HOTA']:.6f}**，调用量少 {(1-lo['calls']/f25['calls'])*100:.2f}%，"
        f"相差 {lo['effect']['point']:+.6f} HOTA。EARLY 为 **{z['HOTA']:.6f}**，"
        f"只省 {early_cut} / {f25['calls']:,} 次调用（{early_cut/f25['calls']*100:.3f}%），"
        '现有暂停规则没有带来有量级的预算减少。各档使用相同冻结教师、固定候选和独立的因果状态。全部属于开发集。',
        table(['预算','实际问答','宏 HOTA','减 25%','95% CI','视觉 token','累计教师前向秒'],table_rows),
        table(['方向',*run.TAGS],drows),
        '## 按方向的检测、关联及身份指标',
        table(['预算','方向','DetA','AssA','IDF1'],mrows),
        '## 配对差值',
        table(['预算','方向','HOTA','减 25%','95% CI'],pilot),
        'Dance 按物理视频、SportsMOT 按原始录像、seed 0 成对抽样 2,000 次。KITTI 两方向只有四个视频，'
        '仅点估计并按固定值计入六向宏区间。25% 引用旧 14,038 个答复及预测。新四档分别真实选题、独立支付，'
        '总计 39,325 次新推理。真实模型秒和视觉 token 由对应收据累计。25% 费用为原有策略的历史测量。'
        '这些数值与共享 A800 排队、重放和公用前端有关，不能作为同硬件独立冷启动的速度比。',
        f"八个 worker 的累计占卡墙钟为 {core:.3f} 小时，包含生成、旧档重放和封存。"
        f"官评已覆盖 {eval_record['official']['total_tasks']} 套预测，"
        f"{eval_record['official']['evaluated_tasks']} 套为本轮执行，"
        f"官方阶段墙钟 {eval_record['official']['total_wall_seconds']:.3f} 秒。19 阈值 TP 加权汇总复算误差为 0.0。"
        '教师参数 SHA 保持原值，生成 GT 打开 0。',
        '现有 25% 相对最强同调用量的历史整视频 4,800 步对照 +5.079 HOTA，相对最强满预算 −1.265。'
        '各档逐帧 9,352 维固定 4,800 步对照另在运行，暂无同成本优胜结论。'
        '第一档 +15～+20、同墙钟速度和三个独立全量消融仍未验收。'
        ' [严格逐帧对照](face_causal_pareto_kd_20261202_STATUS.md) · [25% 整视频强对照](face_dance_early_presence_20261202.md)',
        '[主结果](face_causal_pareto_20261202.json) · [成本、置信区间和审计](face_causal_pareto_20261202_audit.json)',
    ]
    (run.PUBLIC/(run.NAME+'_REPORT.md')).write_text('\n\n'.join(text)+'\n')
    print(macro,flush=True)


if __name__=='__main__':
    main()
