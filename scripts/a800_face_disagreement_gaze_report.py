"""Report TrackEval and the never-trained audit stratum for the KITTI gaze study."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_disagreement_gaze import ARMS, NAME, OUT, TARGET, absolute_side
from scripts.a800_face_kitti_tracker_type import intent
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_scene_tracker_null import generic_metric
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata


def main():
    start = OUT/'before_GT.json'
    manifest = read(start)
    assert manifest['gt']==0 and manifest['exact_render']
    assert file_sha(start)==read(OUT/'official.json')['seal']
    cases = read(OUT/'registered.json')['cases']
    prior = read(PUBLIC/'face_team_six_direction_20261202.json')['data']
    table_cost, table_model, table_video, table_slice, table_suffix, paired = [], [], [], [], [], []
    stats, stages, brier = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    index = {}
    for name,h in manifest['units'].items():
        root = Path(name)
        f = root/'sealed.json'
        assert h==file_sha(f)
        unit = read(f)
        assert not unit['gt'] and all(file_sha(root/k)==v for k,v in unit['files'].items())
        task = unit['task']
        assert unit['prediction_sha']==file_sha(Path(task['folder'])/'predictions_seal.json')
        index[task['pair'],task['video'],task['method']] = (root,unit)

    output = {}
    for d in ('C2','C5'):
        selected = sorted([c for c in cases if c['pair']==d], key=lambda c:c['evaluated_video'])
        by_mode = defaultdict(list)
        subsets = defaultdict(lambda:defaultdict(set))
        for c in selected:
            v=c['evaluated_video']
            md=subset_metadata(TARGET,v)
            y=truth(md,TARGET,v)
            obs={tuple(o):j for j,o in enumerate(md['videos'][v]['observations'])}
            baseline=None
            queryfile=Path(c['temporal_queries'])
            assert file_sha(queryfile)==c['temporal_queries_sha256']
            for a in read(queryfile)['queries']:
                tag=a['query_text']
                kind,_=intent(tag)
                body,_=query_group(tag)
                for label,applies in (('车辆',kind==1),('行人',kind==2),('绝对左右',absolute_side(tag)!=0),
                                      ('显式动静',body in ('moving','still')),('朝向与转向',body=='direction')):
                    if applies:
                        subsets[label][v].add(a['query_id'])
            for arm in ARMS:
                root,unit=index[d,v,arm]
                task=unit['task']
                by_mode[arm].append(task)
                p=mask_from_seal(Path(task['folder']),md)
                if baseline is None:
                    assert arm=='CLOCK'
                    baseline=p
                change=p & ~baseline
                lost=baseline & ~p
                stamp=stats[d,arm]
                stamp.update(logical=unit['logical'], calls=unit['cost']['calls'], tokens=unit['cost']['tokens'],
                             forward=unit['cost']['forward'], stream=unit['wall'],
                             replay=unit['logical']-unit['cost']['calls'], added_match=int((change & y).sum()),
                             added_other=int((change & ~y).sum()), dropped_match=int((lost & y).sum()),
                             dropped_other=int((lost & ~y).sum()))
                stamp['peak']=max(stamp['peak'],unit['cost']['peak'])
                for z in read(root/'choices.json'):
                    group=stages[d,arm,z['kind'],z['family']]
                    label=int(y[z['q'],obs[z['frame'],z['track']]])
                    yes=int(z['answer']>.5)
                    group.update(n=1,changed=int(z['track']!=z['old']),match=label,yes=yes,
                                 true_yes=(label and yes),false_yes=(not label and yes))
                    if z['family']!='test':
                        continue
                    state=brier[d,arm,z['kind']]
                    state.update(n=1, weight=z['weight'])
                    for r in ('p0','p1','forecast'):
                        state['teacher_'+r]+=(z[r]-z['answer'])**2
                        state['label_'+r]+=(z[r]-label)**2
                table_video.append([d,v,arm,metrics([task])['HOTA']])
        output[d]={}
        for arm in ARMS:
            result=metrics(by_mode[arm])
            output[d][arm]=result
            table_model.append([d,arm,*[result[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            cost=stats[d,arm]
            table_cost.append([d,arm,*[cost[k] for k in ('logical','replay','calls','tokens','forward','stream')],
                               cost['peak']/2**30])
            table_suffix.append([d,arm,*[cost[k] for k in ('added_match','added_other','dropped_match','dropped_other')]])
            for label,s in subsets.items():
                table_slice.append([d,arm,label,sum(map(len,s.values())),
                        generic_metric([(t,s[t['video']]) for t in by_mode[arm]])])
        p=output[d]['FEEDBACK']['HOTA']
        diffs=[p-output[d][m]['HOTA'] for m in ARMS[:-1]]
        paired.append([d,*diffs,prior[d]['new']['HOTA'],p-prior[d]['new']['HOTA'],
                      diffs[0]>=.5 and min(diffs)>0])
    choice_table = [[*k,*[v[n] for n in ('n','changed','match','yes','true_yes','false_yes')]]
                    for k,v in sorted(stages.items()) if k[-1]=='allocation']
    errors = ['teacher_'+r for r in ('p0','p1','forecast')]+['label_'+r for r in ('p0','p1','forecast')]
    brier_table = [[*k,v['n'],v['weight']/v['n'],*[v[e]/v['n'] for e in errors]] for k,v in sorted(brier.items())]
    passed=all(a[-1] for a in paired)
    atomic_json(PUBLIC/(NAME+'.json'),dict(metrics=output,passed=passed,paired=paired,gt_generation=0,
        before_GT=file_sha(start),official=file_sha(OUT/'official.json'),gpus=read(OUT/'gpu_plan.json')['gpus'],
        cost=table_cost,by_video=table_video,slices=table_slice,changes=table_suffix,choices=choice_table,audit=brier_table))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 同预算复核对象与独立反馈',
        'C2、C5 各覆盖四个完整 DEV 视频。四臂共享原问题时钟、句子、随机校验地址和逐批单/双视图与视觉 token 数。'
        '有可区分备选的批全部重新核验。其它批使用此前封存答案。校验拟合和校验测试的回答均从身份更新和直接输出中移除。'
        '因此 CLOCK 使用共同校验，只在可分配槽保持原地址。',
        f'预登记的六向扩展门槛{"通过" if passed else "未通过"}。',
        table(['方向','配置','HOTA','DetA','AssA','IDF1','IDSW'],table_model),
        table(['方向','FEEDBACK − CLOCK','FEEDBACK − UNIFORM','FEEDBACK − STATIC','此前正式 DEV','FEEDBACK − 此前','通过'],paired),
        table(['方向','录像','配置','HOTA'],table_video),
        table(['方向','配置','文本切面','表达数','HOTA'],table_slice),
        table(['方向','配置','逻辑次数','沿用','实际新问','真实视觉 token','新前向累计秒','含复用在线流累计秒','峰值 GiB'],table_cost),
        table(['方向','配置','信号','分配子集','槽数','改地址','真匹配','教师 Yes','正确 Yes','错误 Yes'],choice_table),
        table(['方向','配置','信号','未拟合校验数','几何权重','教师Brier 原预测','教师Brier 几何','教师Brier 混合',
               'GT Brier 原预测','GT Brier 几何','GT Brier 混合'],brier_table),
        table(['方向','配置','新增已匹配','新增无匹配','删去已匹配','删去无匹配'],table_suffix),
        '候选标签是固定候选库中官方一对一匹配。行增减是与 CLOCK 的预测集合差，不能当作 TrackEval 重新配对后的 FP 差。'
        '留出校验的教师软回答和二值 GT 分开报告。所有生成输出与审计均先封存，GT 打开为 0。'
        '每臂完整因果前缀重放一致，GPU 峰值是分配值。各方向只有四个视频，报告点估计。'
        '这里未测同硬件零缓存冷启动。',
        '[预登记与预算定义](face_disagreement_gaze_protocol_20261202.md)',
    ))+'\n')
    print(paired,flush=True)


if __name__=='__main__':
    main()
