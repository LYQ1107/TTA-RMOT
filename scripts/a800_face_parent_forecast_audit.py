"""Evaluate prospectively recorded parent reliability against teacher and offline GT after sealing."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np

from scripts.a800_face_chromatic import cases, subset_metadata
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_parent_gaze_full import OUT,PILOT,SEEN
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_measurement_tables import table


def one(group):
    first = group[0]
    video,target = first['evaluated_video'],first['target']
    md = subset_metadata(target, video)
    obs,truth = labels(md,target,video)
    lookup = {tuple(row):i for i,row in enumerate(obs)}
    out = {}
    for case in group:
        pair = case['pair']
        for arm in ('reference','active'):
            folder = (PILOT if (pair,video) in SEEN else OUT)/arm/pair/video
            unit = read(folder/'sealed.json')
            journal = folder/'forecasts.jsonl'
            assert file_sha(journal)==unit['files'][journal.name]
            selected = []
            for row in map(json.loads,journal.read_text().splitlines()):
                if not (row['fresh'] and row['proposed']):continue
                gt = int(truth[row['q'],lookup[row['frame'],row['track']]])
                selected.append([row['parent_mean'],row['y'],gt])
            assert len(selected)==unit['changes'].get('trials',0)
            out[pair,arm]=selected
    return out


def run():
    seal = OUT/'before_GT.json'
    assert len(read(seal)['units'])==296
    m = read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    groups=defaultdict(list)
    for case in cases(): groups[case['target'],case['evaluated_video']].append(case)
    data=defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        for batch in pool.map(one,groups.values()):
            for key,rows in batch.items():data[key].extend(rows)
    tables=[];results={}
    for (p,arm),rows in sorted(data.items()):
        pred,ans,truth=np.asarray(rows).T
        def improvement(y):
            return float(np.mean((.5-y)**2-(pred-y)**2))
        result=dict(n=len(rows),forecast=pred.mean(),soft_teacher=ans.mean(),matched_GT=truth.mean(),
                    teacher_brier_gain=improvement(ans),gt_brier_gain=improvement(truth),
                    threshold_agreement=np.mean((ans>=.5)==truth))
        assert len(rows)==m[p]['cost'][arm]['trials']
        results[p+'/'+arm]=result
        tables.append([p,arm,len(rows),result['forecast'],result['soft_teacher'],result['matched_GT'],
                       result['teacher_brier_gain'],result['gt_brier_gain'],result['threshold_agreement']])
    atomic_json(PUBLIC/'face_parent_gaze_forecast_20261201.json',dict(master=file_sha(seal),results=results))
    (PUBLIC/'face_parent_gaze_forecast_20261201.md').write_text('# 反馈是否同时预测教师和独立 GT\n\n'+
        table(['方向','选题','首次核查数','事前概率','教师软概率','GT 匹配率','对教师 Brier 改善','对 GT Brier 改善','教师二值与 GT 同意率'],tables)+
        '\n\n每个视频每个父句与物理 ID 仅计首次有效核查。概率在当前回答之前写入；只在全部预测封存后单独对齐逐帧一对一 GT。Brier 改善为恒定 0.5 的平方损失减去在线校准的损失，正值表示改善；对教师一列保留冻结模型原软概率。两种注视各自检查了不同的人，跨臂的 Brier 不在同一样本上。各表是被选中核查的人群，外推到所有人需要额外证据。\n')


if __name__=='__main__':
    run()

