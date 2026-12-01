"""Post-seal diagnosis of where the two gaze policies spend the same calls."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_membership_value import OUT, cases, read, file_sha, atomic_json, subset_metadata
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table


def one(case):
    p,v,t=case['pair'],case['evaluated_video'],case['target']
    md=subset_metadata(t,v)
    bank=md['videos'][v]
    obs=np.array(bank['observations'])
    mot=np.array([line.split(',')[:6] for line in bank['lines']],float)
    np.testing.assert_array_equal(mot[:,1],obs[:,1])
    offset=np.unique(mot[:,0]-obs[:,0]);assert len(offset)==1
    xy=mot[:,2:6].copy();xy[:,2:]+=xy[:,:2]
    groups={f:np.flatnonzero(obs[:,0]==f) for f in np.unique(obs[:,0])}
    evidence={};out=defaultdict(Counter)
    for policy in ('ORIGINAL','VALUE'):
        folder=OUT/policy/p/v
        rows=read(folder/'forecasts.json')
        evidence[policy]=defaultdict(list)
        for r in rows:evidence[policy][r['q']].append(r)
    for q,ep in enumerate(md['episodes']):
        gt=load_eval_gt(gt_root(t),v,ep['expression_id'])
        present=any(bool(boxes) for boxes in gt.values())
        gt_at={}
        for policy,forecasts in evidence.items():
            c=out[policy]
            c['present_queries' if present else 'empty_queries']+=1
            c['covered_present' if present else 'covered_empty']+=int(bool(forecasts[q]))
            for r in forecasts[q]:
                f=r['frame']
                if f not in gt_at:
                    indices=groups[f];boxes=gt.get(int(f+offset[0]),[])
                    iou=overlaps(xy[indices],[box for _,box in boxes])
                    gt_at[f]={int(obs[indices[i],1]) for i in matched_pairs(iou,list(range(len(indices))))}
                y=int(r['track'] in gt_at[f]);teacher=r['p_teacher'];base=r['base'];post=r['posterior']
                pred=base+r['trust']*(post-base)
                c['calls']+=1;c['empty_calls']+=int(not present);c['GT_positive']+=y
                c['teacher_yes']+=int(teacher>=.5);c['teacher_correct']+=int((teacher>=.5)==bool(y))
                if r['fresh']:
                    c['fresh']+=1
                    c['brier_gain_to_teacher']+=(base-teacher)**2-(pred-teacher)**2
                    c['brier_gain_to_GT']+=(base-y)**2-(pred-y)**2
    return p,v,out


def main():
    master=read(OUT/'before_GT.json')
    assert len(master['units'])==296 and all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    total=defaultdict(lambda:defaultdict(Counter));details={}
    with ProcessPoolExecutor(8) as pool:
        for p,v,z in pool.map(one,cases()):
            details[p+'/'+v]=z
            for key,c in z.items():total[p][key].update(c)
    rows=[]
    for p,z in sorted(total.items()):
        for pol,c in z.items():
            rows.append([p,pol,c['covered_present'],c['present_queries'],c['covered_empty'],c['empty_queries'],
                c['calls'],c['empty_calls'],c['GT_positive'],c['teacher_correct']/c['calls'],
                c['brier_gain_to_teacher']/c['fresh'],c['brier_gain_to_GT']/c['fresh']])
    atomic_json(PUBLIC/'face_membership_coverage_20261201.json',dict(total=total,details=details,seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_membership_coverage_20261201.md').write_text('# 相同预算实际看了哪些目标\n\n'+table(
        ['方向','注视','问到的有目标句','全部有目标句','问到的空句','全部空句','实问','花在空句','问到的正候选','教师正确率','首次预测对教师 Brier 改善','首次预测对 GT Brier 改善'],rows)+
        '\n\n该表仅在两臂完整预测封存后计算。标签按 MOT 原始帧号对齐，IoU≥0.5 一对一匹配。Brier 比较在看到当前付费回答前锁定的概率，仅纳入本视频首次见到的句子–身份对。两种策略购入的样本不同，其教师正确率也受到选样影响。\n')


if __name__=='__main__':main()

