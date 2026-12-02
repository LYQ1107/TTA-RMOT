"""Bound current six-direction gains from modifying only selected KITTI queries."""
from collections import Counter
from pathlib import Path

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_kitti_complementary_side as side
from scripts import a800_face_kitti_joint_clock as joint
from scripts import a800_face_predicate_ceiling as bound
from scripts.a800_face_measurement_tables import table

NAME='face_kitti_motion_capacity_20261202'
REPORT=joint.REPORT.with_name(NAME)
gaze,read,sha,write=joint.gaze,joint.read,joint.sha,joint.write
FAMILIES=('MOVING','STILL','MOVING_STILL','MOTION_SIDE','ALL_KITTI')


def query_families(text):
    tag,_=joint.query_group(text)
    semantic=parse_v4_query_semantics([text])[0]
    return np.asarray([tag=='moving',tag=='still',tag in ('moving','still'),
                       tag in ('moving','still','direction') or bool(semantic['side']),True])


def run():
    latest=side.OUT/'before_GT.json'
    origin=bound.ROOT/'oracle_seal.json'
    completed=bound.ROOT/'official.json'
    live,oracle=read(latest),read(origin)
    assert not live['GT_open_attempts'] and read(completed)['parent']==sha(origin)
    original={t['video']:t for t in oracle['tasks'] if '/oracle/KITTI-V2/' in t['folder']}
    assert len(original)==4
    report=read(side.REPORT.with_suffix('.json'))['composition']
    direction={}
    audit={}
    for pair in ('C2','C5'):
        totals=np.zeros((len(FAMILIES),3,2,19))
        coverage=Counter()
        tasks=[]
        for video,o in sorted(original.items()):
            folder=Path(o['folder'])
            assert sha(folder/'bounds.json')==o['bound'] and sha(folder/'predictions_seal.json')==o['pred']
            caps=read(folder/'bounds.json')
            matched=bound.matrices(folder)
            ref=side.OUT/'ORIGINAL'/pair/video
            assert sha(ref/'sealed.json')==live['units'][str(ref)]
            row=read(ref/'sealed.json')
            assert not row['GT_open_attempts']
            task=next(t for t in row['tasks'] if t['method']=='ORIGINAL_SIDE')
            used=Path(task['folder'])
            prev=bound.matrices(used)
            meta=gaze.subset_metadata('KITTI-V2',video)
            q={video+'+'+e['expression_id']:query_families(e['query_text']) for e in meta['episodes']}
            assert q.keys()==prev.keys()==caps.keys()==matched.keys()
            for seq,select in q.items():
                cap=np.asarray(caps[seq]['stats'])
                for z in (prev[seq],matched[seq]):
                    assert np.all(z[0]<=cap[0]+1e-6) and np.all(z[1]>=cap[1]-1e-6)
                totals[:,0]+=prev[seq]
                totals[:,1]+=np.where(select[:,None,None],matched[seq],prev[seq])
                totals[:,2]+=np.where(select[:,None,None],cap,prev[seq])
                coverage.update({k:int(x) for k,x in zip(FAMILIES,select,strict=True)})
            audit[f'{pair}/{video}']=dict(reference=live['units'][str(ref)],oracle_bounds=o['bound'],
                         base_statistics=sha(used/'results/pedestrian_detailed.csv'))
            tasks.append(task)
        baseline=joint.result(tasks)[0]['HOTA']
        np.testing.assert_allclose([bound.hota(x) for x in totals[:,0]],baseline,rtol=0,atol=1e-9)
        np.testing.assert_allclose(baseline,report['directions'][pair]['HOTA'],rtol=0,atol=1e-9)
        direction[pair]={k:dict(count=coverage[k],base=baseline,matched=bound.hota(a[1]),upper=bound.hota(a[2]))
                         for k,a in zip(FAMILIES,totals,strict=True)}
    rows=[]
    macro={}
    base=report['macro']['HOTA']
    single=base-report['macro']['vs_single_full']
    for k in FAMILIES:
        a,b=(direction[pair][k] for pair in ('C2','C5'))
        score=base+sum(r['upper']-r['base'] for r in (a,b))/6
        macro[k]=dict(upper=score,gain=score-single,gap_to_15=max(0.,single+15-score))
        rows.append([k,a['count'],a['matched'],a['upper'],b['matched'],b['upper'],score,score-single])
    assert all(y['upper']>=y['matched'] for v in direction.values() for y in v.values())
    write(REPORT.with_suffix('.json'),dict(directions=direction,macro=macro,composition=report,audit=audit,
        official=sha(completed),oracle=sha(origin),live=sha(latest),new_predictions=0,new_teacher=0,new_GPU=0))
    doc='# 只修改 KITTI 动静句能追回多少 HOTA\n\n'
    doc+=('【ORACLE，仅诊断】固定当前 43.938 六方向组合和原版满预算单框基线。'
          '只开放表中指定 KITTI 表达，其他所有官方统计保持。'
          '按原框和 ID 计算的 IoU0.5 完美名单提供可实现诊断值。'
          '松弛上界允许每个阈值独立选择原框，并放宽身份关联与误报。'
          '当前 KITTI 原值逐方向由官方逐表达统计独立复算。\n\n')
    doc+=table(['开放语句','每方向表达数','C2 完美名单','C2 上界','C5 完美名单','C5 上界',
                '六方向上界','上界相对满预算单框'],rows)
    doc+='\n\n复用已独立封存和评测的候选真值，零新 GPU、教师、预测。所有视频为 DEV。\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(macro,flush=True)


if __name__=='__main__':
    run()
