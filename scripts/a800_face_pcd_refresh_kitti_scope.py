"""Attribute the KITTI refresh difference using sealed official per-query counts."""
from collections import defaultdict
from pathlib import Path
import csv

import numpy as np

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_measurement_tables import table

NAME = 'face_pcd_refresh_kitti_scope_20261202'


def data(task):
    video = task['video']
    m = full.gaze.subset_metadata('KITTI-V2',video)
    texts = [e['query_text'] for e in m['episodes']]
    labels = {}
    for e,a in zip(m['episodes'],parse_v4_query_semantics(texts),strict=True):
        text = e['query_text']
        cls = full.intent(text)[0]
        side, motion = bool(a['side']),bool(a['mot'] or a['hdir'])
        tag = ('方位与运动' if motion and side else '运动或朝向' if motion else '只含方位' if side else '其余')
        labels[f'{video}+{e["expression_id"]}'] = (bool(cls),tag)
    filename = Path(task['folder'])/'results/pedestrian_detailed.csv'
    with filename.open() as f:
        for r in csv.DictReader(f):
            if r['seq']=='COMBINED':
                continue
            cls,tag = labels.pop(r['seq'])
            arrays = [np.array([float(r[f'{k}___{i}']) for i in range(5,100,5)])
                      for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')]
            yield r['seq'],cls,tag,np.stack(arrays)
    assert not labels


def hota(a):
    tp,fp,fn,assoc = a
    return float(100*np.mean(np.sqrt(assoc/np.maximum(tp+fp+fn,1.))))


def main():
    reg = full.OUT/'before_GT.json'
    frozen = full.read(reg)
    original = full.run.PUBLIC/(full.NAME+'.json')
    prior = full.read(original)
    assert full.sha(reg)==prior['before_GT'] and not frozen['GT_open_attempts']
    metrics,summary = [],{}
    for d in ('C2','C5'):
        records = defaultdict(dict)
        for task in frozen['tasks']:
            if task['pair']!=d:
                continue
            folder = Path(task['folder'])
            assert frozen['predictions'][str(folder)]==full.sha(folder/'predictions_seal.json')
            for identifier,cls,tag,raw in data(task):
                tp,fp,fn,assoc = raw
                records[identifier][task['method']] = (cls,tag,np.stack((tp,fp,fn,tp*assoc)))
        groups, mix, side = defaultdict(list), [], []
        for r in records.values():
            cls,tag,dense = r['DENSE']
            rc,rt,hold = r['REFRESH']
            assert (cls,tag)==(rc,rt)
            pair = (dense,hold)
            groups[cls,tag].append(pair)
            groups['全部','全部'].append(pair)
            mix.append(hold if cls else dense)
            side.append(dense if tag=='只含方位' else hold)
        for (cls,tag), values in sorted(groups.items(),key=str):
            left,right = np.sum(values,axis=0)
            scope = '车辆或行人' if cls is True else '其它类别' if cls is False else cls
            metrics.append([d,scope,tag,len(values),hota(left),hota(right),hota(right)-hota(left),
                            int(right[0,9]-left[0,9]),int(right[1,9]-left[1,9])])
        a,b = np.sum(groups['全部','全部'],axis=0)
        for m,x in (('DENSE',a),('REFRESH',b)):
            assert abs(hota(x)-prior['metrics'][d][m]['HOTA'])<1e-9
        summary[d] = dict(dense=hota(a),refresh=hota(b),mix=hota(np.sum(mix,axis=0)),
                          side_dense=hota(np.sum(side,axis=0)))
    p = full.run.PUBLIC/NAME
    full.write(p.with_suffix('.json'),dict(official_input_sha256=full.sha(original),rows=metrics,mixture=summary,
              new_teacher_calls=0,GPU_calls=0))
    p.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 四帧刷新在查询细分上的变化',
        '事后诊断。使用已有语言解析的互斥方位和运动组、原单类规则、已封存官评充分统计量。'
        '两个方向的整集合成结果一致。以下 TP/FP 是 IoU .5 的变化。',
        table(['方向','类别','观察条件','表达数','密集 HOTA','刷新 HOTA','HOTA 差','TP 差','FP 差'],metrics),
        table(['方向','密集','刷新','仅已识别单类取刷新','只含方位取密集、其它取刷新'],
              [[d,x['dense'],x['refresh'],x['mix'],x['side_dense']] for d,x in summary.items()]),
        '混合列用到了两套不同的实际教师答复，仅作为可恢复性诊断。下一步若在实时方法用这个结构，需要用单一预算重放和与原模式同硬件计时。'
        '这些 DEV 数据已参与方法设计。',
        '[原官评](face_pcd_refresh_kitti_full_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    main()
