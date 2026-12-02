"""Compare query addresses and final membership in the sealed F25 refresh pairs."""
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pcd_refresh as run
from scripts.a800_face_measurement_tables import table


NAME = 'face_pcd_refresh_actions_20261202'


def one(direction):
    guard = run.gaze.generation_guard()
    root = run.OUT if direction=='C2' else run.OUT.with_name('face_causal_pcd_refresh_cross_20261202')
    pin = root/'before_GT.json'
    register = run.read(pin)
    assert not register['GT_open_attempts']
    video = dict(run.cold.WATCH)[direction]
    target = run.gaze.PAIRS[direction][1]
    md = run.gaze.subset_metadata(target,video)
    books,masks,inputs = [],[],{str(pin):run.sha(pin)}
    for variant in run.VARIANTS:
        folder = root/variant/'units'/direction/'F25'
        stream,unit = (folder/k for k in ('answers.json','sealed.json'))
        receipt = run.read(unit)
        assert not receipt['GT_open_attempts'] and register['units'][str(folder)]==run.sha(unit)
        assert receipt['answers_sha']==run.sha(stream)
        rows = run.read(stream)
        assert all(max(r['causal_frames'])<=r['frame_id'] for r in rows)
        record = {(r['query_id'],r['frame_id'],r['track_id']):r for r in rows}
        assert len(record)==len(rows)==receipt['calls']
        prediction = Path(receipt['task']['folder'])
        masks.append(run.gaze.mask_from_seal(prediction,md))
        books.append(record)
        for p in (stream,unit,prediction/'predictions_seal.json'):
            inputs[str(p)] = run.sha(p)
    dense,sparse = books
    common = dense.keys() & sparse.keys()
    spans = [(dense[key]['probability'],sparse[key]['probability']) for key in common]
    dense_mask, sparse_mask = masks
    assert not guard
    return dict(dense_calls=len(dense),refresh_calls=len(sparse),shared_addresses=len(common),
                shared_changed_teacher_input=sum(dense[k]['key']!=sparse[k]['key'] for k in common),
                shared_changed_causal_frames=sum(dense[k]['causal_frames']!=sparse[k]['causal_frames'] for k in common),
                shared_changed_soft=sum(a!=b for a,b in spans),
                shared_changed_threshold=sum((a>=.5)!=(b>=.5) for a,b in spans),
                shared_max_soft_delta=max((abs(a-b) for a,b in spans),default=0.),
                added=int(np.count_nonzero(sparse_mask & ~dense_mask)),removed=int(np.count_nonzero(dense_mask & ~sparse_mask)),
                inputs=inputs,GT_open_attempts=0)


def main():
    results = {d:one(d) for d in ('C1','C2','C3')}
    p = run.PUBLIC/NAME
    run.write(p.with_suffix('.json'),dict(directions=results,GT_open_attempts=0,teacher_calls=0,GPU_calls=0))
    keys = ('dense_calls','refresh_calls','shared_addresses','shared_changed_teacher_input','shared_changed_soft',
            'shared_changed_threshold','shared_max_soft_delta','added','removed')
    p.with_suffix('.md').write_text('\n\n'.join((
        '# 原图四帧刷新对付费地址的影响',
        '三段仅从封存 F25 答复和输出核对。地址为句子、帧、原 MOT 轨迹 ID。'
        '共有地址的教师请求键和因果帧逐项核对，概率二值边界取 .5。',
        table(['方向','密集调用','刷新调用','共有地址','共有输入键有变','共有软分有变','共有硬判断有变',
               '共有概率最大差','刷新增加的行','刷新移除的行'],
              [[d,*(r[k] for k in keys)] for d,r in results.items()]),
        'Dance 和 SportsMOT 各自完全复用同样的实际地址和答复。KITTI 的刷新输入改变了付费选择。'
        '同预算下的 KITTI HOTA 是完整在线系统差值，不能单独归因为继承特征或某一笔答复。',
        '[KITTI 的预测和成本](face_causal_pcd_refresh_20261202.md) · '
        '[Dance 与 SportsMOT](face_causal_pcd_refresh_cross_20261202.md)'
    ))+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
