from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from scripts import a800_face_sports_overlap_precision as exp
from scripts.a800_face_measurement_tables import table


def count_video(v):
    guard=exp.gaze.generation_guard()
    meta=exp.gaze.subset_metadata('SportsMOT',v)['videos'][v]
    obs=np.asarray(meta['observations'])
    boxes=np.asarray([x.split(',')[2:6] for x in meta['lines']],float)
    z=Counter()
    peak=0.
    by=exp.gaze.by_frame(obs)
    for ix in by.values():
        t=boxes[ix]
        if len(t)<2:
            continue
        j,k=np.triu_indices(len(t),1)
        a,b=t[j],t[k]
        lo=np.maximum(a[:,:2],b[:,:2])
        hi=np.minimum(a[:,:2]+a[:,2:],b[:,:2]+b[:,2:])
        inter=(hi-lo).clip(0).prod(1)
        area=a[:,2:].prod(1)+b[:,2:].prod(1)-inter
        ratios=np.divide(inter,area,out=np.zeros_like(inter),where=area>0)
        z.update(pairs=len(ratios),iou_50=int((ratios>=.50).sum()),iou_70=int((ratios>=.70).sum()),
                 iou_80=int((ratios>=.80).sum()),iou_85=int((ratios>=.85).sum()))
        peak=max(peak,float(ratios.max()))
    assert not guard
    return v,dict(z,frames=len(by),observations=len(obs),max_iou=peak)


def main():
    source=exp.OUT/'before_GT.json'
    m=exp.read(source)
    assert not m['GT_open_attempts'] and all(exp.sha(Path(p))==h for p,h in m['units'].items())
    names=sorted({Path(p).parent.name for p in m['units']})
    assert len(names)==45
    with ProcessPoolExecutor(10) as w:
        rows=dict(w.map(count_video,names))
    totals=Counter()
    for z in rows.values():
        totals.update({key:value for key,value in z.items() if key!='max_iou'})
    peak=max(z['max_iou'] for z in rows.values())
    base=dict(totals,peak_iou=peak)
    report=exp.PUBLIC/'face_sports_overlap_precision_20261203_SUPPORT'
    exp.write(report.with_suffix('.json'),dict(files=exp.sha(source),by_video=rows,totals=base,GT_open_attempts=0))
    labels=('frames','observations','pairs','iou_50','iou_70','iou_80','iou_85','max_iou')
    report.with_suffix('.md').write_text('\n\n'.join([
        '# SportsMOT 固定候选的实际重叠覆盖',
        '事后资产支持核对。独立计算完整 45 个物理录像中每帧所有无向候选对的 IoU。未改变阈值、预测或原评测。',
        table(['视频',*labels],[[v,*[z.get(k,0) for k in labels]] for v,z in rows.items()]),
        f'包含 {base["pairs"]:,} 对。IoU≥.85 有 {base["iou_85"]:,} 对，全局最大 {peak:.6f}。'
        '该资产盘点不读取 GT。低 IoU 区间只报告覆盖，未用来选择阈值。',
        '[完整实验](face_sports_overlap_precision_20261203.md)'
    ])+'\n')
    print(base,flush=True)


if __name__=='__main__':
    main()
