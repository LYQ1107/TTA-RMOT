"""Count baseline candidate errors reachable by the frozen local review footprint."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_local_review import BUY, OUT, local_mask
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

NAME='face_local_review_capacity_20261202'
COUNTS=('all_rows','all_positive','all_fn','reachable_fn','all_fp','reachable_fp','footprint','reachable_positive')


def unit(item):
    from scripts.a800_face_proxy_risk import truth

    path,h=item
    root=Path(path)
    seal=root/'sealed.json'
    assert file_sha(seal)==h
    meta=read(seal)
    assert not meta['GT_open_attempts']
    d,v=root.parts[-2:]
    source=BUY/'plan'/d/(v+'.json')
    config=read(source)
    t=config['target']
    choices={r['method']:r for r in meta['tasks']}
    md=subset_metadata(t,v)
    mask=mask_from_seal(Path(choices['DROP']['folder']),md)
    gt=truth(md,t,v)
    assert gt.shape==mask.shape
    footprint=np.zeros_like(mask)
    if config['appointments']:
        doc=Path(config['source'])
        assert file_sha(doc)==config['source_sha']
        excluded={z['donor'] for z in config['appointments']}
        ordinary=[a for i,a in enumerate(read(doc)) if i not in excluded]
        coords=np.asarray(md['videos'][v]['observations'])
        qs={r['expression_id']:i for i,r in enumerate(md['episodes'])}
        raw=meta['methods']['LOCAL_RAW']
        _,footprint=local_mask(mask,None,coords,ordinary,raw['routes'],qs,config['lag'],True)
        assert int(footprint.sum())==raw['footprint']
    fn,fp=~mask&gt,mask&~gt
    return d,v,[int(y) for y in (mask.size,gt.sum(),fn.sum(),(fn&footprint).sum(),
                                fp.sum(),(fp&footprint).sum(),footprint.sum(),(gt&footprint).sum())]


def main():
    src=OUT/'before_GT.json'
    summary=read(src)
    official=read(OUT/'official.json')
    idx=OUT/'official_inputs.json'
    assert official['seal']==file_sha(idx) and read(idx)['all_manifest']==file_sha(src)
    assert not summary['gt'] and summary['episodes']==3506 and len(summary['units'])==148
    with ProcessPoolExecutor(12) as pool:
        data=list(pool.map(unit,summary['units'].items()))
    result=defaultdict(Counter)
    for d,v,A in data:
        stats=dict(zip(COUNTS,A,strict=True))
        result[d].update(stats)
        result['all'].update(stats)
    rows=[]
    for d,x in sorted(result.items()):
        fractions=[100*x['reachable_fn']/max(x['all_fn'],1),100*x['reachable_fp']/max(x['all_fp'],1),
                   100*x['footprint']/max(x['all_rows'],1)]
        assert all(0<=a<=100 for a in fractions)
        rows.append([d,*[x[k] for k in COUNTS],*fractions])
    atomic_json(PUBLIC/(NAME+'.json'),dict(official=file_sha(OUT/'official.json'),predictions=file_sha(src),
                                          totals=result,rows=rows,by_video=data))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 已封存限域复核能触及多少候选错误',
        '独立 GT 假设检验完成后，只做诊断计数。DROP 的漏选和误选按官方匹配的固定候选行标签计算。'
        '有效域由已买预约、同句同轨、0.6 秒和正常新答截断确定。乘积计数与读出软分数和目标 GT 无关。'
        '表中的可触及错误是已登记空间允许修复的最大候选行数。没有用 GT 生成任何改动或进行追踪器复评。',
        table(['方向','全部候选–句子行','有匹配真行','漏选','可触及漏选','误选','可触及误选',
               '有效域行','有效域中真行','可触及漏选 %','可触及误选 %','有效域覆盖 %'],rows),
        '真实框缺失的目标没有候选行。TrackEval 仍能因跨帧关联和匹配重算而变化，因此这些计数不能作为 HOTA 数值上界。',
        '[限域正式比较](face_local_review_20261202.md) · [机器表](face_local_review_capacity_20261202.json)',
    ])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
