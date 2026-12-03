"""Exactly decompose the reported count-matched HOTA difference by official component."""
import csv
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_order_evidence as rank
from scripts.a800_face_measurement_tables import table

NAME='face_dance_hota_gap_attribution_20261203'
read,sha,write=rank.read,rank.sha,rank.write


def components(tasks):
    acc=np.zeros((4,19))
    for r in tasks:
        file=Path(r['folder'])/'results/pedestrian_detailed.csv'
        proof=read(Path(r['folder'])/'official_completion.json')
        assert proof['status']=='PASS' and proof['detailed_sha256']==sha(file)
        with file.open() as handle:
            for row in csv.DictReader(handle):
                if row['seq']=='COMBINED':
                    continue
                tp,fp,fn,association=np.asarray([[float(row[f'{k}___{a}']) for a in range(5,100,5)]
                    for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
                acc+=np.stack((tp,fp,fn,association*tp))
    tp,fp,fn,associated=acc
    return (tp/np.maximum(tp+fp+fn,1),associated/np.maximum(tp,1))


def hota(d,a):
    return float(100*np.sqrt(d*a).mean())


def attribution(method,reference):
    dm,am=method
    dn,an=reference
    ds=hota(dm,an)-hota(dn,an)
    de=hota(dm,am)-hota(dn,am)
    a=(hota(dn,am)-hota(dn,an)+hota(dm,am)-hota(dm,an))*.5
    d=(ds+de)*.5
    delta=hota(dm,am)-hota(dn,an)
    assert abs(a+d-delta)<1e-12
    return dict(delta=delta,detection=d,association=a)


def main():
    rows=[]
    roots=(rank.OUT,rank.OUT.with_name('face_dance_temporal_rank_20261203_H100'))
    labels=('排序 Brier 校准','因果平滑 1 秒')
    source={}
    for label,root in zip(labels,roots,strict=True):
        file,ledger=rank.references(root)
        source[label]=sha(file)
        z=[]
        for u,h in ledger['units'].items():
            p=Path(u)
            assert sha(p)==h
            z.append(read(p))
        public=read(rank.dual.parts.PUBLIC/(root.name+'.json'))
        for d in rank.dual.parent.DIRECTIONS:
            cohort=[e for e in z if e['old']['P']['pair']==d]
            assert len(cohort)==25
            for a in rank.fair.WITH_SIDE:
                method=f'P_AT_{a}'
                p=components([x['tasks'][method] for x in cohort])
                b=components([x['old'][a] for x in cohort])
                r=attribution(p,b)
                check=public['comparisons'][f'{d}'][f'{method}-{a}']['delta']
                assert abs(r['delta']-check)<1e-12
                rows.append(dict(configuration=label,direction=d,control=a,**r))
    f=rank.dual.parts.PUBLIC/NAME
    write(f.with_suffix('.json'),dict(source=source,metrics=rows,new_predictions=0,GT_file_reads=0))
    f.with_suffix('.md').write_text('\n\n'.join([
        '# 固定人数差距的 DetA 和 AssA 精确分解',
        '对每个 IoU 阈值按官方 TP 权重先合并。分别交换聚合后的 DetA 与 AssA，'
        '对两种替换顺序取平均。两项贡献逐比较精确相加到已发布 HOTA 差。该分解在封存评价表上完成。',
        table(['配置','方向','人数与比较方法','HOTA 差','DetA 贡献','AssA 贡献'],[list(x.values()) for x in rows]),
        '只读已封存官方统计，无新预测或教师。分量交换是指标归因，没有将混合值当作新方法成绩。',
        '[同证据排序](face_dance_order_evidence_20261203.md) · [一秒因果平滑](face_dance_temporal_rank_20261203_H100.md)'
    ])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
