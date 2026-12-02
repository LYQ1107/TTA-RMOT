"""Compare named colors and relative-brightness team queries after seal."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_sports_uniform_partition as experiment
from scripts.a800_face_measurement_tables import table

REPORT=experiment.REPORT.with_name(experiment.NAME+'_SLICES')
scope=experiment.workflow.sports
gaze,read,write,sha=experiment.gaze,experiment.read,experiment.write,experiment.sha


def run():
    master=experiment.OUT/'before_GT.json'
    seal=read(master)
    final=read(experiment.OUT/'official.json')
    assert final['seal']==sha(master) and len(seal['units'])==90 and not seal['GT_open_attempts']
    models=('PARENT',*experiment.ARMS)
    counters=defaultdict(Counter)
    stats=defaultdict(lambda:defaultdict(lambda:np.zeros((4,19))))
    for folder,pin in seal['units'].items():
        marker=Path(folder)/'sealed.json'
        assert sha(marker)==pin
        meta=read(marker)
        assert not meta['GT_open_attempts']
        parent=meta['parent']
        d,v=parent['pair'],parent['video']
        queries=gaze.subset_metadata(experiment.TARGET,v)['episodes']
        rules=experiment.parsed([q['query_text'] for q in queries])
        assert list(rules)==meta['scope']
        for family in ('light','color'):
            selected={queries[q]['expression_id']:family for q,(group,_) in rules.items() if group==family}
            if not selected:
                continue
            counters[d].update({family:len(selected)})
            for arm in models:
                t=parent if arm=='PARENT' else (meta['arms'][arm]['task'] or parent)
                stats[d,family,arm][scope.recording(v)]+=scope.role_meters(t,selected)
        counters[d].update(meta['usage'])
    rows=[]
    for d in experiment.SPORTS:
        for family in ('light','color'):
            keys=sorted(stats[d,family,'PARENT'])
            if not keys:
                continue
            n=len(keys)
            draw=np.random.RandomState(0).randint(n,size=(2000,n))
            ref=np.stack([stats[d,family,'PARENT'][k] for k in keys])
            base=float(scope.hota(scope.hota_sums(ref.sum(0))))
            ref_bootstrap=scope.hota(scope.hota_sums(ref[draw].sum(1)))
            for arm in models:
                values=np.stack([stats[d,family,arm][k] for k in keys])
                combined=values.sum(0)
                hota=float(scope.hota(scope.hota_sums(combined)))
                interval=np.quantile(scope.hota(scope.hota_sums(values[draw].sum(1)))-ref_bootstrap,[.025,.975])
                rows.append([d,family,arm,n,counters[d][family],hota,hota-base,
                             f'[{interval[0]:+.4f}, {interval[1]:+.4f}]',int(combined[0,9]),int(combined[1,9])])
    doc='# 同场队服的语义切面对比\n\n'
    doc+=table(['方向','切面','读出','原录像','表达','HOTA','相对父','配对 95% CI','TP50','FP50'],rows)
    doc+='\n\n'+table(['方向','完成分组的帧','正色度证据行','负色度证据行','反馈接受行'],
                            [[d,*[c[k] for k in ('group_frames','positive','negative','calibrated_rows')]]
                             for d,c in sorted(counters.items())])
    doc+='\n\n采用预测全部封存后的官评充分统计，原录像聚类 2,000 次，seed 0。所有数据为 DEV。\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(rows=rows,counts=counters,seal=sha(master)))
    print(rows,counters,flush=True)


if __name__=='__main__':
    run()
