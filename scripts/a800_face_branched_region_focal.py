"""Attribute the candidate-panel replacement separately from extra-candidate acquisition."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_branched_region as panel
from scripts.a800_face_marked_cardinality import family
from scripts.a800_face_measurement_tables import table

NAME=panel.NAME+'_FOCAL'


def estimate(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    proof=Path(f)
    z=panel.read(proof)
    assert panel.sha(proof)==h and not z['GT_open_attempts']
    d,v=proof.parent.parent.name,proof.parent.name
    plan=panel.OUT/'plan'/d/(v+'.json')
    assert panel.sha(plan)==z['plan']
    cell=panel.read(plan)
    source,pin=cell['source']
    assert panel.sha(Path(source))==pin
    ledger=panel.read(Path(source))['paid']
    px=proof.with_name('rows.json')
    assert panel.sha(px)==z['rows_sha']
    target=panel.gaze.PAIRS[d][1]
    if not z['n']:
        return d,{}
    md=panel.gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    stats=defaultdict(Counter)
    for r in panel.read(px):
        f,q,k,_,old=ledger[r['slot']]
        assert (f,q,k)==(r['frame'],r['query'],r['focal'])
        index=r['tracks'].index(k)
        lbl=bool(y[q,r['columns'][index]])
        new=r['arms']['SMALL']['p'][index]
        for name in ('ALL',family(md['episodes'][q]['query_text'])):
            stats[name].update(n=1,positives=int(lbl),old_brier=(old-lbl)**2,new_brier=(new-lbl)**2,
                old_tp=int(old>=.5 and lbl),new_tp=int(new>=.5 and lbl),
                old_fp=int(old>=.5 and not lbl),new_fp=int(new>=.5 and not lbl),
                fixed=int((old>=.5)!=lbl and (new>=.5)==lbl),damaged=int((old>=.5)==lbl and (new>=.5)!=lbl))
    return d,stats


def main():
    p=panel.OUT/'before_GT.json'
    z=panel.read(p)
    assert len(z['units'])==148 and not z['GT_open_attempts']
    counts=defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(12) as pool:
        for d,groups in pool.map(estimate,z['units'].items()):
            for name,item in groups.items():
                counts[d][name].update(item)
    rows=[[d,k,n['n'],n['positives'],n['old_brier']/n['n'],n['new_brier']/n['n'],
           n['old_tp'],n['new_tp'],n['old_fp'],n['new_fp'],n['fixed'],n['damaged']]
               for d,x in sorted(counts.items()) for k,n in sorted(x.items())]
    stem=panel.PUBLIC/NAME
    panel.write(stem.with_suffix('.json'),dict(strata=counts,source=panel.sha(p),teacher_calls=0))
    stem.with_suffix('.md').write_text('\n\n'.join([
        '# 双候选面板替换原焦点答复的误差',
        '在同样的原付费地址上，对比原冻结 FACE-V6 的封存答复和含两块独立视觉特写的小面板答复。'
        '固定 GT 匹配，报告各自的 Brier、0.5 阈值下的 TP、FP 和改对改错数量。该事后诊断只用已封存答复。',
        table(['方向','语义','原焦点数','真匹配','原 Brier','新 Brier','旧 TP','新 TP','旧 FP','新 FP','改对','改错'],rows),
        f'[机器记录及哈希]({NAME}.json)'])+'\n')
    print('FOCAL',{d:round((x['ALL']['new_brier']-x['ALL']['old_brier'])/x['ALL']['n'],5) for d,x in counts.items()},flush=True)


if __name__=='__main__':
    main()
