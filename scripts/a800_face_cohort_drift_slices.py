"""Audit accepted forecast labels and KITTI slices after cohort-drift sealing."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_fair_kitti_slices as labels
from scripts import a800_face_cohort_drift as trial
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_predicate_ceiling import hota, matrices

NAME = trial.NAME + '_SLICES'
read, sha, write = trial.read, trial.sha, trial.write


def calibration(item):
    from scripts.a800_face_proxy_risk import truth

    p, pin = item
    path = Path(p)
    assert sha(path) == pin
    unit = read(path)
    parent = unit['tasks']['BASE']
    d, v = parent['pair'], parent['video']
    target = trial.gaze.PAIRS[d][1]
    f = np.asarray(unit['forecast'],float).reshape(-1,7)
    if not len(f):
        return d, np.zeros(7)
    md = trial.gaze.subset_metadata(target,v)
    obs = {tuple(a):i for i,a in enumerate(md['videos'][v]['observations'])}
    f0,q,t = f[:,:3].astype(int).T
    j = [obs[a,b] for a,b in zip(f0,t,strict=True)]
    y = truth(md,target,v)[q,j]
    actual = f[:,3]
    predictions = f[:,4:]
    return d, np.r_[len(f),((predictions-actual[:,None])**2).sum(0),((predictions-y[:,None])**2).sum(0)]


def run():
    seal = trial.OUT/'before_GT.json'
    official = trial.OUT/'official_receipts.json'
    source = read(seal)
    evaluations = read(official)
    assert not source['GT_open_attempts'] and evaluations['source'] == sha(seal)
    total = defaultdict(lambda:np.zeros(7))
    with ProcessPoolExecutor(6) as pool:
        for d,z in pool.map(calibration,source['units'].items()):
            total[d] += z
    table1 = [[d,int(a[0]),*[float(z) for z in a[1:]/a[0]]] for d,a in sorted(total.items()) if a[0]]
    registry = read(labels.counts.main.OUT/'plan.json')['units']
    arms = ('BASE',*trial.MODES)
    rows = []
    for d in ('C2','C5'):
        mapping = labels.slice_labels(registry,d)
        sums = defaultdict(lambda:np.zeros((2,19)))
        counts = defaultdict(int)
        for path,pin in source['units'].items():
            f = Path(path)
            assert sha(f)==pin
            u = read(f)
            if u['tasks']['BASE']['pair']!=d:
                continue
            cache = {}
            for a in arms:
                directory = Path(u['tasks'][a]['folder'])
                if directory not in cache:
                    receipt = directory/'official_completion.json'
                    if str(receipt) in evaluations['receipts']:
                        assert sha(receipt)==evaluations['receipts'][str(receipt)]
                    cache[directory] = matrices(directory)
                for group,array in cache[directory].items():
                    for tag in mapping[group]:
                        sums[tag,a] += array
                        if a=='BASE':
                            counts[tag] += 1
        assert counts['ALL']==862
        report = read(trial.PUBLIC/f'{trial.NAME}.json')
        for a in arms:
            assert abs(hota(sums['ALL',a])-report['results'][d]['metrics'][a]['HOTA'])<1e-8
        for tag,n in sorted(counts.items()):
            base = hota(sums[tag,'BASE'])
            rows.append([d,tag,n,base,*[hota(sums[tag,a])-base for a in trial.MODES]])
    dest = trial.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(seal=sha(seal),official=sha(official),rows=rows,calibration=table1))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 同帧共模校正的标签与 KITTI 切面',
        '只对预先封存的付费地址预报比较教师原答复与候选真匹配。没有为未被询问的候选提供标签。'
        '样本因原付费策略而有选择偏差。对本轮派生预测沿用独立官方 TrackEval 充分统计。',
        table(['方向','样本','源教师 Brier','共模教师 Brier','递归教师 Brier','源真值 Brier','共模真值 Brier',
               '递归真值 Brier'],table1),
        table(['方向','切面','表达数','BASE HOTA',*trial.MODES],rows),
        '第二表后五列相对正式组 HOTA。切面可重叠。每方向四个 KITTI 视频只给点估计。'
        '0 新 GPU、教师与预测。 [完整验证](face_cohort_drift_20261203.md)',
    ))+'\n',encoding='utf-8')
    print(table1,flush=True)


if __name__=='__main__':
    run()
