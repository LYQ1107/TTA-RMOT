"""Score causal drift forecasts against sealed, dense frozen-model witnesses."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pcd_refresh as run
from scripts.a800_face_causal_pcd_refresh_drift import overlap
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_team_side_diagnostic import binary_auc

NAME = 'face_pcd_refresh_risk_20261202'
KINDS = ('GLOBAL','AGE','AGE_IOU','AGE_MARGIN','JOINT','JOINT_DELAYED')
SIZES = (1,4,16,20,80,80)


def prequential(obs, boxes, actual, fresh, measured):
    """Forecast from past feedback, then learn on frames in the fixed audit schedule."""
    assert actual.shape == fresh.shape and np.all(np.diff(obs[:,0])>=0)
    rates = np.full((len(KINDS),*actual.shape),np.nan,np.float32)
    witness = np.zeros(actual.shape,dtype=bool)
    trained = np.zeros(len(obs),dtype=bool)
    seen_frame, anchors = {}, {}
    counts = [np.zeros((2,n),np.int64) for n in SIZES]
    delayed = np.zeros_like(counts[-1])
    ends = np.r_[0,np.flatnonzero(np.diff(obs[:,0]))+1,len(obs)]
    for lo,hi in zip(ends[:-1],ends[1:],strict=True):
        f = int(obs[lo,0])
        ids = list(map(int,obs[lo:hi,1]))
        is_refresh = f in measured
        indices = np.array([i for i,k in enumerate(ids,lo) if seen_frame.get(k)==f-1],np.int64)
        if len(indices):
            old = np.array([anchors[int(obs[i,1])] for i in indices])
            age = f-obs[old,0]-1
            assert ((0<=age)&(age<4)).all()
            spatial = np.digitize(overlap(boxes[indices],boxes[old]),(.5,.7,.9))
            margins = fresh[:,old]
            ms = np.digitize(np.abs(margins),(.25,.5,1,2))
            qa = np.broadcast_to(age[None,:],ms.shape)
            qs = np.broadcast_to(spatial[None,:],ms.shape)
            code = (qa*4+qs)*5+ms
            cells = (np.zeros_like(code),qa,qa*4+qs,qa*5+ms,code,code)
            for policy,(c,b) in enumerate(zip(counts,cells,strict=True)):
                rates[policy][:,indices] = (c[0,b]+.5)/(c[1,b]+1.)
            y = (actual[:,indices]>0)!=(margins>0)
            witness[:,indices] = y
            if is_refresh:
                refresh_y = (fresh[:,indices]>0)!=(margins>0)
                trained[indices] = True
                for k,(c,b) in enumerate(zip(counts,cells,strict=True)):
                    batch = np.stack((np.bincount(b[refresh_y],minlength=SIZES[k]),
                                      np.bincount(b.ravel(),minlength=SIZES[k])))
                    if k==len(counts)-1:
                        c += delayed
                        delayed = batch
                    else:
                        c += batch
        for i,track in enumerate(ids,lo):
            seen_frame[track] = f
            if is_refresh:
                anchors[track] = i
        if not is_refresh:
            assert all(track in anchors for track in ids)
    return rates,witness,trained


def evidence(direction):
    single = direction=='C2'
    asset = run.OUT if single else run.OUT.with_name('face_causal_pcd_refresh_cross_20261202')
    report = run.PUBLIC/(asset.name+'.json')
    r = run.read(report)
    reg = asset/'before_GT.json'
    frozen = run.read(reg)
    assert not frozen['GT_open_attempts'] and run.sha(reg)==r['before_GT']
    full,sparse = (asset/m/'units'/direction/'F25' for m in run.VARIANTS)
    inputs = {str(reg):r['before_GT']}
    for base in (full,sparse):
        seal = base/'sealed.json'
        assert run.sha(seal)==frozen['units'][str(base)]
        inputs[str(seal)] = run.sha(seal)

    def load(p,expected):
        found = run.sha(p)
        assert found==expected
        inputs[str(p)] = found
        return np.load(p)

    def src(mode):
        idx = mode if single else f'{direction}/{mode}'
        return r['values' if single else 'results'][idx]['source']

    s,sr = (src(m) for m in run.VARIANTS)
    a,b = (Path(x['asset']) for x in (s,sr))
    obs = load(a/'observations.npy',s['hashes']['observations.npy'])
    tp = load(b/'observations.npy',sr['hashes']['observations.npy'])
    measured = set(map(int,tp[:,0]))
    on = np.isin(obs[:,0],np.array(sorted(measured)))
    np.testing.assert_array_equal(obs[on],tp)
    actual = load(a/'margin.npy',s['hashes']['margin.npy']).reshape(-1,len(obs))
    held = run.read(sparse/'appearance.json')['held_margin']
    fresh = load(sparse/'held_margin.npy',held).reshape(actual.shape)
    video = dict(run.cold.WATCH)[direction]
    target = run.gaze.PAIRS[direction][1]
    bank = run.gaze.subset_metadata(target,video)['videos'][video]
    np.testing.assert_array_equal(obs,bank['observations'])
    boxes = np.asarray([line.split(',')[2:6] for line in bank['lines']],dtype=float)
    return obs,boxes,actual,fresh,measured,inputs


def measure(direction):
    guard = run.gaze.generation_guard()
    obs,boxes,actual,fresh,measured,inputs = evidence(direction)
    rates,witness,trained = prequential(obs,boxes,actual,fresh,measured)
    prefix = obs[:,0] <= np.median(obs[:,0])
    short,check,_ = prequential(obs[prefix],boxes[prefix],actual[:,prefix],fresh[:,prefix],measured)
    np.testing.assert_array_equal(short,rates[:,:,prefix])
    np.testing.assert_array_equal(check,witness[:,prefix])
    valid = np.isfinite(rates[0]) & ~np.isin(obs[:,0],list(measured))[None,:]
    f_groups = np.split(np.arange(len(obs)),np.flatnonzero(np.diff(obs[:,0]))+1)
    flips = witness[valid]
    rows = []
    for kind,p in zip(KINDS,rates,strict=True):
        score = p[valid]
        select = np.argsort(-score,kind='stable')[:len(score)//10]
        auc_frames = []
        for ix in f_groups:
            v = valid[:,ix]
            y = witness[:,ix][v]
            if y.any() and not y.all():
                auc_frames.append(binary_auc(y,p[:,ix][v]))
        rows.append([kind,float(np.mean((score-flips)**2)),binary_auc(flips,score),float(np.mean(auc_frames)),
                     float(flips[select].sum()/flips.sum())])
    assert not guard
    return direction,dict(rows=rows,feedback_pairs=int(trained.sum()*len(actual)),forecast_pairs=int(valid.sum()),
                          sign_reversals=int(flips.sum()),inputs=inputs,GT_open_attempts=0)


def main():
    with ProcessPoolExecutor(3) as pool:
        values = dict(pool.map(measure,('C1','C2','C3')))
    gate = {d:b['rows'][4][1]<b['rows'][3][1] and b['rows'][4][3]>b['rows'][3][3] for d,b in values.items()}
    p = run.PUBLIC/NAME
    run.write(p.with_suffix('.json'),dict(directions=values,gate=gate,passed=all(gate.values()),
              GPU_calls=0,teacher_calls=0,GT_open_attempts=0))
    report = ['# 已封存 PCD 的实时变号风险',
              '真实刷新之后才反馈旧冻结分数的变号信息。所有未刷新位置只用于对密集冻结输出计分。'
              '这是源模型时间漂移测试，指标不含 GT。测试使用每段视频实际刷新时钟。当前段后半截删去时，前半截的风险预测逐值一致。']
    for d,value in values.items():
        report.extend((f'## {d}',f'实际反馈 {value["feedback_pairs"]:,} 个候选–句子对。非刷新样本 '
                       f'{value["forecast_pairs"]:,}，其中变号 {value["sign_reversals"]:,}。',
                       table(['风险估计','平均 Brier','AUROC','同帧 AUROC','最高风险 10% 覆盖变号比例'],value['rows'])))
    report.extend((f'联合风险超过置信度加滞后的两项条件逐段通过情况 {gate}。',
                   f'[事前登记]({NAME}_PROTOCOL.md)'))
    p.with_suffix('.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print(gate,flush=True)


if __name__=='__main__':
    main()
