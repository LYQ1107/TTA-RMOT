"""Compute oracle feasibility only after persistent-decision support is sealed."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_identity_edge_bound as envelope
from scripts import a800_face_persistent_decision as method
from scripts.a800_face_delayed_oracle import oracle_evaluate
from scripts.a800_face_proxy_risk import truth

NAME = method.NAME+'_CAPACITY'
OUT = method.OUT/'oracle'
clock, gaze, read, sha, write, table = method.clock, method.gaze, method.read, method.sha, method.write, method.table


def build(item):
    name,pin = item
    original = Path(name)
    assert sha(original)==pin
    z = read(original)
    assert not z['GT_open_attempts']
    source = Path(z['input'])
    assert sha(source)==z['source']
    d,v,model,target,md,obs,base,_ = clock.bank(read(source)['unit'])
    f = original.with_name('support.npz')
    support_hash = sha(f)
    assert support_hash==z['support']
    with np.load(f) as data:
        support = data['support']>0
    y = truth(md,target,v)
    mask = np.where(support,y,base)
    folder = OUT/d/v
    gaze.seal_mask(folder,md,mask.ravel(),target=target,model=model,method='ORACLE_PERSISTENT_SCOPE',
        GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
        extra=dict(offline_oracle_uses_GT=True,source_GT_open_attempts=0,support_sha256=support_hash))
    raw_mot = np.array([r.split(',')[:6] for r in md['videos'][v]['lines']],float)
    fs = raw_mot[:,0].astype(int)
    ids = np.unique(raw_mot[:,1],return_inverse=True)[1]
    np.testing.assert_array_equal(raw_mot[:,1],obs[:,1])
    np.testing.assert_array_equal(fs,obs[:,0]+(target=='KITTI-V2'))
    boxes = np.vstack((raw_mot[:,2:6],np.zeros(4)))
    nf = max(max(q['frame_count'] for q in md['episodes']),int(fs.max()))+1
    pad = np.full((nf,np.bincount(fs).max()),len(fs),int)
    for frame,ix in gaze.by_frame(np.column_stack((fs,ids))).items():
        pad[frame,:len(ix)] = ix
    gold = envelope.gt_root(target)/'gt_template'/v
    stats = np.zeros((3,2,19))
    n_gt = 0
    for q,r in enumerate(md['episodes']):
        raw = np.array([row.split(',')[:8] for row in (gold/r['expression_id']/'gt.txt').read_text().splitlines()
                        if row.strip()],float).reshape(-1,8)
        x,c = envelope.episode(raw,fs,ids,boxes,pad,base[q],support[q])
        stats += x
        n_gt += c
    old = Path(z['tasks']['BASE']['folder'])/'official_completion.json'
    baseline = read(old)
    assert baseline['prediction_seal_sha256']==z['pins'][str(old.parent)]
    assert n_gt==int(baseline['metrics']['GT_Dets'])
    bound = envelope.bounds(stats)
    assert baseline['HOTA_unrounded']<=bound[0]+1e-8, (d,v,baseline['HOTA_unrounded'],bound)
    assert bound[0]<=bound[1]+1e-8 and bound[1]<=bound[2]+1e-8, (d,v,bound)
    path = folder/'bound.json'
    write(path,dict(
        task=dict(pair=d,video=v,method='ORACLE',folder=str(folder)),source=pin,
        base=z['tasks']['BASE'],base_official_sha=sha(old),stats=stats.tolist(),oracle_bound=bound,
        eligible=int(support.sum()),gt=n_gt,oracle_sha=sha(folder/'predictions_seal.json')))
    return str(path),sha(path)


def generate():
    source = method.OUT/'before_GT.json'
    report = method.PUBLIC/f'{method.NAME}.json'
    z = read(source)
    assert not z['GT_open_attempts'] and read(report)['source']==sha(source)
    envelope.contract()
    begin = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(build,z['units'].items()))
    assert len(units)==148
    write(OUT/'before_eval.json',dict(source=sha(source),report=sha(report),units=units,
                                     offline_oracle_uses_GT=True,wall=perf_counter()-begin))
    print('SEALED ORACLE',len(units),flush=True)


def thresholds(source):
    vals = {}
    for p,pin in read(source)['units'].items():
        f = Path(p)
        assert sha(f)==pin
        u=read(f)
        d = u['tasks']['BASE']['pair']
        v = vals.setdefault(d,np.zeros((2,4),int))
        for _,_,_,_,b,prob,n,permit in u['forecasts']:
            v[b//2] += [1,n>=6,n>=6 and prob>=.65,permit]
    return vals


def evaluate():
    source = method.OUT/'before_GT.json'
    f = OUT/'before_eval.json'
    z = read(f)
    assert z['source']==sha(source) and z['offline_oracle_uses_GT']
    assert z['report']==sha(method.PUBLIC/f'{method.NAME}.json')
    units = []
    for name,pin in z['units'].items():
        x=Path(name)
        assert sha(x)==pin
        u = read(x)
        assert sha(x.parent/'predictions_seal.json')==u['oracle_sha']
        units.append(u)
    begin = perf_counter()
    with ProcessPoolExecutor(14) as pool:
        dirs = list(pool.map(oracle_evaluate,[u['task'] for u in units]))
    receipts = {}
    for u,name in zip(units,dirs,strict=True):
        folder = Path(name)
        receipt = folder/'official_completion.json'
        r=read(receipt)
        assert r['offline_oracle_uses_GT'] and r['prediction_seal_sha256']==u['oracle_sha']
        assert r['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        assert r['HOTA_unrounded']<=u['oracle_bound'][1]+1e-8
        receipts[str(receipt)] = sha(receipt)
    receipt_path = OUT/'official_receipts.json'
    write(receipt_path,dict(source=sha(f),receipts=receipts))
    parent = read(method.PUBLIC/'face_latest_count_identity_20261203.json')
    rows = {}
    for d in gaze.PAIRS:
        subset=[u for u in units if u['task']['pair']==d]
        upper = envelope.bounds(np.sum([u['stats'] for u in subset],axis=0))
        base,_,error = method.cohort.result([u['base'] for u in subset])
        actual,_,error2 = method.cohort.result([u['task'] for u in subset])
        assert error==error2==0
        assert actual['HOTA']<=upper[1]+1e-8
        rows[d]=dict(support=sum(u['eligible'] for u in subset),base=base,oracle=actual,upper=upper,
                     single=parent['single_box_reference'][d]['single'])
    ids = thresholds(source)
    oracle_macro = mean(r['oracle']['HOTA'] for r in rows.values())
    upper = mean(r['upper'][1] for r in rows.values())
    strict = mean(r['upper'][2] for r in rows.values())
    base = mean(r['base']['HOTA'] for r in rows.values())
    historical = mean(r['single'] for r in rows.values())
    output = method.PUBLIC/NAME
    write(output.with_suffix('.json'),dict(
        source=sha(source),oracle=sha(f),official=sha(receipt_path),rows=rows,base=base,oracle_macro=oracle_macro,
        scope_upper=upper,full_upper=strict,historical=historical,seconds=perf_counter()-begin,
        gates={d:a.tolist() for d,a in ids.items()}))
    output.with_suffix('.md').write_text('\n\n'.join((
        '# 同一持续分歧区域的精度容量',
        '【ORACLE，仅诊断】全部 148 个单元。只改变已封存的持续分歧支持区。固定候选 IoU 0.5 真值构造一套名单，'
        '另直接计算允许该区任意改写的上界。固定区保留原结果；实际两种风险读出均未发生改动。',
        table(['方向','支撑行','BASE HOTA','GT诊断 HOTA','固定上界','支撑上界','全放开上界','支撑上界较满预算单框'],
              [[d,a['support'],a['base']['HOTA'],a['oracle']['HOTA'],*a['upper'],a['upper'][1]-a['single']]
               for d,a in rows.items()]),
        f'诊断名单宏 HOTA {oracle_macro:.6f}，较正式 {oracle_macro-base:+.6f}，'
        f'相对满额单框 {oracle_macro-historical:+.6f}。放开该区域的严格宏上界 {upper:.6f}，'
        f'相对满额单框 {upper-historical:+.6f}。全部候选开放上界 {strict:.6f}。'
        '上界有松弛；达到上界没有保证。',
        table(['方向','动作','独立均匀支持','样本通过','再通过软正确率','三门全过'],
              [[d,s,*x] for d,a in ids.items() for s,x in zip(method.SIGNS,a.tolist(),strict=True)]),
        f'{len(receipts)} 套诊断名单独立复算误差为 0。生成新教师与 GPU 调用为 0。'
        '官方 GT 只进入后封存的独立诊断流程。',
        f'[容量登记]({NAME}_PROTOCOL.md) · [正式风险读出]({method.NAME}.md)',
    ))+'\n',encoding='utf-8')
    print('oracle/base/historical/scope_upper/all_upper',oracle_macro,base,historical,upper,strict,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
