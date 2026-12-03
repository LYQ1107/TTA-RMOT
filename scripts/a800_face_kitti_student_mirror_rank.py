"""Evaluate within-side candidate orders after the mirror experiment is sealed."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_kitti_student_mirror as exp
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

OUT = exp.OUT
REPORT = exp.REPORT.with_name(exp.NAME + '_RANK')
PROTOCOL = REPORT.with_name(REPORT.name+'_PROTOCOL.md')
read,write,sha = exp.read,exp.write,exp.sha
VIEWS = ('RAW','MIRROR','IMAGE_ONLY','MIX_MIRROR','MIX_IMAGE_ONLY')


def auc(scores, y):
    positives = y.sum(1)
    ranks = rankdata(scores,axis=1)
    return ((ranks*y).sum(1)-positives*(positives+1)/2)/(positives*(y.shape[1]-positives))


def stats(source):
    f,h = source
    pin=Path(f)
    assert sha(pin)==h
    d,v=pin.parts[-3:-1]
    data=read(pin)
    plan=read(OUT/'plan.json')['units'][f'{d}/{v}']
    base_path=Path(plan['path'])
    source_pin=pin.with_name('margin.npz')
    assert sha(base_path)==plan['input_sha'] and sha(source_pin)==data['file_sha256']
    old=read(base_path)
    _,_,_,_,metadata,obs,roster,raw=exp.common.archive.bank(old['unit'])
    y=truth(metadata,exp.TARGET,v)
    with np.load(source_pin) as a:
        qs=a['chosen']
        np.testing.assert_array_equal(a['obs'],obs)
        mirror,wrong=a['MIRROR'],a['IMAGE_ONLY']
        width=int(a['width'])
    types,_=exp.typed_candidates(metadata['videos'][v])
    xy=np.asarray([r.split(',')[2:6] for r in metadata['videos'][v]['lines']],dtype=float)
    half=np.sign(xy[:,0]+xy[:,2]*.5-width*.5)
    kind, side=np.asarray([plan['text'][str(q)][:2] for q in qs]).T
    labels=y[qs]
    original=raw[qs]
    masks=roster[qs]
    protect=exp.lock_rows(obs,roster.shape,old['paid'])[qs]
    out=defaultdict(Counter)
    for _,cols in exp.gaze.by_frame(obs).items():
        for k in (1,2):
            for loc in (-1,1):
                ix=cols[(types[cols]==k)&(half[cols]==loc)]
                chosen=np.flatnonzero((kind==k)&(side==loc))
                if len(ix)<2 or not len(chosen):
                    continue
                index=np.ix_(chosen,ix)
                yy=labels[index]
                current=masks[index]
                lock=protect[index]
                active=current&~lock
                waiting=~current&~lock
                eligible=active.any(1)&waiting.any(1)
                good=(active&~yy).any(1)&(waiting&yy).any(1)
                harm=(active&yy).any(1)&(waiting&~yy).any(1)
                c=out[(k,loc)]
                c.update(lists=len(yy), candidates=yy.size, eligible=int(eligible.sum()),
                         good_only=int((good&~harm).sum()), harm_only=int((harm&~good).sum()),
                         both=int((good&harm).sum()), neither=int((eligible&~good&~harm).sum()))
                mix=yy.any(1)&(~yy).any(1)
                if not mix.any():
                    continue
                a,b,w = (exp.frame_ranks(x[index][mix]) for x in (original,mirror,wrong))
                for view, score in zip(VIEWS,(a,b,w,.5*(a+b),.5*(a+w)),strict=True):
                    c[view]+=float(auc(score,yy[mix]).sum())
                c['mixed']+=int(mix.sum())
    return d,v,dict(out)


def run():
    before = OUT/'source_before_GT.json'
    master = read(before)
    downstream = OUT/'before_GT.json'
    prediction = read(downstream)
    official = OUT/'official_receipts.json'
    evaluated=read(official)
    assert master['plan']==sha(OUT/'plan.json') and prediction['sources'][str(before)]==sha(before)
    assert not master['GT_open_attempts'] and not prediction['GT_open_attempts']
    assert evaluated['predictions']==sha(downstream) and evaluated['exact_recompute_error']==0
    assert all(sha(Path(f))==h for f,h in evaluated['files'].items())
    with ProcessPoolExecutor(8) as pool:
        observations=list(pool.map(stats,sorted(master['pins'].items())))
    all_groups=defaultdict(Counter)
    for d,v,groups in observations:
        for (k,side),items in groups.items():
            phrases=('vehicle' if k==1 else 'pedestrian','left' if side==-1 else 'right')
            for a in (v,'all',*phrases):
                all_groups[d,a].update(items)
    rank,coverage = [],[]
    for (d,k),c in sorted(all_groups.items()):
        if c['mixed']:
            rank.append([d,k,c['mixed'],*[c[v]/c['mixed'] for v in VIEWS]])
        coverage.append([d,k,*[c[v] for v in ('lists','candidates','eligible','good_only','harm_only','both','neither')]])
    write(REPORT.with_suffix('.json'),dict(ranks=rank,coverage=coverage,
          sealed_predictions_sha256=sha(downstream),official_receipt_sha256=sha(official),
          registered_sha256=sha(PROTOCOL),GT_only_diagnostic=True,model_calls=0))
    pages=[
        '# KITTI 镜像分数的同侧候选排序',
        '【GT，仅诊断】每个视频取同类同侧候选。AUROC 仅在同一帧句同时有真匹配和未匹配时计算。所有比较共享官方框、ID、匹配和帧句。',
        table(['方向','范围','有两类的名单',*VIEWS],rank),
        table(['方向','范围','可用名单','候选','可换名单','只能改对','只能改错','既能改对也能改错','无影响'],coverage),
        '可换的候选同时排除已付费位置。两个方向共享四个 DEV 视频。原预测封存及官评精确复算之后只读标签，未生成预测或追加任何模型前向。',
        f'[诊断登记]({PROTOCOL.name}) · [完整 HOTA 结果]({exp.REPORT.name}.md)'
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(pages)+'\n',encoding='utf-8')
    print([x for x in rank if x[1]=='all'],flush=True)


if __name__=='__main__':
    run()
