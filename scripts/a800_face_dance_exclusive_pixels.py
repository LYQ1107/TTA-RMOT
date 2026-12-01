"""Isolate color measurements from candidate overlap using the sealed Dance roster."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit, logit

from flex_uda.active.chromatic_evidence import BIN, GRIDS, LIGHT, MeasuredQueries, observe
from flex_uda.active.identity_edge import student_probability
from scripts.a800_face_chromatic import OUT as COLOR
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import (
    OUT as ROSTER, PAIRS, atomic_json, cohort, file_sha, generation_guard, input_data, live_masks,
    official_part, read, seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_dance_exclusive_pixels_20261202'
OUT = COLOR.parent / NAME
ARMS = ('BASE','RAW','EXCLUSIVE')
DIRECTIONS = ('C1','C6')


def exclusive_hist(rgb, boxes):
    n = len(boxes)
    out = np.zeros((n,4,11), np.float32)
    for ch,(u,v) in enumerate(GRIDS):
        x = np.floor(boxes[:,0,None]+boxes[:,2,None]*u).astype(int)
        y = np.floor(boxes[:,1,None]+boxes[:,3,None]*v).astype(int)
        keep = (x>=0)&(x<rgb.shape[1])&(y>=0)&(y<rgb.shape[0])
        for j,(a,b,w,h) in enumerate(boxes):
            other = (x>=a)&(x<a+w)&(y>=b)&(y<b+h)
            other[j] = False
            keep &= ~other
        rows,pix = np.nonzero(keep)
        c = rgb[y[rows,pix],x[rows,pix]].astype(int)//8
        code = c[:,0]*1024+c[:,1]*32+c[:,2]
        out[:,ch,:9] = np.bincount(rows*9+BIN[code],minlength=n*9).reshape(-1,9)
        out[:,ch,9] = np.bincount(rows,weights=LIGHT[code],minlength=n)
        out[:,ch,10] = np.bincount(rows,minlength=n)
    return out


def contract():
    rgb = np.random.RandomState(0).randint(0,256,(80,80,3),dtype=np.uint8)
    boxes = np.array([[5,5,30,30],[45,45,20,20]],float)
    np.testing.assert_array_equal(exclusive_hist(rgb,boxes),observe(rgb,boxes))
    boxes[1] = boxes[0]
    assert not exclusive_hist(rgb,boxes)[:,:3,10].any()
    assert observe(rgb,boxes)[:,:3,10].min()==81


def estimate(case):
    guard = generation_guard()
    v = case['evaluated_video']
    md = subset_metadata('Dance',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    boxes = np.array([r.split(',')[2:6] for r in bank['lines']],float)
    src = COLOR/'measurements'/'Dance'/v
    z = read(src/'sealed.json')
    file = src/'measurements.npz'
    assert not z['GT_open_attempts'] and file_sha(file)==z['sha']
    with np.load(file) as a:
        np.testing.assert_array_equal(obs,a['obs'])
        raw,times,index = a['hist'],a['times'],a['index']
    assert np.all(times[index]<=obs[:,0])
    ex = np.zeros_like(raw)
    measured = np.zeros(len(ex),bool)
    started = perf_counter()
    for t,h in z['images'].items():
        f = int(t)
        curr = np.flatnonzero(obs[:,0]==f)
        idx = index[curr]
        assert (times[idx]==f).all() and not measured[idx].any()
        path = Path(bank['image_root'])/f'{f:06d}.png'
        assert file_sha(path)==h
        with Image.open(path) as img:
            rgb = np.asarray(img.convert('RGB'))
        np.testing.assert_array_equal(observe(rgb,boxes[curr]),raw[idx])
        ex[idx] = exclusive_hist(rgb,boxes[curr])
        measured[idx] = True
    assert np.all(measured)
    assert (ex[:,:3,10]<=raw[:,:3,10]).all() and not guard
    affected = np.any(ex[:,:2,10] <= .9*raw[:,:2,10],axis=1) & (raw[:,:2,10].min(1)>0)
    dst = OUT/'measurements'/v
    dst.mkdir(parents=True,exist_ok=True)
    saved = dst/'measure.npz'
    np.savez_compressed(saved, raw=raw, ex=ex,index=index,times=times,affected=affected[index],obs=obs)
    receipt = dst/'sealed.json'
    atomic_json(receipt,dict(gt=0,src=file_sha(src/'sealed.json'),results=file_sha(saved),
                             affected=int(affected[index].sum()),cols=len(obs),seconds=perf_counter()-started))
    return str(receipt),file_sha(receipt)


def reorder(obs,base,protected,native,raw,ex,affected,parser):
    scores,valids = zip(*(parser.values(c) for c in (raw,ex)),strict=True)
    ok = valids[0] & valids[1]
    for q,dims in enumerate(parser.dims):
        if dims:
            ok[q] &= np.all(ex[:,[x[0] for x in dims],10]>=20,axis=1)
    anchor = logit(student_probability(base,expit(native)).clip(1e-6,1-1e-6))
    probs = [a.clip(1e-6,1-1e-6) for a in scores]
    rank = [anchor+logit(p) for p in probs]
    out = {m:base.copy() for m in ARMS[1:]}
    blocks=defaultdict(list)
    for j,(f,_) in enumerate(obs):
        blocks[f].append(j)
    history=Counter()
    for cols in blocks.values():
        j = np.asarray(cols,dtype=int)
        if not np.any(affected[j]):
            continue
        take=ok[:,j] & ~protected[:,j]
        n=np.sum(base[:,j] & take,axis=1)
        selected=np.flatnonzero((0<n)&(n<take.sum(1)))
        history.update(lists=len(selected))
        for q in selected:
            k=j[take[q]]
            for arm,s in zip(ARMS[1:],rank,strict=True):
                order=np.lexsort((obs[k,1],-s[q,k]))
                out[arm][q,k]=False
                out[arm][q,k[order[:n[q]]]]=True
        assert all(np.array_equal(a[:,j].sum(1),base[:,j].sum(1)) for a in out.values())
    assert all(np.array_equal(a[protected],base[protected]) for a in out.values())
    return out,history


def decode(case):
    guard=generation_guard()
    d,v=case['pair'],case['evaluated_video']
    md,obs,rawbase,paid,cols = input_data(case)
    old=ROSTER/'live'/d/v
    pin=read(old/'sealed.json')
    assert pin['gt']==0 and file_sha(old/'sealed.json')==read(ROSTER/'before_GT.json')['units'][str(old)]
    before=mask_from_seal(old/'LAST',md)
    calculated,protect=live_masks(rawbase,obs,paid,cols)
    np.testing.assert_array_equal(before,calculated['LAST'])
    p=Path(case['temporal_queries'])
    assert file_sha(p)==case['temporal_queries_sha256']
    q=read(p)['queries']
    assert [a['query_id'] for a in q]==[a['expression_id'] for a in md['episodes']]
    parser=MeasuredQueries([a['query_text'] for a in q])
    margin=margin_bank('Dance',PAIRS[d][0])
    native=np.stack([margin[e['start']:e['stop']] for e in md['episodes']])
    value=OUT/'measurements'/v
    s=read(value/'sealed.json')
    assert s['gt']==0 and file_sha(value/'sealed.json')==read(OUT/'measurements.json')['units'][str(value/'sealed.json')]
    assert file_sha(value/'measure.npz')==s['results']
    with np.load(value/'measure.npz') as a:
        np.testing.assert_array_equal(a['obs'],obs)
        index=a['index']
        raw,ex,affected=a['raw'][index],a['ex'][index],a['affected']
        assert (a['times'][index]<=obs[:,0]).all()
    started=perf_counter()
    masks,stats=reorder(obs,before,protect,native,raw,ex,affected,parser)
    seconds=perf_counter()-started
    cut=obs[:,0]<=int((obs[:,0].min()+obs[:,0].max())//2)
    shortened,_=reorder(obs[cut],before[:,cut],protect[:,cut],native[:,cut],raw[cut],ex[cut],affected[cut],parser)
    dst=OUT/'outputs'/d/v
    tasks=[]
    for arm,pred in masks.items():
        np.testing.assert_array_equal(pred[:,cut],shortened[arm])
        folder=dst/arm
        seal_mask(folder,md,pred.ravel(),target='Dance',model=PAIRS[d][0],method=arm,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=arm,folder=str(folder)))
    base=next(dict(t,method='BASE') for t in pin['tasks'] if t['method']=='LAST')
    assert not guard
    atomic_json(dst/'sealed.json',dict(gt=0,base=base,tasks=tasks,proof=file_sha(value/'sealed.json'),
                                      stats=stats,secs=seconds,old=file_sha(old/'sealed.json')))
    return str(dst),file_sha(dst/'sealed.json'),tasks


def generate():
    contract()
    cases=[x for x in cohort('full') if x['pair'] in DIRECTIONS]
    assert len(cases)==50
    with ProcessPoolExecutor(8) as pool:
        z=dict(pool.map(estimate,[x for x in cases if x['pair']=='C1']))
    atomic_json(OUT/'measurements.json',dict(units=z,gt=0))
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(decode,cases))
    atomic_json(OUT/'before_GT.json', dict(gt=0, units={p:h for p,h,_ in units},
                                         tasks=[a for _,_,ts in units for a in ts]))
    print('sealed Dance',len(units),flush=True)


def report():
    from scripts.a800_face_proxy_risk import truth

    f=OUT/'before_GT.json'
    manifest=read(f)
    assert manifest['gt']==0 and read(OUT/'official.json')['seal']==file_sha(f)
    details, impact, diff, total=[],[],[],{}
    organized=defaultdict(dict)
    by=defaultdict(Counter)
    for name,h in manifest['units'].items():
        p=Path(name)
        assert file_sha(p/'sealed.json')==h
        rec=read(p/'sealed.json')
        d,v=p.parts[-2:]
        tasks={t['method']:t for t in [rec['base'],*rec['tasks']]}
        organized[d][v]=tasks
        md=subset_metadata('Dance',v)
        y=truth(md,'Dance',v)
        old=mask_from_seal(Path(tasks['BASE']['folder']),md)
        bc=OUT/'measurements'/v
        with np.load(bc/'measure.npz') as pack:
            assert file_sha(bc/'sealed.json')==rec['proof']
            touch=pack['affected']
        for m in ARMS[1:]:
            p=mask_from_seal(Path(tasks[m]['folder']),md)
            for name,j in [('有覆盖',touch),('无覆盖',~touch)]:
                new=p[:,j] & ~old[:,j]
                lost=old[:,j] & ~p[:,j]
                by[d,m,name].update(add_true=int((new & y[:,j]).sum()),add_other=int((new & ~y[:,j]).sum()),
                                     loss_true=int((lost & y[:,j]).sum()),loss_other=int((lost & ~y[:,j]).sum()))
    wins=[]
    for d,units in sorted(organized.items()):
        assert len(units)==25
        scores={}
        hist={}
        for m in ARMS:
            statistics=metrics([x[m] for x in units.values()])
            scores[m]=statistics
            details.append([d,m,*[statistics[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        summ={v:{m:official([t]) for m,t in items.items()} for v,items in units.items()}
        for a,b in [('RAW','BASE'),('EXCLUSIVE','RAW'),('EXCLUSIVE','BASE')]:
            z=intervals(summ,a,b,False)
            hist[a+'-'+b]=z
            diff.append([d,a,b,z['delta'],ci(z['ci95'])])
        wins.append(hist['EXCLUSIVE-BASE']['ci95'][0]>0 and hist['EXCLUSIVE-RAW']['delta']>0)
        total[d]=dict(scores=scores,effects=hist)
    for k,v in sorted(by.items()):
        impact.append([*k,*[v[n] for n in ('add_true','add_other','loss_true','loss_other')]])
    measures=read(OUT/'measurements.json')['units']
    totals=Counter()
    for path,h in measures.items():
        assert file_sha(Path(path))==h
        z=read(Path(path))
        totals.update(rows=z['cols'],affected=z['affected'],CPU_seconds=z['seconds'])
    passed=all(wins)
    atomic_json(PUBLIC/(NAME+'.json'),dict(passed=passed,results=total,changes=impact,measurements=totals,seal=file_sha(f)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# Dance 邻人像素干扰固定人数实测',
        '两个跨域方向各 25 个 DEV 视频。以既有实付 LAST 名单为底；新旧直方图使用完全相同的图像与采样时间。'
        f'新测量的 {totals["rows"]:,} 个 MOT 观测中 {totals["affected"]:,} 个出现预登记的邻人区域覆盖。',
        f'原定作为候选读出的门槛{"通过" if passed else "未通过"}。',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],details),
        table(['方向','方法','对照','HOTA差','95%视频聚类区间'],diff),
        table(['方向','读出','是否覆盖','新加入真匹配','新加入无匹配','丢失真匹配','删除无匹配'],impact),
        f'新增采样 CPU 工作者累计 {totals["CPU_seconds"]:.2f} 秒。生成 GT 打开为 0，教师与 GPU 调用为 0。'
        '帧及表达原人数与付费身份预测均逐项保持。行集合差基于固定候选一对一 GT 匹配。全部名单前缀重放一致。',
        '[预登记](face_dance_exclusive_pixel_protocol_20261202.md)',
    ))+'\n')
    print(diff,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','report'))
    phase=parser.parse_args().phase
    if phase=='evaluate':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[phase]()
