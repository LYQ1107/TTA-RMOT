"""Measure box-exclusive color and select past views using geometry alone."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from flex_uda.a100.runtime import relocate
from scripts import a800_face_chroma_holdout as prior

NAME = 'face_colour_ownership_20261203'
SOURCE = prior.OUT.with_name(prior.NAME+'_UNIFORM')
OUT = prior.OUT.with_name(NAME)
gaze, read, sha, write, pilot = prior.gaze, prior.read, prior.sha, prior.write, prior.pilot
MODES = ('RAW','FIXED','ADAPT','TIME','SHAM')


def ownership(bounds, size, roi, peers):
    left,top,right,bottom = bounds
    w,h = size
    xs = left+(np.arange(w)+.5)*(right-left)/w
    ys = top+(np.arange(h)+.5)*(bottom-top)/h
    ambiguous = np.zeros(roi.shape,bool)
    for x,y,bw,bh in peers:
        u = (xs>=x)&(xs<x+bw)
        v = (ys>=y)&(ys<y+bh)
        ambiguous |= v[:,None]&u[None,:]
    exclusive = roi&~ambiguous
    mirror = exclusive.copy()
    idx = np.flatnonzero(roi.any(axis=0))
    if len(idx):
        mirror[:,idx] = exclusive[:,idx[::-1]]
    assert int(exclusive.sum())==int(mirror.sum()) and not np.any(mirror&~roi)
    return exclusive,mirror


def choose(ages, scores):
    return sorted((t for t in ages if scores[t]>=.5),key=lambda t:(-scores[t],-t))[:3]


def contract():
    roi = np.zeros((10,10),bool)
    roi[1:9,2:8] = True
    visible,sham = ownership((0,0,10,10),(10,10),roi,[(0,0,4,10),(9,0,1,10)])
    assert visible.sum()==sham.sum()==32
    assert not visible[4,3] and sham[4,3] and visible[4,6] and not sham[4,6]
    assert choose([1,2,3,4,5],{1:.1,2:.6,3:1.,4:1.,5:.8})==[4,3,5]
    assert choose([1,2,3],{1:.3,2:0.,3:.9})==[3]
    print('PASS in-frame box exclusion, reflected equal area, selection and insufficient coverage',flush=True)


def manifest():
    source = SOURCE/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts'] and seal['mode']=='uniform' and len(seal['units'])==148
    physical = defaultdict(dict)
    pins = defaultdict(dict)
    for f,h in seal['units'].items():
        path = Path(f)
        assert sha(path)==h
        z = read(path)
        assert not z['GT_open_attempts']
        d,v = z['direction'],z['video']
        domain = gaze.PAIRS[d][1]
        pins[domain,v][f] = h
        for row in z['rows']:
            k = (row['frame'],row['query'],row['track'])
            if k in physical[domain,v]:
                item = physical[domain,v][k]
                assert item['archived']==row
                item['directions'].append(d)
            else:
                physical[domain,v][k] = dict(archived=row,directions=[d])
    assert len(pins)==74 and sum(map(len,physical.values()))==292
    return source,[(t,v,physical[t,v],p) for (t,v),p in sorted(pins.items())]


def generate_unit(job):
    guard = gaze.generation_guard()
    target,v,points,pins = job
    md = gaze.subset_metadata(target,v)['videos'][v]
    obs = np.asarray(md['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in md['lines']],float)
    look = {tuple(o):i for i,o in enumerate(obs)}
    by_frame = gaze.by_frame(obs)
    lifetime = prior.parent.visible_age(obs)
    fps = prior.parent.FPS[target]
    suffix = '.jpg' if target=='SportsMOT' else '.png'
    root = relocate(md['image_root'])
    begin = perf_counter()
    reads = Counter()

    def filename(f):
        return root/f'{f:06d}{suffix}'

    @lru_cache(maxsize=None)
    def frame_size(f):
        with Image.open(filename(f)) as image:
            shape = image.size
        reads['headers'] += 1
        return shape

    @lru_cache(maxsize=8)
    def get_image(f):
        p = filename(f)
        with Image.open(p) as image:
            rgb = image.convert('RGB')
        reads['RGB'] += 1
        return rgb,sha(p)

    @lru_cache(maxsize=8)
    def masks(f,tr,part):
        i = look[f,tr]
        box = boxes[i]
        x,y,w,h = box
        bounds = prior.upstream()['xywh_to_xyxy_with_margin'](box,frame_size(f),.2,None,8)
        size = (320,320)
        roi = prior.parent.region((bounds,(x,y,x+w,y+h)),size,part)
        frame_peers = by_frame[f]
        a,b = ownership(bounds,size,roi,boxes[frame_peers[frame_peers!=i]])
        return roi,a,b,float(a.sum()/roi.sum()) if roi.any() else 0.

    def measure(f,tr,part,color,arm):
        current,digest = get_image(f)
        roi,exclusive,sham,_ = masks(f,tr,part)
        take = {'RAW':roi,'FIXED':exclusive,'SHAM':sham}[arm]
        x = prior.upstream()['crop_with_margin'](current,boxes[look[f,tr]],.2,None,8)
        return prior.color_measure(x.resize((320,320),Image.Resampling.BICUBIC),take,color),digest

    output = []
    roll_times = tuple(range(0,int(.64*fps)+1,2))
    for _,item in sorted(points.items()):
        row = item['archived']
        t,tr,part,color = (row[k] for k in ('frame','track','part','color'))
        age = int(lifetime[look[t,tr]])
        dates = [t-lag for lag in roll_times if lag<=age]
        assert set(row['frames'])<=set(dates)
        assert all(lifetime[look[f,tr]]==age-(t-f) and f<=t for f in dates)
        state = {f:masks(f,tr,part)[-1] for f in dates}
        history = sorted(choose(dates,state))
        fixed = row['frames']
        supported = dict(RAW=True,FIXED=all(state[f]>=.5 for f in fixed),
                         ADAPT=len(history)==3,TIME=len(history)==3,SHAM=len(history)==3)
        calculated = {}
        raw = [measure(f,tr,part,color,'RAW') for f in fixed]
        np.testing.assert_array_equal([p for p,_ in raw],row['measurements'])
        assert [h for _,h in raw]==row['image_sha']
        calculated['RAW'] = dict(frames=fixed,measurements=row['measurements'],hue=row['median'],veto=row['remove'])
        for arm,fsel,mode in [('FIXED',fixed,'FIXED'),('ADAPT',history,'FIXED'),
                              ('TIME',history,'RAW'),('SHAM',history,'SHAM')]:
            if not supported[arm]:
                calculated[arm]=dict(calculated['RAW'],veto=False,abstained=True)
                continue
            result = [measure(f,tr,part,color,mode) for f in fsel]
            values = [p for p,_ in result]
            calculated[arm] = dict(frames=fsel,measurements=values,hue=float(np.median([p[0] for p in values])),
                                   veto=prior.veto(values),abstained=False,image_sha=[h for _,h in result])
        output.append(dict(archived=row,directions=item['directions'],modes=calculated,
                           visible={int(f):ratio for f,ratio in state.items()},covered=any(state[f]<1 for f in fixed)))
    assert not guard
    path = OUT/target/(v+'.json')
    write(path,dict(target=target,video=v,rows=output,pins=pins,reads=dict(reads),
                    GT_open_attempts=len(guard),wall=perf_counter()-begin))
    return str(path),sha(path)


def generate():
    guard = gaze.generation_guard()
    contract()
    source,jobs = manifest()
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(generate_unit,jobs))
    assert not guard and len(units)==len(jobs)==74
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),GT_open_attempts=0,
                                   wall=perf_counter()-start,addresses=sum(len(r) for _,_,r,_ in jobs)))
    print('SEALED exact RAW replication and neighbor-controlled history',flush=True)


def label(item):
    from scripts.a800_face_proxy_risk import truth

    p,h = item
    path = Path(p)
    assert sha(path)==h
    data = read(path)
    assert not data['GT_open_attempts'] and all(sha(Path(f))==sha1 for f,sha1 in data['pins'].items())
    target,v = data['target'],data['video']
    md = gaze.subset_metadata(target,v)
    qs = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    addresses = {tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
    y = truth(md,target,v) if data['rows'] else None
    for r in data['rows']:
        a = r['archived']
        r.update(gt=bool(y[qs[a['query']],addresses[a['frame'],a['track']]]),video=v,
                 recording=pilot.recording(v) if target=='SportsMOT' else v,
                 color=a['color'],part=a['part'],teacher=a['teacher'])
        for arm,x in r['modes'].items():
            r[arm] = x['hue']
    return target,v,data['rows'],data['reads']


def stats(rows, target):
    y = np.asarray([r['gt'] for r in rows],bool)
    true = int(y.sum())
    false = int((~y).sum())
    summaries = {}
    for mode in MODES:
        removed = np.asarray([r['modes'][mode]['veto'] for r in rows],bool)
        hud = [{**r,'current':r['RAW'],'median':r[mode],'saturation':r['archived']['saturation']} for r in rows]
        within = prior.grouped_auc(hud)
        summaries[mode] = dict(veto_true=int((removed&y).sum()),veto_false=int((removed&~y).sum()),
                               auc=prior.parent.auc(y,[r[mode] for r in rows]),within=within['auc']['median'],
                               pairs=within['pairs'],coverage=sum(not r['modes'][mode].get('abstained') for r in rows),
                               ci_vs_raw=prior.bootstrap([{**r,'teacher':r['RAW'],'median':r[mode]} for r in rows],target))
    return dict(n=len(rows),true=true,false=false,arms=summaries,
                archived=prior.parent.auc(y,[r['teacher'] for r in rows]))


def evaluate():
    path = OUT/'before_GT.json'
    seal = read(path)
    assert not seal['GT_open_attempts'] and seal['source']==sha(SOURCE/'before_GT.json') and seal['addresses']==292
    with ProcessPoolExecutor(10) as pool:
        labeled = list(pool.map(label,seal['units'].items()))
    result,by_clip,by_scope,detail,coverage = {},{},[],[],{}
    for target in ('Dance','KITTI-V2','SportsMOT'):
        rows = [r for domain,_,values,_ in labeled if target==domain for r in values]
        summary = stats(rows,target)
        result[target] = summary
        by_clip[target] = {v:stats(values,'KITTI-V2') for domain,v,values,_ in labeled if target==domain and values}
        for arm,q in summary['arms'].items():
            detail.append([target,arm,summary['n'],summary['true'],summary['false'],q['coverage'],q['veto_true'],q['veto_false'],
                           q['auc'],q['within'],q['ci_vs_raw']])
        cells=defaultdict(list)
        for r in rows:
            cells[r['color'],r['part']].append(r)
        for (color,part),sub in sorted(cells.items()):
            p = stats(sub,'KITTI-V2')
            by_scope.append([target,color,part,p['n'],p['true'],p['false'],
                             sum(x['covered'] and not x['gt'] for x in sub),
                             p['arms']['RAW']['veto_false'],p['arms']['ADAPT']['veto_false']])
        cnt=Counter()
        for d,_,_,reads in labeled:
            if d==target:
                cnt.update(reads)
        coverage[target] = dict(cnt,shared=sum(r['covered'] for r in rows),
             shared_positive=sum(r['covered'] and r['gt'] for r in rows),
             shared_negative=sum(r['covered'] and not r['gt'] for r in rows),
             changed_dates=sum(r['modes']['ADAPT']['frames']!=r['modes']['RAW']['frames'] for r in rows))
    for target in ('KITTI-V2','SportsMOT'):
        q = result[target]
        a,b,c = (q['arms'][arm] for arm in ('ADAPT','RAW','SHAM'))
        delta = a['within']-b['within'] if a['within'] is not None and b['within'] is not None else -1.
        threshold = delta>=-.02 if target=='KITTI-V2' else delta>0 and a['within']>c['within']
        q['passed']=bool(q['true']>=12 and q['false']>=12 and a['veto_false']/q['false']>=.20
                         and a['veto_true']/q['true']<=.02 and threshold)
    advanced = all(result[t]['passed'] for t in ('KITTI-V2','SportsMOT'))
    assert sum(v['n'] for v in result.values())==292
    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(result=result,by_clip=by_clip,by_scope=by_scope,coverage=coverage,
                                       GT_open_attempts=0,wall=seal['wall'],advanced=advanced,source=sha(path)))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 独占衣着区域和历史视图选择',
        f'同一批 292 个高置信物理地址，复现原三帧路径。封存前生成 GT 打开 0，新增教师和 GPU 均为零。'
        f'CPU 封存墙钟 {seal["wall"]:.3f} 秒。进入闭环试验：{advanced}。',
        pilot.table(['目标','读出','地址','真','假','合法','删真','删假','AUROC','同录像色相部位AUROC','较RAW 95% CI'],detail),
        pilot.table(['目标','框重叠地址','重叠真','重叠假','历史取帧改变','RGB解码','图像尺寸读取'],
                    [[t,*[q.get(k,0) for k in ('shared','shared_positive','shared_negative','changed_dates','RGB','headers')]]
                     for t,q in coverage.items()]),
        pilot.table(['目标','色相','部位','地址','真','假','重叠假','RAW删假','选帧独占删假'],by_scope),
        '相同参考帧的 FIXED 改动隔离框重叠。TIME 和 SHAM 分别控制选帧和像素数量。'
        '同一物理样本仅统计一次，GT 由独立程序在封存后计算。正式 HOTA 引用原整集评测。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(dict(result=result,coverage=coverage,advanced=advanced),flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[ap.parse_args().phase]()
