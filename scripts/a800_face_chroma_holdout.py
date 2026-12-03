"""Verify a pixel-only color cue on disjoint sealed F25 high-confidence addresses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.stats import rankdata
import yaml

from flex_uda.a100.runtime import relocate
from flex_uda.teacher.yestrack_backend import upstream_functions
from scripts import a800_face_chroma_necessity as parent
from scripts.a800_face_posterior_roster_transfer import UNIFORM, uniform_unit

NAME = 'face_chroma_holdout_20261203'
OUT = parent.OUT.with_name(NAME)
gaze, read, sha, write, pilot = parent.gaze, parent.read, parent.sha, parent.write, parent.pilot
ARMS = ('teacher','current','median','saturation')


@lru_cache(maxsize=1)
def upstream():
    setup = yaml.safe_load((pilot.ROOT/'configs/teacher/base_qwen2b.yaml').read_text())
    return upstream_functions(relocate(setup['yestrack_source']))


def color_measure(image, roi, required):
    x = np.asarray(image,dtype=np.uint8)
    hsv = cv2.cvtColor(x,cv2.COLOR_RGB2HSV)
    mask = roi&(hsv[:,:,1]>=51)
    hue = np.digitize(hsv[:,:,0],parent.CUTS)%len(parent.COLORS)
    denom = int(roi.sum())
    assert denom>0
    return [int((mask&(hue==parent.COLORS.index(required))).sum())/denom,int(mask.sum())/denom]


def veto(values):
    if len(values)!=3:
        return False
    return all(hue<.02 and sat>=.20 for hue,sat in values)


def contract():
    assert veto([[.01,.21],[.01,.19],[.01,.25]]) is False
    assert veto([[.02,.21],[.01,.29],[.01,.25]]) is False
    assert veto([[.01,.21],[.01,.29],[.01,.25]]) is True
    x = Image.new('RGB',(20,20),(150,10,10))
    np.testing.assert_array_equal(color_measure(x,np.ones((20,20),bool),'red'),[1.,1.])
    np.testing.assert_array_equal(color_measure(x,np.ones((20,20),bool),'orange'),[0.,1.])
    toy = [dict(video='a',color='red',part='body',gt=gt,**{a:value for a in ARMS})
           for gt,value in [(True,1.),(False,0.)]]
    assert grouped_auc(toy)==dict(pairs=1,groups=1,auc={a:1. for a in ARMS})
    print('PASS hue, saturation, strict cutoffs and within-group rank accounting',flush=True)


def per_unit(job):
    guard = gaze.generation_guard()
    source,h,exclude,mode = job
    seal = Path(source)/'sealed.json'
    assert sha(seal)==h
    state = read(seal)
    d,v = Path(source).parts[-2:]
    assert not state['GT_open_attempts']
    if mode=='uniform':
        book = Path(source)/'FACE'/'answers.json'
        expected = state['outputs']['FACE']['answers_sha']
        entries = []
        for r in uniform_unit(d,v,h):
            x = r['request']
            assert max(r['causal_frames'])<=x['frame_id']
            entries.append(dict(x,probability=r['answer']['yes_probability'],key=r['answer']['request_id']))
    else:
        book = Path(state['book'])
        expected = state['answers_sha']
        entries = read(book)
    assert sha(book)==expected
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)['videos'][v]
    obs = np.asarray(md['observations'])
    ages = parent.visible_age(obs)
    lookup = {tuple(x):i for i,x in enumerate(obs)}
    boxes = np.asarray([x.split(',')[2:6] for x in md['lines']],float)
    fps = parent.FPS[target]
    path = relocate(md['image_root'])
    extension = '.jpg' if target=='SportsMOT' else '.png'
    start = perf_counter()

    @lru_cache(maxsize=8)
    def frame(t):
        raw = path/f'{t:06d}{extension}'
        with Image.open(raw) as image:
            return image.convert('RGB'),sha(raw)

    result = []
    reasons = Counter()
    for x in entries:
        t,q,tr = x['frame_id'],x['query_id'],x['track_id']
        scope = parent.color_scope(x['query_text'])
        key = (target,v,t,q,tr)
        if x['probability']<.8 or not scope:
            continue
        reasons['high_scope'] += 1
        if ages[lookup[t,tr]]<(fps+1)//2:
            reasons['immature'] += 1
            continue
        if key in exclude:
            reasons['previous_address'] += 1
            continue
        reasons['eligible'] += 1
        color,part = scope
        values,digests = [],[]
        for f in (t-4,t-2,t):
            i = lookup[f,tr]
            assert ages[i]==ages[lookup[t,tr]]-(t-f) and f<=t
            im,h0 = frame(f)
            bbox = boxes[i]
            bounds = upstream()['xywh_to_xyxy_with_margin'](bbox,im.size,.2,None,8)
            cropped = upstream()['crop_with_margin'](im,bbox,.2,None,8).resize((320,320),Image.Resampling.BICUBIC)
            x1,y1,w,h = bbox
            roi = parent.region((bounds,(x1,y1,x1+w,y1+h)),cropped.size,part)
            values.append(color_measure(cropped,roi,color))
            digests.append(h0)
        med,sat = np.median(values,axis=0)
        result.append(dict(frame=t,track=tr,query=q,color=color,part=part,teacher=x['probability'],
                           current=values[-1][0],median=float(med),saturation=float(sat),measurements=values,
                           frames=[t-4,t-2,t],image_sha=digests,remove=veto(values),teacher_key=x['key']))
    assert not guard
    file = OUT/d/(v+'.json')
    write(file,dict(direction=d,video=v,rows=result,source=str(seal),source_sha=sha(seal),teacher_sha=sha(book),
                    GT_open_attempts=len(guard),wall=perf_counter()-start,counts=dict(reasons)))
    return str(file),sha(file)


def generate(mode):
    guard = gaze.generation_guard()
    contract()
    paths = [prior/'plan.json' for prior in (parent.prior.OUT,parent.OUT)]
    previous = [read(p) for p in paths]
    assert not any(z['GT_open_attempts'] for z in previous)
    exclude = set()
    for z in previous:
        for key,rows in z['units'].items():
            d,v = key.split('/')
            target = gaze.PAIRS[d][1]
            exclude.update((target,v,r['frame'],r['query_id'],r['track']) for r in rows)
    f25 = parent.full.independent.OUT/'before_GT.json'
    reference = (UNIFORM/'before_GT.json') if mode=='uniform' else f25
    original = read(reference)
    assert not original['GT_open_attempts']
    if mode=='uniform':
        for folder,h in read(f25)['units'].items():
            path = Path(folder)
            seal = path/'sealed.json'
            assert sha(seal)==h
            state = read(seal)
            book = Path(state['book'])
            assert sha(book)==state['answers_sha'] and not state['GT_open_attempts']
            d,v = path.parts[-2:]
            target = gaze.PAIRS[d][1]
            exclude.update((target,v,x['frame_id'],x['query_id'],x['track_id']) for x in read(book))
        jobs = [(key,h,exclude,mode) for key,h in original['units'].items()
                if Path(key).parent.parent.name=='FULL']
    else:
        jobs = [(key,h,exclude,mode) for key,h in original['units'].items()]
    assert len(jobs)==148
    begin = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(per_unit,jobs))
    assert not guard and len(units)==148
    write(OUT/'before_GT.json',dict(source=sha(reference),excluded=len(exclude),old_plans={str(p):sha(p) for p in paths},
                                   units=units,GT_open_attempts=0,wall=perf_counter()-begin,mode=mode))
    print('SEALED disjoint pixel cue on the original six-direction cohort',flush=True)


def audit(item):
    from scripts.a800_face_proxy_risk import truth

    path,h = item
    file = Path(path)
    assert sha(file)==h
    row = read(file)
    assert not row['GT_open_attempts'] and sha(Path(row['source']))==row['source_sha']
    direction,v = row['direction'],row['video']
    target = gaze.PAIRS[direction][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v) if row['rows'] else None
    lookup = {tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}
    queries = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    for r in row['rows']:
        r['gt'] = bool(y[queries[r['query']],lookup[r['frame'],r['track']]])
        r['recording'] = pilot.recording(v) if target=='SportsMOT' else v
        r['video'] = v
    return direction,row['rows'],row.get('counts',dict(eligible=len(row['rows'])))


def grouped_auc(rows):
    cells = defaultdict(list)
    for r in rows:
        cells[r['video'],r['color'],r['part']].append(r)
    sums = Counter()
    pairs = 0
    for a in cells.values():
        n = sum(r['gt'] for r in a)
        m = len(a)-n
        if n*m:
            y = np.asarray([r['gt'] for r in a])
            for arm in ARMS:
                sums[arm] += float(rankdata([r[arm] for r in a])[y].sum()-n*(n+1)/2)
            pairs += n*m
    return dict(pairs=pairs,groups=len(cells),auc={a:sums[a]/pairs if pairs else None for a in ARMS})


def bootstrap(rows, target):
    if not rows or target=='KITTI-V2':
        return None
    clusters = defaultdict(list)
    for i,r in enumerate(rows):
        clusters[r['recording']].append(i)
    index = [np.asarray(x) for _,x in sorted(clusters.items())]
    draws = np.random.RandomState(0).randint(len(index),size=(2000,len(index)))
    y = np.asarray([r['gt'] for r in rows])
    p = np.asarray([r['teacher'] for r in rows])
    hue = np.asarray([r['median'] for r in rows])
    effects = []
    for draw in draws:
        ids = np.concatenate([index[i] for i in draw])
        labels = y[ids]
        if labels.any() and not labels.all():
            effects.append(parent.auc(labels,hue[ids])-parent.auc(labels,p[ids]))
    return np.quantile(effects,[.025,.975]).tolist() if effects else None


def summarize(rows,target):
    y = np.asarray([r['gt'] for r in rows],bool)
    true = int(y.sum())
    false = int((~y).sum())
    veto_true = int(sum(r['remove'] and r['gt'] for r in rows))
    veto_false = int(sum(r['remove'] and not r['gt'] for r in rows))
    auc = {arm:parent.auc(y,[r[arm] for r in rows]) for arm in ARMS}
    grouped = grouped_auc(rows)
    gate = (true>=12 and false>=12 and veto_false/false>=.20 and veto_true/true<=.02
            and grouped['pairs'] and grouped['auc']['median']>grouped['auc']['saturation'])
    return dict(rows=len(rows),positive=true,negative=false,veto_true=veto_true,veto_false=veto_false,
                auc=auc,within=grouped,CI=bootstrap(rows,target),gate=bool(gate))


def report(mode):
    file = OUT/'before_GT.json'
    seal = read(file)
    assert not seal['GT_open_attempts'] and len(seal['units'])==148
    assert all(sha(Path(p))==h for p,h in seal['old_plans'].items())
    reference = (UNIFORM if mode=='uniform' else parent.full.independent.OUT)/'before_GT.json'
    assert seal['source']==sha(reference) and seal.get('mode','f25')==mode
    begin = perf_counter()
    with ProcessPoolExecutor(10) as pool:
        records = list(pool.map(audit,seal['units'].items()))
    summaries,coverage,kitti_videos = {},{},{}
    for direction,(_,t) in gaze.PAIRS.items():
        subset = [(p,c) for d,p,c in records if d==direction]
        rows = [r for p,_ in subset for r in p]
        coverage[direction] = dict(sum((Counter(c) for _,c in subset),Counter()))
        summaries[direction] = summarize(rows,t)
    for t in ('Dance','KITTI-V2','SportsMOT'):
        unique = {}
        for d,p,_ in sorted(records,key=lambda record:record[0]):
            if gaze.PAIRS[d][1]!=t:
                continue
            for r in p:
                key = (r['video'],r['frame'],r['query'],r['track'])
                unique.setdefault(key,r)
        pool = list(unique.values())
        summaries[t] = summarize(pool,t)
        if t=='KITTI-V2':
            videos = sorted({r['video'] for r in pool})
            kitti_videos = {v:summarize([r for r in pool if r['video']==v],t) for v in videos}
    promote = all(summaries[t]['gate'] for t in ('KITTI-V2','SportsMOT'))
    total = sum(len(b) for _,b,_ in records)
    unique_count = sum(summaries[t]['rows'] for t in ('Dance','KITTI-V2','SportsMOT'))

    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(results=summaries,new_GPU=0,new_VLM=0,advance=promote,n=total,unique_physical=unique_count,cohort=mode,coverage=coverage,kitti_videos=kitti_videos,
                                       GT_open_attempts=0,seal=sha(file),sealing_wall=seal['wall'],
                                       evaluation_wall=perf_counter()-begin))
    detail = [[k,*[s[a] for a in ('rows','positive','negative','veto_true','veto_false')],
               *[s['auc'][a] for a in ARMS],s['CI']] for k,s in summaries.items()]
    within = [[k,s['within']['groups'],s['within']['pairs'],*[s['within']['auc'][a] for a in ARMS]]
              for k,s in summaries.items()]
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 颜色占比在不重叠地址的验证',
        '教师答复来源为已封存 FULL 均匀档案。' if mode=='uniform' else '教师答复来源为原正式低预算 F25。',
        f'全 148 单元，排除两批既有探针中的 {seal["excluded"]} 个物理地址，'
        f'得到 {total} 个方向地址，三个目标合并后有 {unique_count} 个物理地址。'
        '读取当前及过去 2、4 帧的色相分布，'
        f'新增 GPU 和教师调用均为零。进入整集试验：{promote}。',
        pilot.table(['方向','可解析高置信地址','未满半秒','前次地址','本次地址'],
                    [[d,*[counts.get(k,0) for k in ('high_scope','immature','previous_address','eligible')]]
                     for d,counts in coverage.items()]),
        pilot.table(['方向／目标','地址','真肯定','误肯定','删真','删假','教师AUROC','当前色相AUROC',
                     '中位色相AUROC','中位饱和度AUROC','中位色相减教师95%区间'],detail),
        pilot.table(['方向／目标','分层','可比真假对','教师AUROC','当前色相AUROC','中位色相AUROC','中位饱和度AUROC'],within),
        pilot.table(['KITTI 视频','地址','真','假','删真','删假','教师AUROC','中位色相AUROC'],
                    [[v,*[s[k] for k in ('rows','positive','negative','veto_true','veto_false')],
                      s['auc']['teacher'],s['auc']['median']] for v,s in kitti_videos.items()]) if kitti_videos else
        '本面板没有 KITTI 合格地址。',
        f'逐址记录真实三帧图像和 SHA256。生成 GT 打开次数 0，先封存再匹配。'
        f'封存墙钟 {seal["wall"]:.3f} 秒，诊断墙钟 {perf_counter()-begin:.3f} 秒。',
        '组内比较要求同一录像剪辑、颜色与部位，按真假对数加权。'
        '域级面板按相同剪辑、帧、ID 和句子去重，同一地址保留字典序首个方向。'
        '以录像为抽样簇。引用既有正式整集成绩，保留 DEV 候选诊断口径。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(dict(total=total,promote=promote,targets={t:summaries[t] for t in ('Dance','KITTI-V2','SportsMOT')}),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','generate','report'))
    cli.add_argument('--source',choices=('f25','uniform'),default='f25')
    args = cli.parse_args()
    if args.source=='uniform':
        NAME += '_UNIFORM'
        OUT = OUT.with_name(NAME)
    if args.phase=='contract':
        contract()
    else:
        globals()[args.phase](args.source)
