"""Intervene on query-relevant chroma with balanced within-part sham edits."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import re

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit
from scipy.stats import rankdata

from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP, parse_v4_query_semantics
from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_verdict_code as prior
from scripts.a800_face_latest_count_identity import visible_age
from scripts.a800_face_entry_budget import full, FPS

NAME = 'face_chroma_necessity_20261203'
OUT = prior.OUT.with_name(NAME)
gaze, read, sha, write, pilot = prior.gaze, prior.read, prior.sha, prior.write, prior.pilot
ARMS = ('FULL','NAMED','SHAM')
COLORS = ('red','orange','yellow','green','blue','purple','pink')
CUTS = (10,25,38,88,137,160,172)
WORD = re.compile(r'\b('+'|'.join(COLORS)+r')\b',re.I)
SECTION = {'body':(.20,.80), 'upper':(.18,.52), 'lower':(.51,.85)}


def color_scope(text):
    color = {x.lower() for x in WORD.findall(text)}
    if len(color)!=1 or re.search(r'\b(?:not|without|neither|or|except)\b',text,re.I):
        return None
    color, = color
    features, = parse_v4_query_semantics([text])
    if features['ent']>0 and features['all_cols']:
        return color,'body'
    index = _V4_COLOR_MAP[color]
    upper,lower = index in features['top_cols'],index in features['bot_cols']
    if upper and lower and re.search(r'\ball in\b',text,re.I):
        return color,'body'
    if upper!=lower:
        return color,'upper' if upper else 'lower'
    return None


def region(basis, size, section):
    (left,top,right,bottom),(x1,y1,x2,y2) = basis
    w,h = size
    vw,vh = right-left,bottom-top
    u = (np.arange(w)+.5)/w*vw+left
    v = (np.arange(h)+.5)/h*vh+top
    ylo,yhi = SECTION[section]
    xx = (u>=x1+.20*(x2-x1))&(u<x1+.80*(x2-x1))
    yy = (v>=y1+ylo*(y2-y1))&(v<y1+yhi*(y2-y1))
    return yy[:,None]&xx[None,:]


def balanced_edits(image, roi, color):
    assert image.dtype==np.uint8 and image.shape[:2]==roi.shape
    hsv = cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    y = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
    saturation = hsv[:,:,1]
    partition = np.digitize(hsv[:,:,0],CUTS)%len(COLORS)
    chromatic = roi&(saturation>=51)
    desired = chromatic&(partition==COLORS.index(color))
    other = chromatic&~desired
    area = int(roi.sum())
    named_count = int(desired.sum())
    matching_count = 0
    pairs = []
    if area:
        rows,columns = np.nonzero(roi)
        d2 = (np.arange(roi.shape[0])[:,None]-rows.mean())**2+(np.arange(roi.shape[1])[None,:]-columns.mean())**2
        bins = (y//32)*8+saturation//32
        for code in np.intersect1d(bins[desired],bins[other]):
            a = np.flatnonzero(desired&(bins==code))
            b = np.flatnonzero(other&(bins==code))
            n = min(len(a),len(b))
            ia = a[np.argsort(d2.flat[a],kind='stable')[:n]]
            ib = b[np.argsort(d2.flat[b],kind='stable')[:n]]
            pairs.extend(zip(ia,ib,strict=True))
        matching_count = len(pairs)
    count = min(matching_count,area//5)
    stats = dict(region=area,named=named_count,paired=matching_count,pixels=count)
    if count==0 or count*50<area:
        return None,stats
    pair = np.asarray(pairs,int)
    order = np.argsort(d2.flat[pair[:,0]]+d2.flat[pair[:,1]],kind='stable')
    take = pair[order[:count]]
    assert np.array_equal(bins.flat[take[:,0]],bins.flat[take[:,1]])
    assert (roi.flat[take]).all() and not np.intersect1d(take[:,0],take[:,1]).size
    adjusted = []
    for j in range(2):
        altered = image.copy()
        altered.reshape(-1,3)[take[:,j]] = y.flat[take[:,j]][:,None]
        assert np.array_equal(cv2.cvtColor(altered,cv2.COLOR_RGB2GRAY),y)
        assert (image!=altered).any(2).sum()==count
        adjusted.append(Image.fromarray(altered))
    return adjusted,stats


def contract():
    im = np.zeros((20,20,3),dtype=np.uint8)
    im[:,:10] = [180,0,0]
    im[:,10:] = [0,92,0]
    concept = color_scope('dancing person in a red shirt')
    assert concept==('red','upper')
    assert color_scope('vehicles without red roofs') is None
    assert color_scope('red and blue car') is None
    assert color_scope('dancing person with blue Tshirt and white pants')==('blue','upper')
    assert color_scope('dancing person dressed all in purple')==('purple','body')
    assert color_scope('dancing person with black shirt and blue pants')==('blue','lower')
    roi = region(((-4,-4,24,24),(0,0,20,20)),(20,20),'body')
    views,s = balanced_edits(im,roi,'red')
    assert views is not None and 0<s['pixels']<=s['region']//5
    assert not (np.asarray(views[0])[:,:10]==im[:,:10]).all()
    np.testing.assert_array_equal(np.asarray(views[0])[:,10:],im[:,10:])
    assert balanced_edits(im,roi,'blue')[0] is None
    print('PASS strict single-color scope, ROI, equal area, bins and preserved luminance',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    source = prior.OUT/'plan.json'
    z = read(source)
    parent = prior.OUT/'before_GT.json'
    info = read(parent)
    assert not z['GT_open_attempts'] and not info['GT_open_attempts'] and info['plan']==sha(source)
    units,counts = defaultdict(list),Counter()
    exclude = set()
    for key,array in z['units'].items():
        d,v = key.split('/')
        target = gaze.PAIRS[d][1]
        for row in array:
            exclude.add((target,v,*prior.parent.key(row)))
            if (scope:=color_scope(row['text'])) is not None:
                units[key].append(dict(row,color=scope[0],part=scope[1],cohort='PERSISTENT'))
                counts[d] += 1
    persistent = set(units)
    original = full.independent.OUT/'before_GT.json'
    pins = read(original)
    assert not pins['GT_open_attempts']
    eligible = defaultdict(dict)
    paid_refs = {}
    for p,h in pins['units'].items():
        seal = Path(p)/'sealed.json'
        assert sha(seal)==h
        q = read(seal)
        book = Path(q['book'])
        assert not q['GT_open_attempts'] and sha(book)==q['answers_sha']
        d,v = Path(p).parts[-2:]
        target = gaze.PAIRS[d][1]
        candidates = []
        obs = np.asarray(gaze.subset_metadata(target,v)['videos'][v]['observations'])
        age = {tuple(address):int(n) for address,n in zip(obs,visible_age(obs),strict=True)}
        for x in read(book):
            t,track,expression = (x['frame_id'],x['track_id'],x['query_id'])
            key = (target,v,t,expression,track)
            if x['probability']<.8 or age[t,track]<(FPS[target]+1)//2 or key in exclude:
                continue
            if (scope:=color_scope(x['query_text'])) is not None:
                candidates.append(dict(target=target,video=v,frame=t,track=track,query_id=expression,
                                       text=x['query_text'],cohort='F25_HIGH',view=x['view'],
                                       color=scope[0],part=scope[1],original_key=x['key'],old_p=x['probability'],
                                       original_causal=x['causal_frames']))
        if candidates:
            eligible[d][v] = deque(sorted(candidates,key=lambda x:sha256(x['original_key'].encode()).digest()))
            paid_refs[f'{d}/{v}'] = dict(seal=str(seal),sha=h,book=str(book),book_sha=q['answers_sha'])
    supplemental = Counter()
    for d,streams in eligible.items():
        while supplemental[d]<48 and any(streams.values()):
            for v,q in sorted(streams.items()):
                if q and supplemental[d]<48:
                    units[f'{d}/{v}'].append(q.popleft())
                    supplemental[d] += 1
    refs = {k:z['refs'][k] for k in persistent}
    used_paid = {k:paid_refs[k] for k,q in units.items() if any(r['cohort']=='F25_HIGH' for r in q)}
    for rows in units.values():
        identities = [prior.parent.key(r) for r in rows]
        assert len(set(identities))==len(rows)
        rows.sort(key=prior.parent.key)
    assert all(sha(Path(p))==h for p,h in refs.values()) and not guard
    write(OUT/'plan.json',dict(units=dict(units),refs=refs,paid_refs=used_paid,counts=counts,supplemental=supplemental,
                              prior=sha(source),prior_receipt=sha(parent),f25_master=sha(original),GT_open_attempts=len(guard)))
    print('SEALED explicit color and body scope',dict(counts),dict(supplemental),flush=True)


def score(name,rows,reference,teacher,signature):
    guard = gaze.generation_guard()
    root = OUT/'answers'/name
    receipt = root/'sealed.json'
    response = root/'scores.json'
    if receipt.exists():
        r = read(receipt)
        assert r['plan']==signature and not r['GT_open_attempts'] and sha(response)==r['scores']
        return str(receipt),sha(receipt)
    begin = perf_counter()
    inputs = prior.render_unit(name,rows,reference,teacher,lambda p,_:p,crop_geometry=True)
    accepted,flags = [],[]
    for r,images,prompt in inputs:
        rgb = np.asarray(images[-1])
        roi = region(r['crop_geometry'],images[-1].size,r['part'])
        changed,stats = balanced_edits(rgb,roi,r['color'])
        flags.append(dict(key=prior.parent.key(r),accepted=changed is not None,**stats))
        if changed is None:
            continue
        views = dict(FULL=images,NAMED=[*images[:-1],changed[0]],SHAM=[*images[:-1],changed[1]])
        img_shas = {a:images_sha(z) for a,z in views.items()}
        assert len(set(img_shas.values()))==3 and img_shas['FULL']==r['visual_sha']
        accepted.append((dict(r,edit=stats,sha_views=img_shas),views,prompt))
    render = perf_counter()-begin
    cost={a:Counter() for a in ARMS}
    response_rows=[]
    start_arm = sha256(name.encode()).digest()[0]%len(ARMS)
    for start in range(0,len(accepted),4):
        batch = accepted[start:start+4]
        presentation = [p for _,_,p in batch]
        data = [dict(r,readout={}) for r,_,_ in batch]
        phase = (start_arm+start//4)%len(ARMS)
        visual = None
        for arm in (*ARMS[phase:],*ARMS[:phase]):
            t = perf_counter()
            values = teacher.backend.forward([g[arm] for _,g,_ in batch],presentation)
            assert len(values)==len(batch) and all(x['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for x in values)
            tokens = [x['visual_tokens'] for x in values]
            assert all(n==r.get('tokens',n) for r,n in zip(data,tokens,strict=True))
            assert visual is None or visual==tokens
            visual = tokens
            c = cost[arm]
            c.update(calls=len(values),visual=sum(x['visual_tokens'] for x in values),batches=1,
                     forward=values[0]['batch_forward_seconds'],wall=perf_counter()-t)
            c['peak']=max(c['peak'],values[0]['allocated_peak_bytes'])
            for r,x in zip(data,values,strict=True):
                r['readout'][arm]=x
        response_rows.extend(data)
    assert not guard and len(response_rows)==len(accepted)
    write(response,response_rows)
    write(receipt,dict(scores=sha(response),plan=signature,coverage=flags,cost=cost,cache_hits=0,
                       render=render,device=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=len(guard)))
    return str(receipt),sha(receipt)


def worker(index):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    file = OUT/'plan.json'
    z = read(file)
    h = sha(file)
    admission = read(OUT/'admission.json')
    assert admission['plan']==h and not z['GT_open_attempts']
    root = OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    teacher = prior.parent.main.raw.IncrementalTeacher(pilot.ROOT,[],root/'unused.sqlite',pf_mode='FACE_V6')
    receipts = {}
    for name in admission['groups'][index]:
        if name in z['paid_refs']:
            r = z['paid_refs'][name]
            assert sha(Path(r['seal']))==r['sha'] and sha(Path(r['book']))==r['book_sha']
        refs = prior.parent.indexed(z['refs'][name]) if name in z['refs'] else {}
        p,fp = score(name,z['units'][name],refs,teacher,h)
        receipts[p]=fp
    check = teacher.backend.seal_frozen()
    teacher.close()
    assert check['frozen_parameters_unchanged'] and check['final_parameter_sha256']==EXPECTED_WEIGHT_SHA and not guard
    write(root/'receipt.json',dict(units=receipts,weights=check,GT_open_attempts=len(guard)))


def audit(item):
    from scripts.a800_face_proxy_risk import truth

    f,h,plan = item
    p = Path(f)
    assert sha(p)==h
    r = read(p)
    scores = p.with_name('scores.json')
    assert not r['GT_open_attempts'] and not r['cache_hits'] and r['plan']==plan and sha(scores)==r['scores']
    d,v = p.parts[-3:-1]
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    qs = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    address = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    y = truth(md,target,v)
    rows = []
    for row in read(scores):
        j = address[row['frame'],row['track']]
        label = bool(y[qs[row['query_id']],j])
        values = row['readout']
        ps = {arm:float(expit(v1['yes_logit']-v1['no_logit'])) for arm,v1 in values.items()}
        rows.append(dict(gt=label,prob=ps,recording=pilot.recording(v) if target=='SportsMOT' else v,
                         effect=ps['SHAM']-ps['NAMED'],color=row['color'],part=row['part'],cohort=row['cohort'],
                         ratio=row['edit']['named']/row['edit']['region'],
                         full_drift=(max(abs(values['FULL'][key]-val) for key,val in
                                         zip(('yes_logit','no_logit'),row['previous_logit']))
                                     if 'previous_logit' in row else None),
                         old_p_drift=abs(ps['FULL']-row['old_p']) if 'old_p' in row else None))
    assert len(rows)==sum(a['accepted'] for a in r['coverage'])
    return d,v,rows,r


def auc(y,x):
    n,p = int((~y).sum()),int(y.sum())
    if not n or not p:
        return None
    return float((rankdata(x)[y].sum()-p*(p+1)/2)/(p*n))


def statistics(rows,target):
    positives = [r for r in rows if r['gt']]
    negatives = [r for r in rows if not r['gt']]
    y = np.asarray([r['gt'] for r in rows],bool)
    dp,dn = [float(np.mean([r['effect'] for r in g])) if g else None for g in (positives,negatives)]
    gap = dp-dn if dp is not None and dn is not None else None
    ci = None
    if gap is not None and target!='KITTI-V2':
        grouped = defaultdict(lambda:np.zeros(4))
        for r in rows:
            grouped[r['recording']] += [r['effect']*r['gt'],r['gt'],r['effect']*(not r['gt']),not r['gt']]
        x = np.stack([v for _,v in sorted(grouped.items())])
        draw = np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
        a,b,c,d = x[draw].sum(1).T
        k = (b>0)&(d>0)
        if k.any():
            ci = np.quantile(a[k]/b[k]-c[k]/d[k],[.025,.975]).tolist()
    return dict(n=len(rows),positive=len(positives),negative=len(negatives),average_true=dp,average_false=dn,
                separation=gap,ci95=ci,auc_full=auc(y,[r['prob']['FULL'] for r in rows]),
                auc_effect=auc(y,[r['effect'] for r in rows]),auc_color=auc(y,[r['ratio'] for r in rows]))


def report():
    source = OUT/'before_GT.json'
    seal = read(source)
    plan = OUT/'plan.json'
    assert seal['plan']==sha(plan) and not seal['GT_open_attempts'] and seal['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(f))==h for f,h in seal['workers'].items())
    tasks = [(f,h,seal['plan']) for f,h in seal['units'].items()]
    with ProcessPoolExecutor(10) as pool:
        completed = list(pool.map(audit,tasks))
    groups = {}
    summary,directions,counts,costs,cohorts = [],[],[],[],[]
    axes = ('n','positive','negative','average_true','average_false','separation','ci95','auc_full','auc_effect','auc_color')
    for d,(_,target) in gaze.PAIRS.items():
        q = [r for code,_,rows,_ in completed if code==d for r in rows]
        total = sum(len(r['coverage']) for code,_,_,r in completed if code==d)
        counts.append([d,total,len(q),sum(r['prob']['FULL']>=.8 for r in q)])
        for label,cohort in [('全体',q),('高置信',[r for r in q if r['prob']['FULL']>=.8])]:
            st = statistics(cohort,target)
            directions.append([d,label,*[st[k] for k in axes]])
    for target in ('Dance','KITTI-V2','SportsMOT'):
        rows = [r for d,_,b,_ in completed if gaze.PAIRS[d][1]==target for r in b]
        for source_cohort in ('PERSISTENT','F25_HIGH'):
            specific = [r for r in rows if r['cohort']==source_cohort]
            st = statistics(specific,target)
            cohorts.append([target,source_cohort,*[st[k] for k in axes]])
        all_rows = statistics(rows,target)
        selected = statistics([r for r in rows if r['prob']['FULL']>=.8],target)
        gate = bool(selected['positive']>=12 and selected['negative']>=12 and selected['separation']>=.05
                    and (target!='SportsMOT' or selected['ci95'][0]>0))
        summary.extend([[target,label,*[st[k] for k in axes]] for label,st in (('全体',all_rows),('高置信',selected))])
        counters = defaultdict(Counter)
        for d,_,_,r in completed:
            if gaze.PAIRS[d][1]!=target:
                continue
            for a,x in r['cost'].items():
                counters[a].update({k:v for k,v in x.items() if k!='peak'})
                counters[a]['peak'] = max(counters[a]['peak'],x.get('peak',0))
        assert len({(c['calls'],c['visual']) for c in counters.values()})==1
        for a,c in counters.items():
            costs.append([target,a,*[c[k] for k in ('calls','visual','batches','forward','wall')],c['peak']/2**30])
        groups[target] = dict(all=all_rows,confident=selected,gate=gate,cost={a:dict(c) for a,c in counters.items()})
    pass_both = all(groups[t]['gate'] for t in ('KITTI-V2','SportsMOT'))
    n = sum(len(q) for _,_,q,_ in completed)
    raw_diff = max((r['full_drift'] for _,_,b,_ in completed for r in b if r['full_drift'] is not None),default=0.)
    old_p_drift = max((r['old_p_drift'] for _,_,b,_ in completed for r in b if r['old_p_drift'] is not None),default=0.)
    inputs = read(plan)
    tags = ['目标','范围','地址','真','假','真平均差','假平均差','真假差','95%区间','原分数AUROC','差分AUROC','像素比AUROC']
    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(groups=groups,directions=directions,counts=counts,costs=costs,
                                       total=n,cohorts=cohorts,advanced=pass_both,total_calls=3*n,GT_open_attempts=0,
                                       previous_f25_max_abs_probability_difference=old_p_drift,
                                       previous_logit_max_abs_difference=raw_diff,plan=sha(plan),seal=sha(source)))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 颜色证据的局部必要性',
        f'从原 685 个持续地址筛出 {sum(inputs["counts"].values())} 个单一色彩地址，'
        f'另纳入原 F25 封存流的 {sum(inputs["supplemental"].values())} 个高置信地址。'
        f'{n} 个具备同部位、等面积和亮度饱和度分箱可配对的真实色彩。'
        f'新教师调用 {3*n} 次，{len(seal["workers"])} 张 A800；进入下一步观察试验：{pass_both}。',
        pilot.table(['方向','可解析地址','可配对编辑','原信心≥0.8'],counts),
        pilot.table(tags,summary),
        pilot.table(['方向',*tags[1:]],directions),
        pilot.table(tags,cohorts),
        pilot.table(['目标','画面','调用','视觉token','前向批数','前向秒','墙钟秒','峰值GiB'],costs),
        f'分箱和像素计数逐址严格一致，灰度亮度逐像素保真。'
        f'生成 GT 打开 0，旧探针原图重放与留档最大 logit 差 {raw_diff:.6f}。'
        f'F25 补充层最大软概率差 {old_p_drift:.6f}（旧流为 BF16 概率）。'
        f'GPU 采集端到封存墙钟 {seal["wall"]:.3f} 秒。',
        '差分针对保持同一原始真值的反事实视图。分层同时报告原软分数与廉价色相占比，'
        '反映独立像素读出能覆盖的样本。正式整集 HOTA 引用此前封存结果。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(dict(total=n,advanced=pass_both,heads={k:v['confident'] for k,v in groups.items()}),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','launch','worker','report'))
    parser.add_argument('--index',type=int)
    args = parser.parse_args()
    if args.phase=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
