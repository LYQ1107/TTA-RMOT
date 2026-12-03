"""Read out persistent disagreements only after independent past identities support the edit."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_cohort_drift as cohort
from scripts import a800_face_posterior_roster_transfer as uniform
from scripts.a800_face_measurement_tables import table

NAME = 'face_persistent_decision_20261203'
OUT = cohort.OUT.with_name(NAME)
PUBLIC = cohort.PUBLIC
clock, gaze, read, sha, write = cohort.clock, cohort.gaze, cohort.read, cohort.sha, cohort.write
ARMS = ('BASE', 'RISK', 'RISK_FIXED')
SIGNS = ('ADD','DROP')
Z90 = 1.2815515655446004


def certainty(total, positive, personal):
    count = np.broadcast_to(total, personal.shape) - (personal >= 0)
    success = np.broadcast_to(positive, personal.shape) - np.maximum(personal, 0)
    n = count + 2.
    p = (success + 1.) / n
    center = p + Z90**2 / (2*n)
    radius = Z90 * np.sqrt(p * (1-p) / n + Z90**2 / (4*n*n))
    return p, count, (center-radius)/(1+Z90**2/n)


def route(obs, margin, base, paid, fps, audit):
    """Current identity and all other current answers are excluded from the forecast."""
    tracks, columns = np.unique(obs[:,1],return_inverse=True)
    queries = len(base)
    shape = (queries,len(tracks))
    previous = np.zeros(shape,bool)
    seen = np.zeros(shape,bool)
    age = np.zeros(shape,np.int32)
    sign_last = np.full(shape,-1,np.int8)
    was_visible = np.full(len(tracks),-2,np.int32)
    personal = np.full((len(tracks),4),-1.)
    totals = np.zeros(4,np.int64)
    positive = np.zeros(4)
    coverage = np.zeros(base.shape,np.int8)
    proposed, fixed = base.copy(),base.copy()
    asked = defaultdict(list)
    for t,q,tr,_,p in paid:
        asked[t].append((q,tr,p))
    addresses = {(t,q,tr) for t,q,tr,*_ in paid}
    predictions, feedback = [], []
    duration = (fps+1)//2

    for t,ix in sorted(gaze.by_frame(obs).items()):
        cols = columns[ix]
        continuous = was_visible[cols] == t-1
        seen[:,cols[~continuous]] = False
        scores = margin[:,ix]
        yes = scores>0
        old = previous[:,cols]
        parent = base[:,ix]
        differs = (yes!=old) & continuous
        sign = old.astype(np.int8)
        bins = 2*sign + (abs(scores)>=.5)
        streak = np.where(differs,np.where(sign_last[:,cols]==sign,age[:,cols]+1,1),0)
        stable = streak>=duration
        p_all,n_all,low_all = certainty(totals,positive,personal[cols])
        column = np.broadcast_to(np.arange(len(cols)),bins.shape)
        p, n, low = (a[column,bins] for a in (p_all,n_all,low_all))

        support = stable & (parent==old) & ~seen[:,cols]
        local = {int(tr):j for j,tr in enumerate(obs[ix,1])}
        for q,tr,_ in asked[t]:
            support[q,local[tr]] = False
        legal = support & (n>=6) & (p>=.65) & (low>.5)
        coverage[:,ix] = np.where(support,sign+1,0)
        proposed[:,ix] = np.where(legal,yes,parent)
        for q in np.flatnonzero((legal&~old).any(1)&(legal&old).any(1)):
            sides = [np.flatnonzero(legal[q] & (old[q]==i)) for i in range(2)]
            count = min(map(len,sides))
            for i,group in enumerate(sides):
                order = np.lexsort((obs[ix[group],1],-abs(scores[q,group]),-p[q,group]))
                fixed[q,ix[group[order[:count]]]] = i==0
        for i,q,tr in audit.get(t,()):
            if (t,q,tr) not in addresses:
                j=local[tr]
                if support[q,j]:
                    predictions.append([i,int(t),q,tr,int(bins[q,j]),float(p[q,j]),
                                        int(n[q,j]),bool(legal[q,j])])
        queued = []
        for q,tr,y in sorted(asked[t]):
            j = local[tr]
            seen[q,cols[j]] = True
            if stable[q,j]:
                b = int(bins[q,j])
                quality = y if b<2 else 1-y
                feedback.append([int(t),q,tr,b,float(p[q,j]),int(n[q,j]),quality])
                queued.append((cols[j],b,quality))
        for col,b,y in queued:
            if personal[col,b]<0:
                personal[col,b]=y
                totals[b]+=1
                positive[b]+=y
        previous[:,cols], age[:,cols] = parent,streak
        sign_last[:,cols] = np.where(differs,sign,-1)
        was_visible[cols]=t
    return {'RISK':proposed,'RISK_FIXED':fixed},coverage,predictions,feedback,totals.tolist()


def contract():
    p,n,_ = certainty(np.array([8,0,0,0]),np.array([7.,0,0,0]),
                      np.array([[1.,-1,-1,-1],[-1.,-1,-1,-1]]))
    np.testing.assert_array_equal(n[:,0],[7,8])
    np.testing.assert_allclose(p[:,0],[7/9,8/10])
    obs = np.array([(f,tr) for f in range(4) for tr in range(1,11)])
    score = np.tile([1.,-1.]*5,(1,4))
    base = score<0
    calls = [(1,0,t,'CROP',float(t%2)) for t in range(1,11)]
    masks,support,forecasts,feedback,_ = route(obs,score,base,calls,2,{1:[(0,0,1)]})
    assert not support.any() and not forecasts
    assert len(feedback)==10 and all(x[5]==0 and x[4]==.5 for x in feedback)
    masks,support,*_ = route(obs,score,base,[],2,{})
    assert (support[:,10:]!=0).all()
    np.testing.assert_array_equal(masks['RISK'],base)
    # Both action cells have enough distinct past identities. A fresh eleventh/twelfth ID is editable.
    obs = np.array([(f,tr) for f in range(4) for tr in range(1,21)])
    score = np.tile([1.,-1.]*10,(1,4))
    base = score<0
    calls = [(1,0,t,'CROP',float(t%2)) for t in range(1,17)]
    masks,support,forecasts,*_ = route(obs,score,base,calls,2,{2:[(0,0,17),(1,0,18)]})
    assert all(r[-1] and r[-2]==8 for r in forecasts)
    assert masks['RISK'][0,56] and not masks['RISK'][0,57]
    np.testing.assert_array_equal(masks['RISK_FIXED'][:,40:60].sum(),base[:,40:60].sum())
    prefix = route(obs[:60],score[:,:60],base[:,:60],calls,2,{2:[(0,0,17),(1,0,18)]})
    np.testing.assert_array_equal(prefix[0]['RISK'],masks['RISK'][:,:60])
    print('PASS exact identity exclusion, same-frame batching, protected rows, fixed counts and prefix',flush=True)


def extract_address(item):
    d,v,pin = item
    guard = gaze.generation_guard()
    rows = uniform.uniform_unit(d,v,pin)
    values = []
    for row in rows:
        r = row['request']
        assert max(row['causal_frames'])<=r['frame_id']
        values.append([r[k] for k in ('frame_id','query_id','track_id')])
    dest = OUT/'addresses'/d/f'{v}.json'
    assert not guard
    write(dest,dict(answers=pin,address=values,GT_open_attempts=0))
    return str(dest),sha(dest)


def addresses():
    guard = gaze.generation_guard()
    source = uniform.UNIFORM/'before_GT.json'
    z = read(source)
    assert not z['GT_open_attempts']
    jobs = []
    for folder,pin in z['units'].items():
        p = Path(folder)
        if p.parts[-3]=='FULL' and p.parts[-2] in gaze.PAIRS:
            jobs.append((*p.parts[-2:],pin))
    assert len(jobs)==148
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(extract_address,jobs))
    assert not guard
    write(OUT/'address_seal.json',dict(source=sha(source),units=units,GT_open_attempts=0))


def unit(item):
    name,pin,address_pin = item
    guard = gaze.generation_guard()
    source = Path(name)
    assert sha(source)==pin
    entry = read(source)
    assert not entry['GT_open_attempts']
    d,v,_,target,md,obs,base,score = clock.bank(entry['unit'])
    root = OUT/d/v
    dest = root/'sealed.json'
    if dest.exists():
        old = read(dest)
        assert old['source']==pin and old['address_source']==address_pin and not old['GT_open_attempts']
        assert sha(root/'support.npz')==old['support']
        return str(dest),sha(dest)
    src = OUT/'addresses'/d/f'{v}.json'
    assert sha(src)==address_pin
    qmap = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    union = defaultdict(list)
    for i,(t,q,tr) in enumerate(read(src)['address']):
        union[t].append((i,qmap[q],tr))
    fps = clock.FPS[target]
    masks,support,forecasts,fit,n = route(obs,score,base,entry['paid'],fps,union)
    cut = obs[:,0]<=entry['cut']
    short = route(obs[cut],score[:,cut],base[:,cut],[r for r in entry['paid'] if r[0]<=entry['cut']],
                  fps,{t:v for t,v in union.items() if t<=entry['cut']})
    assert short[2]==[r for r in forecasts if r[1]<=entry['cut']]
    assert short[3]==[r for r in fit if r[0]<=entry['cut']]
    np.testing.assert_array_equal(short[1],support[:,cut])
    tasks = {'BASE':dict(entry['unit']['task'],method='BASE')}
    new = []
    for a,x in masks.items():
        np.testing.assert_array_equal(x[:,cut],short[0][a])
        assert not ((x!=base)&(support==0)).any()
        if a=='RISK_FIXED':
            for ix in gaze.by_frame(obs).values():
                np.testing.assert_array_equal(x[:,ix].sum(1),base[:,ix].sum(1))
        alias = next((b for b in tasks if np.array_equal(x,base if b=='BASE' else masks[b])),None)
        if alias:
            tasks[a] = dict(tasks[alias],method=a)
        else:
            tasks[a] = clock.full.publish_prediction(root/a,md,x,d,a)
            new.append(a)
    root.mkdir(parents=True,exist_ok=True)
    with (root/'support.tmp').open('wb') as handle:
        np.savez_compressed(handle,support=support)
    (root/'support.tmp').replace(root/'support.npz')
    assert not guard
    write(dest,dict(source=pin,address_source=address_pin,support=sha(root/'support.npz'),
                    input=str(source),tasks=tasks,new=new,n=n,forecasts=forecasts,fit=fit,GT_open_attempts=0,
                    pins={p:sha(Path(p)/'predictions_seal.json') for p in {t['folder'] for t in tasks.values()}},
                    totals={k:entry['unit'][k] for k in ('episodes','calls','tokens')}))
    return str(dest),sha(dest)


def generate():
    guard = gaze.generation_guard()
    source = clock.OUT/'before_GT.json'
    check = read(source)
    samples = OUT/'address_seal.json'
    independent = read(samples)
    assert not check['GT_open_attempts'] and not independent['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in {**check['source'],**check['margin_hashes']}.items())
    paths = independent['units']
    jobs = []
    for p,h in check['plans'].items():
        x = Path(p)
        a = OUT/'addresses'/x.parent.name/x.name
        jobs.append((p,h,paths[str(a)]))
    assert len(jobs)==len(paths)==148
    begin = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,jobs))
    assert not guard
    write(OUT/'before_GT.json',dict(source=sha(source),addresses=sha(samples),units=units,
                                    GT_open_attempts=0,wall=perf_counter()-begin))
    print('SEALED',len(units),flush=True)


def inspect(u):
    from scripts.a800_face_proxy_risk import truth

    p,z = u
    root = Path(p).parent
    f = Path(z['input'])
    assert sha(f)==z['source']
    case = read(f)['unit']
    d,v,_,target,md,obs,base,_ = clock.bank(case)
    y = truth(md,target,v)
    pin = (root/'support.npz')
    assert sha(pin)==z['support']
    with np.load(pin) as archive:
        support = archive['support']
    edited = gaze.mask_from_seal(Path(z['tasks']['RISK']['folder']),md)!=base
    capacity = [[int(count.sum()),int((count & ok).sum()),int((count&edited).sum()),int((count&ok&edited).sum())]
                for count,ok in ((support==1,y),(support==2,~y))]
    a = OUT/'addresses'/d/f'{v}.json'
    assert sha(a)==z['address_source']
    index = {(t,tr):j for j,(t,tr) in enumerate(obs)}
    answers = uniform.uniform_unit(d,v,read(a)['answers'])
    audits = np.zeros((2,2,5))
    for i,t,q,tr,b,forecast,n,choose in z['forecasts']:
        item = answers[i]
        r = item['request']
        assert (r['frame_id'],r['query_id'],r['track_id'])==(t,md['episodes'][q]['expression_id'],tr)
        side = b//2
        col = index[t,tr]
        true = bool(y[q,col]) if side==0 else not y[q,col]
        qwen = float(item['answer']['yes_probability'])
        soft = qwen if side==0 else 1-qwen
        assert support[q,col]==side+1 and edited[q,col]==choose
        values = [1,soft,true,(forecast-soft)**2,(forecast-true)**2]
        audits[side,0]+=values
        if choose:
            audits[side,1]+=values
    feedback = np.zeros((2,4))
    for t,q,tr,b,p,n,x in z['fit']:
        side = b//2
        target = y[q,index[t,tr]]
        actual = target if side==0 else not target
        feedback[side]+= [1,x,actual,(p-actual)**2]
    return d, dict(capacity=capacity,audits=audits.tolist(),active=feedback.tolist())


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    src = OUT/'before_GT.json'
    master = read(src)
    assert not master['GT_open_attempts'] and master['source']==sha(clock.OUT/'before_GT.json')
    assert master['addresses']==sha(OUT/'address_seal.json')
    assert read(OUT/'address_seal.json')['source']==sha(uniform.UNIFORM/'before_GT.json')
    units, tasks = {}, []
    for p,h in master['units'].items():
        f = Path(p)
        assert sha(f)==h
        z = read(f)
        assert not z['GT_open_attempts']
        for folder,pin in z['pins'].items():
            assert sha(Path(folder)/'predictions_seal.json')==pin
        units[p] = z
        tasks.extend(z['tasks'][k] for k in z['new'])
    assert len(units)==148
    phase = evaluate_many(tasks,max_workers=20,use_cache=False) if tasks else {}
    receipts = {}
    for t in tasks:
        path = Path(t['folder'])
        row = path/'official_completion.json'
        r = read(row)
        assert r['status']=='PASS' and r['prediction_seal_sha256']==sha(path/'predictions_seal.json')
        assert r['detailed_sha256']==sha(path/'results/pedestrian_detailed.csv')
        receipts[str(row)] = sha(row)
    receipt_path = OUT/'official_receipts.json'
    write(receipt_path,dict(source=sha(src),receipts=receipts))
    with ProcessPoolExecutor(8) as pool:
        raw = list(pool.map(inspect,units.items()))
    parent = read(PUBLIC/'face_latest_count_identity_20261203.json')
    amounts, metrics, activity, support, audits = {}, [], [], [], []
    cluster = defaultdict(lambda:defaultdict(lambda:defaultdict(lambda:np.zeros((2,19)))))
    for d,(_,target) in gaze.PAIRS.items():
        selection = [u for u in units.values() if u['tasks']['BASE']['pair']==d]
        original = parent['single_box_reference'][d]['single']
        values = {}
        for a in ARMS:
            val,film,error = cohort.result([u['tasks'][a] for u in selection])
            assert error==0 and len(film)==len(selection)
            values[a] = val
            for v,x in film.items():
                cluster[d][cohort.recording(v) if target=='SportsMOT' else v]['ADAPT' if a=='RISK' else a] += x
            metrics.append([d,a,*[val[k] for k in ('HOTA','DetA','AssA','IDF1','DetRe','IDSW','rows')],
                            val['HOTA']-original])
        assert abs(values['BASE']['HOTA']-parent['metrics'][d]['BASE']['HOTA'])<1e-9
        counts = {k:sum(u['totals'][k] for u in selection) for k in ('episodes','calls','tokens')}
        diag = {k:np.sum([x[k] for dd,x in raw if dd==d],axis=0).tolist()
                for k in ('capacity','audits','active')}
        stat = clock.intervals(cluster[d],'BASE','ADAPT',target=='KITTI-V2')
        amounts[d] = dict(counts=counts,metrics=values,diag=diag,interval=stat)
        activity.append([d,*counts.values(),stat['delta'],str(stat['ci95'])])
        for side,sign in enumerate(SIGNS):
            support.append([d,sign,*diag['capacity'][side],*diag['active'][side]])
            for sample,a in zip(('全部支撑','实际改动'),diag['audits'][side],strict=True):
                audits.append([d,sign,sample,int(a[0]),*[v/a[0] if a[0] else None for v in a[1:]]])
    assert sum(a['counts']['calls'] for a in amounts.values())==14038
    assert sum(a['counts']['episodes'] for a in amounts.values())==3506
    assert sum(a['counts']['tokens'] for a in amounts.values())==2422554
    macro = {a:mean(x['metrics'][a]['HOTA'] for x in amounts.values()) for a in ARMS}
    paired = cohort.paired_macro(cluster)
    positive = sum(x['interval']['delta']>0 for x in amounts.values())
    independent = np.sum([x['diag']['audits'] for x in amounts.values()],axis=0)[:,1]
    checks = dict(gain=macro['RISK']-macro['BASE']>=.30,directions=positive>=4,confidence=paired[0]>0,
                  fixed=macro['RISK_FIXED']>macro['BASE'],
                  independent=bool(np.all(independent[:,0]>=30)&np.all(independent[:,2]>=.65*independent[:,0])))
    target = PUBLIC/NAME
    write(target.with_suffix('.json'),dict(results=amounts,macro=macro,paired=paired,positive=int(positive),
        checks=checks,promoted=all(checks.values()),source=sha(src),official=sha(receipt_path),
        exact=phase,new_teacher=0,new_GPU=0,GT_open_attempts=0,elapsed=master['wall']))
    target.with_suffix('.md').write_text('\n\n'.join((
        '# 持续名单分歧的六方向前瞻风险检验',
        f'全 148 单元、3,506 条表达、14,038 次原冻结教师答复。{len(tasks)} 套新名单经独立 TrackEval 复算。'
        '生成 GT 打开和新教师调用均为零，半段前缀逐项等价，官方聚合复算差为零。',
        f'RISK 宏 HOTA {macro["RISK"]:.6f}，相对原名单 {macro["RISK"]-macro["BASE"]:+.6f}，'
        f'聚类区间 [{paired[0]:+.6f},{paired[1]:+.6f}]，正方向 {positive}/6。'
        f'固定人数后 {macro["RISK_FIXED"]-macro["BASE"]:+.6f}。晋级 {all(checks.values())}。',
        table(['方向','方案','HOTA','DetA','AssA','IDF1','DetRe','IDSW','行数','相对满额单框'],metrics),
        table(['方向','表达','原调用','原视觉 token','RISK减BASE','95%区间'],activity),
        table(['方向','动作','可改行','其中正确','实际改动','改对','主动核验','软正确和','真正确数','真Brier和'],support),
        table(['方向','动作','范围','均匀地址','平均软正确','实际正确率','教师Brier','真值Brier'],audits),
        f'名单生成墙钟 {master["wall"]:.3f} 秒，来自封存特征和原问答重放。'
        '表中独立均匀答复只用于复核，已排除原付费同址。官方指标的候选匹配可能随名单改变。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print(macro,paired,checks,flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','addresses','generate','evaluate'))
    globals()[ap.parse_args().phase]()
