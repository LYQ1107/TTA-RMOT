"""Causal, leave-track-out colour calibration from the sealed F25 sentences."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_colour_constancy as pixels
from scripts import a800_face_kitti_object_evidence as parent
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.diag_pf_query_information import average_precision

NAME = 'face_kitti_colour_crossfit_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC = parent.PUBLIC
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
official, archive, gaze = parent.official, parent.archive, parent.gaze
read, sha, write = parent.read, parent.sha, parent.write
METHODS = ('PIXEL','RIDGE','RECURSIVE','SHAM','RIDGE_DROP_ONLY','RIDGE_AT_BASE','BASE_AT_RIDGE')
MODES = METHODS[:4]
ALPHA = .5
N_COLOURS = 9


class ColourRidge:
    """One observation per track, with exact rank-one removal at prediction time."""

    def __init__(self, width):
        self.covariance = ALPHA*np.eye(width)
        self.vector = np.zeros(width)
        self.track = {}
        self.total_sign = np.zeros(2,np.int64)
        self.scoring = {}
        self.scored_total = np.array([.5,1.])
        self.model = None

    def add(self,k,x,p,y):
        if k in self.track:
            return
        sign = int(y >= .85)
        residual = y-p
        self.track[k] = (x.copy(),residual,sign)
        self.total_sign[sign] += 1
        self.covariance += np.outer(x,x)
        self.vector += x*residual
        self.model = None

    def score(self,k,p0,p1,y):
        if k not in self.scoring:
            delta = p1-p0
            item = np.array([delta*(y-p0),delta*delta])
            self.scored_total += item
            self.scoring[k] = item

    def forecast(self, tracks, features, prior):
        supported = np.zeros(len(tracks),bool)
        raw = prior.copy()
        recursive = prior.copy()
        if (self.total_sign==0).any():
            return raw,recursive,supported
        if self.model is None:
            inv = np.linalg.inv(self.covariance)
            self.model = inv,inv@self.vector
        inv,beta = self.model
        residual = features@beta
        for j,k in enumerate(tracks):
            k = int(k)
            member = self.track.get(k)
            if member is not None:
                sampled,y,sign = member
                if self.total_sign[sign]==1:
                    continue
                u = inv@sampled
                leverage = sampled@u
                assert leverage < 1.
                residual[j] += (features[j]@u)*(sampled@beta-y)/(1.-leverage)
            supported[j] = True
            raw[j] = np.clip(prior[j]+residual[j],.01,.99)
            seen = self.scoring.get(k)
            if len(self.scoring)-int(seen is not None)>=8:
                fit = self.scored_total if seen is None else self.scored_total-seen
                w = np.clip(fit[0]/fit[1],0.,1.)
                recursive[j] = prior[j]+w*(raw[j]-prior[j])
        return raw,recursive,supported


def scope(texts):
    descriptions = list(map(parent.rules,texts))
    colours = defaultdict(list)
    train = {}
    for q,r in enumerate(descriptions):
        if not r or r['kind']!=1 or 'body' not in r['atoms'] or len(r['atoms']['body'])!=1:
            continue
        c, = r['atoms']['body']
        simple = r['complete'] and set(r['atoms'])=={'body'}
        colours[c].append((q,r['side'],simple))
        if simple:
            train[q] = c,r['side']
    return colours,train


def place(obs, pred, donor, native, lock):
    out = np.zeros_like(pred)
    for ix in gaze.by_frame(obs).values():
        available = ~lock[:,ix]
        p = pred[:,ix]
        rank = p+.1*np.tanh(native[:,ix])
        out[:,ix] = choose(rank,p,available,(available&donor[:,ix]).sum(1))
        np.testing.assert_array_equal(out[:,ix].sum(1),donor[:,ix].sum(1))
    return out


def replay(obs,kind,side,base,raw,pixel,book,descriptions):
    colours,training = descriptions
    body = pixel[:2,:,2]
    valid = np.isfinite(body).all(axis=(0,2)) & (kind==1)
    # Histograms are already L1-normalized and ownership clipped by the sealed sensor.
    features = np.c_[np.ones(len(obs)),np.nan_to_num(np.sqrt(body[0])),np.nan_to_num(np.sqrt(body[1]))].astype('float64')
    prior = .10+.80*body[1].T
    states = {c:ColourRidge(features.shape[1]) for c in colours}
    results = {arm:base.copy() for arm in (*MODES,'RIDGE_DROP_ONLY')}
    locks = lock_rows(obs,base.shape,book)
    events = defaultdict(list)
    for f,q,k,_,p in book:
        if q in training:
            events[f].append((q,k,p))
    trace = []
    counts = defaultdict(Counter)
    for frame,ix in gaze.by_frame(obs).items():
        ix = ix[valid[ix]]
        keys = {int(k):j for j,k in enumerate(obs[ix,1])}
        values = {}
        for c,model in states.items():
            p0 = prior[c,ix].astype('float64')
            tracks = obs[ix,1]
            p1,p2,live = model.forecast(tracks,features[ix],p0)
            current = ix[live]
            bogus = p1.copy()
            bogus[live] = np.roll(p1[live],1)
            values[c] = (p0,p1,p2,live)
            if not len(current):
                continue
            for q,s,simple in colours[c]:
                mutate = ~locks[q,current]
                if s:
                    mutate &= side[current]==s
                for name,p in zip(MODES,(p0,p1,p2,bogus),strict=True):
                    low = (p[live]<=.15)&mutate
                    high = (p[live]>=.85)&mutate&simple
                    results[name][q,current[low]] = False
                    results[name][q,current[high]] = True
                    if name=='RIDGE':
                        results['RIDGE_DROP_ONLY'][q,current[low]] = False
                counts[c].update(active=int(mutate.sum()))
        # All same-frame forecasts are immutable before ingestion of this frame's answers.
        pending = []
        for q,k,y in events[frame]:
            if k not in keys:
                continue
            col = keys[k]
            j = ix[col]
            c,side_value = training[q]
            if side_value and side[j]!=side_value:
                continue
            model = states[c]
            p0,p1,p2,live = values[c]
            if live[col]:
                trace.append([int(frame),int(q),int(k),int(c),float(y),float(p0[col]),float(p1[col]),float(p2[col])])
                model.score(k,p0[col],p1[col],y)
            if y<=.15 or y>=.85:
                pending.append((c,k,j,float(p0[col]),y))
        for c,k,j,p,y in pending:
            states[c].add(k,features[j],p,y)
    results['RIDGE_AT_BASE'] = place(obs,results['RIDGE'],base,raw,locks)
    results['BASE_AT_RIDGE'] = place(obs,base,results['RIDGE'],raw,locks)
    assert all(np.array_equal(a[locks],base[locks]) for a in results.values())
    np.testing.assert_array_equal(place(obs,base,base,raw,locks),base)
    summary = {str(c):dict(counts[c],positive=int(m.total_sign[1]),negative=int(m.total_sign[0]),
                           scored_tracks=len(m.scoring),weight=float(np.clip(m.scored_total[0]/m.scored_total[1],0.,1.)))
               for c,m in states.items()}
    return results,summary,trace


def contract():
    model = ColourRidge(3)
    x = np.array([[1.,.3,.5],[1.,.1,.4],[1.,.7,.1],[1.,.4,.9]])
    p = np.array([.3,.2,.7,.7])
    y = np.array([.90,.10,.05,.95])
    for j in range(4):
        model.add(j,x[j],p[j],y[j])
    model.add(1,x[2],p[2],.95)
    predicted,_,ok = model.forecast(np.arange(4),x,p)
    assert ok.all() and len(model.track)==4
    for j in range(4):
        keep = np.arange(4)!=j
        a = x[keep]
        expected = p[j]+x[j]@np.linalg.solve(a.T@a+ALPHA*np.eye(3),a.T@(y[keep]-p[keep]))
        np.testing.assert_allclose(predicted[j],np.clip(expected,.01,.99),rtol=1e-12)
    model2 = ColourRidge(3)
    model2.add(3,x[0],p[0],y[0]); model2.add(4,x[1],p[1],y[1])
    _,_,ok = model2.forecast(np.array([3,9]),x[:2],p[:2])
    assert ok.tolist()==[False,True]
    assert scope(['red cars','cars move on the right','red cars on the left','no red cars'])[1]=={0:(3,0),2:(3,-1)}
    print('PASS exact ridge leave-track-out, non-duplication, support, and strict colour scope',flush=True)


def unit(item):
    work = perf_counter()
    guard = gaze.generation_guard()
    source,pin = item
    f = Path(source)
    z = read(f)
    assert sha(f)==pin and not z['GT_open_attempts']
    d,v,_,target,meta,obs,base,raw = archive.bank(z['unit'])
    assert target==parent.TARGET
    cut = int((obs[0,0]+obs[-1,0])//2)
    old = perf_counter()
    observed,_,sensor_sha = pixels.read_features(target,v,obs,cut)
    sensor_seconds = perf_counter()-old
    provider = pixels.OUT/'pixels'/target/v/'sealed.json'
    assert sha(provider)==sensor_sha
    kinds,_ = parent.motion.typed_candidates(meta['videos'][v])
    ids = {r['expression_id']:j for j,r in enumerate(meta['episodes'])}
    original = read(parent.independent.OUT/'units'/d/v/'sealed.json')
    assert not original['GT_open_attempts']
    fbook = Path(original['book'])
    assert sha(fbook)==original['answers_sha']
    paid = read(fbook)
    assert all(max(r['causal_frames'])<=r['frame_id'] for r in paid)
    assert [(x['frame_id'],ids[x['query_id']],x['track_id'],x['view'],x['probability']) for x in paid]==[tuple(t) for t in z['paid']]
    _,_,side,_ = parent.project_slots(meta,obs,raw,paid,{},v)
    details = scope([r['query_text'] for r in meta['episodes']])
    outputs,audit,trace = replay(obs,kinds,side,base,raw,observed,z['paid'],details)
    early = obs[:,0]<=cut
    rest,_,trace_prefix = replay(obs[early],kinds[early],side[early],base[:,early],raw[:,early],observed[:,early],
                                  [a for a in z['paid'] if a[0]<=cut],details)
    assert [a for a in trace if a[0]<=cut]==trace_prefix
    assert all(np.array_equal(y[:,early],rest[k]) for k,y in outputs.items())
    target_task = z['unit']['task']
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=z['unit']['seal_sha256'])
    path = OUT/'native'/d/v
    path.mkdir(parents=True,exist_ok=True)
    tasks = {'BASE':target_task}
    for label,value in outputs.items():
        tasks[label] = target_task if np.array_equal(value,base) else official.compact.save_mask(
            path/label,meta,value.ravel(),card,label,target_task)
    tf = path/'forecasts.json'
    write(tf,trace)
    assert not guard
    result = official.seal(path,dict(key=f'{d}/{v}',tasks=tasks,forecasts=sha(tf),sources={source:pin,str(provider):sensor_sha,
                 str(fbook):original['answers_sha']},audit=audit,sensor_seconds=sensor_seconds,seconds=perf_counter()-work,
                 calls=z['unit']['calls'],tokens=z['unit']['tokens'],queries=len(meta['episodes'])))
    print('SEALED',d,v,len(trace),round(perf_counter()-work,2),flush=True)
    return result


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    contract()
    proof = archive.OUT/'before_GT.json'
    manifest = read(proof)
    assert not manifest['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in manifest['margin_hashes'].items())
    chosen = [(f,h) for f,h in manifest['plans'].items() if Path(f).parent.name in parent.DIRECTIONS]
    assert len(chosen)==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,chosen))
    totals = Counter()
    for f in units:
        z = read(Path(f))
        totals.update({k:z[k] for k in ('calls','tokens','queries')})
    assert totals==dict(calls=10456,tokens=1927866,queries=1724) and not guard
    record = {str(f):sha(f) for f in (proof,PROTOCOL,pixels.OUT/'observed.json')}
    write(OUT/'before_GT.json',dict(units=units,sources=record,totals=totals,seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED zero-GT forecasts and rosters',len(units),flush=True)


def measure_forecasts():
    from scripts.a800_face_proxy_risk import truth

    rows = defaultdict(list)
    for f,h in read(OUT/'before_GT.json')['units'].items():
        pin = Path(f)
        z = read(pin)
        assert sha(pin)==h and not z['GT_open_attempts']
        d,v = z['key'].split('/')
        md = gaze.subset_metadata(parent.TARGET,v)
        label = truth(md,parent.TARGET,v)
        obs = {tuple(o):i for i,o in enumerate(md['videos'][v]['observations'])}
        data = pin.with_name('forecasts.json')
        assert sha(data)==z['forecasts']
        for t,q,k,c,y,*p in read(data):
            a = [float(y),int(label[q,obs[t,k]]),*p]
            rows[d,'ALL'].append(a)
            rows[d,parent.color.COLORS[c]].append(a)
    out = {}
    for (d,c),group in sorted(rows.items()):
        a = np.asarray(group)
        labels = a[:,1]==1
        out[f'{d}/{c}'] = {n:dict(n=len(a),positives=int(labels.sum()),teacher_brier=float(np.mean((p-a[:,0])**2)),
                                    GT_brier=float(np.mean((p-labels)**2)),GT_ap=average_precision(p,labels))
                            for n,p in zip(MODES[:3],a[:,2:].T,strict=True)}
    return out


def evaluate():
    result = official.evaluate(OUT,methods=METHODS,expected_units=8)
    metrics = result['metrics']['native']
    checks = {arm:{d:x[arm]['HOTA']-x['BASE']['HOTA']>=.15 and x['RIDGE_AT_BASE']['HOTA']>x['BASE']['HOTA']
                   for d,x in metrics.items()} for arm in ('RIDGE','RECURSIVE')}
    promote = any(all(a.values()) for a in checks.values())
    forecast = measure_forecasts()
    result.update(promote=promote,checks=checks,prequential=forecast,root=str(OUT))
    write(PUBLIC/(NAME+'.json'),result)
    rows = [[d,arm,m['HOTA'],m['HOTA']-x['BASE']['HOTA'],m['DetA'],m['DetRe'],m['AssA'],m['IDF1'],m['rows']]
            for d,x in metrics.items() for arm,m in x.items()]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# KITTI 已付整句的跨轨迹颜色校准',
        '保留四视频两方向的全部原整句答复。1,724 表达，10,456 个原付费地址、1,927,866 个视觉 token，新增教师和 GPU 均为零。'
        f'作用域扩展门槛通过情况为 {promote}。',
        table(['方向','方案','HOTA','较正式 F25','DetA','DetRe','AssA','IDF1','行数'],rows),
        table(['方向／颜色','读出','预报地址','GT 正例','对后续答复 Brier','事后 GT Brier','事后 GT AP'],[
            [scope,arm,*m.values()] for scope,x in forecast.items() for arm,m in x.items()]),
        f'生成墙钟 {result["generated_seconds"]:.2f} 秒，包含已封存像素直方图读取和半片因果复验。'
        f'官评及逐例归因用时 {result["eval_seconds"]:.2f} 秒，复算误差 0.0。生成 GT 打开零，四视频为 DEV，仅报点估计。',
        f'[预登记]({PROTOCOL.name}) · [逐色证据、逐方向切面及封存]({NAME}.json)',
    ])+'\n',encoding='utf-8')
    print('HOTA',{d:{a:round(m['HOTA'],6) for a,m in x.items()} for d,x in metrics.items()},checks,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
