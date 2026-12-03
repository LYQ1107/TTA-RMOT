"""Replay an incompatible-query contrast on the complete KITTI candidate bank."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_cardinality_containment as previous
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_null_contrast_20261203'
OUT = previous.OUT.with_name(NAME)
REPORT = previous.REPORT.with_name(NAME)
common, gaze, archive = previous.common, previous.gaze, previous.archive
read, write, sha, compact = previous.read, previous.write, previous.sha, previous.compact
ARMS = ('RAW_FIXED','NULL_FIXED','SHAM_FIXED','RAW_AT_NULL','NULL_JOINT','ADAPT_JOINT')
DIRECTIONS = ('C2','C5')
DECAY = 2**(-1/10)


def iqr(value,axis=None,omit=False):
    quantile = np.nanquantile if omit else np.quantile
    a,b = quantile(value,[.25,.75],axis=axis)
    return np.maximum(b-a,1.)


def null_witness(raw,ids,frame,memory):
    signal = np.median(raw-np.median(raw,axis=1,keepdims=True),axis=0)
    if len(ids)>1 and len(raw)>=2:
        for j,t in enumerate(ids):
            past,value = memory.get(t,(-2,0.))
            if past==frame-1:
                signal[j] = DECAY*value+(1.-DECAY)*signal[j]
            memory[t] = frame,signal[j]
    else:
        return np.zeros(len(ids))
    return np.clip(signal/iqr(signal),-1.,1.)


def ranked(score,valid,k):
    order = np.argsort(-np.where(valid,score,-np.inf),axis=1,kind='stable')
    return np.argsort(order,axis=1,kind='stable') < k[:,None]


def cutoff(raw,valid,k):
    values = np.sort(np.where(valid,raw,-np.inf),axis=1)[:,::-1]
    i = np.arange(len(raw))
    n = valid.sum(1)
    left = values[i,np.maximum(k,1)-1]
    right = values[i,np.minimum(k,n-1)]
    return np.where(k==0,values[:,0]+.5,np.where(k==n,values[i,n-1]-.5,.5*(left+right)))


def adjusted_count(raw,modified,cut,valid,k):
    diff = ((modified>cut[:,None])&valid).sum(1)-((raw>cut[:,None])&valid).sum(1)
    return np.clip(k+diff,0,valid.sum(1))


class Feedback:
    def __init__(self):
        self.total = np.zeros(2)
        self.own = defaultdict(lambda:np.zeros(2))
        self.seen = set()
        self.error = np.zeros(3)

    def weight(self,ids):
        residual = self.total-np.asarray([self.own[t] for t in ids])
        return np.clip((4.+residual[:,0])/(8.+residual[:,1]),0.,1.)

    def observe(self,q,t,raw,amended,adapt,y):
        if (q,t) not in self.seen:
            self.seen.add((q,t))
            step = amended-raw
            stats = np.array([(y-raw)*step,step*step])
            self.total += stats
            self.own[t] += stats
            self.error += np.square(np.asarray([raw,amended,adapt])-y)


def decode(obs,types,qtype,source,base,locks,tape):
    result = {a:base.copy() for a in ARMS}
    memory,calibration = {}, {k:Feedback() for k in (1,2)}
    events = defaultdict(list)
    for f,q,t,_,p in tape:
        events[f].append((q,t,p))
    qids = {k:np.flatnonzero(qtype==k) for k in (1,2)}
    history, stats = {},Counter()
    previous_frame = -2
    for f,indices in gaze.by_frame(obs).items():
        next_history = {}
        for kind in (1,2):
            wanted = qids[kind]
            nulls = qids[3-kind]
            cols = indices[types[indices]==kind]
            cols = cols[np.argsort(obs[cols,1],kind='stable')]
            ids = obs[cols,1]
            if len(cols)<2 or len(nulls)<2 or not len(wanted):
                continue
            bias = null_witness(source[np.ix_(nulls,cols)],ids,f,memory)
            all_free = ~locks[np.ix_(wanted,cols)]
            rows = wanted[all_free.sum(1)>=2]
            if not len(rows):
                continue
            ix = np.ix_(rows,cols)
            valid = ~locks[ix]
            own = base[ix]
            k = (own&valid).sum(1)
            raw = source[ix]/iqr(np.where(valid,source[ix],np.nan),axis=1,omit=True)[:,None]
            null = raw-bias
            sham = raw-np.roll(bias,1)
            cut = cutoff(raw,valid,k)
            moved = adjusted_count(raw,null,cut,valid,k)
            raw_p, null_p = expit(raw), expit(null)
            adapt = raw_p+(null_p-raw_p)*calibration[kind].weight(ids)
            move_adapt = adjusted_count(raw_p,adapt,expit(cut),valid,k)
            arms = dict(RAW_FIXED=(raw,k),NULL_FIXED=(null,k),SHAM_FIXED=(sham,k),
                        RAW_AT_NULL=(raw,moved),NULL_JOINT=(null,moved),ADAPT_JOINT=(adapt,move_adapt))
            for name,(rank,count) in arms.items():
                chosen = ranked(rank,valid,count)
                np.testing.assert_array_equal(chosen.sum(1),count)
                result[name][ix] = chosen | (own&~valid)
            next_history[kind] = ({int(q):i for i,q in enumerate(rows)},
                                  {int(t):j for j,t in enumerate(ids)},valid,raw_p,null_p,adapt)
            stats.update(lists=len(rows),supported_candidates=int(valid.sum()),
                         fixed_exchanges=int((result['NULL_FIXED'][ix]!=result['RAW_FIXED'][ix]).sum())//2,
                         null_ups=int(np.maximum(moved-k,0).sum()),null_downs=int(np.maximum(k-moved,0).sum()),
                         adapt_ups=int(np.maximum(move_adapt-k,0).sum()),adapt_downs=int(np.maximum(k-move_adapt,0).sum()))
        for q,t,y in events.get(f,()):
            kind = int(qtype[q])
            if f!=previous_frame+1 or kind not in history:
                continue
            rows,tr,valid,raw_p,null_p,adapt = history[kind]
            if q in rows and t in tr and valid[rows[q],tr[t]]:
                at = rows[q],tr[t]
                calibration[kind].observe(q,t,raw_p[at],null_p[at],adapt[at],y)
        history = next_history
        previous_frame = f
    errors = {k:dict(n=len(v.seen),sq=v.error.tolist()) for k,v in calibration.items()}
    return result,dict(stats),errors


def contract():
    raw = np.array([[2.,.3,-1.],[1.,1.,3.],[0.,0.,0.]])
    keep = np.ones_like(raw,bool)
    k = np.array([0,2,3])
    np.testing.assert_array_equal(adjusted_count(raw,raw,cutoff(raw,keep,k),keep,k),k)
    np.testing.assert_array_equal(ranked(raw,keep,k)[1],[True,False,True])
    memory = {}
    a = null_witness(np.array([[1.,3.],[101.,103.]]),[7,9],0,memory)
    b = null_witness(np.array([[1.,-3.],[101.,97.]]),[7,9],1,memory)
    c = null_witness(np.array([[1.,-3.],[101.,97.]]),[7,9],3,memory)
    assert a[0]<0 and b[0]<0 and c[0]>0
    estimate = Feedback()
    estimate.observe(4,7,.2,.8,.5,1.)
    assert estimate.weight([7,9])[0]==.5 and estimate.weight([7,9])[1]>.5
    print('PASS stable top-k, ties, gap reset, negative control and leave-identity-out weights',flush=True)


def unit(item):
    f,pin = item
    guard = gaze.generation_guard()
    start = perf_counter()
    p = Path(f)
    old = read(p)
    assert sha(p)==pin and not old['GT_open_attempts']
    origin = old['unit']
    d,v,_,target,md,obs,base,raw = archive.bank(origin)
    assert target=='KITTI-V2' and d in DIRECTIONS
    types, _ = typed_candidates(md['videos'][v])
    qtype = np.asarray([intent(e['query_text'])[0] for e in md['episodes']])
    tape = old['paid']
    protection = lock_rows(obs,base.shape,tape)
    output,stats,feedback = decode(obs,types,qtype,raw,base,protection,tape)
    cut = (int(obs[0,0])+int(obs[-1,0]))//2
    early = obs[:,0]<=cut
    head,*_ = decode(obs[early],types[early],qtype,raw[:,early],base[:,early],protection[:,early],
                    [a for a in tape if a[0]<=cut])
    root = OUT/'units'/d/v
    ref = origin['task']
    tasks = {'BASE':ref}
    seen = {sha256(np.packbits(base)).digest():ref}
    identity = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    for a,decision in output.items():
        np.testing.assert_array_equal(decision[:,early],head[a])
        np.testing.assert_array_equal(decision[protection],base[protection])
        h = sha256(np.packbits(decision)).digest()
        if h not in seen:
            seen[h] = compact.save_mask(root/a,md,decision.ravel(),identity,a,ref)
        tasks[a] = seen[h]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:pin},audit=dict(
        queries=len(base),calls=origin['calls'],tokens=origin['tokens'],
        seconds=perf_counter()-start,scope=stats,feedback=feedback)))


def generate():
    contract()
    guard = gaze.generation_guard()
    clock = perf_counter()
    src = common.oracle_archive.OUT/'before_GT.json'
    old = read(src)
    cohort = [(p,h) for p,h in sorted(old['plans'].items()) if Path(p).parent.name in DIRECTIONS]
    assert len(cohort)==8 and old['GT_open_attempts']==0
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,cohort))
    totals = Counter()
    for f in units:
        u = read(Path(f))['audit']
        totals.update({k:u[k] for k in ('queries','calls','tokens')})
    assert not guard and totals['calls']==10456
    protocol = REPORT.with_name(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sources={str(src):sha(src),str(protocol):sha(protocol)},
          totals=dict(totals),seconds=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED',len(units),dict(totals),flush=True)


def diagnosis(item):
    from scripts.a800_face_proxy_risk import truth

    f,pin = item
    p = Path(f)
    assert sha(p)==pin
    r = read(p)
    d,v = r['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    masks = {a:common.fair.source_mask(t,r['pins'][a],md) for a,t in r['tasks'].items()}
    old = masks['BASE']
    texts = [q['query_text'] for q in md['episodes']]
    scopes = {a:np.asarray([query_group(t)[0]==a for t in texts]) for a in ('moving','still','direction')}
    scopes['side'] = np.asarray([x is not None and x[1]=='location' for x in map(parse,texts)])
    scopes['broad'] = np.asarray([intent(t)[1] for t in texts])
    scopes['all'] = np.ones(len(texts),bool)
    edits = {}
    for scope,keep in scopes.items():
        z,b = y[keep],old[keep]
        edits[scope] = {}
        for a,x in masks.items():
            add,remove = x[keep]&~b, ~x[keep]&b
            edits[scope][a] = [int((add&z).sum()),int((add&~z).sum()),
                               int((remove&z).sum()),int((remove&~z).sum())]
    return r['key'],dict(edits=edits,**r['audit'])


def evaluate():
    comparisons = [('NULL_FIXED','RAW_FIXED'),('NULL_FIXED','SHAM_FIXED'),
                   ('NULL_JOINT','BASE'),('ADAPT_JOINT','BASE')]
    result = common.evaluate(OUT,methods=ARMS,expected_units=8,comparisons=comparisons)
    metrics = result['metrics']['native']
    source = OUT/'before_GT.json'
    seal = read(source)
    with ProcessPoolExecutor(8) as pool:
        diagnostics = dict(pool.map(diagnosis,seal['units'].items()))
    report_rows, scopes, checks = [],[],[]
    gates = {a:all(metrics[d][a]['HOTA']>=metrics[d]['BASE']['HOTA']+.25
                  and metrics[d]['NULL_FIXED']['HOTA']>max(metrics[d][n]['HOTA'] for n in ('RAW_FIXED','SHAM_FIXED'))
                  for d in DIRECTIONS) for a in ('NULL_JOINT','ADAPT_JOINT')}
    for d in DIRECTIONS:
        rows = [x for k,x in diagnostics.items() if k.startswith(d+'/')]
        for a in ('BASE',*ARMS):
            x = metrics[d][a]
            edits = np.asarray([r['edits']['all'][a] for r in rows]).sum(0)
            report_rows.append([d,a,x['HOTA'],x['HOTA']-metrics[d]['BASE']['HOTA'],x['DetA'],x['AssA'],
                                x['IDF1'],x['rows'],*edits.tolist()])
        for a in ARMS:
            for s in ('side','moving','still','direction','broad'):
                scopes.append([d,a,s,*np.asarray([r['edits'][s][a] for r in rows]).sum(0).tolist()])
        for kind in ('1','2'):
            n = sum(x['feedback'][kind]['n'] for x in rows)
            sq = np.asarray([x['feedback'][kind]['sq'] for x in rows]).sum(0)
            checks.append([d,kind,n,*((sq/n).tolist() if n else [None]*3)])
    formal = 45.16985835044164
    macros = {a:formal+sum(metrics[d][a]['HOTA']-metrics[d]['BASE']['HOTA'] for d in DIRECTIONS)/6 for a in ARMS}
    write(REPORT.with_suffix('.json'),dict(result,diagnostics=diagnostics,gates=gates,conditional_macro=macros,
          before_GT=sha(source),totals=seal['totals'],seconds=seal['seconds'],GT_open_attempts=0,new_teacher_calls=0))
    memo = [
        '# KITTI 候选偏差的互斥查询对照',
        'C2/C5 的八个完整单元。所有封存预测使用同样候选和付费账本，生成 GT 打开为 0。'
        f'判定 {gates}。换入两向的条件宏详见机器文件，正式六向基准为 {formal:.6f}。',
        table(['方向','方案','HOTA','差','DetA','AssA','IDF1','输出行','增真','增假','减真','减假'],report_rows),
        table(['方向','方案','表达范围','增真','增假','减真','减假'],scopes),
        table(['方向','类别','先验独立问答','原分 Brier','纠偏 Brier','递归 Brier'],checks),
        f'各方向继承 5,228 个原问答。八单元合计 {seal["totals"]["tokens"]:,} 个视觉位置，'
        f'生成及独立前缀校验用时 {seal["seconds"]:.2f} 秒。无新模型、教师或 GPU 调用。'
        '官评及候选级匹配在封存之后独立完成。四视频只给点估计。',
        f'[事前登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(memo)+'\n',encoding='utf-8')
    print(gates,macros,[(r[0],r[1],r[3]) for r in report_rows],flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
