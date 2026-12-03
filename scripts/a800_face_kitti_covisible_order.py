"""Rank under fixed quotas using causal wins only between co-visible tracks."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_paraphrase_pool as prior
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_covisible_order_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
gaze,archive,compact,read,write,sha = prior.gaze,prior.archive,prior.compact,prior.read,prior.write,prior.sha
common, fair = prior.common, prior.fair
MODES = ('NOW','INDIVIDUAL','PAIR','SHUFFLED','ADAPT')
PAIRS = ('MAIN_AT_POOL','POOL_AT_MAIN')
ARMS = ('POOL','VOTE_CONTEXT',*(mode+'__'+pair for mode in MODES for pair in PAIRS))
DECAY = 2**(-1/10.)


@dataclass
class History:
    frame: int
    ids: np.ndarray
    votes: np.ndarray
    edges: np.ndarray
    percentiles: np.ndarray
    exposures: np.ndarray


def forecast(frame, ids, scores, old):
    comparisons = .5+.5*np.sign(scores[:,:,None]-scores[:,None,:])
    current = comparisons.mean(2)
    votes = np.zeros_like(comparisons)
    mass = np.zeros((len(ids),len(ids)),float)
    totals = np.zeros_like(current)
    occurrences = np.zeros(len(ids),float)
    if old is not None and old.frame==frame-1:
        _, i, j = np.intersect1d(ids,old.ids,assume_unique=True,return_indices=True)
        if len(i):
            dest,origin = np.ix_(i,i),np.ix_(j,j)
            votes[:,dest[0],dest[1]] = old.votes[:,origin[0],origin[1]]*DECAY
            mass[dest] = old.edges[origin]*DECAY
            totals[:,i] = old.percentiles[:,j]*DECAY
            occurrences[i] = old.exposures[j]*DECAY
    common_past = (mass.sum(1)>np.diag(mass))
    pair = np.divide(votes,mass[None],out=comparisons.copy(),where=mass[None]>0).mean(2)
    individual = np.divide(totals,occurrences[None],out=current.copy(),where=occurrences[None]>0)
    state = History(frame,ids,votes+comparisons,mass+1.,totals+current,occurrences+1.)
    return current, individual, pair, common_past, state


def decode(obs, types, groups, raw, sources, locked, answers):
    output = {m+'__'+p:sources[p.split('_AT_')[1]].copy() for m in MODES for p in PAIRS}
    events = {s:defaultdict(list) for s in sources}
    for s,tape in answers.items():
        for f,q,t,y in tape:
            events[s][f].append((q,t,y))
    calibration = {s:{(k,g):prior.Reliability() for k in (1,2) for g in (False,True)} for s in sources}
    state,stats = {},{s:Counter() for s in sources}
    for f,cols in gaze.by_frame(obs).items():
        feedback = {}
        for kind in (1,2):
            ix = cols[types[cols]==kind]
            if not len(ix):
                continue
            ids = obs[ix,1]
            position = {int(t):j for j,t in enumerate(ids)}
            freeze = locked[:,ix]
            native = {s:m[:,ix] for s,m in sources.items()}
            for side in sources:
                key = side,kind
                current,past,pair,eligible,state[key] = forecast(f,ids,raw[side][:,ix],state.get(key))
                wrong = current.copy()
                ordered = np.flatnonzero(eligible)
                ordered = ordered[np.argsort(ids[ordered],kind='stable')]
                wrong[:,ordered] = np.roll(pair[:,ordered],1,axis=1)
                weight = np.array([[calibration[side][kind,g].weight(t) for t in ids] for g in (False,True)])
                mixed = current+weight[groups.astype(np.int8)]*(pair-current)
                context = 2.*native[side]
                rank = {'NOW':current,'INDIVIDUAL':.5*(current+past),'PAIR':.5*(current+pair),
                        'SHUFFLED':.5*(current+wrong),'ADAPT':mixed}
                other = 'POOL' if side=='MAIN' else 'MAIN'
                for name,r in rank.items():
                    score = context+r
                    selected = prior.pick(score,native[other],freeze)
                    np.testing.assert_array_equal(selected.sum(1),native[other].sum(1))
                    np.testing.assert_array_equal(selected[freeze],native[other][freeze])
                    # The anchor must reproduce its own source's entire roster.
                    np.testing.assert_array_equal(prior.pick(score,native[side],freeze),native[side])
                    output[f'{name}__{side}_AT_{other}'][:,ix] = selected
                feedback[key] = (position,current,past,pair,mixed,eligible)
                stats[side].update(observations=len(ids),common_past=int(eligible.sum()),
                                   weight_sum=float(weight.sum()),weights=weight.size,
                                   adapted_weights=int((weight!=.5).sum()))
        track_type = {int(obs[k,1]):int(types[k]) for k in cols}
        for side,by_frame in events.items():
            for q,t,y in by_frame.get(f,()):
                kind = track_type[t]
                positions,a,b,c,w,eligible = feedback[side,kind]
                j = positions[t]
                if eligible[j] and calibration[side][kind,bool(groups[q])].update(t,a[q,j],c[q,j],y):
                    stats[side].update(checks=1,now_sq=float((a[q,j]-y)**2),
                        individual_sq=float((b[q,j]-y)**2),pair_sq=float((c[q,j]-y)**2),adapt_sq=float((w[q,j]-y)**2))
    return output,{s:dict(x) for s,x in stats.items()}


def contract():
    ids = np.array([1,2])
    _,_,_,_,old = forecast(1,ids,np.array([[1.,0.]]),None)
    current,individual,pair,common,_ = forecast(2,np.array([1,2,3]),np.array([[0.,1.,2.]]),old)
    np.testing.assert_allclose(current,[[1./6, .5, 5./6]])
    np.testing.assert_allclose(individual,[[.75,.25,5./6]])
    np.testing.assert_allclose(pair,[[.5,1./6,5./6]])
    np.testing.assert_array_equal(common,[True,True,False])
    # Missing a frame erases the co-visible edge, including the diagonal history.
    a,b,c,d,_ = forecast(3,ids,np.array([[0.,1.]]),old)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(a,c)
    assert not d.any()
    # One trajectory's tertile may change on arrival of new peers with no change
    # to the existing co-visible pair.
    a,b,c,_,_ = forecast(2,np.array([1,2,7]),np.array([[1.,0.,2.]]),old)
    np.testing.assert_array_equal(a,c)
    assert not np.array_equal(a,b)
    print('PASS cohort-conditioned Borda, fallback, true co-visibility and restart after a gap',flush=True)


def phase_inputs(path,pin):
    p = Path(path)
    assert sha(p)==pin
    old = read(p)
    assert not old['GT_open_attempts'] and all(sha(Path(f))==h for f,h in old['inputs'].items())
    d,v = old['key'].split('/')
    historical = read(next(Path(f) for f in old['inputs'] if Path(f).parent.name==d and Path(f).stem==v))
    _,_,_,_,md,obs,base,margin = archive.bank(historical['unit'])
    pool = fair.source_mask(old['tasks']['POOL'],old['pins']['POOL'],md)
    pscore = np.load(next(Path(f) for f in old['inputs'] if Path(f).name=='causal_scores.npy'),mmap_mode='r')
    book = read(next(Path(f) for f in old['inputs'] if Path(f).name=='answers.json'))
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    events = fair.book_events(book,ids,control=True)
    tapes = {'MAIN':[(f,q,t,p) for f,q,t,_,p in historical['paid']],
             'POOL':[(f,q,t,p) for f,rows in events.items() for q,t,p in rows]}
    protect = prior.lock_rows(obs,base.shape,[r[:3] for r in tapes['MAIN']])
    protect |= fair.fair.paid_mask(book,obs,ids,control=True)
    types,_ = prior.typed_candidates(md['videos'][v])
    groups = np.asarray([query_group(q['query_text'])[0] in ('moving','still','direction') for q in md['episodes']])
    return old,d,v,md,obs,types,groups,{'MAIN':margin,'POOL':pscore},{'MAIN':base,'POOL':pool},protect,tapes


def generate_unit(item):
    guard = gaze.generation_guard()
    start = perf_counter()
    f,pin = item
    old,d,v,md,obs,types,groups,raw,base,locked,tapes = phase_inputs(f,pin)
    outcome,stats = decode(obs,types,groups,raw,base,locked,tapes)
    cutoff = (int(obs[0,0])+int(obs[-1,0]))//2
    keep = obs[:,0]<=cutoff
    short, _ = decode(obs[keep],types[keep],groups,{k:a[:,keep] for k,a in raw.items()},
                      {k:a[:,keep] for k,a in base.items()},locked[:,keep],
                      {s:[r for r in tape if r[0]<=cutoff] for s,tape in tapes.items()})
    tasks = {a:old['tasks'][a] for a in ('BASE','POOL')}
    tasks['VOTE_CONTEXT'] = old['tasks']['MAJORITY']
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    cache = {sha256(np.packbits(a).tobytes()).digest():tasks[k] for k,a in (('BASE',base['MAIN']),('POOL',base['POOL']))}
    for mode,bits in outcome.items():
        np.testing.assert_array_equal(bits[:,keep],short[mode])
        b = sha256(np.packbits(bits).tobytes()).digest()
        if b not in cache:
            cache[b] = compact.save_mask(root/mode,md,bits.ravel(),card,mode,tasks['BASE'])
        tasks[mode] = cache[b]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:pin},audit=dict(
        cost=old['audit']['cost'],ranks=stats,seconds=perf_counter()-start)))


def generate():
    contract()
    guard = gaze.generation_guard()
    start = perf_counter()
    p = prior.OUT/'before_GT.json'
    source = read(p)
    assert len(source['units'])==8 and not source['GT_open_attempts']
    inputs = sorted(source['units'].items())
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_unit,inputs))
    prereg = common.PUBLIC/(NAME+'_PROTOCOL.md')
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(q):sha(q) for q in (p,prereg)},
         GT_open_attempts=0,totals=dict(units=8,episodes=1724),seconds=perf_counter()-start))
    print('SEALED',len(units),flush=True)


def capacity(item):
    from scripts.a800_face_proxy_risk import truth

    file,pin = item
    p = Path(file)
    sealed = read(p)
    assert sha(p)==pin and not sealed['GT_open_attempts']
    f,h = next(iter(sealed['source'].items()))
    _,d,v,md,obs,types,groups,_,base,locked,_ = phase_inputs(f,h)
    target = 'KITTI-V2'
    y = truth(md,target,v)
    labels = ('NOW__MAIN_AT_POOL','INDIVIDUAL__MAIN_AT_POOL','PAIR__MAIN_AT_POOL',
              'SHUFFLED__MAIN_AT_POOL','ADAPT__MAIN_AT_POOL','POOL')
    chosen = {a:fair.source_mask(sealed['tasks'][a],sealed['pins'][a],md) for a in labels}
    pool = base['POOL']
    total = {'ALL':Counter(),'MOTION':Counter(),'OTHER':Counter()}
    for scope,rows in total.items():
        q = np.flatnonzero(np.ones(len(y),bool) if scope=='ALL' else groups if scope=='MOTION' else ~groups)
        for ix in gaze.by_frame(obs).values():
            p = np.ix_(q,ix)
            gold,ref = y[p],pool[p]
            rows['truth'] += int(gold.sum())
            cap = np.minimum(gold.sum(1),ref.sum(1))
            rows['quota_cap'] += int(cap.sum())
            by_type, by_lock = np.zeros(len(q),int),np.zeros(len(q),int)
            for kind in (1,2):
                s = np.ix_(q,ix[types[ix]==kind])
                t,z,l = y[s],pool[s],locked[s]
                by_type += np.minimum(t.sum(1),z.sum(1))
                by_lock += (t&z&l).sum(1)+np.minimum((t&~l).sum(1),(z&~l).sum(1))
            assert (by_lock<=by_type).all() and (by_type<=cap).all()
            rows['class_cap'] += int(by_type.sum())
            rows['lock_cap'] += int(by_lock.sum())
            for a,m in chosen.items():
                hit = (m[p]&gold).sum(1)
                assert (hit<=by_lock).all()
                rows[a] += int(hit.sum())
    return f'{d}/{v}',{k:dict(x) for k,x in total.items()}


def report():
    r = common.evaluate(OUT,methods=ARMS,expected_units=8)
    p = OUT/'before_GT.json'
    with ProcessPoolExecutor(8) as pool:
        cap = dict(pool.map(capacity,read(p)['units'].items()))
    comparisons,gates,scores,bounds = [], {}, [], []
    for d,group in r['metrics']['native'].items():
        h = {a:x['HOTA'] for a,x in group.items()}
        for name,row in group.items():
            scores.append([d,name,*[row[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')]])
        for m in MODES:
            at_p = h[m+'__MAIN_AT_POOL']
            orig = at_p-h['POOL']
            reverse = h['BASE']-h[m+'__POOL_AT_MAIN']
            neg = [at_p-h[a+'__MAIN_AT_POOL'] for a in ('NOW','INDIVIDUAL','SHUFFLED')]
            comparisons.append([d,m,at_p,orig,reverse,*neg])
            if m in ('PAIR','ADAPT'):
                gates[d+'/'+m] = orig>0 and reverse>0 and min(neg)>0
        for scope in ('ALL','MOTION','OTHER'):
            counts = Counter()
            for addr,rows in cap.items():
                if addr.startswith(d+'/'):
                    counts.update(rows[scope])
            t,c,k,l = (counts[a] for a in ('truth','quota_cap','class_cap','lock_cap'))
            actual = counts['NOW__MAIN_AT_POOL']
            bounds.append([d,scope,t,t-c,c-k,k-l,l-actual,actual,counts['PAIR__MAIN_AT_POOL'],
                           counts['ADAPT__MAIN_AT_POOL'],counts['POOL']])
    overview = []
    for address,entry in r['audits'].items():
        for side,counts in entry['ranks'].items():
            n = counts.get('checks',0)
            losses = [counts.get(x,0.)/n if n else '—' for x in ('now_sq','individual_sq','pair_sq','adapt_sq')]
            overview.append([address,side,counts['observations'],counts.get('common_past',0),
                             counts.get('adapted_weights',0),n,*losses,*entry['cost'][side]])
    r.update(gate=gates,capacities=cap,comparisons=comparisons)
    write(REPORT.with_suffix('.json'),r)
    doc = [
        '# KITTI 按共现身份对排序',
        '两个方向全部 1,724 表达，沿用两方原候选、实际教师账本和各自原生预测。'
        '只在同类候选、原选中组内交换顺序。固定各局部人数及双方付费保护。'
        '半视频因果前缀逐位通过。预测封存后独立官方评测，HOTA 复算误差 0.0。',
        f'联合晋级 {gates}。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50','行数'],scores),
        table(['方向','方法','主配 pooled HOTA','同 pooled 人数主差','同正式人数主差',
               '相对 NOW','相对 INDIVIDUAL','相对 SHUFFLED'],comparisons),
        '【ORACLE，仅诊断】以下真匹配人数分解基于封存后固定 IoU .5 一对一标签。'
        '各列是固定池化人数时的约束差值及实际命中，分别核算名额、类别、联合保护和剩余排序空间。',
        table(['方向','切面','可匹配观测','总人数损失','类别人数损失','付费保护损失','剩余排序漏选',
               'NOW 命中','PAIR 命中','ADAPT 命中','POOL 命中'],bounds),
        table(['单元','排序来源','观测','真共现','非初始权重','反馈身份','当前 Brier','单人历史 Brier',
               '同框历史 Brier','递归 Brier','原调用','视觉 token'],overview),
        f"生成 {r['generated_seconds']:.2f} 秒，独立官评及归因 {r['eval_seconds']:.2f} 秒。"
        '新增教师、模型推理及 GPU 时间均为 0。四个 KITTI DEV 视频报告点估计。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gates,comparisons,bounds,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('contract','generate','report'))
    globals()[parser.parse_args().phase]()
