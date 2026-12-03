"""Test sealed gait evidence in complete KITTI tracking with no new visual call."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_articulated_motion as obs_probe
from scripts import a800_face_cardinality_containment as frame
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_articulated_motion_replay_20261203'
OUT = obs_probe.OUT.with_name(NAME)
REPORT = obs_probe.REPORT.with_name(NAME)
common,gaze,read,write,sha,compact = frame.common,frame.gaze,frame.read,frame.write,frame.sha,frame.compact
ARMS = ('GAIT','RAW_MATCHED','SHAM_MATCHED','GAIT_AT_BASE')


def query_rows(queries):
    from scripts.a800_face_kitti_stationary_foot import queries_by_motion

    roster = {}
    for (group,kind),pairs in queries_by_motion(queries).items():
        if kind!=2:
            continue
        for q,query in pairs:
            text = query['query_text']
            tag = parse(text)
            if re.search(r'\b(left|right)\b',text,re.I) and not (tag and tag[1]=='location'):
                continue
            side = (-1 if tag[0]=='left' else 1) if tag and tag[1]=='location' else 0
            roster[q] = (1 if group=='moving' else -1,side)
    return roster


def sustained(obs,values):
    seen = {}
    answer = np.zeros(len(obs),bool)
    for i,(f,t) in enumerate(obs):
        if np.isfinite(values[i]):
            seen[int(f),int(t)] = values[i]>=2.
            answer[i] = sum(seen.get((f-l,t),False) for l in range(4))>=3
    return answer


def decode(obs,base,raw,protection,sides,values,labels):
    output = {a:base.copy() for a in ARMS}
    move = sustained(obs,values)
    eligible = 0
    counts = defaultdict(int)
    for ix in gaze.by_frame(obs).values():
        ix = ix[np.isfinite(values[ix])]
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        if len(ix)<2:
            continue
        permuted = np.roll(move[ix],-1)
        for q,(sign,side) in labels.items():
            c = np.flatnonzero(~protection[q,ix] & ((side==0)|(sides[ix]==side)))
            if len(c)<2:
                continue
            j = ix[c]
            state,rank = base[q,j],raw[q,j]
            genuine = move[j]
            controls = permuted[c]
            agreement = sign*rank>0.
            free = (state!=(sign>0))&agreement
            actual = free&genuine
            count = int(actual.sum())
            eligible += 1
            counts['cross_supported'] += int(genuine.sum())
            aligned_rank = np.argsort(np.argsort(-sign*rank,kind='stable'),kind='stable')
            sham_order = 2.*controls+(len(rank)-aligned_rank)/len(rank)
            for a,order in (('GAIT',None),('RAW_MATCHED',sign*rank),('SHAM_MATCHED',sham_order)):
                if a=='GAIT':
                    chosen = actual
                else:
                    masked = np.where(free,order,-np.inf)
                    chosen = np.argsort(np.argsort(-masked,kind='stable'),kind='stable')<count
                output[a][q,j[chosen]] = sign>0
                assert int((output[a][q,j]!=state).sum())==count
            level = np.argsort(np.argsort(-rank,kind='stable'),kind='stable')
            priority = (len(rank)-level)/len(rank)+2.*state+3.*sign*(genuine&agreement)
            kept = np.argsort(np.argsort(-priority,kind='stable'),kind='stable')<state.sum()
            output['GAIT_AT_BASE'][q,j] = kept
            assert kept.sum()==state.sum()
    return output,dict(eligible_lists=eligible,**counts)


def contract():
    obs = np.array([(f,t) for f in range(5) for t in (1,2,3)])
    scores = np.tile([3.,.2,5.],5)
    scores[0] = .2
    old = np.tile([False,True,False],5)[None]
    freeze = np.tile([False,False,True],5)[None]
    raw = np.tile([.5,.1,.4],5)[None]
    out,_ = decode(obs,old,raw,freeze,np.zeros(len(obs),int),scores,{0:(1,0)})
    assert not out['GAIT'][0,6] and out['GAIT'][0,9] and out['GAIT'][0,12]
    assert out['GAIT_AT_BASE'][0,9] and not out['GAIT_AT_BASE'][0,10]
    assert not out['GAIT'][freeze].any()
    for arm,x in out.items():
        prefix,_ = decode(obs[:12],old[:,:12],raw[:,:12],freeze[:,:12],np.zeros(12,int),scores[:12],{0:(1,0)})
        np.testing.assert_array_equal(x[:,:12],prefix[arm])
    print('PASS causal sustained evidence, exact counts and protected candidates',flush=True)


def unit(item, *, output=OUT, decoder=decode):
    path,h,pins = item
    p = Path(path)
    begin = perf_counter()
    guard = gaze.generation_guard()
    assert sha(p)==h
    old = read(p)
    assert not old['GT_open_attempts']
    d,v,_,target,md,obs,base,source = frame.archive.bank(old['unit'])
    sensor = pins[v]
    f = Path(sensor['sensor'])
    assert sha(f)==sensor['sensor_sha']
    values = np.full(len(obs),np.nan)
    for index,value in read(f)['rows'].items():
        values[int(index)] = value
    protected = lock_rows(obs,base.shape,old['paid'])
    _,side = frame.geometry(target,md['videos'][v],obs)
    track = frame.archive.full.independent.primary.case_table()[d,v]
    q = Path(track['temporal_queries'])
    assert sha(q)==track['temporal_queries_sha256']
    queries = read(q)['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
    labels = query_rows(queries)
    preds,stats = decoder(obs,base,source,protected,side,values,labels)
    k = obs[:,0]<=(obs[0,0]+obs[-1,0])//2
    head,_ = decoder(obs[k],base[:,k],source[:,k],protected[:,k],side[k],values[k],labels)
    for a,x in preds.items():
        np.testing.assert_array_equal(x[:,k],head[a])
        np.testing.assert_array_equal(x[protected],base[protected])
    root = output/'units'/d/v
    ref = old['unit']['task']
    names = {'BASE':ref}
    stored = {sha256(np.packbits(base)).digest():ref}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
    for a,x in preds.items():
        key = sha256(np.packbits(x)).digest()
        if key not in stored:
            stored[key] = compact.save_mask(root/a,md,x.ravel(),card,a,ref)
        names[a] = stored[key]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=names,source={path:h,str(f):sha(f),str(q):sha(q)},
         audit=dict(queries=len(base),tokens=old['unit']['tokens'],calls=old['unit']['calls'],scope=stats,
                    source_flow=str(f),source_margin=old['unit'],query_rows=labels,
                    seconds=perf_counter()-begin)))


def generate(*, out=OUT, produce=unit, validate=contract, protocol=REPORT.with_name(NAME+'_PROTOCOL.md')):
    validate()
    guard = gaze.generation_guard()
    clock = perf_counter()
    p = common.oracle_archive.OUT/'before_GT.json'
    before = read(p)
    f = obs_probe.OUT/'plan.json'
    p2 = obs_probe.OUT/'before_GT.json'
    assert not before['GT_open_attempts'] and read(p2)['plan']==sha(f)
    assert not read(p2)['GT_open_attempts']
    cases = read(f)['cases']
    jobs = [(path,h,cases) for path,h in sorted(before['plans'].items())
            if Path(path).parent.name in ('C2','C5')]
    assert len(jobs)==8
    with ProcessPoolExecutor(8) as pool:
        pins = dict(pool.map(produce,jobs))
    assert not guard
    write(out/'before_GT.json',dict(units=pins,sources={str(a):sha(a) for a in (p,f,p2,protocol)},
         totals=dict(calls=10456,tokens=1927866,queries=1724),
         GT_open_attempts=0,seconds=perf_counter()-clock))
    print('SEALED 8 full KITTI predictions',flush=True)


def signal_diagnosis(task):
    from scripts.a800_face_proxy_risk import truth

    p,h = task
    assert sha(Path(p))==h
    seal = read(Path(p))
    u = seal['audit']
    assert sha(Path(u['source_flow']))==seal['source'][u['source_flow']]
    d,v,_,target,md,obs,_,raw = frame.archive.bank(u['source_margin'])
    y = truth(md,target,v)
    raw_values = read(Path(u['source_flow']))['rows']
    grades = np.full(len(obs),np.nan)
    for j,z in raw_values.items():
        grades[int(j)] = z
    strong = sustained(obs,grades)
    sums = defaultdict(lambda:np.zeros(4))
    coverage = defaultdict(lambda:np.zeros(3,dtype=int))
    for ix in gaze.by_frame(obs).values():
        ix = ix[np.isfinite(grades[ix])]
        if not len(ix):
            continue
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        for q,(sig,_) in u['query_rows'].items():
            q = int(q)
            key = 'moving' if sig==1 else 'still'
            z = y[q,ix]
            coverage[key] += [int(z.sum()),int((z&strong[ix]).sum()),len(ix)]
            if 0<z.sum()<len(z):
                rows = (grades[ix]*sig,np.roll(grades[ix],-1)*sig,raw[q,ix])
                s = [obs_probe.prior.probe.auc(z,r) for r in rows]
                sums[key] += [1.,*s]
    return f'{d}/{v}',dict(signal={a:k.tolist() for a,k in sums.items()},
                           coverage={a:k.tolist() for a,k in coverage.items()})


def evaluate():
    ans = common.evaluate(OUT,methods=ARMS,expected_units=8)
    p = OUT/'before_GT.json'
    with ProcessPoolExecutor(8) as pool:
        dx = dict(pool.map(signal_diagnosis,read(p)['units'].items()))
    scores = ans['metrics']['native']
    rows = []
    for d,s in scores.items():
        for method,x in s.items():
            edits = [[v for v in z[method]] for key,z in ans['fixed_match_edits'].items()
                     if key.startswith(f'native/{d}/') and method in z]
            row = np.sum(edits,axis=0).tolist() if edits else [0]*4
            rows.append([d,method,x['HOTA'],x['HOTA']-s['BASE']['HOTA'],x['DetA'],x['AssA'],x['IDF1'],x['rows'],*row])
    gate = all(s['GAIT']['HOTA']>=s['BASE']['HOTA']+.25
               and s['GAIT']['HOTA']>max(s[a]['HOTA'] for a in ('RAW_MATCHED','SHAM_MATCHED'))
               and s['GAIT_AT_BASE']['HOTA']>s['BASE']['HOTA'] for s in scores.values())
    data = []
    for d in scores:
        for scope in ('moving','still'):
            groups = [r for k,r in dx.items() if k.startswith(d+'/')]
            total = np.sum([r['signal'].get(scope,[0]*4) for r in groups],axis=0)
            obs = np.sum([r['coverage'].get(scope,[0]*3) for r in groups],axis=0)
            rates = (total[1:]/total[0]).tolist() if total[0] else [None]*3
            data.append([d,scope,*obs.tolist(),int(total[0]),*rates])
    write(REPORT.with_suffix('.json'),dict(ans,gate=gate,signal_diagnosis=dx))
    text = [
        '# KITTI 独立腿部运动证据的跟踪结果',
        f'全八个方向–视频和 1,724 条方向–表达。联合门槛 {gate}。预测先封存，官评复算误差 0.0。',
        table(['方向','方案','HOTA','差值','DetA','AssA','IDF1','行数','增真','撤真','增假','撤假'],rows),
        table(['方向','范围','受支持真行','强动作真行','受支持候选','混合列表',
               '光流 AUROC','错配 AUROC','原 margin AUROC'],data),
        '原封存光流复用，无新增模型、教师、GPU 和生成 GT 打开。KITTI 四视频仅报点估计。'
        '头半片复放逐位相同。用于动静证据的开发诊断，完整端到端时延未在本轮重测。',
        f'[预登记]({NAME}_PROTOCOL.md) · [图像与冻结教师探针]({obs_probe.NAME}.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gate,rows,data,flush=True)


def support():
    """Attribute the opportunities for a moving-person addition, offline only."""
    from scripts.a800_face_proxy_risk import truth

    gate = OUT/'official_receipts.json'
    before = OUT/'before_GT.json'
    assert read(gate)['predictions']==sha(before) and read(gate)['exact_recompute_error']==0
    p = common.oracle_archive.OUT/'before_GT.json'
    registered = {(Path(f).parent.name,Path(f).stem):(f,h) for f,h in read(p)['plans'].items()}
    sums = defaultdict(lambda:np.zeros((4,2),int))
    for f,h in read(before)['units'].items():
        assert sha(Path(f))==h
        seal = read(Path(f))
        d,v = seal['key'].split('/')
        a,b = registered[d,v]
        assert sha(Path(a))==b and seal['source'][a]==b
        u = read(Path(a))
        _,_,_,target,md,obs,base,raw = frame.archive.bank(u['unit'])
        y = truth(md,target,v)
        f = seal['audit']['source_flow']
        assert sha(Path(f))==seal['source'][f]
        values = np.full(len(obs),np.nan)
        for j,x in read(Path(f))['rows'].items():
            values[int(j)] = x
        protected = lock_rows(obs,base.shape,u['paid'])
        known = np.isfinite(values)
        strong = sustained(obs,values)
        _,sides = frame.geometry(target,md['videos'][v],obs)
        for q,(sign,side) in seal['audit']['query_rows'].items():
            if sign!=1:
                continue
            q = int(q)
            proposed = strong&~base[q]&((side==0)|(sides==side))
            possible = known&~protected[q]&((side==0)|(sides==side))
            offered = np.zeros(len(obs),bool)
            for cols in gaze.by_frame(obs).values():
                if int(possible[cols].sum())>=2:
                    offered[cols] = possible[cols]
            masks = (proposed,proposed&~protected[q],proposed&offered,proposed&offered&(raw[q]>0))
            sums[d] += np.asarray([[int(mask.sum()),int((mask&y[q]).sum())] for mask in masks])
    summary = {d:r.tolist() for d,r in sums.items()}
    p = REPORT.with_suffix('.json')
    result = read(p)
    result['posthoc_moving_support'] = summary
    write(p,result)
    table_rows = [[d,name,*r] for d,rows in summary.items() for name,r in zip(
        ('强动作且未入选','去除付费保护','同帧至少两个合格候选','再加源 margin 正值保护'),rows,strict=True)]
    extra = ('\n\n## 补入范围的事后诊断\n\n'
             '只对 moving 行人的正式漏选候选计算。以下分层在封存和官评完成后额外统计，'
             '不改预测和晋级门槛。\n\n'
             +table(['方向','约束累加','候选行','其中匹配真行'],table_rows))
    m = REPORT.with_suffix('.md')
    m.write_text(m.read_text().split('\n\n## 补入范围的事后诊断')[0]+extra+'\n',encoding='utf-8')
    print(summary,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate','support'))
    globals()[parser.parse_args().phase]()
