"""Apply necessary spatial evidence and exact sibling witnesses to compound queries."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_halfspace_fair as fair
from scripts import a800_face_kitti_motion_witness as motion
from scripts import a800_face_kitti_typed_halfspace as half
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_query_refresh import protected_projection
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pcd_refresh_kitti_scope import data,hota
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_compound_halfspace_20261203'
OUT = half.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write
ARMS = ('VETO','SIBLING','FACTOR','WRONG')
PROJECTIONS = ('FACTOR_AT_PARENT','PARENT_AT_FACTOR')


def clauses(texts):
    tags = list(map(predicate,texts))
    literal = half.scope(texts)
    by = defaultdict(list)
    for q,k in enumerate(tags):
        if k:
            by[k].append(q)
    result = {}
    for q,tag in enumerate(tags):
        parsed = parse(texts[q])
        if not tag or literal[q,0] or parsed is None or parsed[1]!='location':
            continue
        side = parsed[0]
        pos = 'position:'+side
        if pos not in tag:
            continue
        kind = 1 if 'vehicle' in tag else 2
        residual = tag-{pos}
        extras = residual-{'vehicle','car','person'}
        if not extras:
            continue
        result[q] = (kind,-1 if side=='left' else 1,by.get(residual,[]),'stationary' in extras,
                     kind==1 and extras=={'moving'})
    return result


def decode(base, protected, side, kinds, moving, route):
    output = {a:base.copy() for a in ARMS}
    receipts = {}
    for q,(kind,desired,siblings,stationary,vehicle_motion) in route.items():
        alien = kinds!=kind
        still_false = moving if stationary else np.zeros_like(moving)
        contradiction = alien | (side==-desired) | still_false
        allowed = ~(alien | still_false) & (side==desired)
        exact = base[siblings].all(0) if siblings else np.zeros_like(allowed)
        corroborated = exact | (moving if vehicle_motion else False)
        veto = base[q] & ~contradiction
        alternatives = (veto,veto | (allowed & exact),veto | (allowed & corroborated),
                        (base[q] & ~(alien | still_false | (side==desired))) |
                        (~(alien | still_false) & (side==-desired) & corroborated))
        for arm,z in zip(ARMS,alternatives,strict=True):
            output[arm][q] = np.where(protected[q],base[q],z)
        receipts[q] = [int((allowed & exact & ~protected[q] & ~base[q]).sum()),
                       int((allowed & corroborated & ~exact & ~protected[q] & ~base[q]).sum())]
    return output,receipts


def contract():
    phrases = ['white cars on the left','white cars','vehicles on the left','cars moving on the right',
               'parked cars on the right','cars left of pedestrians']
    c = clauses(phrases)
    assert set(c)=={0,3,4} and c[0][2]==[1] and c[3][-1] and c[4][-2]
    p = np.zeros((6,4),bool)
    p[1] = [True,True,True,True]
    p[4] = [True,True,True,True]
    protected = np.zeros_like(p)
    protected[4,0] = True
    s,k,m = np.array([-1,1,0,1]),np.array([1,1,1,2]),np.array([False,True,False,True])
    a,_ = decode(p,protected,s,k,m,c)
    np.testing.assert_array_equal(a['FACTOR'][0],[True,False,False,False])
    np.testing.assert_array_equal(a['FACTOR'][3],[False,True,False,False])
    np.testing.assert_array_equal(a['FACTOR'][4],[True,False,True,False])
    assert not a['SIBLING'][3].any() and not a['VETO'][0].any()
    print('PASS exact sibling, type and half-space conjunction, unknown motion and paid protection',flush=True)


def load_motion(v,obs):
    m = read(motion.OUT/'before_GT.json')
    receipt,key = m['motion'][v]
    receipt = Path(receipt)
    assert not m['GT_open_attempts'] and sha(receipt)==key
    seal = read(receipt)
    p = receipt.with_name('evidence.npz')
    assert not seal['GT_open_attempts'] and sha(p)==seal['sha256']
    with np.load(p) as z:
        np.testing.assert_array_equal(obs,z['obs'])
        confirmed = z['confirmed'][1] & np.isfinite(z['signal']).all(0)
    return confirmed,key


def witnesses(v,bank,obs):
    team,_ = typed_candidates(bank)
    boxes = np.asarray([s.split(',')[2:6] for s in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as image:
        center = image.width/2
    side = np.where(boxes[:,0]+boxes[:,2]<=center,-1,np.where(boxes[:,0]>=center,1,0))
    moving,key = load_motion(v,obs)
    return side,team,moving,key


def one(unit,source):
    guard = gaze.generation_guard()
    parent = next(t for t in unit['new'] if t['method']=='GEOMETRY')
    d,v = parent['pair'],parent['video']
    out = OUT/d/v
    receipt = out/'sealed.json'
    if receipt.exists():
        return read(receipt)
    root = Path(parent['folder'])
    assert sha(root/'predictions_seal.json')==source['pins'][str(root)]
    md = gaze.subset_metadata('KITTI-V2',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    texts = [e['query_text'] for e in md['episodes']]
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    route = clauses(texts)
    side,team,moving,key = witnesses(v,bank,obs)
    prior = fair.rank_check.joint.OUT/'prior'/d/v
    prior_pin = read(prior/'sealed.json')
    reg = read(fair.rank_check.joint.OUT/'priors.json')
    assert not reg['GT_open_attempts'] and sha(prior/'sealed.json')==reg['units'][str(prior)]
    assert sha(prior/'order.npy')==prior_pin['order']
    src = full.independent.OUT/'units'/d/v/'sealed.json'
    ref = read(src)
    book = Path(ref['book'])
    assert sha(src)==prior_pin['input'] and sha(book)==ref['answers_sha']==unit['ledger_sha256']
    protected = fair.paid_mask(read(book),obs,ids)
    base = gaze.mask_from_seal(root,md)
    start = perf_counter()
    candidates,evidence = decode(base,protected,side,team,moving,route)
    first_half = obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
    preview,_ = decode(base[:,first_half],protected[:,first_half],side[first_half],team[first_half],moving[first_half],route)
    for mode,mask in candidates.items():
        np.testing.assert_array_equal(mask[:,first_half],preview[mode])
    proposal = candidates['FACTOR']
    order = np.load(prior/'order.npy',mmap_mode='r')
    candidates[PROJECTIONS[0]] = protected_projection(operational_order(order,proposal,obs),base,protected,obs)
    candidates[PROJECTIONS[1]] = protected_projection(operational_order(order,base,obs),proposal,protected,obs)
    for ix in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(candidates[PROJECTIONS[0]][:,ix].sum(1),base[:,ix].sum(1))
        np.testing.assert_array_equal(candidates[PROJECTIONS[1]][:,ix].sum(1),proposal[:,ix].sum(1))
    tasks,changes = [],{}
    outside = sorted(set(range(len(texts)))-route.keys())
    assert not guard
    for a,b in candidates.items():
        np.testing.assert_array_equal(b[protected],base[protected])
        np.testing.assert_array_equal(b[outside],base[outside])
        tasks.append(full.publish_prediction(out/a,md,b,d,a))
        changes[a] = [int((b & ~base).sum()),int((base & ~b).sum())]
    z = dict(parent=dict(parent,method='PARENT'),tasks=tasks,calls=unit['calls'],tokens=unit['tokens'],
             affected=[e['expression_id'] for i,e in enumerate(md['episodes']) if i in route],
             siblings=sum(bool(r[2]) for r in route.values()),changes=changes,motion=key,
             evidence=np.array(list(evidence.values()),int).reshape(-1,2).sum(0).tolist(),
             seconds=perf_counter()-start,GT_open_attempts=0)
    write(receipt,z)
    print(d,v,len(route),z['siblings'],z['evidence'],z['changes']['FACTOR'],flush=True)
    return z


def generate():
    guard = gaze.generation_guard()
    contract()
    src = half.OUT/'before_GT.json'
    source = read(src)
    assert not source['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(one,source['units'],[source]*len(source['units'])))
    tasks = [t for u in units for t in u['tasks']]
    assert len(tasks)==48 and not guard
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(parent_sha256=sha(src),tasks=tasks,units=units,pins=pins,GT_open_attempts=0))


def sliced(tasks, scopes):
    r = np.stack([a for t in tasks for ident,_,_,a in data(t) if ident.split('+',1)[1] in scopes[t['video']]])
    r[:,3]*=r[:,0]
    return hota(r.sum(0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and z['parent_sha256']==sha(half.OUT/'before_GT.json')
    for f,h in z['pins'].items():
        assert h==sha(Path(f)/'predictions_seal.json')
    official = evaluate_many(z['tasks'],max_workers=20,use_cache=False)
    assert not official['cache_hits'] and official['evaluated_tasks']==48
    all_rows,outcomes,cost,gate = [],{},[],{}
    for d in ('C2','C5'):
        units = [u for u in z['units'] if u['parent']['pair']==d]
        tasks = [t for u in units for t in [u['parent'],*u['tasks']]]
        scopes = {u['parent']['video']:set(u['affected']) for u in units}
        values = {}
        for a in ('PARENT',*ARMS,*PROJECTIONS):
            ts = [t for t in tasks if t['method']==a]
            assert len(ts)==4
            m,_,error = full.run.cold.result(ts)
            assert error==0
            m['affected'] = sliced(ts,scopes)
            values[a] = m
            all_rows.append([d,a,*[m[k] for k in ('HOTA','affected','DetA','AssA','IDF1','TP50','FP50')]])
        b,c,w = (values[n] for n in ('PARENT','FACTOR','WRONG'))
        gate[d] = dict(native=c['HOTA']-b['HOTA'],scope=c['affected']-b['affected'],
                       wrong=c['HOTA']-w['HOTA'],rank_at_parent=values[PROJECTIONS[0]]['HOTA']-b['HOTA'],
                       rank_at_factor=c['HOTA']-values[PROJECTIONS[1]]['HOTA'])
        outcomes[d]=values
        cost.extend([[d,u['parent']['video'],len(u['affected']),u['siblings'],*u['evidence'],u['calls'],u['tokens'],u['seconds']]
                     for u in units])
    passed = all(min(v['native'],v['scope'])>0 and min(v['rank_at_parent'],v['rank_at_factor'])>=0 for v in gate.values())
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(official=official,before_GT=sha(p),outcomes=outcomes,gate=gate,passed=passed,
                                     costs=cost,units=z['units']))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 合取查询的必要几何条件与同谓词证据',
        '两源四视频，共 48 份新预测封存后无缓存官评。全部 HOTA 复算误差为 0.0。'
        '过去已付费的格、未适用的句子和原候选身份保持。',
        table(['方向','读出','HOTA','适用句 HOTA','DetA','AssA','IDF1','TP@.5','FP@.5'],all_rows),
        table(['方向','视频','适用句','有精确同谓词句','同谓词补入','运动额外补入','原付费调用','原视觉 token','解码和输出秒'],cost),
        table(['方向','原生差','适用切面差','相对错侧差','固定父人数排序差','固定新人数排序差'],
              [[d,*v.values()] for d,v in gate.items()]),
        f'预注册晋级结果为 {passed}。本试验无新教师调用、训练或 GPU。端到端原图时间另测。',
        f'[方案登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(gate,passed,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
