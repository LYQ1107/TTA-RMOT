"""Allocate seats from current typed boxes only for literal class-and-side queries."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_complementary_side as parent
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_query_refresh import protected_projection,side_queries
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pcd_refresh_kitti_scope import data,hota
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_typed_halfspace_20261203'
OUT = full.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write
ARMS = ('GEOMETRY','WRONG','RECURSIVE','GEOM_AT_PARENT','PARENT_AT_GEOM')
FILL = set('a an the are is were be being which that located seen visible at on to in of side side_team positions positioned appear appearing'.split())


def scope(texts):
    rows = np.zeros((len(texts),2),int)
    for i,(text,valid) in enumerate(zip(texts,side_queries(texts),strict=True)):
        value = parse(text) if valid else None
        if value is None or value[1]!='location':
            continue
        normalized = set(re.findall('[a-z]+',value[2]))-FILL
        kind,noun_only = full.intent(' '.join(sorted(normalized)))
        if noun_only:
            rows[i] = (kind,1 if value[0]=='right' else -1)
    return rows


def choose(parent, obs, half, types, rules, protected, events):
    active = (rules[:,0,None]!=0) & (half[None,:]!=0)
    correct = (types[None,:]==rules[:,0,None]) & (half[None,:]==rules[:,1,None])
    wrong = (types[None,:]==rules[:,0,None]) & (half[None,:]==-rules[:,1,None])
    eligible = active & ~protected
    geometry = np.where(eligible,correct,parent)
    sham = np.where(eligible,wrong,parent)
    recursive = parent.copy()
    counts = np.ones((3,2,2),float)
    seen = set()
    indices = tuple((int(k),int(s==1)) for k,s in rules)
    for frame,ix in gaze.by_frame(obs).items():
        trusted = np.array([counts[k,b,0]>counts[k,b,1] for k,b in indices])
        recursive[:,ix] = np.where(trusted[:,None],geometry[:,ix],parent[:,ix])
        for q,col,y in events.get(frame,[]):
            address = (q,int(obs[col,1]))
            if not active[q,col] or correct[q,col]==parent[q,col] or address in seen:
                continue
            seen.add(address)
            k,s = indices[q]
            support = y if correct[q,col] else 1-y
            counts[k,s] += (support,1-support)
    return dict(GEOMETRY=geometry,WRONG=sham,RECURSIVE=recursive),len(seen),counts.tolist()


def contract():
    np.testing.assert_array_equal(scope(['automobiles are located to the left','white cars on the right',
                                         'pedestrians on the right','people walking to the right']),
                                  [[1,-1],[0,0],[2,1],[0,0]])
    obs = np.array([[0,1],[0,2],[1,1],[1,2]])
    b = np.zeros((1,4),bool)
    protect = np.array([[True,False,True,False]])
    r,n,_ = choose(b,obs,np.array([-1,-1,-1,-1]),np.ones(4,int),np.array([[1,-1]]),protect,{0:[(0,0,1.)]})
    assert n==1
    np.testing.assert_array_equal(r['RECURSIVE'],[[False,False,False,True]])
    np.testing.assert_array_equal(r['GEOMETRY'],[[False,True,False,True]])
    assert not r['WRONG'].any()
    print('PASS literal noun gate, held payments, and one-frame teacher delay',flush=True)


def one(case):
    guard = gaze.generation_guard()
    d,v,t,_ = full.location(case)
    out = OUT/d/v
    seal = out/'sealed.json'
    if seal.is_file():
        return read(seal)
    p = parent.OUT/'ORIGINAL'/d/v/'sealed.json'
    q = read(parent.OUT/'before_GT.json')
    assert not q['GT_open_attempts'] and sha(p)==q['units'][str(p.parent)]
    prev = read(p)
    task = next(x for x in prev['tasks'] if x['method']=='ORIGINAL_SIDE')
    src = full.independent.OUT/'units'/d/v/'sealed.json'
    assert sha(src)==read(full.independent.OUT/'before_GT.json')['units'][str(src.parent)]
    ledger = read(src)
    book = Path(ledger['book'])
    assert sha(book)==ledger['answers_sha'] and not ledger['GT_open_attempts']
    md = gaze.subset_metadata(t,v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    coords = {(int(f),int(tr)):k for k,(f,tr) in enumerate(obs)}
    by_track = {int(tr):np.flatnonzero(obs[:,1]==tr) for tr in np.unique(obs[:,1])}
    current = read(book)
    assert len(current)==ledger['calls']
    events,paid = defaultdict(list),defaultdict(list)
    for r in current:
        f,tr,qid,y = r['frame_id'],r['track_id'],qids[r['query_id']],r['probability']
        assert max(r['causal_frames'])<=f
        events[f].append((qid,coords[f,tr],y))
        paid[qid,tr].append((f,y))
    rule = scope([e['query_text'] for e in md['episodes']])
    types,_ = typed_candidates(bank)
    boxes = np.asarray([o.split(',')[2:6] for o in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as image:
        center = image.width/2
    half = np.where(boxes[:,0]+boxes[:,2]<=center,-1,np.where(boxes[:,0]>=center,1,0))
    base = gaze.mask_from_seal(Path(task['folder']),md)
    _,protect = gaze.live_masks(base,obs,paid,by_track)
    start = perf_counter()
    result,n,fit = choose(base,obs,half,types,rule,protect,events)
    middle = (int(obs[0,0])+int(obs[-1,0]))//2
    short = obs[:,0]<=middle
    check,_,_ = choose(base[:,short],obs[short],half[short],types[short],rule,protect[:,short],events)
    for arm in result:
        np.testing.assert_array_equal(check[arm],result[arm][:,short])
    rows = [e for e in gaze.metadata(t)['episodes'] if e['video_id']==v]
    assert [e['expression_id'] for e in rows]==list(qids)
    margins = gaze.margin_bank(t,gaze.PAIRS[d][0])
    raw = np.stack([margins[e['start']:e['stop']] for e in rows])
    geom = result['GEOMETRY']
    result['GEOM_AT_PARENT'] = protected_projection(operational_order(raw,geom,obs),base,protect,obs)
    result['PARENT_AT_GEOM'] = protected_projection(operational_order(raw,base,obs),geom,protect,obs)
    for f in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(result['GEOM_AT_PARENT'][:,f].sum(1),base[:,f].sum(1))
        np.testing.assert_array_equal(result['PARENT_AT_GEOM'][:,f].sum(1),geom[:,f].sum(1))
    assert not guard
    tasks,counts = [],{}
    for arm,pred in result.items():
        diff = pred!=base
        assert not diff[rule[:,0]==0].any() and not diff[protect].any()
        tasks.append(full.publish_prediction(out/arm,md,pred,d,arm))
        counts[arm] = [int((pred&~base).sum()),int((base&~pred).sum())]
    receipt = dict(parent=dict(task,method='PARENT'),new=tasks,scope=[e['expression_id'] for e,r in zip(md['episodes'],rule) if r[0]],
                   calls=len(current),tokens=full.independent_cost(ledger,book)['tokens'],edits=counts,vs_paid=n,
                   posteriors=fit,seconds=perf_counter()-start,ledger_sha256=sha(book),GT_open_attempts=0)
    write(seal,receipt)
    print(d,v,len(receipt['scope']),n,counts['GEOMETRY'],flush=True)
    return receipt


def generate():
    guard = gaze.generation_guard()
    contract()
    plan = full.OUT/'plan.json'
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(one,read(plan)['cases']))
    tasks = [t for u in units for t in u['new']]
    assert len(tasks)==40 and not guard and sum(len(u['scope']) for u in units)==116
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(pins=pins,tasks=tasks,units=units,plan_sha256=sha(plan),GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    manifest = read(p)
    assert not manifest['GT_open_attempts']
    for f,h in manifest['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    official = evaluate_many(manifest['tasks'],max_workers=20,use_cache=False)
    assert official['evaluated_tasks']==40 and not official['cache_hits']
    grouped,gate,lines = {},{},[]
    for d in ('C2','C5'):
        units = [u for u in manifest['units'] if u['parent']['pair']==d]
        active = {u['parent']['video']:set(u['scope']) for u in units}
        metrics = grouped[d] = {}
        for arm in ('PARENT',*ARMS):
            tasks = [u['parent'] if arm=='PARENT' else next(t for t in u['new'] if t['method']==arm) for u in units]
            m,_,error = full.run.cold.result(tasks)
            assert error==0
            part = np.stack([r for t in tasks for ident,_,_,r in data(t)
                             if ident.split('+',1)[1] in active[t['video']]])
            assert len(part)==58
            part[:,3]*=part[:,0]
            m['scope_hota'] = hota(part.sum(0))
            metrics[arm]=m
            lines.append([d,arm,*[m[k] for k in ('HOTA','scope_hota','DetA','AssA','TP50','FP50')]])
        b,g,w = (metrics[a] for a in ('PARENT','GEOMETRY','WRONG'))
        gate[d] = dict(native=g['HOTA']-b['HOTA'],scope=g['scope_hota']-b['scope_hota'],
                       native_vs_wrong=g['HOTA']-w['HOTA'],scope_vs_wrong=g['scope_hota']-w['scope_hota'],
                       rank_at_parent=metrics['GEOM_AT_PARENT']['HOTA']-b['HOTA'],
                       rank_at_geom=g['HOTA']-metrics['PARENT_AT_GEOM']['HOTA'])
    passed = all(min(a[k] for k in ('native','scope','native_vs_wrong','scope_vs_wrong'))>0 and
                 min(a['rank_at_parent'],a['rank_at_geom'])>=0 for a in gate.values())
    dest = full.run.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(before_GT=sha(p),official=official,metrics=grouped,gate=gate,passed=passed,
                                        units=manifest['units']))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 严格单类方位的因果人数分配',
        '全 KITTI 两个源各四个 DEV 视频。保护所有旧付费地址，保留不适用或跨中线框的原决定。'
        '40 份新预测先封存后无缓存 TrackEval，HOTA 复算误差为 0.0。',
        table(['方向','方法','HOTA','58 条适用查询 HOTA','DetA','AssA','TP@.5','FP@.5'],lines),
        table(['方向','视频','适用查询','不同句–轨迹教师证据','原调用','视觉 token','读出和输出秒'],
              [[u['parent']['pair'],u['parent']['video'],len(u['scope']),u['vs_paid'],u['calls'],u['tokens'],u['seconds']]
               for u in manifest['units']]),
        f'事前门槛通过 {passed}。新模型和教师调用均为零。',
        f'[预登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(gate,passed,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','report'))
    globals()[cli.parse_args().phase]()
