"""Compare fixed counts using the published parent's actual continuous order."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_joint_clock as joint
from scripts import a800_face_kitti_typed_halfspace as half
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_query_refresh import protected_projection
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_typed_halfspace_rank_20261203'
OUT = half.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write


def project(unit):
    guard = gaze.generation_guard()
    p = unit['parent']
    d,v = p['pair'],p['video']
    geo = next(a for a in unit['new'] if a['method']=='GEOMETRY')
    t = 'KITTI-V2'
    md = gaze.subset_metadata(t,v)
    obs = np.asarray(md['videos'][v]['observations'])
    ref = full.independent.OUT/'units'/d/v/'sealed.json'
    reg = read(full.independent.OUT/'before_GT.json')
    assert not reg['GT_open_attempts'] and reg['units'][str(ref.parent)]==sha(ref)
    pinned = read(ref)
    book = Path(pinned['book'])
    assert sha(book)==unit['ledger_sha256']==pinned['answers_sha']
    prior = joint.OUT/'prior'/d/v
    prior_pin = prior/'sealed.json'
    r = read(prior_pin)
    master = read(joint.OUT/'priors.json')
    assert not master['GT_open_attempts'] and master['units'][str(prior)]==sha(prior_pin)
    assert r['input']==sha(ref) and r['order']==sha(prior/'order.npy') and not r['GT_open_attempts']
    same_order = np.load(prior/'order.npy',mmap_mode='r')
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    paid = defaultdict(list)
    for a in read(book):
        assert max(a['causal_frames'])<=a['frame_id']
        paid[qids[a['query_id']],a['track_id']].append((a['frame_id'],a['probability']))
    masks = [gaze.mask_from_seal(Path(ref['folder']),md) for ref in (p,geo)]
    tracks = {int(tr):np.flatnonzero(obs[:,1]==tr) for tr in np.unique(obs[:,1])}
    _,protect = gaze.live_masks(masks[0],obs,paid,tracks)
    np.testing.assert_array_equal(masks[0][protect],masks[1][protect])
    order = [operational_order(same_order,m,obs) for m in masks]
    tasks = []
    for name,i,j in [('GEOM_AT_PARENT',1,0),('PARENT_AT_GEOM',0,1)]:
        pred = protected_projection(order[i],masks[j],protect,obs)
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(pred[:,ix].sum(1),masks[j][:,ix].sum(1))
        np.testing.assert_array_equal(pred[protect],masks[j][protect])
        assert not guard
        tasks.append(full.publish_prediction(OUT/d/v/name,md,pred,d,name))
    return dict(parent=p,geometry=geo,new=tasks,order=r['order'],GT_open_attempts=0)


def generate():
    guard = gaze.generation_guard()
    p = half.OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts']
    for f,h in z['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(project,z['units']))
    tasks = [t for u in units for t in u['new']]
    assert len(tasks)==16 and not guard
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)] = sha(f/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(tasks=tasks,units=units,pins=pins,source_sha256=sha(p),GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts'] and z['source_sha256']==sha(half.OUT/'before_GT.json')
    for f,h in z['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    eval_record = evaluate_many(z['tasks'],max_workers=16,use_cache=False)
    assert not eval_record['cache_hits'] and eval_record['evaluated_tasks']==16
    original = read(full.run.PUBLIC/(half.NAME+'.json'))
    results,rows = {},[]
    for d in ('C2','C5'):
        arms = original['metrics'][d]
        n = {k:arms[k]['HOTA'] for k in ('PARENT','GEOMETRY')}
        for key in ('GEOM_AT_PARENT','PARENT_AT_GEOM'):
            tasks = [t for t in z['tasks'] if (t['pair'],t['method'])==(d,key)]
            assert len(tasks)==4
            m,_,error = full.run.cold.result(tasks)
            assert error==0
            n[key]=m['HOTA']
        n['rank_at_parent'] = n['GEOM_AT_PARENT']-n['PARENT']
        n['rank_at_geom'] = n['GEOMETRY']-n['PARENT_AT_GEOM']
        rows.append([d,*n.values()])
        results[d]=n
    passed = bool(original['passed'] and all(min(n['rank_at_parent'],n['rank_at_geom'])>=0 for n in results.values()))
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(before_GT=sha(p),passed=passed,metrics=results,official=eval_record))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 半空间分组与父方案原排序的两向人数比较',
        '两种名单的组内顺序均使用封存 F25 模型的实际连续分。保留几何与原方法的原生预测，各自人数匹配。'
        '16 份投影先封存后评测，官方 HOTA 复算误差 0.0。',
        table(['方向','父 HOTA','几何 HOTA','几何排序配父人数','父排序配几何人数','固定父人数差','固定几何人数差'],rows),
        f'强父排序的晋级门槛通过 {passed}。覆盖两个源全部四个 DEV 视频。',
        f'[复核登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(results,passed,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('generate','report'))
    globals()[cli.parse_args().phase]()
