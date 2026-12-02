"""Give the same literal type-and-side readout to the fitted KD baselines."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_typed_halfspace as half
from scripts import a800_face_kitti_halfspace_rank as rank_check
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts import a800_face_visual_budget_dominance as budget
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_typed_halfspace_fair_20261203'
OUT = half.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write
ARMS = ('SOFT_KD','POOLED')
LEVELS = ('NEAR','FULL')


def paid_mask(rows, obs, ids, *, control=False):
    first = {}
    for row in rows:
        q = row['request'] if control else row
        k = ids[q['query_id']],q['track_id']
        f = q['frame_id']
        assert max(row['causal_frames'])<=f
        first[k] = min(first.get(k,f),f)
    protect = np.zeros((len(ids),len(obs)),bool)
    for tr in np.unique(obs[:,1]):
        ix = np.flatnonzero(obs[:,1]==tr)
        for q in range(len(ids)):
            if (q,tr) in first:
                protect[q,ix] = obs[ix,0]>=first[q,tr]
    return protect


def one(job):
    guard = gaze.generation_guard()
    u,main_unit,controls,main_pin = job
    d,v = u['direction'],u['video']
    root = OUT/d/v
    done = root/'sealed.json'
    if done.is_file():
        return read(done)
    md = gaze.subset_metadata('KITTI-V2',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    texts = [e['query_text'] for e in md['episodes']]
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    rules = half.scope(texts)
    assert [e['expression_id'] for e,rule in zip(md['episodes'],rules) if rule[0]]==main_unit['scope']
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],dtype=float)
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        midline = im.width/2
    side = np.where(boxes[:,0]+boxes[:,2]<=midline,-1,np.where(boxes[:,0]>=midline,1,0))
    types,_ = typed_candidates(bank)
    use = (rules[:,0,None]!=0) & (side[None,:]!=0)
    supported = (rules[:,0,None]==types[None,:]) & (rules[:,1,None]==side[None,:])
    task = next(t for t in main_unit['new'] if t['method']=='GEOMETRY')
    dest = Path(task['folder'])
    assert sha(dest/'predictions_seal.json')==main_pin
    main = gaze.mask_from_seal(dest,md)
    natural = gaze.mask_from_seal(Path(main_unit['parent']['folder']),md)
    prior = rank_check.joint.OUT/'prior'/d/v
    prior_reg = read(rank_check.joint.OUT/'priors.json')
    prior_pin = read(prior/'sealed.json')
    assert not prior_reg['GT_open_attempts'] and prior_reg['units'][str(prior)]==sha(prior/'sealed.json')
    assert sha(prior/'order.npy')==prior_pin['order']
    main_order = operational_order(np.load(prior/'order.npy',mmap_mode='r'),main,obs)
    main_ref = full.independent.OUT/'units'/d/v/'sealed.json'
    ledger = read(main_ref)
    book = Path(ledger['book'])
    assert sha(main_ref)==prior_pin['input'] and sha(book)==main_unit['ledger_sha256']==ledger['answers_sha']
    main_protect = paid_mask(read(book),obs,ids)
    np.testing.assert_array_equal(main,np.where(use & ~main_protect,supported,natural))
    assert u['main_calls']==main_unit['calls'] and u['main_tokens']==main_unit['tokens']
    tasks,references,costs,moved = [],[],{},{}

    def publish(name,value):
        tasks.append(full.publish_prediction(root/name,md,value,d,name))

    for view,rv in u['views'].items():
        for level,tag in zip(LEVELS,(rv['tag'],'FULL'),strict=True):
            f = budget.kd.OUT/'units'/tag/d/v
            p = f/'sealed.json'
            assert sha(p)==controls[str(f)]
            stamp = read(p)
            cfg = stamp['outputs'][view]
            assert not stamp['GT_open_attempts'] and cfg['steps']==4800 and cfg['features']==9352
            answers = f/view/'answers.json'
            assert sha(answers)==cfg['answers_sha']
            values = read(answers)
            calls = len(values)
            tokens = sum(a['answer']['visual_tokens'] for a in values)
            assert (calls,tokens)==tuple(rv['options'][tag])
            assert calls>=main_unit['calls'] and tokens>=main_unit['tokens']
            protect = paid_mask(values,obs,ids,control=True)
            costs[f'{level}_{view}'] = [calls,tokens]
            originals = {a['method']:a for a in stamp['tasks']}
            for method in ARMS:
                original = originals[f'{tag}_{view}_{method}']
                label = f'{level}_{view}_{method}'
                where = Path(original['folder'])
                rival = gaze.mask_from_seal(where,md)
                new = np.where(use & ~protect,supported,rival)
                np.testing.assert_array_equal(new[protect],rival[protect])
                references.append(dict(original,method=label+'_RAW'))
                publish(label,new)
                if level=='NEAR' and view=='FACE':
                    order = np.load(where/'causal_scores.npy',mmap_mode='r')
                    np.testing.assert_array_equal(order>0,rival)
                    adjusted = operational_order(order,new,obs)
                    x = project_framewise(main_order,new,obs)
                    y = project_framewise(adjusted,main,obs)
                    publish('MAIN_AT_'+label,x)
                    publish(label+'_AT_MAIN',y)
                    moved[label] = [int((x!=main)[main_protect].sum()),int((y!=new)[protect].sum())]
    assert not guard
    z = dict(main=dict(task,method='MAIN'),tasks=tasks,refs=references,cost=costs,
             main_cost=[u['main_calls'],u['main_tokens']],paid_countswap_changes=moved,GT_open_attempts=0)
    write(done,z)
    return z


def generate():
    guard = gaze.generation_guard()
    reg = budget.OUT/'before_score.json'
    z = read(reg)
    main = half.OUT/'before_GT.json'
    a = read(main)
    k = budget.kd.OUT/'before_GT.json'
    b = read(k)
    assert z['opponents']==sha(k) and not any(x['GT_open_attempts'] for x in (z,a,b))
    keyed = {(x['parent']['pair'],x['parent']['video']):x for x in a['units']}
    work = []
    for row in z['units']:
        address = row['direction'],row['video']
        if address not in keyed:
            continue
        u = keyed[address]
        f = next(t['folder'] for t in u['new'] if t['method']=='GEOMETRY')
        work.append((row,u,b['units'],a['pins'][f]))
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(one,work))
    tasks = [t for u in units for t in u['tasks']]
    assert len(tasks)==96 and len(units)==8 and not guard
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(tasks=tasks,units=units,pins=pins,parents={str(p):sha(p) for p in (reg,main,k)},
                                   GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    seal = read(p)
    assert not seal['GT_open_attempts'] and all(h==sha(Path(k)) for k,h in seal['parents'].items())
    for f,h in seal['pins'].items():
        assert h==sha(Path(f)/'predictions_seal.json')
    official = evaluate_many(seal['tasks'],max_workers=22,use_cache=False)
    assert not official['cache_hits'] and official['evaluated_tasks']==96
    results,summary,rows,matched,cost,changed = {},{},[],[],[],[]
    for d in ('C2','C5'):
        units = [u for u in seal['units'] if u['main']['pair']==d]
        tasks = [t for u in units for t in [u['main'],*u['tasks'],*u['refs']]]
        metrics = {name:full.run.cold.result([x for x in tasks if x['method']==name]) for name in sorted({x['method'] for x in tasks})}
        assert all(err==0 for _,_,err in metrics.values())
        m = {name:a for name,(a,_,_) in metrics.items()}
        results[d]=m
        native = m['MAIN']['HOTA']
        summary[d] = dict(main=native)
        for level in LEVELS:
            labels = [f'{level}_{view}_{arm}' for view in budget.kd.VIEWS for arm in ARMS]
            summary[d][level.lower()+'_delta'] = native-max(m[a]['HOTA'] for a in labels)
            for name in labels:
                rows.append([d,name,m[name+'_RAW']['HOTA'],m[name]['HOTA'],native-m[name]['HOTA']])
        for arm in ARMS:
            name = 'NEAR_FACE_'+arm
            matched.append([d,name,m['MAIN_AT_'+name]['HOTA']-m[name]['HOTA'],native-m[name+'_AT_MAIN']['HOTA']])
            changed.append([d,name,*np.sum([u['paid_countswap_changes'][name] for u in units],axis=0).tolist()])
        cost.append([d,'MAIN',*np.sum([u['main_cost'] for u in units],axis=0).tolist()])
        for name in sorted(units[0]['cost']):
            cost.append([d,name,*np.sum([u['cost'][name] for u in units],axis=0).tolist()])
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(before_GT=sha(p),official=official,metrics=results,summary=summary,
                                      countmatched=matched,cost=cost,paid_countswap_changes=changed))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 给满收敛对照相同的类型与半空间信息',
        '八个方向–视频，保持 KD 的 9352 维、4,800 步、固定候选和已封存付费证据。原生同信息结果在 96 份全部新预测封存后无缓存官评，HOTA 复算误差为 0.0。',
        table(['方向','对照','原对照 HOTA','同信息对照 HOTA','主方案减同信息对照'],rows),
        table(['方向','主 HOTA','主减最近档最强','主减满额最强'],[[d,*s.values()] for d,s in summary.items()]),
        table(['方向','最近双视野对照','固定对照人数的排名差','固定主方法人数的排名差'],matched),
        table(['方向','对照','交换时改动主原付费保护','交换时改动对照原付费保护'],changed),
        table(['方向','观察流','调用','视觉 token'],cost),
        '人数交换单列为排序诊断。零新增教师、训练或 GPU。',
        f'[对照定义]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(summary,matched,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('generate','report'))
    globals()[cli.parse_args().phase]()
