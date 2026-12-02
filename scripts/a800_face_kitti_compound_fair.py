"""Compare sealed compound readouts under the same information and fixed counts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_compound_halfspace as compound
from scripts import a800_face_kitti_halfspace_fair as fair

NAME = 'face_kitti_compound_fair_20261203'
OUT = compound.OUT.with_name(NAME)
gaze,read,sha,write = fair.gaze,fair.read,fair.sha,fair.write
full,budget = fair.full,fair.budget


def entry(address, inputs, pins):
    guard = gaze.generation_guard()
    d,v = address
    costs,proposal,comparisons = inputs
    root = OUT/d/v
    receipt = root/'sealed.json'
    if receipt.exists():
        return read(receipt)
    md = gaze.subset_metadata('KITTI-V2',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    route = compound.clauses([e['query_text'] for e in md['episodes']])
    side,team,moving,witness_pin = compound.witnesses(v,bank,obs)
    assert witness_pin==proposal['motion']
    assert [q for q,i in ids.items() if i in route]==proposal['affected']

    def load(row, hashes):
        path = Path(row['folder'])
        assert sha(path/'predictions_seal.json')==hashes[str(path)]
        return gaze.mask_from_seal(path,md)

    task = next(t for t in proposal['tasks'] if t['method']=='FACTOR')
    main = load(task,pins['main'])
    parent = load(proposal['parent'],pins['half'])
    prior = fair.rank_check.joint.OUT/'prior'/d/v
    prior_pin = read(prior/'sealed.json')
    assert pins['order'][str(prior)]==sha(prior/'sealed.json')
    assert sha(prior/'order.npy')==prior_pin['order']
    ledger = full.independent.OUT/'units'/d/v/'sealed.json'
    info = read(ledger)
    book = Path(info['book'])
    assert sha(ledger)==prior_pin['input'] and sha(book)==info['answers_sha']
    main_paid = fair.paid_mask(read(book),obs,ids)
    expected,_ = compound.decode(parent,main_paid,side,team,moving,route)
    np.testing.assert_array_equal(main,expected['FACTOR'])
    order = fair.operational_order(np.load(prior/'order.npy',mmap_mode='r'),main,obs)
    tasks,changed,refs = [],{},[dict(task,method='MAIN')]
    half_arms = {t['method']:t for t in comparisons['tasks']}
    raw_arms = {t['method']:t for t in comparisons['refs']}
    spans = gaze.by_frame(obs)

    def publish(label,mask):
        assert not guard
        tasks.append(full.publish_prediction(root/label,md,mask,d,label))

    for view,supply in costs['views'].items():
        for level,tag in zip(fair.LEVELS,(supply['tag'],'FULL'),strict=True):
            path = budget.kd.OUT/'units'/tag/d/v
            assert sha(path/'sealed.json')==pins['kd'][str(path)]
            config = read(path/'sealed.json')['outputs'][view]
            answers = path/view/'answers.json'
            assert sha(answers)==config['answers_sha'] and config['steps']==4800 and config['features']==9352
            rows = read(answers)
            usage = [len(rows),sum(a['answer']['visual_tokens'] for a in rows)]
            assert usage==comparisons['cost'][f'{level}_{view}']
            assert all(x>=y for x,y in zip(usage,comparisons['main_cost'],strict=True))
            paid = fair.paid_mask(rows,obs,ids,control=True)
            for arm in fair.ARMS:
                label = f'{level}_{view}_{arm}'
                half_row = half_arms[label]
                original = load(half_row,pins['rival'])
                z,_ = compound.decode(original,paid,side,team,moving,route)
                candidate = z['FACTOR']
                np.testing.assert_array_equal(candidate[paid],original[paid])
                publish(label,candidate)
                refs.append(dict(half_row,method=label+'_HALF'))
                if level!='NEAR' or view!='FACE':
                    continue
                raw = Path(raw_arms[label+'_RAW']['folder'])
                rank = np.load(raw/'causal_scores.npy',mmap_mode='r')
                np.testing.assert_array_equal(rank>0,gaze.mask_from_seal(raw,md))
                rank = fair.operational_order(rank,candidate,obs)
                lock = main_paid | paid
                changed[label] = []
                moves = (('MAIN_AT_'+label,order,main,candidate,main_paid),
                         (label+'_AT_MAIN',rank,candidate,main,paid))
                for name,receiver,native,donor,own in moves:
                    common = compound.protected_projection(receiver,donor,lock,obs)
                    np.testing.assert_array_equal(common[lock],donor[lock])
                    for ix in spans.values():
                        np.testing.assert_array_equal(common[:,ix].sum(1),donor[:,ix].sum(1))
                    free = fair.project_framewise(receiver,donor,obs)
                    publish(name,free)
                    publish(name+'_UNION',common)
                    changed[label].append([int((free!=native)[own].sum()),int(lock.sum())])
    assert len(tasks)==16 and not guard
    result = dict(address=address,tasks=tasks,refs=refs,changed=changed,cost=comparisons['cost'],
                  main_cost=comparisons['main_cost'],scope=proposal['affected'],GT_open_attempts=0)
    write(receipt,result)
    print(d,v,len(tasks),flush=True)
    return result


def generate():
    guard = gaze.generation_guard()
    paths = dict(main=compound.OUT/'before_GT.json',half=compound.half.OUT/'before_GT.json',
                 rival=fair.OUT/'before_GT.json',cost=budget.OUT/'before_score.json',
                 kd=budget.kd.OUT/'before_GT.json',order=fair.rank_check.joint.OUT/'priors.json')
    inputs = {key:read(path) for key,path in paths.items()}
    assert not any(s['GT_open_attempts'] for s in inputs.values())
    sets = {
        'cost':{(r['direction'],r['video']):r for r in inputs['cost']['units']},
        'main':{(r['parent']['pair'],r['parent']['video']):r for r in inputs['main']['units']},
        'rival':{(r['main']['pair'],r['main']['video']):r for r in inputs['rival']['units']},
    }
    pins = {k:inputs[k]['pins'] for k in ('main','half','rival')}
    pins.update({k:inputs[k]['units'] for k in ('kd','order')})
    assert set(sets['main'])==set(sets['rival']) and len(sets['main'])==8
    with ProcessPoolExecutor(8) as pool:
        args = [(key,[s[key] for s in sets.values()],pins) for key in sorted(sets['main'])]
        units = [f.result() for f in [pool.submit(entry,*job) for job in args]]
    tasks = [t for u in units for t in u['tasks']]
    receipts = {}
    for task in tasks:
        path = Path(task['folder'])
        gaze.verify_predictions(path)
        receipts[str(path)] = sha(path/'predictions_seal.json')
    assert len(receipts)==len(tasks)==128 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,pins=receipts,
                                   sources={str(path):sha(path) for path in paths.values()},GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    p = OUT/'before_GT.json'
    z = read(p)
    assert not z['GT_open_attempts']
    assert all(sha(Path(f))==key for f,key in z['sources'].items())
    assert all(sha(Path(f)/'predictions_seal.json')==key for f,key in z['pins'].items())
    official = evaluate_many(z['tasks'],max_workers=22,use_cache=False)
    assert not official['cache_hits'] and official['evaluated_tasks']==128
    scores,summary,rows,match,changed,usage = {},{},[],[],[],[]
    for d in ('C2','C5'):
        group = [u for u in z['units'] if u['address'][0]==d]
        tasks = [t for u in group for t in [*u['tasks'],*u['refs']]]
        scoped = {u['address'][1]:set(u['scope']) for u in group}
        metrics = {}
        for a in sorted({t['method'] for t in tasks}):
            arm = [t for t in tasks if t['method']==a]
            value,_,error = full.run.cold.result(arm)
            assert len(arm)==4 and error==0
            value['compound_slice'] = compound.sliced(arm,scoped)
            metrics[a] = value
        scores[d] = metrics
        main = metrics['MAIN']['HOTA']
        summary[d] = {'main':main}
        usage.append([d,'MAIN',*np.sum([u['main_cost'] for u in group],axis=0)])
        for level in fair.LEVELS:
            labels = [f'{level}_{view}_{arm}' for view in budget.kd.VIEWS for arm in fair.ARMS]
            best = max(labels,key=lambda a:metrics[a]['HOTA'])
            summary[d][level.lower()] = dict(best=best,delta=main-metrics[best]['HOTA'])
            for a in labels:
                m,b = metrics[a],metrics[a+'_HALF']
                rows.append([d,a,b['HOTA'],m['HOTA'],m['compound_slice'],main-m['HOTA']])
            for view in budget.kd.VIEWS:
                a = f'{level}_{view}'
                usage.append([d,a,*np.sum([u['cost'][a] for u in group],axis=0)])
        for arm in fair.ARMS:
            a = 'NEAR_FACE_'+arm
            for suffix in ('','_UNION'):
                match.append([d,a+suffix,metrics['MAIN_AT_'+a+suffix]['HOTA']-metrics[a]['HOTA'],
                              main-metrics[a+'_AT_MAIN'+suffix]['HOTA']])
            changed.append([d,a,*np.sum([u['changed'][a] for u in group],axis=0)[:,0]])
    q = full.run.PUBLIC/NAME
    serial = lambda rows:[[int(v) if isinstance(v,np.integer) else v for v in row] for row in rows]
    write(q.with_suffix('.json'),dict(before_GT=sha(p),official=official,summary=summary,metrics=scores,
                                     countmatched=match,changed=serial(changed),cost=serial(usage)))
    table = fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 合取规则的公平验证',
        '四视频、两方向。先封存 128 份新预测，再无缓存调用官方 TrackEval。全部 HOTA 聚合复算误差为 0.0。'
        '保持每个方案的完整候选和原始付费账本。最近档每个视频的调用和视觉 token 均不少于主方法。'
        '对照软 KD 使用原 9,352 维和 4,800 步。',
        table(['方向','方法','主 HOTA','主减该档最强'],[[d,a['best'],x['main'],a['delta']]
              for d,x in summary.items() for a in (x['near'],x['full'])]),
        table(['方向','对照','之前 HOTA','相同合取 HOTA','合取句 HOTA','主减对照'],rows),
        table(['方向','最近档双视野','固定对照人数差','固定主人数差'],match),
        '带 UNION 的两路固定人数只允许在双方付费保护并集以外更换候选。保护内锁定人数提供方的决策。',
        table(['方向','对照','原始交换改动的主保护数','原始交换改动的对照保护数'],changed),
        table(['方向','观察流','实际调用','视觉 token'],usage),
        'CPU 重放。新增教师调用、训练和 GPU 均为 0。本表为 DEV。',
        f'[对照登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(summary,match,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
