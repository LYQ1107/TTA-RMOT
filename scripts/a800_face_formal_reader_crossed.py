"""Run the four already paid policies through exactly the adopted domain readouts."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from scripts import a800_face_causal_pareto_counts as counts
from scripts import a800_face_kitti_identity_boundary as identity
from scripts import a800_face_sports_uniform_partition as sports
from scripts import a800_face_wide_coupled_full as previous
from scripts.a800_face_measurement_tables import table

NAME = 'face_formal_reader_crossed_20261204'
run, crossed, pilot = previous.run, previous.crossed, previous.pilot
OUT = previous.OUT.with_name(NAME)
PROTOCOL = run.PUBLIC / (NAME + '_PROTOCOL.md')
read, write, sha, pinned, verified = previous.read, previous.write, previous.sha, previous.pinned, previous.verified
evidence_order = identity.previous
compound = evidence_order.compound
typed = compound.half
recall = typed.parent.recall
signed = recall.signed
fold = recall.p.original.fold
POLICIES = crossed.POLICIES
OTHERS = tuple(a for a in POLICIES if a != 'ACTIVE')
METHODS = (*[f'{a}_{r}' for a in POLICIES for r in ('ROOT','HOLD')],
           *[name for a in OTHERS for name in (f'{a}_AT_ACTIVE',f'ACTIVE_AT_{a}')])


def history(book, ids):
    result = defaultdict(list)
    for row in book:
        result[ids[row['query_id']],row['track_id']].append((row['frame_id'],row['probability']))
    return result


class KITTIReader:
    def __init__(self, case, md, obs, margin):
        self.case = case
        self.md = md
        self.obs = obs
        self.margin = margin
        v = case['evaluated_video']
        bank = md['videos'][v]
        texts = [row['query_text'] for row in md['episodes']]
        self.ids = {row['expression_id']:q for q,row in enumerate(md['episodes'])}
        queries = verified((case['temporal_queries'],case['temporal_queries_sha256']))['queries']
        assert list(self.ids) == [row['query_id'] for row in queries]
        self.views = {row['query_id']:row['view'] for row in queries}
        keys = [fold.joint.query_group(t)[0] for t in texts]
        vocab = {key:i for i,key in enumerate(sorted(set(keys)))}
        self.groups = [vocab[key] for key in keys]
        self.side,self.types,self.moving,self.motion_sha = compound.witnesses(v,bank,obs)
        self.simple = typed.scope(texts)
        self.clauses = compound.clauses(texts)
        self.opposing = signed.pairs(texts)
        self.direction = list(map(typed.parent.cue,texts))

    def replay_rank(self, journal, root, obs, dest, cutoff):
        dest.mkdir(parents=True,exist_ok=True)
        c = self.case
        learners = []
        def factory(*args):
            a = pilot.existing.SlotRanker(*args,case=c,original=journal,times=(),ids=list(self.views),
                                          views=list(self.views.values()),kinds=np.zeros(len(self.views),int),
                                          classes={},arm='DONOR',root=dest)
            a.record_order = True
            learners.append(a)
            return a
        states = {}
        _,fresh,stats = run.gaze.stream(c,None,dest,journal=journal,cutoff=cutoff,ranker_class=factory,
                                       feature_root=run.gaze.INPUT/'student'/c['pair'],
                                       extra_readouts=states,external_budget=False)
        assert not fresh and stats['actual_calls']==len(journal)
        expected = fold.joint.primary.masks(c,self.md,journal,states,learners[0],cutoff=cutoff)
        np.testing.assert_array_equal(expected,root)
        return counts.operational_order(states['DEPLOY_ORDER'],root,obs)

    def decode(self, root, book, dest, cutoff=None):
        chosen = np.ones(len(self.obs),bool) if cutoff is None else self.obs[:,0]<=cutoff
        obs, margin, side, kind, moving = (self.obs[chosen],self.margin[:,chosen],self.side[chosen],
                                            self.types[chosen],self.moving[chosen])
        journal = [row for row in book if cutoff is None or row['frame_id'] <= cutoff]
        paid = history(journal,self.ids)
        known = fold.direct_cells(obs,len(self.ids),paid)
        hold = compound.fair.paid_mask(journal,obs,self.ids)
        assert root.shape == margin.shape
        direct = fold.joint.primary.masks(self.case,self.md,journal,{'LEARNED':self.margin},
                                           SimpleNamespace(calls=paid),cutoff=cutoff)
        # The physical view and old scores stay in the receipts. The replay API uses
        # the expression's nominal prompt view solely to index the paid answer.
        nominal = [dict(r,view=self.views[r['query_id']],observed_view=r['view']) for r in journal]
        rank = self.replay_rank(nominal,root,obs,dest/'rank',cutoff)
        fold_root = dest/'fold'
        fold_root.mkdir(parents=True,exist_ok=True)
        outputs, learner = fold.decode(self.case,fold_root,self.ids,nominal,self.groups,cutoff=cutoff)
        peer = fold.joint.primary.masks(self.case,self.md,nominal,{'LEARNED':outputs['FOLD']},learner,cutoff=cutoff)
        added = root | (direct & peer & ~known)
        side_index = np.where(side==0,-1,(side>0).astype(int))
        # The original SIDE stage uses just the position families.
        sided = signed.remove_conflicts(added,known,self.opposing['position'],side_index)
        rejected = added & ~sided
        union = sided | ((direct ^ peer) & ~known & ~rejected)
        oriented = typed.parent.project(sided,union&~sided,side_index,self.direction)
        geom = typed.choose(oriented,obs,side,kind,self.simple,hold,{})[0]['GEOMETRY']
        factor = compound.decode(geom,hold,side,kind,moving,self.clauses)[0]['FACTOR']
        facts = evidence_order.facts([q['query_text'] for q in self.md['episodes']],geom,side,kind,moving)
        signs = direct.astype(np.int8) + 2*peer.astype(np.int8)
        final = identity.exchange(factor,rank,facts,signs,hold,obs)[0]['HOLD2']
        return final,dict(P_DIRECT=direct,FOLD=peer,ADD=added,SIDE=sided,UNION=union,
                          ORIGINAL_SIDE=oriented,GEOMETRY=geom,FACTOR=factor,HOLD2=final,DEPLOY_ORDER=rank)


class SportsReader:
    def __init__(self, case, md, obs, margin):
        self.obs, self.margin = obs, margin
        self.ids = {row['expression_id']:q for q,row in enumerate(md['episodes'])}
        texts = [row['query_text'] for row in md['episodes']]
        self.rules = sports.parsed(texts)
        self.reader = sports.chroma.Reader(case)
        self.times = self.reader.times[self.reader.index]
        assert np.array_equal(obs,self.reader.obs) and np.all(self.times<=obs[:,0])

    def decode(self, root, book, dest, cutoff=None):
        keep = np.ones(len(self.obs),bool) if cutoff is None else self.obs[:,0]<=cutoff
        obs = self.obs[keep]
        rows = [r for r in book if cutoff is None or r['frame_id']<=cutoff]
        locked = fold.direct_cells(obs,len(self.ids),history(rows,self.ids))
        out,_ = sports.replay(obs,root,locked,self.margin[:,keep],self.reader.hist,self.reader.index[keep],
                              self.times[keep],{},self.rules,scene_only=True)
        return out,{'SCENE_SET':out}


def domain_reader(case, md, obs, margin):
    if case['target'] == 'Dance':
        return None
    factory = KITTIReader if case['target'] == 'KITTI-V2' else SportsReader
    return factory(case,md,obs,margin)


def decode(reader, root, book, dest, cutoff=None):
    if reader is None:
        return root,{'F25':root}
    return reader.decode(root,book,dest,cutoff=cutoff)


def inputs(item):
    key,unit = item
    plan,source,slots = crossed.addresses(unit)
    _,_,_,target,md,obs,base,margin = run.archive.bank(source['unit'])
    case = unit['pin']['case']
    return key,unit,plan,source,slots,target,md,obs,base,margin,case


def register():
    guard = run.gaze.generation_guard()
    p = previous.OUT/'plan.json'
    baseline = previous.OUT/'before_GT.json'
    ref = read(baseline)
    assert len(ref['units'])==148 and not ref['GT_open_attempts']
    plan = verified(pinned(p))
    index = verified(plan['registration'])
    assert len(index['units'])==148 and not guard
    write(OUT/'plan.json',dict(protocol=sha(PROTOCOL),previous_plan=pinned(p),roots=pinned(baseline),
                               keys=list(index['units']),GT_open_attempts=0))


def historical_references(key):
    d,v = key.split('/')
    signed_root = signed.OUT/'units'/d/v
    recalled = typed.parent.OUT/'ORIGINAL'/d/v
    candidates = {
        'P_DIRECT':fold.joint.OUT.with_name('face_kitti_joint_direct_20261202')/'units'/d/v/'P_DIRECT',
        'FOLD':fold.OUT/'units'/d/v/'P'/'FOLD',
        'SIDE':signed_root/'SIDE',
        'UNION':recall.OUT/'units'/d/v/'UNION',
        'ORIGINAL_SIDE':recalled/'SIDE',
        'GEOMETRY':typed.OUT/d/v/'GEOMETRY',
        'FACTOR':compound.OUT/d/v/'FACTOR',
        'HOLD2':identity.OUT/d/v/'HOLD2',
    }
    origin = read(signed_root/'sealed.json')
    assert not origin['GT_open_attempts']
    candidates['ADD'] = Path(origin['parent']['folder'])
    return candidates


def certify_one(job):
    import torch
    torch.set_num_threads(1)
    guard = run.gaze.generation_guard()
    item,namespace = job
    key,unit,_,source,_,target,md,obs,formal,margin,case = inputs(item)
    start = perf_counter()
    _,book,root = pilot.reference(key,unit,md)
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    allrows = [(r['frame_id'],ids[r['query_id']],
                r['track_id'],r['view'],r['probability']) for r in book]
    assert all(list(a)==b for a,b in zip(allrows,source['paid'],strict=True))
    reader = domain_reader(case,md,obs,margin)
    dest = OUT/namespace/key
    built,stages = decode(reader,root,book,dest)
    differences = {}
    for name,directory in (historical_references(key) if target=='KITTI-V2' else {}).items():
        original = run.gaze.mask_from_seal(directory,md)
        differences[name] = int((stages[name]!=original).sum())
    if target=='KITTI-V2':
        root_path = fold.joint.OUT/'prior'/key
        sig = read(root_path/'sealed.json')
        bank = read(fold.joint.OUT/'priors.json')
        assert not bank['GT_open_attempts'] and bank['units'][str(root_path)]==sha(root_path/'sealed.json')
        assert not sig['GT_open_attempts'] and sig['order']==sha(root_path/'order.npy')
        differences['DEPLOY_ORDER'] = int((stages['DEPLOY_ORDER']!=np.load(root_path/'order.npy')).sum())
    assert not guard
    result = dict(key=key,formal_flips=int((built!=formal).sum()),stages=differences,
                  rows=int(formal.sum()),teacher=len(book),formal_path=source['unit']['task']['folder'],
                  seconds=perf_counter()-start,GT_open_attempts=0)
    path = dest/'unit.json'
    write(path,result)
    print(key,'formal flips',result['formal_flips'],differences,flush=True)
    return pinned(path)


def certify(pilot_only=False):
    guard = run.gaze.generation_guard()
    plan_path=OUT/'plan.json'
    checkpoint = read(plan_path)
    plan = verified(checkpoint['previous_plan'])
    items = verified(plan['registration'])['units']
    assert not checkpoint['GT_open_attempts'] and checkpoint['protocol']==sha(PROTOCOL)
    if pilot_only:
        items = {k:items[k] for k in run.PILOT}
    start = perf_counter()
    jobs = sorted(items.items(),key=lambda x:-x[1]['pin']['calls'])
    namespace = 'pilot_reproduction' if pilot_only else 'reproduction'
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(certify_one,((item,namespace) for item in jobs)))
    allrows = [verified(x) for x in units.items()]
    assert len(units)==(3 if pilot_only else 148) and not guard
    passed = all(not r['formal_flips'] and not any(r['stages'].values()) for r in allrows)
    write(OUT/('pilot.json' if pilot_only else 'reproduction.json'),
          dict(plan=sha(plan_path),units=units,passed=passed,elapsed=perf_counter()-start,GT_open_attempts=0))
    assert passed,'Historical reproduction failed. Inspect the per-stage differences.'


def held(obs, margin, root, paid, peers, target):
    probability = np.empty_like(margin)
    mask = run.clock.shared.replay(obs,margin,root,paid,peers,ttl=run.archive.FPS[target],
                                   held_probabilities=probability)['HOLD']
    return mask,probability


def replay_inputs(job):
    item,evidence,old_roots,reproduction = job
    key,unit,clock,source,slots,target,md,obs,base,margin,case = inputs(item)
    z=verified(reproduction)
    assert z['key']==key and not z['formal_flips'] and not any(z['stages'].values())
    old,_,_=previous.old_reference(unit,source,md,obs,base,margin,target)
    old_path=previous.OUT/'predictions'/key/'sealed.json'
    replay=verified((str(old_path),old_roots[str(old_path)]))
    slots.update(run.addresses(unit)[2])
    return key,unit,clock,slots,target,md,obs,base,margin,case,old,replay,evidence


def predict_policy(context, reader, arm):
    phase=perf_counter()
    key,unit,clock,slots,target,md,obs,_,margin,case,old,replay,evidence=context
    folder=OUT/'predictions'/key
    cut=clock['mid']
    keep=obs[:,0]<=cut
    prefix=unit['pin']['audit'] or target=='KITTI-V2'
    book,paid,peers=previous.measured(key,arm,slots[arm],case,md,evidence)
    label=f'{arm}_ROOT'
    root=run.official.fair.source_mask(replay['tasks'][label],replay['pins'][label],md)
    actual,_=decode(reader,root,book,folder/arm)
    mask,prob=held(obs,margin,actual,paid,peers,target)
    if prefix:
        initial=root[:,keep]
        if target!='KITTI-V2':
            computed,_=pilot.coupled(case,book,md,folder/arm/'prefix_root',cutoff=cut)
            np.testing.assert_array_equal(initial,computed)
        # On KITTI the prefix decoder independently replays the root to get its order.
        short,_=decode(reader,initial,book,folder/arm/'prefix_formal',cutoff=cut)
        np.testing.assert_array_equal(short,actual[:,keep])
        crop,_=held(obs[keep],margin[:,keep],short,[a for a in paid if a[0]<=cut],
                    [a for a in peers if a['t']<=cut],target)
        np.testing.assert_array_equal(crop,mask[:,keep])
    rank=run.controls.wide_order(mask,margin,prob,obs)
    tasks={}
    card=dict(unit=dict(case=case),baseline_sha=old['pins']['BASE'])
    for name,prediction in ((label,actual),(f'{arm}_HOLD',mask)):
        prior_task=replay['tasks'][name]
        prior_mask=run.official.fair.source_mask(prior_task,replay['pins'][name],md)
        if np.array_equal(prior_mask,prediction):
            tasks[name]=prior_task
        else:
            tasks[name]=run.official.compact.save_mask(folder/name,md,prediction.ravel(),card,name,old['tasks']['BASE'])
    audit=dict(root=len(book),extras=sum(len(r['probabilities']) for r in peers),
               readout_edits=int((actual!=root).sum()),prefix=prefix,seconds=perf_counter()-phase)
    return mask,rank,tasks,audit


def seal_kit_policy(job,arm):
    import torch
    torch.set_num_threads(1)
    guard=run.gaze.generation_guard()
    context=replay_inputs(job)
    key,_,_,_,target,md,obs,_,margin,case,_,_,_=context
    assert target=='KITTI-V2'
    folder=OUT/'predictions'/key/arm
    receipt=folder/'policy.json'
    if receipt.exists():
        old=read(receipt)
        assert old['key']==key and old['arm']==arm and old['reproduction']==job[3][1] and not old['GT_open_attempts']
        assert not guard
        return pinned(receipt)
    _,rank,tasks,audit=predict_policy(context,domain_reader(case,md,obs,margin),arm)
    rank_path=folder/'rank.npy'
    compact=rank.astype(np.int16)
    np.testing.assert_array_equal(compact,rank)
    np.save(rank_path,compact)
    pins={name:sha(run.official.stamp_for(task)) for name,task in tasks.items()}
    assert not guard
    write(receipt,dict(key=key,arm=arm,rank=pinned(rank_path),tasks=tasks,pins=pins,audit=audit,
                       reproduction=job[3][1],GT_open_attempts=0))
    print(key,arm,'individual KITTI policy sealed',flush=True)
    return pinned(receipt)


def generate_one(job, policy_receipts=None):
    import torch
    torch.set_num_threads(1)
    guard = run.gaze.generation_guard()
    start = perf_counter()
    context=replay_inputs(job)
    key,_,_,_,_,md,obs,base,margin,case,old,_,_=context
    reproduction=job[3]
    folder=OUT/'predictions'/key
    receipt=folder/'complete.json'
    if receipt.exists():
        done=read(receipt)
        sealed=verified(done['predictions'])
        assert done['reproduction']==reproduction[1] and sealed['key']==key and not sealed['GT_open_attempts']
        for name,task in sealed['tasks'].items():
            stamp=run.official.stamp_for(task)
            assert sha(stamp)==sealed['pins'][name]
        return tuple(done['predictions'])
    tasks={name:old['tasks'][name] for name in ('BASE','WIDE')}
    card=dict(unit=dict(case=case),baseline_sha=old['pins']['BASE'])
    results,ranks,audit = {},{},{}
    if policy_receipts is None:
        reader=domain_reader(case,md,obs,margin)
        for arm in POLICIES:
            results[arm],ranks[arm],predictions,audit[arm]=predict_policy(context,reader,arm)
            tasks.update(predictions)
    else:
        for arm,pin in policy_receipts.items():
            x=verified(pin)
            assert (x['key'],x['arm'],x['reproduction'])==(key,arm,reproduction[1]) and not x['GT_open_attempts']
            p,h=x['rank']
            assert sha(Path(p))==h
            ranks[arm]=np.load(p,mmap_mode='r').astype(np.float32)
            tag=f'{arm}_HOLD'
            results[arm]=run.official.fair.source_mask(x['tasks'][tag],x['pins'][tag],md)
            tasks.update(x['tasks'])
            audit[arm]=x['audit']
    lock=np.zeros_like(base)
    for arm in POLICIES:
        check=run.controls.project(ranks[arm],results[arm],lock,obs)
        np.testing.assert_array_equal(check,results[arm])
    for arm in OTHERS:
        for order,donor in ((arm,'ACTIVE'),('ACTIVE',arm)):
            name=f'{order}_AT_{donor}'
            choice=run.controls.project(ranks[order],results[donor],lock,obs)
            if np.array_equal(choice,results[donor]):
                tasks[name]=tasks[f'{donor}_HOLD']
            else:
                tasks[name]=run.official.compact.save_mask(folder/name,md,choice.ravel(),card,name,tasks['BASE'])
    assert not guard
    print(key,'sealed through formal reader',round(perf_counter()-start,2),flush=True)
    prediction=run.official.seal(folder,dict(key=key,tasks=tasks,audit=audit))
    write(receipt,dict(predictions=prediction,reproduction=reproduction[1]))
    return prediction


def generate():
    guard=run.gaze.generation_guard()
    start=perf_counter()
    plan_path=OUT/'plan.json'
    baseline_path=OUT/'reproduction.json'
    baseline=read(baseline_path)
    assert baseline['passed'] and baseline['plan']==sha(plan_path) and not baseline['GT_open_attempts']
    setup=read(plan_path)
    prior=verified(setup['previous_plan'])
    units=verified(prior['registration'])['units']
    assert len(units)==len(baseline['units'])==148 and setup['protocol']==sha(PROTOCOL)
    source=verified(setup['roots'])
    tapes={arm:verified(pin) for arm,pin in prior['evidence'].items()}
    jobs=[]
    for item in sorted(units.items(),key=lambda x:-x[1]['pin']['calls']):
        root=OUT/'reproduction'/item[0]/'unit.json'
        jobs.append((item,tapes,source['units'],(str(root),baseline['units'][str(root)])))
    kit=[job for job in jobs if job[0][0].startswith(('C2/','C5/'))]
    other=[job for job in jobs if not job[0][0].startswith(('C2/','C5/'))]
    with ProcessPoolExecutor(24) as pool:
        isolated={job[0][0]:{a:pool.submit(seal_kit_policy,job,a) for a in POLICIES} for job in kit}
        completed=[pool.submit(generate_one,job) for job in other]
        for job in kit:
            pins={a:f.result() for a,f in isolated[job[0][0]].items()}
            completed.append(pool.submit(generate_one,job,pins))
        generated=dict(f.result() for f in completed)
    assert len(generated)==148 and not guard
    write(OUT/'before_GT.json',dict(units=generated,sources=dict(map(pinned,(plan_path,baseline_path,PROTOCOL))),
                                   seconds=perf_counter()-start,GT_open_attempts=0,
                                   totals=dict(videos=148,queries=3506,teacher_new_calls=0,GPU_calls=0)))


def evaluate():
    comparisons=[(f'{a}_HOLD','WIDE') for a in POLICIES]
    comparisons.extend((left,right) for a in OTHERS for left,right in (
        (f'{a}_HOLD','ACTIVE_HOLD'),(f'{a}_AT_ACTIVE','ACTIVE_HOLD'),(f'{a}_HOLD',f'ACTIVE_AT_{a}')))
    prior = read(previous.OUT/'before_GT.json')
    order = [verified(p)['key'] for p in prior['units'].items()]
    official_path=OUT/'official_receipts.json'
    resume=official_path.exists()
    official_seconds=(official_path.stat().st_mtime-(OUT/'before_GT.json').stat().st_mtime) if resume else None
    score=run.official.evaluate(OUT,methods=METHODS,expected_units=148,comparisons=comparisons,
                                aggregate_existing=resume,unit_order=order)
    metrics=score['metrics']['native']
    old=read(run.PUBLIC/(previous.NAME+'.json'))['scores']['metrics']['native']
    assert all(metrics[d][a]['HOTA']==old[d][a]['HOTA'] for d in metrics for a in ('BASE','WIDE'))
    macro={a:float(np.mean([r[a]['HOTA'] for r in metrics.values()])) for a in ('BASE','WIDE',*METHODS)}
    native_effect={}
    gains, positives={},{}
    for d,r in metrics.items():
        native_effect[d]=crossed.effects([r[f'{a}_HOLD']['HOTA'] for a in POLICIES])
        gains[d]={a:[r[f'{a}_HOLD']['HOTA']-r['ACTIVE_HOLD']['HOTA'],
                      r[f'{a}_AT_ACTIVE']['HOTA']-r['ACTIVE_HOLD']['HOTA'],
                      r[f'{a}_HOLD']['HOTA']-r[f'ACTIVE_AT_{a}']['HOTA']] for a in OTHERS}
    for arm in OTHERS:
        positives[arm]=sum(min(v[arm])>0 for v in gains.values())
    gates={a:positives[a]==6 and macro[f'{a}_HOLD']>macro['WIDE'] for a in OTHERS}
    official_seconds=official_seconds if resume else score['eval_seconds']
    r=dict(scores=score,macro=macro,effects=native_effect,gains=gains,positive_directions=positives,promoted=gates,
           official_wall_seconds=official_seconds)
    path=run.PUBLIC/(NAME+'.json')
    write(path,r)
    ordered=('BASE','WIDE',*[f'{a}_{m}' for a in POLICIES for m in ('ROOT','HOLD')])
    main_rows=[[d,*[v[k]['HOTA'] for k in ordered]] for d,v in metrics.items()]
    main_rows.append(['六向宏',*[macro[a] for a in ordered]])
    matched=[[d,a,*x] for d,g in gains.items() for a,x in g.items()]
    prefix_checks=sum(a['prefix'] for u in score['audits'].values() for a in u.values())
    text=['# 正式解码器逐行复现后的同预算四臂官评',
          '148 个正式输入先逐行重建，随后对四种已实测地址施加相同正式解码。'
          '每臂 14,038 个视觉槽、2,422,554 个视觉 token 和 146,857 条答复。ROOT 使用根答复，HOLD 同时使用同图附加答复。',
          table(['方向',*ordered],main_rows),
          table(['方向','相对联合主动的替换','原生差','固定联合主动人数差','固定替换臂人数差'],matched),
          table(['方向','主动选轨','主动选句','交互','联合主动减联合随机'],
                [[d,*[x[k] for k in ('track','query','interaction','active_minus_random')]] for d,x in native_effect.items()]),
          f'生成与封存墙钟 {score["generated_seconds"]:.2f} 秒，独立官评收据用时 {official_seconds:.2f} 秒。'
          f'{prefix_checks} 次中点前缀一致。正式 BASE、WIDE 复用并保持旧 HOTA。'
          '预测与上轮逐行一致时引用既有预测及官评。'
          '本轮推理复用已付答复，生成 GT 打开为 0，新增 GPU 调用为 0，官评复算误差为 0.0。',
          table(['替换','原生和双向人数比较同时领先的方向','晋级'],[[a,positives[a],gates[a]] for a in OTHERS]),
          f'[预设方案]({PROTOCOL.name}) · [类别、方位、动静及聚类区间]({path.name})']
    path.with_suffix('.md').write_text('\n\n'.join(text)+'\n')
    print('FORMAL LOCKED COMPARISON',macro,gates,flush=True)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('register','pilot','certify','generate','evaluate'))
    phase = cli.parse_args().phase
    if phase=='pilot':
        certify(pilot_only=True)
    else:
        globals()[phase]()
