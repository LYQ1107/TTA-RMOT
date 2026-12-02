"""Replay strictly visible yes/no evidence into the original causal tracking kernel."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_visible_support as sensor

NAME = 'face_kitti_visible_replay_20261203'
OUT = sensor.OUT.with_name(NAME)
gaze,read,sha,write = sensor.gaze,sensor.read,sensor.sha,sensor.write
acq = sensor.acq
full = acq.full
compound = acq.compound
half = compound.half
fair = acq.replay.fair
joint = fair.rank_check.joint
primary = joint.primary
ARMS = ('ARCHIVE','RANK','VISIBLE')
PROJECTIONS = ('VISIBLE_AT_ARCHIVE','ARCHIVE_AT_VISIBLE')


class LedgerGaze(primary.BudgetGaze):
    def __init__(self,*args,schedule,**kw):
        super().__init__(*args,**kw)
        self.schedule=schedule
        self.honoured=0
        self.overrides=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        chosen=self.schedule.get(frame,())
        assert len(chosen)==len(q)
        if not chosen:
            return q,k
        rows=np.asarray([a for a,_ in chosen],int)
        cols=np.asarray([self.edge_ids[t] for _,t in chosen],int)
        if np.array_equal(rows,q) and np.array_equal(cols,k):
            self.honoured+=len(chosen)
            return q,k
        moved=set(np.flatnonzero((rows!=q)|(cols!=k)))
        self.honoured+=len(chosen)-len(moved)
        self.overrides+=len(moved)
        self.tested=[x for x in self.tested if not moved.intersection(x[1:3])]
        actual=set(zip(rows,cols))
        self.selected_pairs=[(r,a,b) for r,a,b in self.selected_pairs if (r,a) in actual and (r,b) in actual]
        self.pending=[]
        for row,tr in chosen:
            old=self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=row,track=tr,
                                     proposed=bool(old[row]) if old is not None else False,
                                     fresh=(row,tr) not in self.parents.checked,
                                     parent_mean=float(self.parents.num[row]/self.parents.den[row])))
        return rows,cols


def replanned(archived,settings,readings,seen,relocated):
    redirected={}
    for a in settings:
        assert len(a['old'])==len(a['RANK']) and len(set(a['RANK']))==len(a['RANK'])
        group=(a['frame'],a['query']['query_id'])
        redirected.update({(*group,t):(*group,k) for t,k in zip(a['old'],a['RANK'],strict=True)})
    rank,visible=[],[]
    for a in archived:
        old=a['frame_id'],a['query_id'],a['track_id']
        if old not in redirected:
            rank.append(a)
            visible.append(a)
            continue
        key=redirected[old]
        shown=readings[key]
        assert shown['arms']['VISIBLE_BINARY']['tokens']==seen[old]['arms']['JOINT']['tokens']
        if key==old:
            b=a
        else:
            keys=('target','video_id','frame_id','query_id','query_text','track_id','view','key','causal_frames')
            paid=relocated[key]
            assert paid['key']==shown['key'] and paid['causal_frames']==shown['causal_frames']
            b={k:paid[k] for k in keys}
            b.update(cache_hit=False,probability=paid['arms']['JOINT']['prob'])
        assert max(shown['causal_frames'])<=a['frame_id']
        rank.append(b)
        visible.append(dict(b,probability=shown['arms']['VISIBLE_BINARY']['prob']))
    return rank,visible


def kernel(case,md,journal,dest,*,cutoff=None,ranker=None,tag='F25'):
    schedule=defaultdict(list)
    qids={q['expression_id']:n for n,q in enumerate(md['episodes'])}
    for r in journal:
        schedule[r['frame_id']].append((qids[r['query_id']],r['track_id']))
    selected=[]
    d,v=case['pair'],case['evaluated_video']
    dest.mkdir(parents=True,exist_ok=True)
    def build(*args):
        a=(ranker or LedgerGaze)(*args,tag=tag,mode='KEEP',video=v,reader=gaze.Reader(case),
                     dest=dest,record_order=True,schedule=schedule)
        selected.append(a)
        return a
    extra={}
    _,new,stats=gaze.stream(case,None,dest,cutoff=cutoff,journal=journal,ranker_class=build,
                             feature_root=gaze.INPUT/'student'/d,extra_readouts=extra,external_budget=False)
    learner,=selected
    if hasattr(learner,'isolated'):
        stats['isolated_answers']=learner.isolated
    consumed=len([r for r in journal if cutoff is None or r['frame_id']<=cutoff])
    assert not new and stats['actual_calls']==consumed==learner.honoured+learner.overrides
    return primary.masks(case,md,journal,extra,learner,cutoff),extra['DEPLOY_ORDER'],stats,learner.overrides


def rule_output(mask,paid,obs,side,kind,moving,rules,route):
    m,_,_=half.choose(mask,obs,side,kind,rules,paid,{})
    return compound.decode(m['GEOMETRY'],paid,side,kind,moving,route)[0]['FACTOR']


def load_ledgers(row,guide,seal,archive_pin):
    c=row['unit']['case']
    d,v=c['pair'],c['evaluated_video']
    events=joint.input_for(row)
    receipt,p,original=events[:3]
    src=full.independent.OUT/'units'/d/v/'sealed.json'
    assert sha(src)==archive_pin and not receipt['GT_open_attempts']
    original_folder=Path(receipt['task']['folder'])
    gaze.verify_predictions(original_folder)
    source=sensor.OUT/v/'sealed.json'
    assert sha(source)==seal
    ss=read(source)
    assert not ss['GT_open_attempts'] and sha(source.with_name('scores.json'))==ss['scores_sha']
    old=sensor.acq.replay.OUT/v/'sealed.json'
    old_receipt=read(old)
    assert not old_receipt['GT_open_attempts'] and sha(old.with_name('scores.json'))==old_receipt['scores_sha']
    address=lambda r:(r['frame_id'],r['query_id'],r['track_id'])
    measured={address(r):r for r in read(source.with_name('scores.json'))}
    before={address(r):r for r in read(old.with_name('scores.json'))}
    shifted=acq.OUT/v/'sealed.json'
    assert sha(shifted)==read(acq.OUT/'before_GT.json')['pins'][v]
    assert not read(shifted)['GT_open_attempts'] and sha(shifted.with_name('scores.json'))==read(shifted)['scores_sha']
    relocated={address(r):r for r in read(shifted.with_name('scores.json'))}
    rank,visible=replanned(original,guide,measured,before,relocated)
    addresses=lambda rs:[(r['frame_id'],r['query_id']) for r in rs]
    assert addresses(original)==addresses(rank)==addresses(visible)
    count=sum(a['track_id']!=b['track_id'] for a,b in zip(original,rank,strict=True))
    assert count==sum(len(set(r['RANK'])-set(r['old'])) for r in guide)
    return receipt,p,original,rank,visible,count


def one(row,guide,seal,archive_pin):
    started=perf_counter()
    guard=gaze.generation_guard()
    case=row['unit']['case']
    d,v=case['pair'],case['evaluated_video']
    md=gaze.subset_metadata(sensor.TARGET,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    root=OUT/d/v
    path=root/'sealed.json'
    if path.exists():
        a=read(path)
        assert not guard and a['sensor']==seal and a['archive']==archive_pin and not a['GT_open_attempts']
        for t in a['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        return a
    receipt,p,original,rank,visible,count=load_ledgers(row,guide,seal,archive_pin)
    original_folder=Path(receipt['task']['folder'])
    all_new={}
    diagnostics={}
    masks={}
    side,kind,moving,geom_pin=compound.witnesses(v,bank,obs)
    texts=[e['query_text'] for e in md['episodes']]
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    rules=half.scope(texts)
    route=compound.clauses(texts)
    mid=int((obs[0,0]+obs[-1,0])//2)
    keep=obs[:,0]<=mid
    for arm,journal in zip(ARMS,(original,rank,visible),strict=True):
        folder=root/arm/'kernel'
        raw,native,stats,overrides=kernel(case,md,journal,folder)
        if arm=='ARCHIVE':
            np.testing.assert_array_equal(raw,gaze.mask_from_seal(original_folder,md))
            assert not overrides
        short,rank_short,_,_=kernel(case,md,journal,folder/'prefix',cutoff=mid)
        np.testing.assert_array_equal(short,raw[:,keep])
        np.testing.assert_array_equal(rank_short[:,keep],native[:,keep])
        paid=fair.paid_mask(journal,obs,ids)
        mask=rule_output(raw,paid,obs,side,kind,moving,rules,route)
        brief=rule_output(short,paid[:,keep],obs[keep],side[keep],kind[keep],moving[keep],rules,route)
        np.testing.assert_array_equal(mask[:,keep],brief)
        masks[arm]=mask
        if arm in ('ARCHIVE','VISIBLE'):
            all_new[arm]=fair.operational_order(native,mask,obs)
        diagnostics[arm]=dict(overrides=overrides,stats=stats,rows=int(mask.sum()))
    parent,new=masks['ARCHIVE'],masks['VISIBLE']
    projections=(fair.project_framewise(all_new['VISIBLE'],parent,obs),
                 fair.project_framewise(all_new['ARCHIVE'],new,obs))
    tasks=[full.publish_prediction(root/arm/'predictions',md,m,d,arm)
           for arm,m in zip((*ARMS,*PROJECTIONS),(*masks.values(),*projections),strict=True)]
    assert not guard
    record=dict(tasks=tasks,archive=archive_pin,sensor=seal,diagnostics=diagnostics,
                geometry=geom_pin,changed_addresses=count,usage=full.independent_cost(receipt,p),seconds=perf_counter()-started,GT_open_attempts=0)
    write(path,record)
    print(d,v,count,{a:b['overrides'] for a,b in diagnostics.items()},record['seconds'],flush=True)
    return record


def generate():
    guard=gaze.generation_guard()
    inputs=(sensor.OUT/'before_GT.json',acq.OUT/'plan.json',full.independent.OUT/'before_GT.json',
            acq.replay.OUT/'before_GT.json',acq.OUT/'before_GT.json')
    teacher,plan,f25,baseline,shifts=map(read,inputs)
    assert not any(x['GT_open_attempts'] for x in (teacher,plan,f25,baseline,shifts))
    assert plan['paired_answers']==sha(inputs[-2])
    for v,h in baseline['pins'].items():
        assert sha(acq.replay.OUT/v/'sealed.json')==h
    with ProcessPoolExecutor(8) as pool:
        jobs=[]
        for r in joint.fixed.registration():
            c=r['unit']['case']
            d,v=c['pair'],c['evaluated_video']
            pin=f25['units'][str(full.independent.OUT/'units'/d/v)]
            assert pin==r['reference_sha256']
            jobs.append(pool.submit(one,r,plan['cases'][v]['comparison'][d],teacher['pins'][v],pin))
        units=[f.result() for f in jobs]
    tasks=[t for u in units for t in u['tasks']]
    pins={t['folder']:sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}
    assert len(pins)==len(tasks)==40 and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,pins=pins,inputs={str(p):sha(p) for p in inputs},GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['inputs'].items())
    for k,h in z['pins'].items():
        assert sha(Path(k)/'predictions_seal.json')==h
    official=evaluate_many(z['tasks'],max_workers=20,use_cache=False)
    assert official['evaluated_tasks']==40 and not official['cache_hits']
    composition=read(full.run.PUBLIC/'face_route1_compound_composition_20261203.json')
    control=read(full.run.PUBLIC/'face_kitti_compound_fair_20261203.json')
    all_scores,summary,rows={}, {}, []
    timing=[]
    for u in z['units']:
        task=u['tasks'][0]
        for key,d in u['diagnostics'].items():
            timing.append([task['pair'],task['video'],key,d['stats']['actual_calls'],u['usage']['tokens'],
                           u['changed_addresses'] if key!='ARCHIVE' else 0,d['overrides'],d['stats']['adapt_and_emit_sec']])
    for d in ('C2','C5'):
        results={}
        for arm in (*ARMS,*PROJECTIONS):
            t=[t for t in z['tasks'] if (t['pair'],t['method'])==(d,arm)]
            a,_,error=full.run.cold.result(t)
            assert len(t)==4 and error==0
            results[arm]=a
            rows.append([d,arm,*[a[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')]])
        x={k:v['HOTA'] for k,v in results.items()}
        y=control['summary'][d]
        summary[d]=dict(native=x['VISIBLE']-x['ARCHIVE'],vs_rank=x['VISIBLE']-x['RANK'],
                        fixed_old=x[PROJECTIONS[0]]-x['ARCHIVE'],fixed_new=x['VISIBLE']-x[PROJECTIONS[1]],
                        versus_composition=x['VISIBLE']-composition['directions'][d]['HOTA'],
                        versus_fair_high=x['VISIBLE']-(y['main']-y['full']['delta']))
        all_scores[d]=results
    passed=all(s['native']>0 and s['vs_rank']>0 and s['fixed_old']>=0 for s in summary.values())
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(before_GT=sha(p),official=official,metrics=all_scores,summary=summary,passed=passed,timing=timing))
    table=fair.table
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 严格二值的同预算整段跟踪',
        '两向四视频，40 份新预测先封存再无缓存官评。HOTA 聚合复算误差 0.0。'
        'ARCHIVE 进入共有半空间读出前与原独立 F25 逐行相同。恢复原模型并完整重放兼容地址和严格二值证据。'
        '固定真实原时钟，移走的答复不再被模型读取，三臂前缀复现，GT 打开零次。',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','TP50','FP50'],rows),
        table(['方向','减 ARCHIVE','减 RANK','固定 ARCHIVE 人数','固定新人数','减当前正式组合','减满额同信息'],[[d,*x.values()] for d,x in summary.items()]),
        table(['方向','视频','策略','原付费调用','原视觉 token','实际槽位替换','内部提名与固定时钟差异','CPU 适配与读出秒'],timing),
        f'通过两方向登记门槛 {passed}。本实验不更换六方向组合，全部为 DEV。完整墙钟与本轮纯回放分开。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(summary,passed,flush=True)


def audit():
    """Separate direct paid-pair edits from changes elsewhere after official scoring."""
    from scripts.a800_face_proxy_risk import truth
    p=OUT/'before_GT.json'
    z=read(p)
    assert not z['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in z['inputs'].items())
    sensor_receipt=read(sensor.OUT/'before_GT.json')
    prior_answers=read(sensor.witness.OUT/'before_GT.json')
    totals=defaultdict(lambda:defaultdict(Counter))
    rows=[]
    for v,digest in sensor_receipt['pins'].items():
        f=sensor.OUT/v/'sealed.json'
        assert sha(f)==digest and sha(f.with_name('scores.json'))==read(f)['scores_sha']
        src=sensor.witness.OUT/v/'sealed.json'
        assert sha(src)==prior_answers['pins'][v] and sha(src.with_name('events.json'))==read(src)['events']
        box={(r['frame_id'],r['query_id'],r['track_id']):r['arms']['VISIBLE_BINARY']['prob']
             for r in read(f.with_name('scores.json'))}
        md=gaze.subset_metadata(sensor.TARGET,v)
        obs=np.asarray(md['videos'][v]['observations'])
        ids={r['expression_id']:i for i,r in enumerate(md['episodes'])}
        y=truth(md,sensor.TARGET,v)
        for d,event in read(src.with_name('events.json')).items():
            changed=[a for a in event if a['scoped'] and box[a['frame_id'],a['query_id'],a['track_id']]!=a['probability']]
            touch=fair.paid_mask(changed,obs,ids)
            study={t['method']:t for t in z['tasks'] if (t['pair'],t['video'])==(d,v)}
            masks=[]
            for arm in ('RANK','VISIBLE'):
                folder=Path(study[arm]['folder'])
                assert sha(folder/'predictions_seal.json')==z['pins'][str(folder)]
                masks.append(gaze.mask_from_seal(folder,md))
            rank,visible=masks
            for a,subset in (('paid history',touch),('outside paid history',~touch)):
                added=visible & ~rank & subset
                removed=rank & ~visible & subset
                r=dict(added_hit=int((added&y).sum()),added_false=int((added&~y).sum()),
                       removed_hit=int((removed&y).sum()),removed_false=int((removed&~y).sum()))
                totals[d][a].update(r)
                rows.append([d,v,a,*r.values()])
    doc=full.run.PUBLIC/(NAME+'_PROPAGATION')
    header=['方向','视频','此次答复改动覆盖','补入匹配','补入误选','删掉匹配','删掉误选']
    for d,arms in totals.items():
        rows.extend([d,'合计',k,*r.values()] for k,r in arms.items())
    write(doc.with_suffix('.json'),dict(predictions=sha(p),totals=totals,rows=rows))
    doc.with_suffix('.md').write_text('\n\n'.join((
        '# 严格二值回放改变了哪些候选行',
        '封存后仅做 GT 归因。用同句、同跟踪 ID、且当前时刻之前始终可达的至少一次答复概率改变，标记直接覆盖。'
        '分类包括受这次两种答复的历史差异覆盖的格与其余候选格。'
        '补入和删掉行以固定候选逐帧匹配计数。官方 ID 重匹配统计另列。',
        fair.table(header,rows),
        f'[完整 TrackEval]({NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(dict(totals),flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate','audit'))
    globals()[p.parse_args().phase]()
