"""Change the selector's frozen prior without changing the prior used in inference."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, time_ns

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts import a800_face_causal_pareto as primary
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_causal_cold as cold
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_route1_fair_report import independent_cost
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_nomination_only_20261202'
OUT = primary.OUT.with_name(NAME)
MODULE = 'scripts.a800_face_kitti_nomination_only'
DIRECTIONS = ('C2', 'C5')
gaze, read, sha, write = primary.gaze, primary.read, primary.sha, primary.write


class HeldPrior:
    def __init__(self):
        self.last = None
        self.since = 0
        self.visible = set()
        self.values = {}
        self.refreshes = 0

    def update(self, frame, tracks, margin):
        current = set(map(int, tracks))
        self.since += 1
        if self.last is None or frame != self.last + 1 or current - self.visible or self.since == 4:
            self.since = 0
            self.refreshes += 1
            self.values = {int(track): margin[:, i].copy() for i, track in enumerate(tracks)}
        self.last, self.visible = frame, current
        return np.column_stack([self.values[int(t)] for t in tracks])


def nomination_parameters(dense, held, logits, mix):
    shifted = logits + (held.astype(float) - dense)
    probabilities = expit(shifted)
    return shifted, probabilities, np.einsum('s,sqt->qt', mix, probabilities)


class NominationGaze(primary.BudgetGaze):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held = HeldPrior()

    def step(self, frame, tracks, boxes, features, valid, margin, ask):
        self.nomination = self.held.update(frame, tracks, margin)
        return super().step(frame, tracks, boxes, features, valid, margin, ask)

    def choose(self, frame, tracks, margin, logits, probs, prediction, crosses, mix, batch, available, descriptors):
        if not np.array_equal(margin, self.nomination):
            logits, probs, prediction = nomination_parameters(margin, self.nomination, logits, mix)
        return super().choose(frame, tracks, self.nomination, logits, probs, prediction,
                              crosses, mix, batch, available, descriptors)


def contract():
    held = HeldPrior()
    a = np.array([[1., 2.]])
    np.testing.assert_array_equal(held.update(1, [1, 2], a), a)
    np.testing.assert_array_equal(held.update(2, [2, 1], 8*a), a[:, ::-1])
    np.testing.assert_array_equal(held.update(3, [1], 5*a[:, :1]), a[:, :1])
    np.testing.assert_array_equal(held.update(4, [1, 2], 3*a), 3*a)
    np.testing.assert_array_equal(held.update(6, [1, 2], 4*a), 4*a)
    for f in (7, 8, 9):
        np.testing.assert_array_equal(held.update(f, [1, 2], 5*a), 4*a)
    np.testing.assert_array_equal(held.update(10, [1, 2], 6*a), 6*a)
    residual = np.stack([a*.1, -a*.2])
    weights = np.array([.25, .75])
    b = np.array([[5., 4.]])
    logits, probs, mean = nomination_parameters(a, b, a + residual, weights)
    np.testing.assert_allclose(logits, b + residual)
    np.testing.assert_allclose(probs, expit(b + residual))
    np.testing.assert_allclose(mean, weights[0]*probs[0]+weights[1]*probs[1])
    assert held.refreshes == 4
    print('PASS causal refresh and unchanged input to inference contract', flush=True)


def registration():
    master = read(independent.OUT / 'before_GT.json')
    assert len(master['units']) == 148 and not master['GT_open_attempts']
    jobs = []
    for unit in read(primary.OUT / 'plan.json')['units']:
        c = unit['case']
        d,v = c['pair'],c['evaluated_video']
        if d not in DIRECTIONS:
            continue
        base = independent.OUT/'units'/d/v
        pin = master['units'][str(base)]
        assert sha(base/'sealed.json') == pin
        row = read(base/'sealed.json')
        assert not row['GT_open_attempts']
        jobs.append(dict(unit=unit, reference=str(base), reference_sha256=pin, calls=row['calls']))
    assert len(jobs)==8 and all(sum(j['unit']['case']['pair']==d for j in jobs)==4 for d in DIRECTIONS)
    return jobs


def execute(unit, folder, *, teacher=None, journal=None, nomination=False, cutoff=None, order=False):
    c=unit['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    assert t=='KITTI-V2'
    learners=[]
    cls=NominationGaze if nomination else primary.BudgetGaze
    def build(*args):
        g=cls(*args,reader=gaze.Reader(c),dest=folder,tag='F25',mode='KEEP',video=v,record_order=order)
        learners.append(g)
        return g
    output={}
    _,paid,stats=gaze.stream(c,teacher,folder,cutoff=cutoff,journal=journal,ranker_class=build,
                            feature_root=gaze.INPUT/'student'/d,extra_readouts=output,external_budget=False)
    meta=gaze.subset_metadata(t,v)
    pred=primary.masks(c,meta,paid if journal is None else journal,output,learners[0],cutoff)
    obs=np.asarray(meta['videos'][v]['observations'])
    ranking=operational_order(output['DEPLOY_ORDER'],pred,obs) if order else None
    if order:
        np.testing.assert_array_equal(project_framewise(ranking,pred,obs),pred)
    return meta,obs,pred,paid,stats,ranking


def one(row):
    guard=gaze.generation_guard()
    u=row['unit']
    d,v=(u['case'][k] for k in ('pair','evaluated_video'))
    root=OUT/'units'/d/v
    marker=root/'sealed.json'
    if marker.exists():
        old=read(marker)
        assert not old['GT_open_attempts'] and old['reference_sha256']==row['reference_sha256']
        assert sha(root/'actions.json')==old['journal_sha256']
        for t in old['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        return
    if root.exists():
        root.rename(root.with_name(f'{v}_incomplete_{time_ns()}'))
    root.mkdir(parents=True)
    ref=Path(row['reference'])/'sealed.json'
    assert sha(ref)==row['reference_sha256']
    base=read(ref)
    file=Path(base['book'])
    assert sha(file)==base['answers_sha']
    old_actions=read(file)
    start=perf_counter()
    m,o,a,pay,stat,base_order=execute(u,root,journal=old_actions,order=True)
    assert not pay and stat['actual_calls']==base['calls']==len(old_actions)
    np.testing.assert_array_equal(a,gaze.mask_from_seal(Path(base['task']['folder']),m))
    teacher=gaze.MeteredTeacher(root/'teacher.sqlite')
    teacher.start()
    meta,obs,b,events,stat,held_order=execute(u,root,teacher=teacher,nomination=True,order=True)
    stop=perf_counter()
    info=teacher.client.close()
    assert info['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and info['backend_unmodified']
    assert not info['cache_hits'] and stat['actual_calls']==len(events)==teacher.usage['calls']
    assert all(not j['cache_hit'] and max(j['causal_frames'])<=j['frame_id'] for j in events)
    np.testing.assert_array_equal(o,obs)
    assert [q['expression_id'] for q in m['episodes']]==[q['expression_id'] for q in meta['episodes']]
    cut=int(np.unique(o[:,0])[len(np.unique(o[:,0]))//2])
    _,_,replay,pay,_,_=execute(u,root,journal=events,nomination=True,cutoff=cut)
    assert not pay
    np.testing.assert_array_equal(replay,b[:,o[:,0]<=cut])
    tasks=[dict(base['task'],method='DENSE')]
    outputs=(('HOLD_NOMINATION',b,b),('H_at_D',project_framewise(held_order,a,o),a),
             ('D_at_H',project_framewise(base_order,b,o),b))
    for method,pred,k in outputs:
        for ix in gaze.by_frame(o).values():
            np.testing.assert_array_equal(pred[:,ix].sum(1),k[:,ix].sum(1))
        dest=root/method
        gaze.seal_mask(dest,m,pred.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=method,GT_open_attempts=len(guard))
        tasks.append(dict(pair=d,video=v,method=method,folder=str(dest)))
    write(root/'actions.json',events)
    write(root/'batches.json',teacher.batches)
    common=lambda t:Counter(tuple(e[k] for k in ('frame_id','query_id','track_id','view')) for e in t)
    cost=independent_cost(base,file)
    assert not guard and cost['calls']==base['calls']
    write(marker,dict(tasks=tasks,reference_sha256=sha(ref),old_journal=str(file),old_journal_sha256=sha(file),
          journal_sha256=sha(root/'actions.json'),batches_sha256=sha(root/'batches.json'),old=dict(cost),
          nomination=dict(teacher.usage),shared_addresses=sum((common(events)&common(old_actions)).values()),
          cut=cut,wall=stop-start,queries=len(m['episodes']),GT_open_attempts=0))
    print(d,v,'sealed',len(events),'calls',teacher.usage['tokens'],'tokens',flush=True)


def launch():
    guard=gaze.generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=registration()
    cards=(OUT/'admission.json')
    if not cards.exists():
        snap=cold.snapshot()
        assigned=[v['index'] for v in snap.values() if cold.admitted(v)][:4]
        assert len(assigned)==4
        buckets=[[] for _ in assigned]
        sizes=[0 for _ in assigned]
        for job in sorted(jobs,key=lambda r:-r['calls']):
            j=int(np.argmin(sizes))
            buckets[j].append(job)
            sizes[j]+=job['calls']
        write(cards,dict(devices=assigned,snapshot=snap,buckets=buckets))
    plan=read(cards)
    def worker(i):
        gpu=plan['devices'][i]
        bucket=plan['buckets'][i]
        pending=any(not (OUT/'units'/r['unit']['case']['pair']/r['unit']['case']['evaluated_video']/'sealed.json').is_file()
                    for r in bucket)
        if not pending:
            return
        snap=cold.snapshot()[gpu]
        assert cold.admitted(snap),snap
        with (OUT/f'worker{i}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',str(i)],check=True,stdout=f,
                           stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker,range(4)))
    seals,tasks={},[]
    for row in jobs:
        d,v=(row['unit']['case'][k] for k in ('pair','evaluated_video'))
        root=OUT/'units'/d/v
        s=read(root/'sealed.json')
        assert s['reference_sha256']==row['reference_sha256'] and not s['GT_open_attempts']
        seals[str(root)]=sha(root/'sealed.json')
        tasks.extend(s['tasks'])
    assert len(seals)==8 and len(tasks)==32 and not guard
    write(OUT/'before_GT.json',dict(units=seals,tasks=tasks,GT_open_attempts=0))


def worker(index):
    primary.configure_worker()
    for row in read(OUT/'admission.json')['buckets'][index]:
        one(row)


def selector_history(observations, before, after):
    prior=HeldPrior()
    age={}
    for f,ids in sorted(gaze.by_frame(observations).items()):
        prior.update(f,observations[ids,1],np.zeros((1,len(ids))))
        age[int(f)]=prior.since
    key=('frame_id','query_id','track_id','view')
    a,b=[Counter(tuple(j[k] for k in key) for j in ledger) for ledger in (before,after)]
    only_a,only_b=a-b,b-a
    out={}
    for group in ('FRESH_PRIOR','HELD_PRIOR'):
        ref=group=='FRESH_PRIOR'
        def total(counts):
            return sum(n for (f,*_),n in counts.items() if (age[f]==0)==ref)
        out[group]=dict(dense_calls=total(a),hold_calls=total(b),
                        dense_only=total(only_a),hold_only=total(only_b))
    return out


def evaluate():
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_student_refresh_attribution import answer_stats
    from scripts.a800_face_kitti_nomination_slices import table_rows

    path=OUT/'before_GT.json'
    master=read(path)
    assert not master['GT_open_attempts'] and len(master['tasks'])==32
    official=gaze.official_part(path,OUT/'official.json')['official']
    directions={}
    comparisons=[]
    points=[]
    costs=[]
    hypothesis_rows=[]
    budget_match=True
    for d in DIRECTIONS:
        group=[t for t in master['tasks'] if t['pair']==d]
        scores={}
        for family,selection in [('ALL',group),('EXCLUDE_0005',[t for t in group if t['video']!='0005'])]:
            values={}
            for name in ('DENSE','HOLD_NOMINATION','H_at_D','D_at_H'):
                metrics,_,err=result([t for t in selection if t['method']==name])
                assert err<=1e-9
                values[name]=metrics
            scores[family]=values
            a,b,p,q=(values[n]['HOTA'] for n in ('DENSE','HOLD_NOMINATION','H_at_D','D_at_H'))
            comparisons.append([d,family,a,b,b-a,p-a,b-q])
        directions[d]=scores
        for video in sorted({t['video'] for t in group}):
            items=[t for t in group if t['video']==video]
            unit=OUT/'units'/d/video
            row=read(unit/'sealed.json')
            m=gaze.subset_metadata('KITTI-V2',video)
            obs=np.asarray(m['videos'][video]['observations'])
            ids={r['expression_id']:i for i,r in enumerate(m['episodes'])}
            actual=truth(m,'KITTI-V2',video)
            base,change=(read(p) for p in (Path(row['old_journal']),unit/'actions.json'))
            assert sha(Path(row['old_journal']))==row['old_journal_sha256'] and sha(unit/'actions.json')==row['journal_sha256']
            x,y=(answer_stats(j,ids,obs,actual)[0] for j in (base,change))
            budget_match &= row['old']['calls']==row['nomination']['calls']
            budget_match &= row['old']['tokens']==row['nomination']['tokens']
            costs.append([d,video,len(base),len(change),row['old']['tokens'],row['nomination']['tokens'],
                          row['shared_addresses'],x['true_address'],y['true_address'],x['true_yes'],y['true_yes'],
                          x['false_yes'],y['false_yes']])
            for label,z in selector_history(obs,base,change).items():
                hypothesis_rows.append([d,video,label,z['dense_calls'],z['hold_calls'],
                                        z['dense_only'],z['hold_only']])
            a,b,p,q=(result([next(t for t in items if t['method']==k)])[0]['HOTA']
                     for k in ('DENSE','HOLD_NOMINATION','H_at_D','D_at_H'))
            points.append([d,video,a,b,b-a,p-a,b-q])
    passed=budget_match and all(min(r[4:])>0 for r in comparisons if r[1]=='ALL')
    passed &= all(r[4]>0 for r in comparisons if r[1]=='EXCLUDE_0005')
    slice_rows, slices=table_rows(master['tasks'],directions)
    write(primary.PUBLIC/(NAME+'.json'),dict(seal=sha(path),official=official,directions=directions,
          comparisons=comparisons,videos=points,costs=costs,slices=slices,history=hypothesis_rows,
          budget_match=budget_match,passed=passed))
    (primary.PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 只把过去分数用于选题',
        'C2 和 C5 两方向各四段。最终直接保持稠密源，HOLD 只替换提名用的即时先验。'
        '所有预测均先零 GT 封存再独立官评，直接教师实答保持冻结。所有视频为开发集。',
        table(['方向','范围','DENSE','HOLD','HOTA 差','同 DENSE 人数差','同 HOLD 人数差'],comparisons),
        table(['方向','视频','DENSE','HOLD','HOTA 差','同 DENSE 人数差','同 HOLD 人数差'],points),
        '## 已登记语义切面',
        '沿用封存的车／行人映射、方位词解析及动静分类。切面可重合，每个值均用官方 19 阈值 TP 加权重新合并。',
        table(['方向','切面','表达','DENSE','HOLD','HOTA 差','同 DENSE 人数差','同 HOLD 人数差'],slice_rows),
        table(['方向','视频','原问答','新问答','原 token','新 token','共有问答',
               '原真地址','新真地址','真 Yes 原','真 Yes 新','错 Yes 原','错 Yes 新'],costs),
        '## 源分刷新后提名是否仍不同',
        '在 FRESH_PRIOR 帧两臂提名端当前源分相同。这些帧的新旧地址差反映了此前不同问答导致的路径差异。'
        '两个累计状态不再可直接比较为单个递归算子的消融。HELD_PRIOR 的差异也包含当前持有的分数。',
        table(['方向','视频','当前参考','原问答','新问答','仅原臂地址','仅新臂地址'],hypothesis_rows),
        f'次数及视觉 token 逐视频同时相等为 {budget_match}。事先登记的机制检验通过为 {passed}。'
        '真地址与 Yes 归因只使用封存后的固定匹配。两臂使用准备好的学生输入，无原图墙钟声称。',
        '[事前协议]('+NAME+'_PROTOCOL.md) · [上一轮输入与提名同时变化](face_student_refresh_joined_20261202.md)',
    ))+'\n',encoding='utf-8')


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    parser.add_argument('index',type=int,nargs='?')
    a=parser.parse_args()
    if a.phase=='worker':
        worker(a.index)
    else:
        globals()[a.phase]()


if __name__=='__main__':
    main()
