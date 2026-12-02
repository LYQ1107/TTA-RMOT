"""Test a fresh spatial prior while replaying one frozen teacher ledger per video."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.special import expit, logit

from flex_uda.active import observation_learning_inputs as pcd_inputs
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_kitti_query_refresh_20261203'
OUT = full.OUT.with_name(NAME)
gaze, read, sha, write = full.gaze, full.read, full.sha, full.write
PRIMARY = full.PRIMARY
ARMS = ('SIDE_FRESH','SIDE_WRONG','SIDE_HALF','SIDE_LEARN')
PROJECTIONS = ('FRESH_AT_PARENT','PARENT_AT_FRESH')


def side_queries(texts):
    return np.array([bool(row['side'] and not (row['mot'] or row['hdir']))
                     for row in parse_v4_query_semantics(texts)])


def shift_probability(p, delta):
    result = p.copy()
    live = delta!=0
    result[live] = expit(logit(p[live].clip(1e-8,1-1e-8))+delta[live])
    return result


def shuffled_delta(delta, tracks):
    order = np.argsort(tracks,kind='stable')
    indices = np.empty_like(order)
    indices[order] = np.roll(order,1)
    return delta[:,indices]


class SideWeight:
    def __init__(self):
        self.num = .5
        self.den = 1.
        self.seen = set()
        self.scores = Counter()

    def estimate(self):
        return float(np.clip(self.num/self.den,0,1))

    def consume(self, key, held, fresh, actual, weight):
        diff = fresh-held
        if not diff or key in self.seen:
            return
        self.seen.add(key)
        for name,w in [('HOLD',0.),('FRESH',1.),('HALF',.5),('LEARN',weight)]:
            self.scores[name] += (held+w*diff-actual)**2
        self.num += diff*(actual-held)
        self.den += diff*diff


class SpatialReadout(PRIMARY.BudgetGaze):
    def __init__(self, texts, first_pcd, cap, *, fresh, held, frames, **kwargs):
        super().__init__(texts,first_pcd,cap,record_order=True,**kwargs)
        self.side = side_queries(texts)
        self.fresh,self.held,self.frames = fresh,held,frames
        self.side_weight = SideWeight()

    def record_before_questions(self, frame, tracks, margin, prediction):
        ix = self.frames[frame]
        np.testing.assert_array_equal(margin,self.held[:,ix])
        self.delta = np.where(self.side[:,None],self.fresh[:,ix]-margin,0.).astype(np.float64)
        self.wrong = shuffled_delta(self.delta,tracks)
        self.before = prediction
        self.weight = self.side_weight.estimate()

    def check_evidence(self, frame, tracks, q, k, margin, prediction, y):
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)
        held = self.before[q,k]
        fresh = shift_probability(held,self.delta[q,k])
        for a,b,p0,p1,obs in zip(q,k,held,fresh,y,strict=True):
            self.side_weight.consume((int(a),int(tracks[b])),float(p0),float(p1),float(obs),self.weight)

    def emit(self, margin, prediction):
        fresh = shift_probability(prediction,self.delta)
        shifted = {}
        for name,delta,p in (
            ('SIDE_FRESH',self.delta,fresh),
            ('SIDE_WRONG',self.wrong,shift_probability(prediction,self.wrong)),
            ('SIDE_HALF',.5*self.delta,.5*(prediction+fresh)),
            ('SIDE_LEARN',self.weight*self.delta,prediction+self.weight*(fresh-prediction)),
        ):
            # Only ParentMemory mutates during emit; discard that branch's changes.
            trial = copy(self)
            trial.parents = copy(self.parents)
            trial.parents.prev = self.parents.prev.copy()
            trial.parents.checked = self.parents.checked.copy()
            trial.parents.num = self.parents.num.copy()
            trial.parents.den = self.parents.den.copy()
            trial.parents.cost = self.parents.cost.copy()
            revised = margin+delta
            selected = super(SpatialReadout,trial).emit(revised,p)
            shifted[name] = selected
            shifted[name+'_ORDER'] = trial.readouts['DEPLOY_ORDER']
            shifted[name+'_PRIOR'] = revised
        original = super().emit(margin,prediction)
        self.readouts.update(shifted)
        return original


def protected_projection(scores, donor, protect, obs):
    open_order = np.where(protect,-np.inf,scores)
    return project_framewise(open_order,donor&~protect,obs) | (donor&protect)


def contract():
    assert side_queries(['left cars','right walkers','parked cars on the left','vehicles']).tolist()==[True,True,False,False]
    np.testing.assert_array_equal(shuffled_delta(np.array([[0,1,2]]),np.array([1,3,2])),[[1,2,0]])
    np.testing.assert_allclose(shift_probability(np.array([.5,.5,.5]),np.log([.5,1.,2.])),[1/3,.5,2/3])
    state = SideWeight()
    first = state.estimate()
    state.consume((1,1),.1,.9,1.,first)
    assert abs(state.estimate()-(.5+.8*.9)/(1+.8**2))<1e-12
    after = state.estimate()
    state.consume((1,1),.9,.1,0.,after)
    assert state.estimate()==after and len(state.seen)==1
    keep = protected_projection(np.array([[0.,10.,20.,30.]]),np.array([[1,1,0,0]],bool),
                                np.array([[1,0,0,1]],bool),np.array([[0,0],[0,1],[0,2],[0,3]]))
    np.testing.assert_array_equal(keep,[[True,False,True,False]])
    print('PASS spatial scope, identity shuffle, proper update and paid-preserving counts',flush=True)


def replay(case, root, data, fresh, held, obs, book, *, cutoff=None):
    c = case['case']
    direction,video,target = c['pair'],c['evaluated_video'],c['target']
    reference = full.location(case)[3]
    md = gaze.subset_metadata(target,video)
    frames = gaze.by_frame(obs)
    by_track = {int(track):np.flatnonzero((obs[:,1]==track) & (obs[:,0]<=cutoff if cutoff is not None else True))
                for track in np.unique(obs[:,1])}
    keep = obs[:,0]<=cutoff if cutoff is not None else np.ones(len(obs),bool)
    active = obs[keep]
    masks = PRIMARY.masks
    bank = [e for e in gaze.metadata(target)['episodes'] if e['video_id']==video]
    state = {}

    def build(*args,**kw):
        return SpatialReadout(*args,fresh=fresh,held=held,frames=frames,**kw)

    def capture(c, md, events, out, learner, cutoff=None):
        parent = masks(c,md,events,out,learner,cutoff)
        _,protect = gaze.live_masks(parent,active,learner.calls,by_track if cutoff is None else
                                   {int(track):np.flatnonzero(active[:,1]==track) for track in np.unique(active[:,1])})
        identity = learner.side[:,None] & ~protect
        state['base'] = parent
        state['mask'],state['order'] = {},{}
        order = operational_order(out['DEPLOY_ORDER'][:,keep],parent,active)
        state['order']['REFRESH'] = order
        state['protect'] = protect
        for name in ARMS:
            revised = np.where(learner.side[:,None],out[name+'_PRIOR'],held)
            overlay = full.VideoMargins(bank,revised.ravel())
            with patch.object(gaze,'margin_bank',return_value=overlay):
                changed = masks(c,md,events,dict(LEARNED=out[name]),learner,cutoff)
            pred = np.where(identity,changed,parent)
            rank = np.where(identity,out[name+'_ORDER'][:,keep],out['DEPLOY_ORDER'][:,keep])
            state['mask'][name] = pred
            state['order'][name] = operational_order(rank,pred,active)
        cal = learner.side_weight
        state['forecasts'] = dict(pairs=len(cal.seen),squared_error=dict(cal.scores),weight=cal.estimate())
        return parent

    root.mkdir(parents=True,exist_ok=True)
    # The shadow experiment reads the original feature tree and writes only under its new directory.
    with (patch.object(PRIMARY,'BudgetGaze',build),patch.object(PRIMARY,'masks',capture),
          patch.object(full,'location',return_value=(direction,video,target,root))):
        alias = root/'student'
        if not alias.exists():
            alias.symlink_to(reference/'student',target_is_directory=True)
        assert alias.resolve()==(reference/'student').resolve()
        _,paid,stats,_ = full.operate(case,data,journal=book,cutoff=cutoff)
    assert not paid and stats['actual_calls']==sum(cutoff is None or r['frame_id']<=cutoff for r in book)
    return state


def generate_one(case):
    guard = gaze.generation_guard()
    d,v,t,reference = full.location(case)
    root = OUT/d/v
    pin = root/'sealed.json'
    if pin.is_file():
        return read(pin)
    z = read(reference/'sealed.json')
    features = read(reference/'inputs.json')
    placed = Path(features['folder'])
    assert sha(reference/'inputs.json')==z['inputs_sha256'] and sha(reference/'answers.json')==z['answers_sha256']
    assert not z['GT_open_attempts'] and not z['teacher']['cache_hits']
    source = Path(z['task']['folder'])
    assert sha(source/'predictions_seal.json')==read(full.OUT/'before_GT.json')['predictions'][str(source)]
    book = read(reference/'answers.json')
    assert len(book)==z['actual_calls'] and all(max(a['causal_frames'])<=a['frame_id'] for a in book)
    use_verified_local_features()
    history = pcd_inputs.HISTORY/'features'/t/gaze.PAIRS[d][0]/'videos'/v
    a = read(history/'seal.json')
    assert sha(history/'seal.json')==features['live_margin_archive_sha256']
    for n in ('margin.npy','observations.npy','metadata.json'):
        assert sha(history/n)==a['files_sha256'][n]
    md = gaze.subset_metadata(t,v)
    obs = np.asarray(md['videos'][v]['observations'])
    np.testing.assert_array_equal(obs,np.load(history/'observations.npy'))
    assert [e['expression_id'] for e in md['episodes']]==[q['expression_id'] for q in read(history/'metadata.json')['queries']]
    fresh,held = (np.load(p,mmap_mode='r').reshape(-1,len(obs)) for p in (history/'margin.npy',placed/'margin.npy'))
    start = perf_counter()
    state = replay(case,root,features,fresh,held,obs,book)
    elapsed = perf_counter()-start
    np.testing.assert_array_equal(state['base'],gaze.mask_from_seal(source,md))
    mid = int((obs[0,0]+obs[-1,0])//2)
    prefix = replay(case,root/'prefix',features,fresh,held,obs,book,cutoff=mid)
    np.testing.assert_array_equal(state['base'][:,obs[:,0]<=mid],prefix['base'])
    for name in ARMS:
        np.testing.assert_array_equal(state['mask'][name][:,obs[:,0]<=mid],prefix['mask'][name])
        np.testing.assert_array_equal(state['order'][name][:,obs[:,0]<=mid],prefix['order'][name])
    mask = state['mask']
    parent = state['base']
    protect,orders = state['protect'],state['order']
    for name,count,order in (('FRESH_AT_PARENT','REFRESH','SIDE_FRESH'),('PARENT_AT_FRESH','SIDE_FRESH','REFRESH')):
        donor = parent if count=='REFRESH' else mask[count]
        mask[name] = protected_projection(orders[order],donor,protect,obs)
        for ix in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(mask[name][:,ix].sum(1),donor[:,ix].sum(1))
    tasks,edits = [],{}
    assert not guard
    scope = side_queries([e['query_text'] for e in md['episodes']])
    for name,pred in mask.items():
        changed = pred!=parent
        assert not changed[~scope].any() and not changed[protect].any()
        tasks.append(full.publish_prediction(root/name,md,pred,d,name))
        edits[name]=int(changed.sum())
    receipt = dict(direction=d,video=v,original=z['task'],new=tasks,edits=edits,seconds=elapsed,scope=int(scope.sum()),
                   calls=len(book),tokens=z['cost']['tokens'],parent_sha=sha(reference/'sealed.json'),
                   forecasts=state['forecasts'],GT_open_attempts=0)
    write(pin,receipt)
    print(d,v,round(elapsed,2),edits,flush=True)
    return receipt


def generate():
    guard = gaze.generation_guard()
    contract()
    plan = full.OUT/'plan.json'
    cases = read(plan)['cases']
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(generate_one,cases))
    tasks = [t for u in units for t in u['new']]
    assert len(tasks)==48 and sum(u['scope'] for u in units)==498 and not guard
    pins = {}
    for t in tasks:
        f = Path(t['folder'])
        gaze.verify_predictions(f)
        pins[str(f)]=sha(f/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(tasks=tasks,units=units,pins=pins,plan_sha256=sha(plan),GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_pcd_refresh_kitti_scope import data,hota

    pin = OUT/'before_GT.json'
    registered = read(pin)
    assert not registered['GT_open_attempts']
    for f,h in registered['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    official = evaluate_many(registered['tasks'],max_workers=20,use_cache=False)
    assert official['evaluated_tasks']==48 and not official['cache_hits']
    by,rows,cats,learn,gate = {},[],[],[],{}
    units = registered['units']
    for d in ('C2','C5'):
        matched = [u for u in units if u['direction']==d]
        tasks = [u['original'] for u in matched]+[t for t in registered['tasks'] if t['pair']==d]
        metrics = by[d] = {}
        for arm in ('REFRESH',*ARMS,*PROJECTIONS):
            selected = [t for t in tasks if t['method']==arm]
            assert len(selected)==4
            m,_,error = full.run.cold.result(selected)
            assert error==0
            scope = [a for t in selected for _,_,tag,a in data(t) if tag=='只含方位']
            assert len(scope)==249
            arma = np.stack(scope)
            arma[:,3]*=arma[:,0]
            m['SIDE_HOTA'] = hota(arma.sum(0))
            metrics[arm] = m
            rows.append([d,arm,*[m[k] for k in ('HOTA','SIDE_HOTA','DetA','AssA','IDF1')]])
            panel = full.categories(selected)
            cats.append([d,arm,panel['车辆'],panel['行人']])
        b,h,w = (metrics[n] for n in ('REFRESH','SIDE_FRESH','SIDE_WRONG'))
        gate[d] = dict(native=h['HOTA']-b['HOTA'],side=h['SIDE_HOTA']-b['SIDE_HOTA'],
                       side_vs_wrong=h['SIDE_HOTA']-w['SIDE_HOTA'],
                       rank_at_parent=metrics['FRESH_AT_PARENT']['HOTA']-b['HOTA'],
                       rank_at_fresh=h['HOTA']-metrics['PARENT_AT_FRESH']['HOTA'])
        n = sum(u['forecasts']['pairs'] for u in matched)
        learn.append([d,n,*[sum(u['forecasts']['squared_error'].get(k,0) for u in matched)/n if n else '—'
                           for k in ('HOLD','FRESH','HALF','LEARN')],
                      sum(u['calls'] for u in matched),sum(u['tokens'] for u in matched),sum(u['seconds'] for u in matched)])
    passed = all(a['native']>0 and a['side']>0 and a['side_vs_wrong']>0 and
                 min(a['rank_at_parent'],a['rank_at_fresh'])>=0 for a in gate.values())
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(before_GT=sha(pin),official=official,metrics=by,gate=gate,passed=passed,
                                     forecast_rows=learn,units=units))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 方位查询的单账本读出',
        '两源全部四视频，完整重放同一份实际付费地址和答复，原名单逐行复现。'
        '四个实验臂的中点因果前缀逐值相同，新预测封存后完成 48 份无缓存官评，HOTA 复算误差 0.0。',
        table(['方向','方法','HOTA','方位 HOTA','DetA','AssA','IDF1'],rows),
        table(['方向','方法','车辆 HOTA','行人 HOTA'],cats),
        table(['方向','原生差','方位差','方位差相对错配','固定原人数排序差','固定新人数排序差'],
              [[d,*a.values()] for d,a in gate.items()]),
        table(['方向','独立句–轨迹答复','旧锚 Brier','鲜锚 Brier','等权 Brier','递归 Brier','实际原调用','视觉 token','CPU 重放秒'],learn),
        f'事前门槛通过 {passed}。Brier 校验以确实购买的冻结教师软回答为准。'
        '各实验臂共享一次观察，无新增教师或 GPU。原图端到端速度仍有待用实时解码实测。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(passed,gate,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','report'))
    globals()[cli.parse_args().phase]()
