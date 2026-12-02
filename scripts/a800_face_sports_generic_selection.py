"""Fixed-cardinality selection with causal continuity for generic SportsMOT queries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import csv

import numpy as np

from scripts import a800_face_sports_generic_persistence as generic
from scripts import a800_face_sports_uniform_fair as fair
from scripts import a800_face_sports_uniform_budget as budgets
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_generic_selection_20261202'
OUT = fair.OUT.with_name(NAME)
REPORT = fair.REPORT.with_name(NAME)
gaze,read,write,sha = fair.gaze,fair.read,fair.write,fair.sha
sports = budgets.sports
REWARD = {'QUARTER':.25,'MAX':1.,'SHAM':.25}
MODELS = ('P',*fair.PAIRED)
COMBINATIONS = [('P',d) for d in MODELS]+[(k,d) for k in fair.PAIRED for d in ('P',k)]
SURVIVAL = False
RETENTION_OUT = OUT


def replay(obs,prior,static,known,*,strength,wrong=False,quality=None):
    result = np.zeros_like(static)
    previous = {}
    last = None
    diagnostics = Counter()
    for frame,cols in gaze.by_frame(obs).items():
        tracks = obs[cols,1]
        last_state = previous if last==frame-1 else {}
        common = np.fromiter((t in last_state for t in tracks),bool,len(tracks))
        reward = np.zeros((len(prior),len(cols)),dtype=bool)
        if common.any():
            reward[:,common] = np.column_stack([last_state[t] for t in tracks[common]])
        if wrong and common.any():
            co = np.flatnonzero(common)
            stable = co[np.argsort(tracks[co],kind='stable')]
            ranking_bias = reward.copy()
            ranking_bias[:,stable] = np.roll(reward[:,stable],1,axis=1)
        else:
            ranking_bias = reward
        old = static[:,cols]
        locked = known[:,cols]
        ranks = np.argsort(np.argsort(-prior[:,cols],axis=1,kind='stable'),axis=1,kind='stable')
        value = 1.-ranks/len(cols)+strength*ranking_bias
        if quality is not None:
            value += .5*quality[cols]
        value[locked] = -np.inf
        need = (old & ~locked).sum(axis=1)
        pick = np.argsort(np.argsort(-value,axis=1,kind='stable'),axis=1,kind='stable') < need[:,None]
        current = (pick & ~locked) | (old & locked)
        np.testing.assert_array_equal(current.sum(axis=1),old.sum(axis=1))
        np.testing.assert_array_equal(current[locked],old[locked])
        if common.any():
            diagnostics['exposure'] += int(common.sum())*len(prior)
            diagnostics['flips'] += int(np.count_nonzero(current[:,common]!=reward[:,common]))
        result[:,cols] = current
        previous = dict(zip(tracks,current.T,strict=True))
        last = frame
    return result,diagnostics


def contract():
    obs = np.array([[1,1],[1,2],[2,1],[2,2],[4,1],[4,2]])
    source = np.array([[2.,1.,1.,2.,1.,2.]])
    original = np.array([[True,False,False,True,False,True]])
    lock = np.zeros_like(original)
    np.testing.assert_array_equal(replay(obs,source,original,lock,strength=0)[0],original)
    result, stats = replay(obs,source,original,lock,strength=1)
    np.testing.assert_array_equal(result,[[True,False,True,False,False,True]])
    assert stats['exposure']==2 and stats['flips']==0
    np.testing.assert_array_equal(replay(obs[:4],source[:,:4],original[:,:4],lock[:,:4],strength=1)[0],result[:,:4])
    assert np.array_equal(replay(obs,source,original,lock,strength=1,wrong=True)[0],original)
    lock[:,3] = True
    assert np.array_equal(replay(obs,source,original,lock,strength=1)[0],original)
    print('PASS exact fixed count, paid membership, identity gaps, prefix and scrambled-head controls',flush=True)


def name(model,donor):
    return model if model==donor else model+'_AT_'+donor


def generate_unit(record):
    scope = gaze.generation_guard()
    start = perf_counter()
    source,digest = record
    root = Path(source)
    d,v = root.parts[-2:]
    ref = root/'sealed.json'
    row = read(ref)
    assert sha(ref)==digest and not row['GT_open_attempts']
    out = OUT/'units'/d/v
    pin = out/'sealed.json'
    if pin.exists():
        saved = read(pin)
        assert saved['parent_sha']==digest and not saved['GT_open_attempts']
        for task in saved['new']:
            gaze.verify_predictions(Path(task['folder']))
        return str(out),sha(pin)
    tasks = {t['method']:t for t in row['reference']+row['tasks']}
    meta = gaze.subset_metadata(fair.partition.TARGET,v)
    obs = np.asarray(meta['videos'][v]['observations'])
    texts = [x['query_text'] for x in meta['episodes']]
    generic_ids,_ = generic.expressions(texts)
    ids = np.asarray(generic_ids,dtype=int)
    assert not (set(ids)&fair.partition.parsed(texts).keys())
    qids = {x['expression_id']:i for i,x in enumerate(meta['episodes'])}
    active = {meta['episodes'][i]['expression_id'] for i in ids}
    actual = {}
    order = {}
    locked = {}
    # The jersey evidence is neutral for all scoped generic expressions.
    neutral = np.zeros((len(ids),len(obs)),dtype=np.int8)
    for m in MODELS:
        actual[m] = gaze.mask_from_seal(Path(tasks[m]['folder']),meta)
    source = fair.budget.independent.OUT/'units'/d/v/'sealed.json'
    info = read(source)
    book = Path(info['book'])
    assert not info['GT_open_attempts'] and sha(book)==info['answers_sha']
    main_records = read(book)
    assert not any(a['query_id'] in active for a in main_records)
    order['P'] = fair.score_order(sports.native_scores(d,v,meta)[ids],actual['P'][ids],neutral,obs)
    locked['P'] = np.zeros_like(neutral,dtype=bool)
    ctrl = fair.budget.kd.OUT/'units'/row['costs']['FACE']['tag']/d/v
    kd_pin = ctrl/'sealed.json'
    assert sha(kd_pin)==row['controls']['FACE']
    fixed = read(kd_pin)
    face = fixed['outputs']['FACE']
    assert not fixed['GT_open_attempts'] and face['steps']==4800 and face['features']==9352
    answers = ctrl/'FACE/answers.json'
    assert sha(answers)==face['answers_sha']
    control_history,_ = fair.history(read(answers),qids,control=True)
    control_locks = sports.direct_cells(obs,len(qids),control_history)[ids]
    for m in fair.PAIRED:
        f = Path(tasks[m+'_RAW']['folder'])/'causal_scores.npy'
        assert sha(f)==row['score_pins'][str(f)]
        order[m] = fair.score_order(np.load(f,mmap_mode='r')[ids],actual[m][ids],neutral,obs)
        locked[m] = control_locks
    early = obs[:,0] <= (obs[:,0].min()+obs[:,0].max())//2
    fresh, reused, diag = [],[],{}
    variants = {a:dict(strength=b,wrong=a=='SHAM') for a,b in REWARD.items()}
    survival_audit = {}
    if SURVIVAL:
        from scripts import a800_face_sports_survival as forecast

        bank = meta['videos'][v]
        boxes = np.asarray([x.split(',')[2:6] for x in bank['lines']],dtype=float)
        args = bank['width'],bank['height']
        chance,age,survival_audit,_ = forecast.estimate(obs,boxes,*args)
        prefix,_,_,_ = forecast.estimate(obs[early],boxes[early],*args)
        np.testing.assert_array_equal(chance[early],prefix)
        scrambled = chance.copy()
        for cols in gaze.by_frame(obs).values():
            order_by_id = cols[np.argsort(obs[cols,1],kind='stable')]
            scrambled[order_by_id] = np.roll(chance[order_by_id],1)
        variants = {'SURVIVE':dict(strength=1.,quality=chance),'AGE':dict(strength=1.,quality=age),
                    'WRONG':dict(strength=1.,quality=scrambled),'NO_RETENTION':dict(strength=0.,quality=chance)}
        new_root = RETENTION_OUT/'units'/d/v
        old_pin = new_root/'sealed.json'
        old_index = read(RETENTION_OUT/'before_GT.json')
        assert not old_index['GT_open_attempts'] and sha(old_pin)==old_index['units'][str(new_root)]
        old = read(old_pin)
        assert not old['GT_open_attempts'] and old['parent_sha']==digest
        previous_max = {t['method']:t for t in old['new']+old['reused'] if t['method'].startswith('MAX__')}
    for model,donor in COMBINATIONS:
        pairing = name(model,donor)
        original = tasks[pairing]
        full_mask = actual[model] if model==donor else gaze.mask_from_seal(Path(original['folder']),meta)
        original_subset = full_mask[ids]
        check = fair.project_framewise(order[model],actual[donor][ids],obs)
        np.testing.assert_array_equal(check,original_subset)
        reused.append(dict(original,method=pairing))
        _,diag[pairing] = replay(obs,order[model],original_subset,locked[model],strength=0)
        if SURVIVAL:
            maximum = 'MAX__'+pairing
            reused.append(previous_max[maximum])
            diag[maximum] = old['changes'][maximum]
        for arm,args in variants.items():
            if model!='P' and arm=='SHAM':
                continue
            tag = arm+'__'+pairing
            changed,diag[tag] = replay(obs,order[model],original_subset,locked[model],**args)
            prefix_args = dict(args,quality=args['quality'][early]) if 'quality' in args else args
            prefix,_ = replay(obs[early],order[model][:,early],original_subset[:,early],locked[model][:,early],**prefix_args)
            np.testing.assert_array_equal(changed[:,early],prefix)
            if np.array_equal(changed,original_subset):
                reused.append(dict(original,method=tag))
                continue
            bits = full_mask.copy()
            bits[ids] = changed
            path = out/tag
            gaze.seal_mask(path,meta,bits.ravel(),target=fair.partition.TARGET,model=gaze.PAIRS[d][0],
                           method=tag,GT_open_attempts=len(scope))
            gaze.verify_predictions(path)
            fresh.append(dict(pair=d,video=v,method=tag,folder=str(path)))
    assert not scope
    seq = [v+'+'+meta['episodes'][i]['expression_id'] for i in ids]
    write(pin,dict(parent_sha=digest,generic=seq,GT_open_attempts=0,new=fresh,reused=reused,changes=diag,
                   survival={int(k):dict(m) for k,m in survival_audit.items()},
                   calls=len(main_records),seconds=perf_counter()-start))
    return str(out),sha(pin)


def generate():
    audit = gaze.generation_guard()
    parent = fair.OUT/'before_GT.json'
    frozen = read(parent)
    assert not frozen['GT_open_attempts'] and len(frozen['units'])==90
    with ProcessPoolExecutor(max_workers=8) as ex:
        units = dict(ex.map(generate_unit, sorted(frozen['units'].items())))
    tasks = [t for k in units for t in read(Path(k)/'sealed.json')['new']]
    assert len(units)==90 and not audit
    write(OUT/'before_GT.json',dict(parent_sha=sha(parent),units=units,tasks=tasks,GT_open_attempts=0))
    print(len(tasks),'changed masks with preserved counts',flush=True)


def subset(task,scope):
    folder = Path(task['folder'])
    receipt = read(folder/'official_completion.json')
    detail = folder/'results/pedestrian_detailed.csv'
    assert sha(detail)==receipt['detailed_sha256']
    full = np.zeros((4,19))
    with detail.open() as file:
        rows = [r for r in csv.DictReader(file) if r['seq'] in scope]
    assert len(rows)==len(scope)
    for r in rows:
        tp,fp,fn,ass = np.array([[float(r[f'{m}___{n}']) for n in range(5,100,5)]
                                  for m in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
        full += (tp,fp,fn,tp*ass)
    return full


def evaluate():
    source = OUT/'before_GT.json'
    pin = read(source)
    assert not pin['GT_open_attempts'] and pin['parent_sha']==sha(fair.OUT/'before_GT.json')
    official = gaze.official_part(source,OUT/'official.json')['official']
    metrics, scopes, activity = defaultdict(list),{},defaultdict(Counter)
    survival = defaultdict(Counter)
    for root,digest in pin['units'].items():
        receipt = Path(root)/'sealed.json'
        assert sha(receipt)==digest
        r = read(receipt)
        d,v = Path(root).parts[-2:]
        for m in r.get('survival',{}).values():
            survival[d].update(m)
        scopes[d,v] = set(r['generic'])
        for key in r['changes']:
            activity[d,key].update(r['changes'][key])
        for task in r['new']+r['reused']:
            metrics[d,task['method']].append(task)
    scores, weights, rows = {},{},[]
    for (d,arm),tasks in sorted(metrics.items()):
        assert len(tasks)==45 and sum(len(scopes[d,t['video']]) for t in tasks)==105
        values, by_video, error = sports.result(tasks)
        assert error==0
        weights[d,arm] = budgets.clustered(by_video)
        assert len(weights[d,arm])==13
        scores[d,arm] = values['HOTA']
        tp,fp,fn,atp = sum(subset(t,scopes[d,t['video']]) for t in tasks)
        det = tp / np.maximum(tp+fp+fn,1)
        ass = atp / np.maximum(tp,1)
        edits = activity[d,arm]
        rows.append([d,arm,values['HOTA'],100*np.sqrt(det*ass).mean(),100*det.mean(),100*ass.mean(),
                     int(tp[9]),int(fp[9]),edits['flips']/edits['exposure']])
    paired, gate = [],{}
    narrowed = []
    for d in fair.SPORTS:
        draw = np.random.RandomState(0).randint(13,size=(2000,13))
        def compare(arm,base):
            h1,h0 = (sports.hota(weights[d,m][draw].sum(1)) for m in (arm,base))
            delta = scores[d,arm]-scores[d,base]
            paired.append([d,arm,base,delta,*np.quantile(h1-h0,[.025,.975])])
            return delta
        modes = ('SURVIVE','AGE','WRONG','NO_RETENTION') if SURVIVAL else ('QUARTER','MAX')
        for n in modes:
            reference = 'MAX__' if SURVIVAL else ''
            gains = [compare(n+'__'+name('P',donor),reference+name('P',donor)) for donor in MODELS]
            reciprocal = []
            for opponent in fair.PAIRED:
                reciprocal.append(compare(n+'__'+name('P',opponent),n+'__'+opponent))
                reciprocal.append(compare(n+'__P',n+'__'+name(opponent,'P')))
            if SURVIVAL:
                if n=='SURVIVE':
                    against_wrong = compare('SURVIVE__P_AT_FACE_POOLED','WRONG__P_AT_FACE_POOLED')
                    gate[d,n] = bool(gains[0]>=0 and gains[2]>0 and against_wrong>0)
                    max_gap = compare('MAX__P_AT_FACE_POOLED','MAX__FACE_POOLED')
                    narrowed.append(reciprocal[2]>max_gap)
            else:
                sham = [compare(n+'__'+name('P',d0),'SHAM__'+name('P',d0)) for d0 in MODELS]
                gate[d,n] = bool(gains[0]>0 and min(reciprocal)>=0 and min(sham)>0)
    audit = [[d,a['count'],a['positive'],a['forecast']/a['count'],a['previous_age']/a['count'],a['prior']/a['count']]
             for d,a in sorted(survival.items())]
    advanced = all(gate.values()) and any(narrowed) if SURVIVAL else any(
        all(gate[d,a] for d in fair.SPORTS) for a in ('QUARTER','MAX'))
    write(REPORT.with_suffix('.json'),dict(official=official,seal=sha(source),values=rows,comparisons=paired,
          passed={f'{d}/{n}':v for (d,n),v in gate.items()},passed_stage=advanced,survival_audit=audit,
          new_teacher=0,new_GPU=0,GT_open_attempts=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 固定人数的因果存续选集' if SURVIVAL else '# SportsMOT 泛称的固定人数连续选集',
        '90 个 DEV 单元，每方向 105 条泛称。状态只连续继承上一帧，原付费锁定与逐帧人数均通过。'
        '所有变化预测先封存再独立官评。HOTA 复算差为 0.0。',
        table(['方向','臂','完整 HOTA','泛称 HOTA','泛称 DetA','泛称 AssA','TP50','FP50','身份翻转率'],rows),
        table(['方向','方法','参照','HOTA 差','95% 下界','95% 上界'],paired),
        *(('过去已到期的轨迹存续事件为 GT-free 反馈。',
           table(['方向','到期','存续','估计 Brier','年龄分 Brier','.5 Brier'],audit)) if SURVIVAL else ()),
        '晋级情况按方向、名额见机器表。锁定部分使用原固定人数办法的当前选择。'
        '翻转率分母为同一轨迹相邻两帧均有观测的泛称单元。新增 GPU、教师或训练为零。',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(gate,flush=True)


def main():
    global SURVIVAL, NAME, REPORT, OUT
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    p.add_argument('--survival',action='store_true')
    opts = p.parse_args()
    SURVIVAL = opts.survival
    if SURVIVAL:
        from scripts import a800_face_sports_survival as forecast

        NAME = forecast.NAME
        OUT = fair.OUT.with_name(NAME)
        REPORT = fair.REPORT.with_name(NAME)
        if opts.phase=='contract':
            forecast.contract()
    globals()[opts.phase]()


if __name__=='__main__':
    main()
