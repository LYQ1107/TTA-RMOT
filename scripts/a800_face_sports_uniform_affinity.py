"""Isolate the continuous jersey signal at the two rival cardinalities."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_sports_uniform_budget as budgets
from scripts import a800_face_sports_uniform_fair as fair
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

NAME = 'face_sports_uniform_affinity_20261202'
OUT = fair.OUT.with_name(NAME)
REPORT = fair.REPORT.with_name(NAME)
gaze, read, write, sha = fair.gaze, fair.read, fair.write, fair.sha
partition, sports = fair.partition, budgets.sports
MODES = ('HALF','ADAPT','SHAM')
GENERIC = False


class Mixing:
    def __init__(self):
        self.total = defaultdict(lambda:np.zeros(2))
        self.own = defaultdict(lambda:np.zeros(2))

    def coefficient(self,family,track):
        sufficient = self.total[family] - self.own.get((family,track),0.)
        return float(np.clip((4+sufficient[0])/(8+sufficient[1]),0,1))

    def add(self,family,track,base,alternative,yes):
        d = alternative-base
        stat = [d*(yes-base),d*d]
        self.total[family] += stat
        self.own[family,track] += stat


def orders(obs,source,mask,signs,affinity,locked,rules,teacher):
    original = fair.score_order(source,mask,signs,obs)
    outputs = {arm:original.copy() for arm in MODES}
    _,runs,_ = blocks(obs)
    seen = set()
    scores = Counter()
    mix = Mixing()
    for frame,cols in gaze.by_frame(obs).items():
        tracker = obs[cols,1]
        index = {int(t):i for i,t in enumerate(tracker)}
        source_p = (rankdata(source[:,cols],axis=1)-.5)/len(cols)
        visual_p = .5 + .5*affinity[:,cols]
        weights = {}
        for q,(family,_) in rules.items():
            value = visual_p[q]
            reference = source_p[q]
            supported = (signs[q,cols]!=0) & ~locked[q,cols]
            if not supported.any():
                continue
            if family not in weights:
                weights[family] = np.array([mix.coefficient(family,t) for t in tracker])
            weight = weights[family]
            for s in (-1,1):
                for selected in (False,True):
                    group = np.flatnonzero(supported & (signs[q,cols]==s) & (mask[q,cols]==selected))
                    if len(group)<2:
                        continue
                    rank_slots = np.sort(original[q,cols[group]])[::-1]
                    x,y,w = reference[group],value[group],weight[group]
                    preferences = (.5*(x+y),x+w*(y-x),.5*(x+np.roll(y,1)))
                    for arm,preference in zip(MODES,preferences,strict=True):
                        chosen = group[np.argsort(-preference,kind='stable')]
                        outputs[arm][q,cols[chosen]] = rank_slots
        for q,track,yes in teacher.get(frame,()):
            if q not in rules:
                continue
            j = index[track]
            record = q,runs[cols[j]]
            if record in seen:
                continue
            seen.add(record)
            if not signs[q,cols[j]]:
                continue
            family = rules[q][0]
            alpha = mix.coefficient(family,track)
            a,b = source_p[q,j],visual_p[q,j]
            scores.update(audits=1,source_brier=(a-yes)**2,visual_brier=(b-yes)**2,
                          half_brier=((a+b)*.5-yes)**2,adaptive_brier=(a+alpha*(b-a)-yes)**2)
            mix.add(family,track,a,b,yes)
    return original,outputs,scores


def contract():
    obs = np.array([(f,t) for f in (1,2) for t in range(9,13)])
    source = np.tile([[3.,2.,1.,0.]],(1,2))
    mask = np.ones_like(source,dtype=bool)
    sign = np.ones_like(source,dtype=np.int8)
    affinity = np.tile([[.36,.36,1.,.4]],(1,2))
    lock = np.tile([[True,False,False,False]],(1,2))
    rules = {0:('color',1)}
    teacher = {1:[(0,9,1.),(0,10,0.)]}
    base, rank, seen = orders(obs,source,mask,sign,affinity,lock,rules,teacher)
    _, early,_ = orders(obs[:4],source[:,:4],mask[:,:4],sign[:,:4],affinity[:,:4],
                       lock[:,:4],rules,teacher)
    assert seen['audits']==2
    assert rank['HALF'][0,2]>rank['HALF'][0,1] and base[0,2]<base[0,1]
    assert all(np.array_equal(x[:,:4],early[k]) and np.array_equal(x[lock],base[lock]) for k,x in rank.items())
    m = Mixing()
    m.add('color',4,.1,.9,1.)
    assert m.coefficient('color',4)==.5 and m.coefficient('color',5)>.5
    print('PASS exact paid slots, current-frame prefix and leave-current-track-out mixture',flush=True)


def one(job):
    guard = gaze.generation_guard()
    start = perf_counter()
    key,digest = job
    root = Path(key)
    ref = root/'sealed.json'
    assert sha(ref)==digest
    row = read(ref)
    assert not row['GT_open_attempts']
    d,v = root.parts[-2:]
    path = OUT/'units'/d/v
    pin = path/'sealed.json'
    if pin.exists():
        saved = read(pin)
        assert saved['reference_sha']==digest and not saved['GT_open_attempts']
        for task in saved['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return str(path),sha(pin)
    previous = {t['method']:t for t in row['reference']+row['tasks']}
    meta = gaze.subset_metadata(partition.TARGET,v)
    obs = np.asarray(meta['videos'][v]['observations'])
    source = sports.native_scores(d,v,meta)
    primary = gaze.mask_from_seal(Path(previous['P']['folder']),meta)
    texts = [q['query_text'] for q in meta['episodes']]
    desc = partition.parsed(texts)
    ids = {q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    base_pin = partition.OUT/'units'/d/v/'sealed.json'
    assert sha(base_pin)==row['primary']
    base_task = read(base_pin)['parent']
    base = gaze.mask_from_seal(Path(base_task['folder']),meta)
    old = fair.budget.independent.OUT/'units'/d/v/'sealed.json'
    data = read(old)
    assert not data['GT_open_attempts'] and read(base_pin)['parent_sha']==sha(old)
    book = Path(data['book'])
    assert sha(book)==data['answers_sha']
    answers = read(book)
    history, events = fair.history(answers,ids)
    fixed = sports.direct_cells(obs,len(ids),history)
    colour = partition.chroma.Reader(dict(target=partition.TARGET,evaluated_video=v))
    np.testing.assert_array_equal(obs,colour.obs)
    times = colour.times[colour.index]
    assert np.all(times<=obs[:,0]) and colour.sha==read(base_pin)['evidence']
    features = partition.replay(obs,base,fixed,source,colour.hist,colour.index,times,
                                events,desc,include_signs=True,continuous=not GENERIC)
    out, _, _, signs = features[:4]
    np.testing.assert_array_equal(primary,out['SCENE_SET'])
    early = obs[:,0] <= (obs[:,0].max()+obs[:,0].min())//2
    if GENERIC:
        from scripts import a800_face_sports_generic_persistence as memory

        reference, changes, stats = memory.order(obs,source,primary,signs,fixed,texts,events)
        _, prefix,_ = memory.order(obs[early],source[:,early],primary[:,early],signs[:,early],fixed[:,early],
                                  texts,events)
    else:
        affinity = features[4]
        reference, changes, stats = orders(obs,source,primary,signs,affinity,fixed,desc,events)
        _, prefix,_ = orders(obs[early],source[:,early],primary[:,early],signs[:,early],affinity[:,early],
                             fixed[:,early],desc,events)
    for tag,order in changes.items():
        np.testing.assert_array_equal(order[:,early],prefix[tag])
        np.testing.assert_array_equal(order[fixed],reference[fixed])
        np.testing.assert_array_equal(fair.project_framewise(order,primary,obs),primary)
    old_tasks, tasks = [], []
    counts = Counter()
    for opponent in fair.PAIRED:
        fixed_ref = previous['P_AT_'+opponent]
        old_mask = gaze.mask_from_seal(Path(fixed_ref['folder']),meta)
        donor = gaze.mask_from_seal(Path(previous[opponent]['folder']),meta)
        np.testing.assert_array_equal(fair.project_framewise(reference,donor,obs),old_mask)
        old_tasks.append(dict(fixed_ref,method='P_AT_'+opponent))
        for tag,order in changes.items():
            pred = fair.project_framewise(order,donor,obs)
            name = tag+'_AT_'+opponent
            if np.array_equal(pred,old_mask):
                old_tasks.append(dict(fixed_ref,method=name))
                continue
            folder = path/name
            gaze.seal_mask(folder,meta,pred.ravel(),target=partition.TARGET,model=gaze.PAIRS[d][0],
                           method=name,GT_open_attempts=len(guard))
            gaze.verify_predictions(folder)
            counts[name] = int((pred&~old_mask).sum())
            tasks.append(dict(pair=d,video=v,method=name,folder=str(folder)))
    assert not guard
    audit = {k:int(v) if k=='audits' else float(v) for k,v in stats.items()}
    write(pin,dict(reference_sha=digest,GT_open_attempts=0,stats=audit,changed=counts,tasks=tasks,
                   reused=old_tasks,seconds=perf_counter()-start,calls=len(answers)))
    return str(path), sha(pin)


def generate():
    guard = gaze.generation_guard()
    prior = fair.OUT/'before_GT.json'
    x = read(prior)
    assert len(x['units'])==90 and not x['GT_open_attempts']
    with ProcessPoolExecutor(max_workers=10) as pool:
        units = dict(pool.map(one,sorted(x['units'].items())))
    tasks = [t for path in units for t in read(Path(path)/'sealed.json')['tasks']]
    assert len(units)==90 and not guard
    write(OUT/'before_GT.json',dict(source_sha=sha(prior),units=units,tasks=tasks,GT_open_attempts=0))
    print('sealed',len(tasks),'nonidentical fixed-cardinality masks',flush=True)


def evaluate():
    path = OUT/'before_GT.json'
    master = read(path)
    assert not master['GT_open_attempts'] and master['source_sha']==sha(fair.OUT/'before_GT.json')
    official = gaze.official_part(path,OUT/'official.json')['official']
    by_arm = defaultdict(list)
    cost = defaultdict(Counter)
    for root,pin in master['units'].items():
        ref = Path(root)/'sealed.json'
        assert sha(ref)==pin
        row = read(ref)
        d = Path(root).parent.name
        for t in row['tasks']+row['reused']:
            by_arm[d,t['method']].append(t)
        cost[d].update(row['stats'])
        cost[d].update(seconds=row['seconds'],calls=row['calls'])
    results, boot = {},{}
    for key,tasks in by_arm.items():
        assert len(tasks)==45
        results[key], w, err = sports.result(tasks)
        assert err==0
        boot[key] = budgets.clustered(w)
        assert len(boot[key])==13
    rows, passed = [],{}
    advancing, comparison = ('RECURSIVE','TEMPORAL') if GENERIC else ('ADAPT','HALF')
    for d in partition.SPORTS:
        draw = np.random.RandomState(0).randint(13,size=(2000,13))
        passed[d] = False
        for opponent in fair.PAIRED:
            suffix = '_AT_'+opponent
            keys = ['P'+suffix,*[x+suffix for x in MODES]]
            base = results[d,keys[0]]['HOTA']
            values = {}
            for name,key in zip(('P',*MODES),keys,strict=True):
                point = results[d,key]['HOTA']
                values[name] = point
                a,b = [sports.hota(boot[d,k][draw].sum(1)) for k in (key,keys[0])]
                rows.append([d,opponent,name,point,point-base,*np.quantile(a-b,[.025,.975])])
            passed[d] |= values[advancing]>max(values[k] for k in ('P',comparison,'SHAM'))
    readouts = [[d,c['calls'],c['audits'],*[c[k]/c['audits'] if c['audits'] else None for k in
                 ('source_brier','visual_brier','half_brier','adaptive_brier')],c['seconds']]
                for d,c in sorted(cost.items())]
    write(REPORT.with_suffix('.json'),dict(official=official,source=sha(path),rows=rows,feedback=readouts,
          passed=passed,GT_open_attempts=0,new_teacher=0,new_GPU=0))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 泛称的连续身份排序' if GENERIC else '# SportsMOT 球衣连续证据的固定人数排序',
        ('90 个 DEV 单元，全部派生预测先封存再官评。只在相同原名单状态的未核验候选中换顺序。'
         if GENERIC else '90 个 DEV 单元，全部派生预测先封存再官评。只在置信符号和原名单相同的未核验候选中换顺序。') +
        '每种臂逐帧逐句人数与对应双视野对照完全相同，官评 HOTA 复算差为 0.0。',
        '严格匹配球员泛称，持续状态在轨迹中断后清空。' if GENERIC else
        '首次写收据时 NumPy 浮点需要转换为 JSON 数值。修复后续跑，已封存单元完整保留。',
        table(['方向','人数来源','排序','HOTA','较原排序差','95% 下界','95% 上界'],rows),
        table(['方向','原调用','可用教师反馈','当前 Brier','记忆 Brier' if GENERIC else '视觉 Brier',
               '半混 Brier','递归 Brier','合计进程秒'],
              [['—' if value is None else value for value in row] for row in readouts]),
        f'晋级结果为 C3 {passed["C3"]}、C4 {passed["C4"]}。'
        '教师反馈统计与官方固定人数排序分别计算。新增模型、GPU 和教师调用为零。',
        f'[事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(passed,flush=True)


def main():
    global GENERIC, MODES, NAME, OUT, REPORT
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    p.add_argument('--generic',action='store_true')
    opts = p.parse_args()
    GENERIC = opts.generic
    if GENERIC:
        from scripts import a800_face_sports_generic_persistence as memory

        MODES, NAME = memory.MODES, memory.NAME
        OUT = fair.OUT.with_name(NAME)
        REPORT = fair.REPORT.with_name(NAME)
        if opts.phase=='contract':
            memory.contract()
            return
    globals()[opts.phase]()


if __name__=='__main__':
    main()
