"""Restrict explicit opposing memberships using independent causal geometry."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image

from flex_uda.active.query_entailment import describe
from scripts import a800_face_kitti_add_persistence as persistence
from scripts import a800_face_kitti_motion_witness as motion
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_signed_consistency_20261202'
SOURCE = persistence.OUT.with_name(persistence.OUT.name+'_prior')
OUT = persistence.OUT.with_name(NAME)
REPORT = persistence.REPORT.with_name(NAME)
read,write,sha,gaze = persistence.read,persistence.write,persistence.sha,persistence.gaze
ARMS = ('SIDE','MOTION','JOINT','SHAM')
STATIC = False
AXES = {'position':('position:left','position:right'),'motion':('stationary','moving')}
EXPLICIT = re.compile(r'\b(?:on (?:the )?(left|right)|(left|right)[ -]side)\b')


def pairs(texts):
    groups = {key:defaultdict(lambda:[[],[]]) for key in AXES}
    for i,text in enumerate(texts):
        tags = describe(text)
        if not tags:
            continue
        for axis,tern in AXES.items():
            if sum(term in tags for term in tern)!=1:
                continue
            k = int(tern[1] in tags)
            if axis=='position':
                cues = {x for m in EXPLICIT.findall(text.lower()) for x in m if x}
                if cues!={tern[k].split(':')[1]}:
                    continue
            groups[axis][tags-{tern[k]}][k].append(i)
    return {axis:[v for v in group.values() if all(v)] for axis,group in groups.items()}


def remove_conflicts(matrix, protected, families, choice, reversed_evidence=False):
    out = matrix.copy()
    for queries in families:
        both = out[queries[0]].any(0)&out[queries[1]].any(0)
        for winner in (0,1):
            loser = queries[1-winner]
            signal = choice==((1-winner) if reversed_evidence else winner)
            cols = np.flatnonzero(both&signal&~(protected[loser]&out[loser]).any(0))
            out[np.ix_(loser,cols)] = False
    return out


def apply(base, protected, groups, side, moving):
    status = moving.astype(np.int8)*2-1
    # One-sided witness. The opposite arm deliberately reverses this evidence.
    args = (protected,groups['motion'],status)
    move = remove_conflicts(base,*args)
    return dict(SIDE=remove_conflicts(base,protected,groups['position'],side),MOTION=move,
                JOINT=remove_conflicts(move,protected,groups['position'],side),
                SHAM=remove_conflicts(remove_conflicts(base,*args,reversed_evidence=True),
                                      protected,groups['position'],side,reversed_evidence=True))


def contract():
    phrases=['white cars on the left','white cars on the right','white cars moving',
             'white cars stationary','cars beside people','cars moving left']
    rel = pairs(phrases)
    assert rel=={'position':[[[0],[1]]],'motion':[[[3],[2]]]}
    base = np.ones((6,3),bool)
    protect = np.zeros_like(base)
    protect[1,0] = True
    chosen = apply(base,protect,rel,np.array([0,1,-1]),np.array([False,True,False]))
    compare = base.copy()
    compare[0,1]=compare[3,1]=False
    np.testing.assert_array_equal(chosen['JOINT'],compare)
    assert all(np.all(z[protect]==base[protect]) for z in chosen.values())
    assert not chosen['SHAM'][0,0] and chosen['SHAM'][3,1]
    print('PASS exact symmetric token groups, neutral center, protected members and asymmetric motion witness',flush=True)


def one(item):
    path,fingerprint = item
    guard = gaze.generation_guard()
    path = Path(path)
    d,video = path.parts[-2:]
    seal = path/'sealed.json'
    assert sha(seal)==fingerprint
    origin = read(seal)
    assert not origin['GT_open_attempts']
    f25 = next(r for r in persistence.joint.fixed.registration()
               if (r['unit']['case']['pair'],r['unit']['case']['evaluated_video'])==(d,video))
    b,book,replies,md,obs,setup = persistence.joint.input_for(f25)
    if STATIC:
        paid = persistence.joint.OUT/'units'/d/video/'STATIC'
        pay_pin = read(persistence.joint.OUT/'before_GT.json')
        assert not pay_pin['GT_open_attempts'] and sha(paid/'sealed.json')==pay_pin['units'][str(paid)]
        receipt = read(paid/'sealed.json')
        assert not receipt['GT_open_attempts']
        book = paid/'actions.json'
        assert sha(book)==receipt['actions']
        replies = read(book)
    assert sha(book)==origin['book']
    task = origin['add']
    base = gaze.mask_from_seal(Path(task['folder']),md)
    bank = md['videos'][video]
    first = int(obs[:,0].min())
    with Image.open(Path(bank['image_root'])/f'{first:06d}.png') as im:
        midpoint = im.width*.5
    box = np.array([s.split(',')[2:6] for s in bank['lines']],dtype=float)
    side = np.where(box[:,0]+box[:,2]<=midpoint,0,np.where(box[:,0]>=midpoint,1,-1))
    val = read(motion.OUT/'before_GT.json')
    marker,pin = val['motion'][video]
    ms = Path(marker)
    assert not val['GT_open_attempts'] and sha(ms)==pin
    mf = ms.with_name('evidence.npz')
    receipt = read(ms)
    assert not receipt['GT_open_attempts'] and sha(mf)==receipt['sha256']
    with np.load(mf) as z:
        assert np.array_equal(obs,z['obs'])
        moving = z['confirmed'][1]
    qpath = Path(f25['unit']['case']['temporal_queries'])
    assert sha(qpath)==f25['unit']['case']['temporal_queries_sha256']
    queries = read(qpath)['queries']
    ids = {x['expression_id']:i for i,x in enumerate(md['episodes'])}
    assert list(ids)==[q['query_id'] for q in queries]
    qgroups = pairs([q['query_text'] for q in queries])
    priors = defaultdict(list)
    for event in replies:
        key = ids[event['query_id']],event['track_id']
        priors[key].append((event['frame_id'],event['probability']))
    known = persistence.original.fold.direct_cells(obs,len(ids),priors)
    full = apply(base,known,qgroups,side,moving)
    early = obs[:,0]<=receipt['prefix_end']
    past_tracks = set(obs[early,1])
    prefix_events = {k:[a for a in rows if a[0]<=receipt['prefix_end']] for k,rows in priors.items()
                     if rows[0][0]<=receipt['prefix_end'] and k[1] in past_tracks}
    small_obs = obs[early]
    past = persistence.original.fold.direct_cells(small_obs,len(ids),prefix_events)
    prefix = apply(base[:,early],past,qgroups,side[early],moving[early])
    dst = OUT/'units'/d/video
    dst.mkdir(parents=True,exist_ok=True)
    tasks = []
    counts = {}
    for arm in ARMS:
        mask = full[arm]
        assert not np.any(mask&~base) and np.array_equal(mask[known],base[known])
        np.testing.assert_array_equal(mask[:,early],prefix[arm])
        p = dst/arm
        gaze.seal_mask(p,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=arm,GT_open_attempts=len(guard))
        gaze.verify_predictions(p)
        tasks.append(dict(pair=d,video=video,method=arm,folder=str(p)))
        counts[arm]=int((base&~mask).sum())
    assert not guard
    m = dst/'sealed.json'
    write(m,dict(parent=dict(task,method='PARENT'),tasks=tasks,groups={a:len(g) for a,g in qgroups.items()},
                 counts=counts,book=sha(book),motion_pin=pin,GT_open_attempts=0))
    print(d,video,counts,flush=True)
    return str(dst),sha(m)


def generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    parent = SOURCE/'before_GT.json'
    data = read(parent)
    assert not data['GT_open_attempts'] and len(data['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(one,data['units'].items()))
    tasks = [t for path in units for t in read(Path(path)/'sealed.json')['tasks']]
    assert len(tasks)==8*len(ARMS) and not guard
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,parent=sha(parent),GT_open_attempts=0,
                                  generation_seconds=perf_counter()-start))


def attribution(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin = item
    m = Path(path)/'sealed.json'
    assert sha(m)==pin
    seal = read(m)
    assert not seal['GT_open_attempts']
    d,v = Path(path).parts[-2:]
    md = gaze.subset_metadata('KITTI-V2',v)
    y = truth(md,'KITTI-V2',v)
    original = gaze.mask_from_seal(Path(seal['parent']['folder']),md)
    result = {}
    for t in seal['tasks']:
        output = gaze.mask_from_seal(Path(t['folder']),md)
        changed = original & ~output
        m = t['method']
        assert changed.sum()==seal['counts'][m]
        result[m]=dict(removed=int(changed.sum()),removed_true=int((changed&y).sum()),
                       removed_false=int((changed&~y).sum()))
    return dict(pair=d,video=v,parent=seal['parent'],groups=seal['groups'],effects=result)


def compose(scores):
    plan = motion.swap.main.OUT/'plan.json'
    ledger = read(plan)['units']
    reference = REPORT.with_name('face_route1_fair_synthesis_20261202.json')
    input_results = read(reference)['results']['F25']
    assert len(ledger)==148
    eligible = Counter()
    total_queries = 0
    for unit in ledger:
        c = unit['case']
        path = Path(c['temporal_queries'])
        assert sha(path)==c['temporal_queries_sha256']
        items = read(path)['queries']
        total_queries += len(items)
        if pairs([x['query_text'] for x in items])['position']:
            eligible[c['pair']] += 1
    assert total_queries==3506 and set(eligible) <= set(scores)
    rows = {}
    for d,a in input_results.items():
        h = a['primary']['HOTA']
        new = scores[d]['SIDE']['HOTA'] if d in scores else h
        rows[d] = dict(F25=h,SIDE=new,change=new-h,
                       vs_single_full=new-a['full']['SINGLE_SOFT_KD']['HOTA'],
                       vs_best_full=new-max(x['HOTA'] for x in a['full'].values()),
                       vs_best_same=new-max(x['HOTA'] for x in a['same'].values()))
    return dict(rows=rows,macro={k:mean(r[k] for r in rows.values()) for k in rows['C1']},
                affected_videos=dict(eligible),reference_sha=sha(reference),plan_sha=sha(plan),queries=total_queries)


def evaluate():
    start = perf_counter()
    p = OUT/'before_GT.json'
    pin = read(p)
    assert not pin['GT_open_attempts'] and len(pin['tasks'])==8*len(ARMS)
    official = gaze.official_part(p,OUT/'official.json')['official']
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(attribution,pin['units'].items()))
    tasks = [*pin['tasks'],*(x['parent'] for x in units)]
    scores,gates,rows = {},{},[]
    for d in ('C2','C5'):
        metrics = {}
        for arm in ('PARENT',*ARMS):
            ts = [t for t in tasks if t['pair']==d and t['method']==arm]
            assert len(ts)==4
            summary,_,error = persistence.result(ts)
            assert error==0
            metrics[arm]=summary
            edits = Counter()
            for u in units:
                if u['pair']==d:
                    edits.update(u['effects'].get(arm,{}))
            rows.append([d,arm,*[summary[k] for k in ('HOTA','DetA','AssA','DetRe','IDF1','IDSW','TP50','FP50')],
                         edits['removed_true'],edits['removed_false']])
        scores[d]=metrics
        if STATIC:
            a,b = [metrics[k] for k in ('SIDE','PARENT')]
            gates[d]=a['HOTA']>b['HOTA'] and a['AssA']>=b['AssA'] and a['TP50']==b['TP50']
        else:
            a,b,c = [metrics[k] for k in ('JOINT','PARENT','SHAM')]
            gates[d]=a['HOTA']>max(b['HOTA'],c['HOTA']) and a['AssA']>=b['AssA']
    passed=all(gates.values())
    out=REPORT
    summary=compose(scores) if not STATIC else None
    write(out.with_suffix('.json'),dict(scores=scores,units=units,gates=gates,passed=passed,static=STATIC,dev_composition=summary,
          official=official,before_GT_sha=sha(p),GT_open_attempts=0,new_calls=0,
          new_GPU_calls=0,evaluation_seconds=perf_counter()-start))
    text=(
        '# KITTI 明确相反表达的名单冲突\n\n'+f"{'独立选址方位复核' if STATIC else '两向联合约束'}{'通过' if passed else '未通过'}晋级。\n\n"+
        table(['方向','规则','HOTA','DetA','AssA','DetRe','IDF1','IDSW','官评 TP50','官评 FP50',
               '事后删除真行','事后删除误报'],rows)+
        '\n\n同一付费选址的补入参照和固定原框、ID。删行统计使用独立单帧 IoU≥.5 一对一匹配。'
        '每个视频均完成完整原前缀核对。官方聚合误差零，生成 GT 打开和新教师、GPU 均为零。'
        'KITTI 四个录像均为 DEV。 [事前口径](face_kitti_signed_consistency_20261202_PROTOCOL.md)\n')
    if summary:
        values=[*summary['rows'].items(),('宏平均',summary['macro'])]
        text+='\n按 DEV 归因保留 SIDE，组合替换两条 KITTI 方向的实测官评。其余四方向在同一语义规则下没有可解析的明确左右成对表达。\n\n'
        text+=table(['方向','F25','补入与方位组合','差','相对满额单框','相对最强满额','相对最强同调用'],
                    [[d,*x.values()] for d,x in values])+'\n'
    out.with_suffix('.md').write_text(text,encoding='utf-8')
    print('gate',gates,'metrics',rows,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    parser.add_argument('--static-side',action='store_true')
    args=parser.parse_args()
    STATIC=args.static_side
    if STATIC:
        SOURCE=persistence.OUT
        OUT=OUT.with_name(OUT.name+'_static')
        REPORT=REPORT.with_name(REPORT.name+'_static')
        ARMS=('SIDE',)
    globals()[args.phase]()
