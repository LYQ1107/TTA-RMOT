"""Quantify exclusive support and validate additions using only later paid witnesses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_kitti_add_persistence as p
from scripts import a800_face_kitti_signed_consistency as signed
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_complementary_recall_20261202'
OUT = p.OUT.with_name(NAME)
REPORT = p.REPORT.with_name(NAME)
gaze,read,write,sha = p.gaze,p.read,p.write,p.sha
ARMS = ('DIRECT','FOLD','UNION','VALIDATED')
STATIC = False


def exclusive(direct,fold):
    return (direct & ~fold, fold & ~direct)


def gates(groups, pool, obs, events):
    result = np.zeros_like(pool)
    previous = {}
    verified = set()
    # Per semantic group, support channel, then physical track.
    witnesses = defaultdict(dict)
    used = Counter()
    for frame,ix in gaze.by_frame(obs).items():
        tracks = obs[ix,1]
        visible = set(tracks)
        for channel in range(len(pool)):
            for group in np.unique(groups):
                history = witnesses[channel,group]
                outside = [v for tr,v in history.items() if tr not in visible]
                mass = sum(n for n,_ in outside)
                if len(outside)>=4 and mass>=16 and (2+sum(a for _,a in outside))/(4+mass)>.65:
                    q = np.flatnonzero(groups==group)
                    result[channel][np.ix_(q,ix)] = pool[channel][np.ix_(q,ix)]
        # A paid answer that arrives now can only validate an earlier forecast.
        for q,tr,answer in events.get(frame,[]):
            key = q,tr
            if key in verified:
                continue
            verified.add(key)
            if tr not in previous or tr not in visible:
                continue
            col = previous[tr]
            if obs[col,0]!=frame-1:
                continue
            for channel in np.flatnonzero(pool[:,q,col]):
                history = witnesses[channel,groups[q]]
                n,yes = history.get(tr,(0,0.))
                history[tr] = n+1,yes+answer
                used[ARMS[channel]]+=1
        previous = dict(zip(tracks,ix,strict=True))
    return result.any(0),used


def contract():
    direct = np.array([[True,True,False,False]])
    fold = np.array([[True,False,True,False]])
    a,b = exclusive(direct,fold)
    assert a.tolist()==[[False,True,False,False]] and b.tolist()==[[False,False,True,False]]
    frames = np.asarray([(f,t) for f,tracks in ((0,range(4)),(1,range(4)),(2,[8])) for t in tracks])
    pool = np.ones((2,4,len(frames)),bool)
    pool[1] = False
    events = {1:[(q,t,1.) for q in range(4) for t in range(4)]}
    chosen,support = gates(np.zeros(4),pool,frames,events)
    assert not chosen[:,:8].any() and chosen[:,8].all() and support['DIRECT']==16
    print('PASS exclusive support, future answer excluded, and leave-track-out evidence gate',flush=True)


def generate_one(row):
    p.BOOK='STATIC' if STATIC else 'P'
    guard = gaze.generation_guard()
    c = row['unit']['case']
    d,v = c['pair'],c['evaluated_video']
    md,obs,old,support,known,_,groups,_,paid,_,_,book = p.inputs(row,separate_support=True)
    source_root = signed.OUT.with_name(signed.OUT.name+'_static') if STATIC else signed.OUT
    directory = source_root/'units'/d/v
    master = read(source_root/'before_GT.json')
    assert not master['GT_open_attempts'] and sha(directory/'sealed.json')==master['units'][str(directory)]
    source = read(directory/'sealed.json')
    assert source['book']==book and not source['GT_open_attempts']
    task = next(a for a in source['tasks'] if a['method']=='SIDE')
    base = gaze.mask_from_seal(Path(task['folder']),md)
    add = gaze.mask_from_seal(Path(source['parent']['folder']),md)
    rejected = add & ~base
    untouched = ~base & ~known & ~rejected
    pool = np.asarray(exclusive(*support)) & untouched[None,:,:]
    assert not (pool[0]&pool[1]).any()
    opt,seen = gates(groups,pool,obs,paid)
    split = (int(obs[:,0].max())+int(obs[:,0].min()))//2
    keep = obs[:,0]<=split
    limited,_ = gates(groups,pool[:,:,keep],obs[keep],{f:a for f,a in paid.items() if f<=split})
    np.testing.assert_array_equal(limited,opt[:,keep])
    assert not (opt&~pool.any(0)).any()
    masks = (pool[0],pool[1],pool.any(0),opt)
    out = OUT/'units'/d/v
    tasks = []
    for name,m in zip(ARMS,masks,strict=True):
        assert not (m & (base|known|rejected)).any()
        folder = out/name
        gaze.seal_mask(folder,md,(base|m).ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=name,GT_open_attempts=len(guard))
        gaze.verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=name,folder=str(folder)))
    assert not guard
    pth = out/'sealed.json'
    write(pth,dict(parent=dict(task,method='PARENT'),tasks=tasks,witnesses=seen,book=book,calls=row['calls'],
                  GT_open_attempts=0,parent_sha=sha(directory/'sealed.json')))
    print(d,v,[int(a.sum()) for a in masks],flush=True)
    return str(out),sha(pth)


def generate():
    guard = gaze.generation_guard()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate_one,p.joint.fixed.registration()))
    tasks = [t for k in units for t in read(Path(k)/'sealed.json')['tasks']]
    assert not guard and len(tasks)==32 and len(units)==8
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0))


def hindsight(item):
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    root,digest = item
    root = Path(root)
    d,v = root.parts[-2:]
    assert sha(root/'sealed.json')==digest
    input_row = read(root/'sealed.json')
    assert not input_row['GT_open_attempts']
    md = gaze.subset_metadata('KITTI-V2',v)
    target = truth(md,'KITTI-V2',v)
    base = gaze.mask_from_seal(Path(input_row['parent']['folder']),md)
    stats = {}
    for t in input_row['tasks']:
        new = gaze.mask_from_seal(Path(t['folder']),md)
        delta = new & ~base
        stats[t['method']] = dict(add_true=int((delta&target).sum()),add_false=int((delta&~target).sum()))
        if t['method']=='UNION':
            mask = base | (delta & target)
    result = dict(pair=d,video=v,method='ORACLE',folder=str(OUT/'oracle'/d/v))
    gaze.seal_mask(Path(result['folder']),md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                   method='ORACLE',status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),
                   extra=dict(offline_oracle_uses_GT=True,truth_source='fixed one-to-one candidate matching'))
    oracle_evaluate(result)
    return dict(pair=d,video=v,parent=input_row['parent'],ideal=result,stats=stats,
                witnesses=input_row['witnesses'],missing=int((target&~base).sum()),paid=input_row['calls'])


def evaluate():
    manifest = OUT/'before_GT.json'
    pin = read(manifest)
    assert not pin['GT_open_attempts'] and len(pin['tasks'])==32
    real = gaze.official_part(manifest,OUT/'official.json')['official']
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(hindsight,pin['units'].items()))
    tasks = [*pin['tasks'],*[x[k] for x in units for k in ('parent','ideal')]]
    results,rows,proof = {},[],[]
    for d in ('C2','C5'):
        group = [x for x in units if x['pair']==d]
        n = sum(x['missing'] for x in group)
        metrics = {}
        for mode in ('PARENT',*ARMS,'ORACLE'):
            chosen = [r for r in tasks if r['pair']==d and r['method']==mode]
            assert len(chosen)==4
            values,_,error = p.result(chosen)
            assert error==0
            metrics[mode] = values
            rows.append([d,mode,*[values[k] for k in ('HOTA','DetA','AssA','DetRe','TP50','FP50')]])
        for mode in ARMS:
            tally = Counter()
            for x in group:
                tally.update(x['stats'][mode])
            proof.append([d,mode,n,tally['add_true'],tally['add_false'],100*tally['add_true']/n,
                          sum(x['witnesses'].get(mode,0) for x in group)])
        a = metrics['VALIDATED']
        baseline = metrics['PARENT']
        passed = a['HOTA']>max(metrics[m]['HOTA'] for m in ('PARENT','DIRECT','FOLD')) and a['AssA']>baseline['AssA']
        union = metrics['UNION']
        union_gained = all(union[k]>baseline[k] for k in ('HOTA','AssA','DetRe'))
        results[d] = dict(scores=metrics,passed=passed,union_gained=union_gained)
    passed = all(z['passed'] for z in results.values())
    write(REPORT.with_suffix('.json'),dict(stats=results,units=units,passed=passed,official=real,
               GT_open_attempts=0,new_GPU=0,new_calls=0,before_GT_sha=sha(manifest),static=STATIC))
    message = '# KITTI 互补视觉证据的实测覆盖\n\n'
    message += f"两向的留出验证{'通过' if passed else '未通过'}晋级。每方向沿用原账本 5,228 问，新增调用为零。\n\n"
    if STATIC:
        reproduced = all(z['union_gained'] for z in results.values())
        message += f"两向的并集方案在独立 STATIC 选址上{'同时改善' if reproduced else '没有同时改善'} HOTA、AssA、DetRe。\n\n"
    message += table(['方向','规则','HOTA','DetA','AssA','DetRe','官评 TP50','官评 FP50'],rows)
    message += '\n\n'+table(['方向','规则','原真漏选','补入真行','补入误选','漏选触及率 %','独立审计数'],proof)
    message += ('\n\n原保留成员完全相同。补入行按单帧一对一固定匹配作事后归因。'
                'ORACLE 依赖独立评测真值，且只允许现有两路范围内的缺失行。'
                '这项诊断不能作为可部署追踪或严格数学上界。预测先封存，生成 GT 打开和额外 GPU 为零。'
                '四个 KITTI 录像是 DEV。 [事前口径](face_kitti_complementary_recall_20261202_PROTOCOL.md)\n')
    REPORT.with_suffix('.md').write_text(message,encoding='utf-8')
    print('gate',passed,proof,flush=True)


def compose():
    primary = REPORT.with_suffix('.json')
    independent = REPORT.with_name(REPORT.name+'_static').with_suffix('.json')
    ctrl = REPORT.with_name('face_route1_fair_synthesis_20261202.json')
    data,other = read(primary),read(independent)
    for z in (data,other):
        assert not z['GT_open_attempts']
        for record in z['stats'].values():
            values = record['scores']
            assert all(values['UNION'][k]>values['PARENT'][k] for k in ('HOTA','AssA','DetRe'))
    full = read(ctrl)['results']['F25']
    table_rows = {}
    for direction,record in full.items():
        b = record['primary']['HOTA']
        adopted = data['stats'].get(direction,{}).get('scores',{}).get('UNION',{}).get('HOTA',b)
        table_rows[direction] = dict(F25=b,COMPOSED=adopted,delta=adopted-b,
                 vs_single_full=adopted-record['full']['SINGLE_SOFT_KD']['HOTA'],
                 vs_best_full=adopted-max(x['HOTA'] for x in record['full'].values()),
                 vs_best_same=adopted-max(x['HOTA'] for x in record['same'].values()))
    macro = {key:mean(r[key] for r in table_rows.values()) for key in table_rows['C1']}
    write(primary,dict(data,composition=dict(rows=table_rows,macro=macro,reference_sha256=sha(ctrl),
                                            static_sha256=sha(independent))))
    path = REPORT.with_suffix('.md')
    existing = path.read_text(encoding='utf-8').split('\n## 同一目标成本的组合点估计\n',1)[0]
    existing = existing.replace('互补视觉证据和补回上限','互补视觉证据的实测覆盖')
    rows = [[d,*x.values()] for d,x in [*table_rows.items(),('宏平均',macro)]]
    existing += ('\n## 同一目标成本的组合点估计\n\n'
                 '两套问答选址都复现并集在 HOTA、AssA、DetRe 上的局部正向结果。'
                 '此处只用原址的一套，替换八个 KITTI 方向–视频，其余四方向引用封存的 F25。'
                 '口径约束为原成本不变，不计算新增的原图端到端墙钟。\n\n'
                 +table(['方向','原 F25','并集组合','差','满额单框差','最强满额差','最强同调用差'],rows)
                 +'\n\n[两套选址复核](face_kitti_complementary_recall_20261202_static.md)\n')
    path.write_text(existing,encoding='utf-8')
    print('DEV composition',macro,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate','compose'))
    parser.add_argument('--static',action='store_true')
    args=parser.parse_args()
    STATIC=args.static
    if STATIC:
        OUT=OUT.with_name(OUT.name+'_static')
        REPORT=REPORT.with_name(REPORT.name+'_static')
    globals()[args.phase]()
