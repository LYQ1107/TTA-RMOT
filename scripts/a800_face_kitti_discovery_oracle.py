"""Separate the value of an unchanged address from noise in its answer."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_discovery as experiment
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks, hold

NAME = 'face_kitti_discovery_oracle_20261202'
OUT = experiment.OUT.with_name(NAME)
REPORT = experiment.REPORT.with_name(NAME)
joint,gaze,read,write,sha = experiment.joint,experiment.gaze,experiment.read,experiment.write,experiment.sha
METHODS = ('P','STATIC',experiment.METHOD)


def apply(job, *, oracle=False):
    guard = None if oracle else gaze.generation_guard()
    path = Path(job['source'])
    assert sha(path) == job['source_sha256']
    if oracle:
        original = read(OUT/'before_GT.json')
        assert not original['GT_open_attempts']
        marker = OUT/'units'/job['pair']/job['video']/job['method']/'actual.json'
        assert sha(marker) == original['units'][str(marker)]
        actual = read(marker)
        assert actual['task']['folder']
    md = gaze.subset_metadata('KITTI-V2',job['video'])
    obs = np.asarray(md['videos'][job['video']]['observations'])
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    coords = {tuple(o):i for i,o in enumerate(obs)}
    base = gaze.mask_from_seal(Path(job['parent']['folder']),md)
    actions = read(path)
    pairs = np.array([(ids[a['query_id']],coords[(a['frame_id'],a['track_id'])]) for a in actions],dtype=int)
    assert len(pairs)==job['calls'] and len(set(map(tuple,pairs)))==len(pairs)
    runs, grouping, _ = blocks(obs)
    probabilities = np.array([a['probability'] for a in actions])
    if oracle:
        from scripts.a800_face_proxy_risk import truth

        target = truth(md,'KITTI-V2',job['video'])
        values = target[tuple(pairs.T)]
    else:
        values = probabilities
    out, covered = hold(base,pairs,values,runs,grouping,obs)
    root = OUT/'units'/job['pair']/job['video']/job['method']
    name = 'ORACLE' if oracle else 'ACTUAL'
    dest = root/name
    method = f"{job['method']}_{name}"
    task = dict(pair=job['pair'],video=job['video'],method=method,folder=str(dest))
    info = dict(offline_oracle_uses_GT=True) if oracle else {}
    if oracle:
        selected = gaze.mask_from_seal(Path(actual['task']['folder']),md)
        flips = out!=selected
        info.update(corrected_rows=int((flips & (out==target)).sum()),
                    damaged_rows=int((flips & (out!=target)).sum()),
                    matched_gain=int((out & ~selected & target).sum()),matched_loss=int((selected & ~out & target).sum()),
                    true_yes=int((values & (probabilities>.5)).sum()),
                    false_yes=int((~values & (probabilities>.5)).sum()),
                    false_no=int((values & (probabilities<.5)).sum()),equal_answer=int((probabilities==.5).sum()))
    else:
        assert not guard
    if oracle:
        gaze.seal_mask(dest,md,out.ravel(),target='KITTI-V2',model=gaze.PAIRS[job['pair']][0],method=method,
                       status='SEALED_ORACLE_AFTER_GT',GT_open_attempts=len(md['episodes']),extra=info)
    else:
        gaze.seal_mask(dest,md,out.ravel(),target='KITTI-V2',model=gaze.PAIRS[job['pair']][0],method=method,
                       GT_open_attempts=len(guard))
        gaze.verify_predictions(dest)
    marker = root/(name.lower()+'.json')
    write(marker,dict(task=task,inputs=job,selected_rows=int(out.sum()),covered=int(covered.sum()),**info))
    return str(marker),sha(marker)


def prepare():
    guard = gaze.generation_guard()
    original, live, current = (p/'before_GT.json' for p in (experiment.OLD,experiment.OUT,OUT))
    fixed, fresh = read(original),read(live)
    assert not fixed['GT_open_attempts'] and not fresh['GT_open_attempts']
    jobs = []
    for row in joint.fixed.registration():
        p, book, _, _, _, _ = joint.input_for(row)
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        choices = {'P':(book,p['answers_sha'])}
        for arm,location,log in (('STATIC',experiment.OLD,fixed),(experiment.METHOD,experiment.OUT,fresh)):
            home = location/'units'/d/v/arm
            stamp = home/'sealed.json'
            assert sha(stamp) == log['units'][str(home)]
            witness = read(stamp)
            assert not witness['GT_open_attempts'] and witness['calls']==row['calls']
            choices[arm] = (home/'actions.json',witness['actions'])
        for arm,(path,h) in choices.items():
            jobs.append(dict(method=arm,pair=d,video=v,parent=dict(p['task'],method='P'),
                             source=str(path),source_sha256=h,calls=row['calls']))
    with ProcessPoolExecutor(4) as pool:
        units = dict(pool.map(apply,jobs))
    assert len(units)==24 and not guard
    write(current,dict(units=units,jobs=jobs,tasks=[read(Path(p))['task'] for p in units],
                       ledgers={str(p):sha(p) for p in (original,live)},GT_open_attempts=0))


def oracle_one(job):
    return apply(job,oracle=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start = perf_counter()
    marker = OUT/'before_GT.json'
    seal = read(marker)
    assert len(seal['jobs'])==24 and not seal['GT_open_attempts']
    assert all(sha(Path(p))==h for p,h in seal['units'].items())
    official = evaluate_many(seal['tasks'],max_workers=18)
    write(OUT/'actual_official.json',dict(seal=sha(marker),official=official))
    with ProcessPoolExecutor(4) as pool:
        unit = dict(pool.map(oracle_one,seal['jobs']))
    offline = [read(Path(p)) for p in unit]
    t = [x['task'] for x in offline]
    names = OUT/'oracle_seal.json'
    write(names,dict(online=sha(marker),units=unit,tasks=t))
    with ProcessPoolExecutor(12) as pool:
        assert len(list(pool.map(oracle_evaluate,t)))==24
    groups = defaultdict(lambda:defaultdict(list))
    for task in [*seal['tasks'],*t]:
        groups[task['pair']][task['method']].append(task)
    values = defaultdict(dict)
    for d, cases in groups.items():
        for name,tasks in cases.items():
            r,_,err = joint.result(tasks)
            assert len(tasks)==4 and err<=1e-9
            values[d][name] = r
    rows = []
    for d, arms in sorted(values.items()):
        for a in METHODS:
            real, ideal = (arms[a+'_'+k] for k in ('ACTUAL','ORACLE'))
            info = [x for x in offline if x['task']['pair']==d and x['inputs']['method']==a]
            counts = [sum(x[k] for x in info) for k in ('matched_gain','matched_loss','corrected_rows','damaged_rows')]
            rows.append([d,a,real['HOTA'],ideal['HOTA'],ideal['HOTA']-real['HOTA'],*counts])
    doc = '# 同付费地址的完美答复诊断\n\n'
    doc += ('以相同已封存 P 为底表，三套已发生的提问时序固定。'
            '只在同一句同 ID 的连续可见段内保持每次回答，教师 .5 答复保持原状态。'
            '真实答与离线替真使用相同读出。真实答的预测独立封存后才读取匹配真值。'
            '【ORACLE，仅诊断】不反馈给选址，也不借后续真值决定回答的保持长度。'
            'STATIC 和 DISCOVERY 叠加在已有付费的 P 上，包含两套答复的成本。'
            '表中对照只用于归因。\n\n')
    doc += table(['方向','地址','真实答 HOTA','完美当前答 HOTA','差','新增匹配','丢失匹配','改对行','改错行'],rows)
    elapsed=perf_counter()-start
    doc += f'\n\n24 套真实答和 24 套离线预测完成官评。零新 GPU、教师和训练。耗时 {elapsed:.1f} 秒。\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(values=values,rows=rows,offline=offline,real_seal=sha(marker),
          oracle_seal=sha(names),GT_open_attempts=0,new_GPU=0,new_teacher=0,seconds=elapsed,official=official))
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('prepare','evaluate'))
    globals()[p.parse_args().phase]()
