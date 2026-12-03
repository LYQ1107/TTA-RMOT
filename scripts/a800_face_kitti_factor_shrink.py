"""Control relative source rank strength while retaining the factor experiment's inputs."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_factor_holdout as research
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_factor_shrink_20261203'
OUT = research.OUT.with_name(NAME)
REPORT = research.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME + '_PROTOCOL.md')
PLACEMENT = research.PLACEMENT
ARMS = [a + '__' + p for a in ('NOW','FACTOR','SHAM','ADAPT','SHRINK') for p in PLACEMENT]
common, gaze, read, write, sha = research.common, research.gaze, research.read, research.write, research.sha


def masks(obs, types, models, raw, base, locked):
    outputs = {p: base[p.split('_AT_')[1]].copy() for p in PLACEMENT}
    for _, ix in gaze.by_frame(obs).items():
        for kind, info in models.items():
            cols = ix[types[ix] == kind]
            qs = info['chosen']
            if len(cols) < 2 or not len(qs):
                continue
            cols = cols[np.argsort(obs[cols, 1], kind='stable')]
            sub = np.ix_(qs, cols)
            for p in outputs:
                scorer, count = p.split('_AT_')
                rank = research.frame_ranks(raw[scorer][sub])
                constants = .5 * rank + .25 + .25 * base[scorer][sub]
                donor = base[count][sub]
                lock = locked[sub]
                result = research.pick(constants, donor, lock)
                np.testing.assert_array_equal(result.sum(1), donor.sum(1))
                np.testing.assert_array_equal(result[lock], donor[lock])
                outputs[p][sub] = result
    return outputs


def unit(job):
    receipt, h = job
    guard = gaze.generation_guard()
    f = Path(receipt)
    assert sha(f) == h
    u = read(f)
    assert not u['GT_open_attempts']
    source, pin = next(iter(u['source'].items()))
    _, d, v, md, obs, types, _, raw, base, lock, _ = research.prior.phase_inputs(source,pin)
    models = research.prepare([q['query_text'] for q in md['episodes']])
    result = masks(obs, types, models, raw, base, lock)
    limit = obs[:,0] <= (int(obs[0,0])+int(obs[-1,0]))//2
    prefix = masks(obs[limit], types[limit], models, {k:a[:,limit] for k,a in raw.items()},
                   {k:a[:,limit] for k,a in base.items()}, lock[:,limit])
    root = OUT / 'units' / d / v
    root.mkdir(parents=True, exist_ok=True)
    task = {k:a for k,a in u['tasks'].items() if k not in research.ARMS or k in ARMS}
    for k in task:
        assert sha(common.stamp_for(task[k])) == u['pins'][k]
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
    for p,a in result.items():
        np.testing.assert_array_equal(a[:,limit],prefix[p])
        name = 'SHRINK__' + p
        parent = 'POOL' if p.endswith('POOL') else 'BASE'
        task[name] = research.compact.save_mask(root/name,md,a.ravel(),card,name,task[parent])
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=task,source={receipt:h},audit=u['audit']))


def generate():
    t = perf_counter()
    guard = gaze.generation_guard()
    from_path = research.OUT/'before_GT.json'
    old = read(from_path)
    assert not old['GT_open_attempts'] and len(old['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,sorted(old['units'].items())))
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (from_path,PROTOCOL)},
          totals=old['totals'],seconds=perf_counter()-t,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def count_changes(job):
    from scripts.a800_face_proxy_risk import truth

    f,h = job
    assert sha(Path(f))==h
    u = read(Path(f))
    d,v = u['key'].split('/')
    md = gaze.subset_metadata('KITTI-V2',v)
    y = truth(md,'KITTI-V2',v)
    masks = {k:research.prior.fair.source_mask(task,u['pins'][k],md) for k,task in u['tasks'].items()
             if k in ARMS}
    values = {}
    for k,a in masks.items():
        mode,scope = k.split('__')
        if mode=='NOW':
            continue
        now = masks['NOW__'+scope]
        add,drop = a&~now, now&~a
        assert add.sum()==drop.sum()
        values[k] = [int(x.sum()) for x in (add&y,drop&y,add&~y,drop&~y)]
    return f'{d}/{v}',values


def evaluate():
    r = common.evaluate(OUT,methods=ARMS,expected_units=8)
    with ProcessPoolExecutor(8) as pool:
        paired_edits = dict(pool.map(count_changes,sorted(read(OUT/'before_GT.json')['units'].items())))
    comp,cases = [],[]
    for d,m in r['metrics']['native'].items():
        for p in PLACEMENT:
            s = m['SHRINK__'+p]['HOTA']
            comp.append([d,p,s,*[s-m[k+'__'+p]['HOTA'] for k in ('NOW','FACTOR','SHAM','ADAPT')]])
            for k in ('FACTOR','SHAM','ADAPT','SHRINK'):
                name = k+'__'+p
                x = np.sum([xs[name] for unit,xs in paired_edits.items() if unit.startswith(d+'/')],axis=0)
                cases.append([d,p,k,*x.tolist()])
    r.update(shrink_deltas=comp, fixed_now_membership_changes=paired_edits)
    write(REPORT.with_suffix('.json'),r)
    note = [
        '# KITTI 等幅收缩的排序对照',
        '八个 KITTI 方向–视频、1,724 条方向–表达。人数、原框、ID 与付费位置保持。零新增 GPU 与教师。'
        '在原因子试验之后登记，每套预测先封存再单独官评，复算误差 0.0。',
        table(['方向','排序与人数','SHRINK HOTA','较 NOW','较 FACTOR','较 SHAM','较 ADAPT'],comp),
        table(['方向','排序与人数','方案','较同人数 NOW 增真','减真','增假','减假'],cases),
        f'生成 {r["generated_seconds"]:.2f} 秒，官评及归因 {r["eval_seconds"]:.2f} 秒。'
        '生成 GT 打开为零，逐项确认因果前缀。',
        f'[诊断登记]({PROTOCOL.name}) · [原因子结果]({research.REPORT.name}.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(note)+'\n',encoding='utf-8')
    print(comp,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
