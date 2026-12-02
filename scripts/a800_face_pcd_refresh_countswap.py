"""Diagnose both cardinality directions in the canonical PCD comparisons."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pcd_refresh as run
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_sports_uniform_cold import scene_readout
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_student_refresh_countswap import replay

NAME = 'face_pcd_refresh_countswap_20261202'
OUT = run.OUT.with_name(NAME)
DIRS = ('C1','C2','C3')


def parent(direction):
    return run.OUT if direction=='C2' else run.OUT.with_name('face_causal_pcd_refresh_cross_20261202')


def one(direction):
    guard = run.gaze.generation_guard()
    root = parent(direction)
    original = run.read(root/'before_GT.json')
    assert not original['GT_open_attempts']
    folder = OUT/direction
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'ready.json').is_file():
        cached = run.read(folder/'ready.json')
        assert not cached['GT_open_attempts']
        return cached['tasks']
    runs = {}
    for variant in run.VARIANTS:
        base = root/variant/'units'/direction/'F25'
        pin = base/'sealed.json'
        assert run.sha(pin)==original['units'][str(base)]
        dest = folder/variant
        dest.mkdir(exist_ok=True)
        runs[variant] = replay(direction,variant,run.read(pin),dest,source_root=root/variant,
                               readout=scene_readout if direction=='C3' else None)
    md,obs,dense,dense_order = runs['DENSE']
    _,sparse_obs,sparse,sparse_order = runs['REFRESH']
    np.testing.assert_array_equal(obs,sparse_obs)
    video = next(iter(md['videos']))
    model,target = run.gaze.PAIRS[direction]
    tasks = []
    for name,count,order in (('S_at_D',dense,sparse_order),('D_at_S',sparse,dense_order)):
        prediction = project_framewise(order,count,obs)
        for indices in run.gaze.by_frame(obs).values():
            np.testing.assert_array_equal(prediction[:,indices].sum(axis=1),count[:,indices].sum(axis=1))
        dest = folder/name
        assert not guard
        run.gaze.seal_mask(dest,md,prediction.ravel(),target=target,model=model,method=name,GT_open_attempts=0)
        tasks.append(dict(pair=direction,video=video,method=name,folder=str(dest)))
    assert not guard
    run.write(folder/'ready.json',dict(tasks=tasks,GT_open_attempts=0))
    return tasks


def generate():
    guard = run.gaze.generation_guard()
    with ProcessPoolExecutor(3) as pool:
        tasks = [t for result in pool.map(one,DIRS) for t in result]
    assert len(tasks)==6 and not guard
    predictions = {}
    for task in tasks:
        folder = Path(task['folder'])
        run.gaze.verify_predictions(folder)
        predictions[str(folder)] = run.sha(folder/'predictions_seal.json')
    parents = {d:run.sha(parent(d)/'before_GT.json') for d in DIRS}
    run.write(OUT/'before_GT.json',dict(tasks=tasks,predictions=predictions,parents=parents,GT_open_attempts=0))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    seal = OUT/'before_GT.json'
    z = run.read(seal)
    assert not z['GT_open_attempts'] and len(z['tasks'])==6
    for t in z['tasks']:
        p = Path(t['folder'])
        assert run.sha(p/'predictions_seal.json')==z['predictions'][str(p)]
    known = {d:run.read(run.PUBLIC/(parent(d).name+'.json')) for d in DIRS}
    for d in DIRS:
        assert z['parents'][d]==run.sha(parent(d)/'before_GT.json')==known[d]['before_GT']
    official = evaluate_many(z['tasks'],max_workers=12,use_cache=False)
    assert official['evaluated_tasks']==6 and not official['cache_hits']
    rows,metrics = [],{}
    for d in DIRS:
        by = known[d]
        m = {v:(by['values'][v] if d=='C2' else by['results'][f'{d}/{v}'])['metrics'] for v in run.VARIANTS}
        for t in z['tasks']:
            if t['pair']==d:
                m[t['method']],_,error = run.cold.result([t])
                assert error==0
        a,b,c,e = (m[k]['HOTA'] for k in ('DENSE','S_at_D','D_at_S','REFRESH'))
        rows.append([d,a,b,b-a,c,e,e-c])
        metrics[d] = m
    q = run.PUBLIC/NAME
    run.write(q.with_suffix('.json'),dict(official=official,metrics=metrics,before_GT=run.sha(seal),rows=rows))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 正式 PCD 刷新在两种固定人数下的 HOTA',
        '原答复逐条因果重放，原生选择逐行复现。每句每帧交换人数，不改框和 ID。六份预测封存后无缓存官评，复算误差 0.0。',
        table(['方向','稠密','刷新排序配稠密人数','同稠密人数变化','稠密排序配刷新人数','刷新','同刷新人数变化'],rows),
        '比较包含原付费分配差异。仅用三段 DEV 的 F25，不将其视为完整六向结果。',
        f'[登记]({NAME}_PROTOCOL.md) · [付费地址](face_pcd_refresh_actions_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('generate','evaluate'))
    globals()[cli.parse_args().phase]()
