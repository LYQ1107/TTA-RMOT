"""Audit six directions after adding the two compound KITTI readouts."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts import a800_face_halfspace_composition as earlier
from scripts import a800_face_kitti_compound_fair as fair
from scripts.a800_face_measurement_tables import table

NAME = 'face_route1_compound_composition_20261203'
OUT = earlier.OUT.with_name(NAME)
gaze,read,sha,write = earlier.gaze,earlier.read,earlier.sha,earlier.write
full = earlier.full


def generate():
    guard = gaze.generation_guard()
    base = earlier.OUT/'selection.json'
    add = fair.compound.OUT/'before_GT.json'
    a,b = read(base),read(add)
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    substitutions = {}
    for u in b['units']:
        task = next(t for t in u['tasks'] if t['method']=='FACTOR')
        key = task['pair'],task['video']
        substitutions[key] = (task,b['pins'][task['folder']],u['calls'],u['tokens'])
    expected = {(c['pair'],c['evaluated_video']) for c in gaze.cohort('full')}
    units,seen = [],set()
    for u in a['units']:
        old = u['task']
        key = old['pair'],old['video']
        assert key not in seen and key in expected
        seen.add(key)
        assert sha(Path(old['folder'])/'predictions_seal.json')==u['seal_sha256']
        task,h,calls,tokens = substitutions.get(key,(old,u['seal_sha256'],u['calls'],u['tokens']))
        assert (calls,tokens)==(u['calls'],u['tokens'])
        folder = Path(task['folder'])
        gaze.verify_predictions(folder)
        seal = folder/'predictions_seal.json'
        z = read(seal)
        assert sha(seal)==h and z['episode_count']==u['episodes'] and not z['GT_open_attempts']
        units.append(dict(u,task=task,seal_sha256=h))
    assert seen==expected and len(seen)==148 and len(substitutions)==8
    assert sum(u['episodes'] for u in units)==3506 and not guard
    write(OUT/'selection.json',dict(units=units,sources={str(p):sha(p) for p in (base,add)},GT_open_attempts=0))


def evaluate():
    p = OUT/'selection.json'
    z = read(p)
    assert not z['GT_open_attempts'] and all(sha(Path(f))==h for f,h in z['sources'].items())
    prior = read(full.run.PUBLIC/(earlier.NAME+'.json'))
    benchmark = read(full.run.PUBLIC/(fair.NAME+'.json'))
    original = defaultdict(list)
    for u in z['units']:
        t = u['task']
        assert sha(Path(t['folder'])/'predictions_seal.json')==u['seal_sha256']
        original[t['pair']].append(u)
    metrics,rows = {},[]
    for d,group in sorted(original.items()):
        m,_,error = full.run.cold.result([u['task'] for u in group])
        assert error==0
        before = prior['directions'][d]
        delta = m['HOTA']-before['HOTA']
        if d in benchmark['summary']:
            assert m['HOTA']==benchmark['summary'][d]['main']
        else:
            assert delta==0
        metrics[d] = dict(HOTA=m['HOTA'],change=delta,vs_single=before['vs_single']+delta,
                          vs_best=before['vs_best']+delta,metrics=m)
        rows.append([d,len(group),sum(u['episodes'] for u in group),sum(u['calls'] for u in group),
                     sum(u['tokens'] for u in group),*[metrics[d][k] for k in ('HOTA','change','vs_single','vs_best')]])
    macro = {k:mean(r[k] for r in metrics.values()) for k in ('HOTA','change','vs_single','vs_best')}
    q=full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(selection_sha256=sha(p),directions=metrics,macro=macro,coverage=[148,3506],
                                      current_information_kit=benchmark['summary']))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 合取读出的六方向组合',
        '核对 148 个方向–视频、3,506 条表达、各自真实付费开销与预测 SHA。'
        'C2/C5 使用新的合取读出，其他四方向沿用原封存名单。全部官方 HOTA 聚合复算误差为 0.0。',
        table(['方向','单元','表达','付费调用','视觉 token','HOTA','较上一版','较原满额单框','较原满额最强'],rows),
        f'宏 HOTA {macro["HOTA"]:.6f}，较上一版 {macro["change"]:+.6f}，'
        f'较原满额单框 {macro["vs_single"]:+.6f}。距宏增益 +15 仍差 {15-macro["vs_single"]:.3f}。',
        '原满额数字对应历史视觉与解码读出。同信息强对照另表呈现。'
        '本六向组合复用了封存结果，原图端到端计时仍沿用独立计时方案，数据全部为 DEV。',
        f'[同信息 KITTI 对照]({fair.NAME}.md)'
    ))+'\n',encoding='utf-8')
    print(macro,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
