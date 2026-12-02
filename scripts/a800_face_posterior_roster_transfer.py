"""Audit posterior forecasts at independently archived uniform addresses."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_posterior_roster as roster
from scripts.a800_face_causal_pareto_kd import OUT as UNIFORM
from scripts.a800_face_measurement_tables import table

NAME = roster.NAME+'_TRANSFER'
OUT = roster.OUT/'uniform_audit'
gaze, read, sha, write = roster.gaze, roster.read, roster.sha, roster.write
GROUPS = ('UNASKED', 'UNSEEN_PAIR', 'ADD', 'DROP')


def uniform_unit(direction, video, pin):
    folder = UNIFORM/'units'/'FULL'/direction/video
    receipt = folder/'sealed.json'
    assert sha(receipt) == pin
    receipt = read(receipt)
    book = folder/'FACE'/'answers.json'
    assert sha(book) == receipt['outputs']['FACE']['answers_sha'] and not receipt['GT_open_attempts']
    answers = read(book)
    assert len(answers) == receipt['calls']
    return answers


def unit(job):
    file, digest, uniform_pin = job
    source = Path(file)
    assert sha(source) == digest
    original = read(source)
    assert not original['GT_open_attempts']
    direction, video, _, target, md, obs, base, margins = roster.archive.bank(original['prior'])
    rows = uniform_unit(direction, video, uniform_pin)
    queries = {item['expression_id']:i for i,item in enumerate(md['episodes'])}
    active = roster.archive.OUT/'before_GT.json'
    proposed = read(active)
    path = roster.archive.OUT/'plan'/direction/f'{video}.json'
    assert sha(path) == original['inputs'] == proposed['plans'][str(path)]
    paid = read(path)['paid']
    paid_addresses = {(t,q,tr) for t,q,tr,*_ in paid}
    first = {}
    for t,q,tr,*_ in paid:
        first.setdefault((q,tr), t)
    addresses = defaultdict(list)
    for i, row in enumerate(rows):
        req = row['request']
        t, q, tr = req['frame_id'], queries[req['query_id']], req['track_id']
        assert max(row['causal_frames']) <= t
        if (t,q,tr) not in paid_addresses:
            addresses[t].append((i,q,tr,first.get((q,tr),t)>=t))
    forecasts = []

    def save(frame, ids, *predictions):
        if frame in addresses:
            columns = {tr:j for j,tr in enumerate(ids)}
            for i,q,tr,unseen in addresses[frame]:
                coefficients = [float(p[q,columns[tr]]) for p in predictions]
                forecasts.append((i,int(frame),q,tr,unseen,coefficients))

    roster.replay(obs, base, margins, paid, roster.archive.FPS[target], inspect=save)
    assert len(forecasts) == sum(map(len,addresses.values()))
    result = OUT/direction/(video+'.json')
    write(result, dict(direction=direction, video=video, prior=file, prior_sha=digest,
                       uniform_sha=uniform_pin, total=len(rows), forecasts=forecasts, GT_open_attempts=0))
    return str(result), sha(result)


def generate():
    guard = gaze.generation_guard()
    source = roster.OUT/'before_GT.json'
    uniform = UNIFORM/'before_GT.json'
    sealed, archive = read(source), read(uniform)
    assert not sealed['GT_open_attempts'] and not archive['GT_open_attempts']
    jobs = []
    for file, pin in sealed['units'].items():
        case = read(Path(file))
        old = UNIFORM/'units'/'FULL'/case['direction']/case['video']
        jobs.append((file,pin,archive['units'][str(old)]))
    with ProcessPoolExecutor(12) as pool:
        receipts = dict(pool.map(unit,jobs))
    assert len(receipts) == 148 and not guard
    write(OUT/'before_GT.json', dict(receipts=receipts, source=sha(source), uniform=sha(uniform),
                                    GT_open_attempts=len(guard), new_calls=0, GPU_hours=0))
    print('SEALED uniform-address forecasts before joining teacher scores or GT', flush=True)


def per_video(entry):
    from scripts.a800_face_proxy_risk import truth

    file, pin = entry
    path = Path(file)
    assert sha(path) == pin
    receipt = read(path)
    d, v = receipt['direction'], receipt['video']
    assert sha(Path(receipt['prior'])) == receipt['prior_sha'] and not receipt['GT_open_attempts']
    unit = read(Path(receipt['prior']))
    _, _, _, target, md, obs, base, _ = roster.archive.bank(unit['prior'])
    labels = truth(md, target, v)
    answer = uniform_unit(d,v,receipt['uniform_sha'])
    task = Path(unit['tasks']['POOLED']['folder'])
    assert sha(task/'predictions_seal.json') == unit['seals']['POOLED']
    selection = gaze.mask_from_seal(task,md)
    columns = {(t,tr):j for j,(t,tr) in enumerate(obs)}
    sums = np.zeros((len(GROUPS),9))
    for index,t,q,tr,unseen,probability in receipt['forecasts']:
        entry = answer[index]
        assert (t, tr) == (entry['request']['frame_id'], entry['request']['track_id'])
        assert md['episodes'][q]['expression_id'] == entry['request']['query_id']
        qwen = float(entry['answer']['yes_probability'])
        j = columns[t,tr]
        y = float(labels[q,j])
        p = np.asarray(probability)
        values = [1.,qwen,y,*((p-qwen)**2),*((p-y)**2)]
        keep = [True,unseen,selection[q,j] and not base[q,j],base[q,j] and not selection[q,j]]
        sums[np.array(keep)] += values
    return d,v,receipt['total'],sums


def evaluate():
    source = OUT/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts'] and len(seal['receipts']) == 148
    assert seal['source'] == sha(roster.OUT/'before_GT.json') and seal['uniform'] == sha(UNIFORM/'before_GT.json')
    with ProcessPoolExecutor(12) as pool:
        by_video = list(pool.map(per_video,seal['receipts'].items()))
    assert sum(total for _,_,total,_ in by_video) == 55019
    report, rows = {}, []
    for d, (_, target) in gaze.PAIRS.items():
        clusters = defaultdict(lambda:np.zeros((len(GROUPS),9)))
        total = 0
        for key,v,n,stats in by_video:
            if key == d:
                cluster = roster.archive.recording(v) if target=='SportsMOT' else v
                clusters[cluster] += stats
                total += n
        block = np.stack(list(clusters.values()))
        report[d] = {}
        for g,name in enumerate(GROUPS):
            values = block[:,g]
            eligible = values[values[:,0]>0]
            n,*numbers = values.sum(0)
            means = list(np.array(numbers)/n) if n else [None]*8
            interval = [None,None]
            if len(eligible) and target != 'KITTI-V2':
                indices = np.random.RandomState(0).randint(len(eligible),size=(2000,len(eligible)))
                totals = eligible[indices].sum(1)
                interval = [np.quantile((totals[:,a]-totals[:,b])/totals[:,0],[.025,.975]).tolist()
                            for a,b in ((5,3),(8,6))]
            report[d][name] = dict(n=int(n), videos=len(eligible), mean=means, interval=interval)
            rows.append([d,name,int(n),len(eligible),*means,*interval])
        report[d]['uniform_total'] = total
    write(roster.PUBLIC/(NAME+'.json'),dict(seal=sha(source), before_GT=str(source), report=report,
                                          original_answers=55019, GT_open_attempts=0, new_calls=0, GPU_hours=0))
    sections = [
        '# 独立均匀地址上的前向概率迁移',
        '沿用 55,019 个已封存的全预算双视野均匀答复。预测只用主动预算账本且排除同一地址，'
        '封存后才加入均匀答复及候选 IoU 0.5 一对一匹配标签。均匀策略仍有自己的时钟与候选约束。',
        table(['方向','地址范围','地址','原视频','均匀教师 p','GT 阳性率','BASE 教师 Brier',
               'HOLD 教师 Brier','POOLED 教师 Brier','BASE GT Brier','HOLD GT Brier','POOLED GT Brier',
               '教师 ΔBrier 95% CI','GT ΔBrier 95% CI'],rows),
        '区间使用配对原视频聚类 2,000 次、种子 0，比较 POOLED 减 BASE；负值代表 Brier 下降。'
        'KITTI 只做点估计。ADD/DROP 由封存名单确定，均匀答复和 GT 不参与生成。'
        '新增 GPU 小时、教师调用和预测生成中的 GT 打开均为 0。',
        f'[预登记]({NAME}_PROTOCOL.md) · [精确机器结果]({NAME}.json)'
    ]
    (roster.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print('AUDITED',sum(report[d]['UNASKED']['n'] for d in report),'independent unasked addresses',flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=['generate','evaluate'])
    globals()[parser.parse_args().phase]()
