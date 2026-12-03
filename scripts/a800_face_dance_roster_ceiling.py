"""Bound recombination of sealed Dance rosters without reading annotations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import csv
import gzip
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_dance_side_reserve as reserve
from scripts import a800_face_dance_roster_relax as roster
from scripts.a800_face_measurement_tables import table

NAME = 'face_dance_roster_ceiling_20261204'
REPORT = reserve.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
read, sha, write = reserve.read, reserve.sha, reserve.write
official, label = reserve.official, reserve.label
DONORS = ('P', *reserve.CONTROLS)
SCORES = ('DUAL_H100','OPEN','HYSTERESIS','EXPECTED','RATIO',*reserve.ARMS)


def hota(pair):
    return float(100*np.sqrt(pair[0]/np.maximum(1,pair[1])).mean())


def maximise(data):
    """For every alpha, choose exactly one sealed scorer for each group."""
    n,d = data[:,:,0,:],data[:,:,1,:]
    g,_,a = n.shape
    rows,alpha = np.arange(g)[:,None],np.arange(a)[None,:]
    ratio = np.zeros(a,dtype=np.float64)
    for _ in range(100):
        chosen = np.argmax(n-ratio*d,axis=1)
        objective = n[rows,chosen,alpha].sum(0)
        denominator = d[rows,chosen,alpha].sum(0)
        new = objective/np.maximum(1,denominator)
        if np.max(np.abs(new-ratio))<=1e-13:
            residual = np.max(n-new*d,axis=1).sum(0)
            assert np.max(np.abs(residual))<=1e-7
            return np.stack((objective,denominator)),chosen
        ratio = new
    raise RuntimeError('fractional ceiling over sealed rosters did not converge')


def contract():
    rng = np.random.RandomState(1)
    for _ in range(24):
        d = rng.randint(0,20,size=(4,3,3))
        n = d*rng.rand(*d.shape)
        stats,choice = maximise(np.stack((n,d),axis=2))
        reference = []
        for a in range(d.shape[-1]):
            reference.append(max(n[np.arange(4),ids,a].sum()/max(d[np.arange(4),ids,a].sum(),1)
                                 for ids in product(range(3),repeat=4)))
        np.testing.assert_allclose(stats[0]/np.maximum(stats[1],1),reference,rtol=0,atol=1e-13)
        assert choice.shape==(4,3)
    print('PASS 24 exhaustive three-alpha roster ceilings',flush=True)


def matrices(task,pin,expected_sequences=17):
    root = Path(task['folder'])
    stamp = official.stamp_for(task)
    assert sha(stamp)==pin
    if stamp.name=='packed.json':
        completion = root/'official_metrics.json'
        record = read(completion)
        assert record['packed_sha']==pin
        data_file = root/'official_detailed.csv.gz'
        assert sha(data_file)==record['compressed_sha']
        handle = gzip.open(data_file,'rt',newline='')
    else:
        completion = root/'official_completion.json'
        record = read(completion)
        assert record['prediction_seal_sha256']==pin
        data_file = root/'results/pedestrian_detailed.csv'
        assert sha(data_file)==record['detailed_sha256']
        handle = data_file.open(newline='')
    assert record['status']=='PASS'
    out = {}
    with handle:
        for row in csv.DictReader(handle):
            if row['seq']=='COMBINED':
                continue
            assoc,tp,fp,fn = np.array([[float(row[f'{key}___{j}']) for j in range(5,100,5)]
                                      for key in ('AssA','HOTA_TP','HOTA_FP','HOTA_FN')])
            out[row['seq']] = np.stack((tp*assoc,tp+fp+fn))
    assert len(out)==expected_sequences and abs(hota(sum(out.values()))-record['HOTA_unrounded'])<1e-7
    return out,(str(completion),sha(completion))


def video(item):
    file,h,previous_file,b = item
    f,old_roster = Path(file),Path(previous_file)
    assert sha(f)==h and sha(old_roster)==b
    reserve_unit,historical = read(f),read(old_roster)
    assert not reserve_unit['GT_open_attempts'] and not historical['GT_open_attempts']
    older,pin = next(iter(reserve_unit['source'].items()))
    assert sha(Path(older))==pin
    prior = read(Path(older))
    assert not prior['GT_open_attempts'] and prior['key']==reserve_unit['key']
    coeff,verified = {},{}
    names = None
    for donor in DONORS:
        original = 'BASE' if donor=='P' else donor
        base_key = 'BASE' if donor=='P' else label('H100','P',donor)
        definitions = [(reserve_unit['tasks'][base_key],reserve_unit['pins'][base_key])]
        for arm,unit,lookup in [('OPEN',prior,'pins'),('HYSTERESIS',historical,'seals'),
                ('EXPECTED',prior,'pins'),('RATIO',prior,'pins'),*[(x,reserve_unit,'pins') for x in reserve.ARMS]]:
            k = label(arm,'P',donor)
            definitions.append((unit['tasks'][k],unit[lookup][k]))
        definitions.append((reserve_unit['tasks'][original],reserve_unit['pins'][original]))
        values = []
        for task,h0 in definitions:
            data,(receipt,digest) = matrices(task,h0)
            verified[receipt] = digest
            if names is None:
                names = sorted(data)
            assert sorted(data)==names
            values.append(np.stack([data[e] for e in names]))
        coeff[donor] = np.stack(values,axis=1)
    return reserve_unit['key'],coeff,verified


def audit():
    contract()
    start = perf_counter()
    marker = reserve.OUT/'before_GT.json'
    source = read(marker)
    prior,archive = roster.order.references(roster.OUT)
    current = read(reserve.OUT/'official_receipts.json')
    assert current['predictions']==sha(marker) and current['exact_recompute_error']==0
    assert not source['GT_open_attempts'] and len(source['units'])==len(archive['units'])==50
    by_video = {tuple(Path(p).parts[-3:-1]):(p,h) for p,h in archive['units'].items()}
    jobs = [(p,h,*by_video[tuple(Path(p).parts[-3:-1])]) for p,h in sorted(source['units'].items())]
    with ProcessPoolExecutor(12) as workers:
        result = list(workers.map(video,jobs))
    coeff = defaultdict(list)
    pins = {}
    for key,metrics,files in result:
        pins.update(files)
        for donor,data in metrics.items():
            coeff[key.split('/')[0],donor].append(data)
    rows,details,ceilings = [],{},defaultdict(dict)
    for (d,donor),items in sorted(coeff.items()):
        assert len(items)==25 and all(x.shape==(17,len(SCORES)+1,2,19) for x in items)
        frame = np.stack(items)
        summed = frame.sum(axis=(0,1))
        fixed = {name:hota(s) for name,s in zip((*SCORES,'REFERENCE'),summed,strict=True)}
        valid = frame[:,:,:len(SCORES)]
        video_stats,video_choice = maximise(valid.sum(1))
        query_stats,query_choice = maximise(valid.reshape(-1,len(SCORES),2,19))
        best = max(SCORES,key=fixed.__getitem__)
        scores = [fixed[best],hota(video_stats),hota(query_stats)]
        assert np.all(np.diff(scores)>=-1e-9)
        rows.append([d,donor,fixed['REFERENCE'],best,*scores,scores[2]-fixed['REFERENCE']])
        details.setdefault(d,{})[donor] = dict(fixed=fixed,upper=dict(video=scores[1],query=scores[2]),
            counts=dict(video=dict(Counter(SCORES[j] for j in video_choice.ravel())),
                        query=dict(Counter(SCORES[j] for j in query_choice.ravel()))))
        if donor=='P':
            ceilings[d] = details[d][donor]['upper']
    base = read(reserve.REPORT.with_name('face_latest_count_identity_20261203.json'))
    old = mean(v['single'] for v in base['single_box_reference'].values())
    others = sum(v['BASE']['HOTA'] for d,v in base['metrics'].items() if d not in ceilings)
    macro = {mode:(others+sum(row[mode] for row in ceilings.values()))/6 for mode in ('video','query')}
    threshold = old+15
    initial = (others+sum(details[d]['P']['fixed']['REFERENCE'] for d in ceilings))/6
    r = dict(families=SCORES,details=details,reference=old,initial=initial,macro_upper=macro,
            remains_below_first_tier=macro['query']<threshold,remaining=max(0,threshold-macro['query']),
            protocols={str(p):sha(p) for p in (PROTOCOL,marker,prior)},official_receipts=pins,
            new_predictions=0,new_GT_open_attempts=0,new_teacher=0,new_GPU=0,seconds=perf_counter()-start)
    write(REPORT.with_suffix('.json'),r)
    sections = ['# 组合已有 Dance 名单的离线上界',
        '【ORACLE，仅诊断】50 个方向–视频、850 条表达、三种固定人数。允许每个 IoU 阈值事后单独选择已测读出。'
        '该自由度比任何不读评测的部署策略更宽。没有读取 GT 文件，也没有生成任何预测或额外教师结果。',
        table(['方向','人数来自','原强参照','单读出最好','单读出 HOTA','按视频上界','按表达上界','按表达上界减原强参照'],rows),
        f'保留其他四向，当前条件组合 {initial:.6f}。按视频选择六向上界 {macro["video"]:.6f}，'
        f'按表达选择上界 {macro["query"]:.6f}，较满额单框 {macro["query"]-old:+.6f}。'
        f'首档对应六向 {threshold:.6f}，与表达上界仍差 {r["remaining"]:.6f}。'
        '只约束这些已经生成的名单。新观察、更广的轨迹覆盖或不同人数规则不在上界定义内。',
        f'所有逐视频统计复现已有官评，核对 {len(pins)} 个回执。CPU 耗时 {r["seconds"]:.2f} 秒。'
        f' [预登记]({PROTOCOL.name}) · [机器表]({REPORT.name}.json)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print(rows,initial,macro,r['remaining'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','audit'))
    globals()[cli.parse_args().stage]()
