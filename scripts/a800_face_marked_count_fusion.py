"""Test whether frozen count likelihoods complement sealed F25 counts."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_marked_cardinality as probe
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_marked_count_fusion_20261204'
OUT = probe.OUT.with_name(NAME)
REPORT = probe.REPORT.with_name(NAME)
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
read,sha,write,gaze = probe.read,probe.sha,probe.write,probe.gaze
ARMS = ('FUSE','AGREE','SHAM')


def median(p):
    return int(np.searchsorted(np.cumsum(p),.5))


def posterior(p,anchor):
    result = p*np.exp2(-np.abs(np.arange(len(p))-anchor))
    return result/result.sum()


def choices(p,wideshot,wrong,k):
    fixed = np.eye(len(p))[k]
    if wrong is None:
        return {a:fixed for a in ARMS}
    fused = posterior(p,k)
    steps = np.sign([median(p)-k,median(wideshot)-k,median(fused)-k])
    action = k+int(steps[0]) if steps[0]==steps[1]==steps[2] else k
    return dict(FUSE=fused,AGREE=np.eye(len(p))[action],SHAM=posterior(wrong,k))


def contract():
    n = 9
    for k in range(n):
        np.testing.assert_allclose(median(posterior(np.ones(n)/n,k)),k,atol=0,rtol=0)
    p = np.eye(6)[4]
    a = choices(p,p,np.eye(6)[0],1)
    assert (median(a['FUSE']),median(a['AGREE']),median(a['SHAM']))==(4,2,0)
    assert median(choices(p,np.eye(6)[0],p,1)['AGREE'])==1
    assert all(median(x)==1 for x in choices(p,p,None,1).values())
    print('PASS anchored normalization, one-step agreement, same-frame sham and no-support fallback',flush=True)


def generate():
    guard = gaze.generation_guard()
    start = perf_counter()
    contract()
    original = probe.OUT/'before_GT.json'
    frozen = read(original)
    plan = read(probe.OUT/'plan.json')
    assert frozen['plan']==sha(probe.OUT/'plan.json') and not frozen['GT_open_attempts']
    units = {}
    for key,expected in sorted(frozen['units'].items()):
        target,v = key.split('/')
        case = plan['cases'][key]
        folder = probe.OUT/'units'/key
        assert sha(folder/'sealed.json')==expected
        f = folder/'answers.json'
        assert sha(f)==read(folder/'sealed.json')['answers']
        raw = read(f)
        rows_by_frame = defaultdict(list)
        for row in raw:
            rows_by_frame[row['frame']].append(row)
        md = gaze.subset_metadata(target,v)
        obs = md['videos'][v]['observations']
        columns = {tuple(x):i for i,x in enumerate(obs)}
        qids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
        original_count = {}
        for d in probe.TARGETS[target]:
            ref = case['references'][d]
            f0 = Path(ref['task']['folder'])
            assert sha(f0/'predictions_seal.json')==ref['sha']
            original_count[d] = gaze.mask_from_seal(f0,md)
        rows = []
        for e in raw:
            t,q = e['frame'],e['query']
            idx = [columns[t,k] for k in e['tracks']]
            peers = [x for x in rows_by_frame[t] if x['query']!=q]
            assert len(peers)<=1 and all(x['tracks']==e['tracks'] for x in peers)
            wrong = np.asarray(peers[0]['answers']['FOVEA_NOW']['probability']) if peers else None
            a,b = (np.asarray(e['answers'][k]['probability']) for k in ('FOVEA_NOW','SCENE'))
            outputs,centers = {},{}
            for d,x in original_count.items():
                k0 = int(x[qids[q],idx].sum())
                centers[d] = k0
                for arm,p in choices(a,b,wrong,k0).items():
                    outputs[d+'/'+arm] = dict(probability=p.tolist())
            rows.append(dict(frame=t,query=q,tracks=e['tracks'],family=e['family'],history=e['history'],
                             sham_query=peers[0]['query'] if peers else None,original=centers,answers=outputs))
        p = OUT/'units'/key/'counts.json'
        write(p,rows)
        units[key] = [str(p),sha(p)]
    assert not guard and sum(len(read(Path(p))) for p,_ in units.values())==354
    write(OUT/'before_GT.json',dict(source=sha(original),plan=sha(probe.OUT/'plan.json'),
          protocol=sha(PROTOCOL),units=units,wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluate():
    marker = OUT/'before_GT.json'
    seal = read(marker)
    p = probe.OUT/'plan.json'
    assert not seal['GT_open_attempts'] and seal['plan']==sha(p) and seal['protocol']==sha(PROTOCOL)
    cases = read(p)['cases']
    groups = defaultdict(list)
    for key,(name,pin) in sorted(seal['units'].items()):
        f = Path(name)
        assert sha(f)==pin
        stored = read(f)
        rows = probe.offline(key,cases[key],stored)
        for data,actual in zip(rows,stored,strict=True):
            assert data['original']==actual['original']
            data['sham_query'] = actual['sham_query']
            groups[data['target']].append(data)
    outputs,table_rows = {},[]
    for target,rows in groups.items():
        ds = probe.TARGETS[target]
        passed = {a:True for a in ARMS if a!='SHAM'}
        details = {}
        for i,d in enumerate(ds):
            base = np.asarray([r['metrics'][d] for r in rows]).mean(0)
            for a in ARMS:
                name = d+'/'+a
                m = np.asarray([r['metrics'][name] for r in rows]).mean(0)
                delta = m-base
                band = probe.uncertainty(rows,name,d)
                edits = sum(r['measured'][name]!=r['original'][d] for r in rows)
                details[name] = dict(base=base.tolist(),new=m.tolist(),delta=delta.tolist(),ci95=band,changed=edits)
                table_rows.append([target,d,a,base[0],m[0],delta[0],ci(band[0] if band else None),
                                   delta[6+i],edits,int(sum(r['sham_query'] is None for r in rows))])
                if a!='SHAM':
                    passed[a] &= bool(delta[0]<=-.1 and delta[6+i]>=0)
        outputs[target] = dict(gate=passed,details=details)
    name = REPORT.with_suffix('.json')
    write(name,dict(source=sha(marker),targets=outputs,lists=groups,GT_open_attempts=0,
                    new_teacher=0,new_gpu=0,new_predictions_full_track=0))
    summary = ['# 已付费计数和原人数的条件融合',
        '三个域共 354 个已封存的名单。当前特写概率、全景概率和原 F25 人数保持原样。'
        '固定排序 F1 只随人数变化。新增教师、GPU、生成 GT 打开均为零。',
        table(['域','方向','融合','原 MAE','新 MAE','MAE 差','95% 视频聚类区间','固定排序 F1 差',
              '改人数的名单','无同帧查询的名单'],table_rows),
        f'条件门槛 { {t:x["gate"] for t,x in outputs.items()} }。只表示这批已测名单的离线比较。',
        f'[预登记]({PROTOCOL.name}) · [逐名单结果]({name.name})']
    REPORT.with_suffix('.md').write_text('\n\n'.join(summary)+'\n',encoding='utf-8')
    print(table_rows,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().stage]()
