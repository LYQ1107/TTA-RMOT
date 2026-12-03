"""Isolate nomination effects under the same sealed Dance gaze policy."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_interleaved_gaze as gaze
from scripts.a800_face_measurement_tables import PUBLIC, table

paired, budget = gaze.paired, gaze.budget
read, write, sha = paired.read, paired.write, paired.sha
NAME = 'face_dance_gaze_nomination_20261203'
OUT = paired.OUT.with_name(NAME)
ARMS = ('SOURCE','SPECIFIC','VISIBLE')
REFERENCES = ('SINGLE_224','SINGLE_320')


def visible(boxes):
    starts, ends = boxes[:, :2], boxes[:, :2] + boxes[:, 2:]
    common = np.minimum(ends[:, None, :], ends[None, :, :]) - np.maximum(starts[:, None, :], starts[None, :, :])
    overlap = np.maximum(common, 0).prod(axis=2)
    np.fill_diagonal(overlap, 0.)
    return boxes[:, 2:].prod(axis=1) - overlap.max(axis=1)


def replay(nomination, tracks, queries, tape, order, limit, cap):
    prior = [budget.blocks('PAIR_224',row,tracks,scores)
             for row,scores in zip(tape,nomination,strict=True)]
    start = budget.replay(order,prior,limit)
    state = gaze.Evidence(nomination,tracks,queries,tape)
    for q,cols,price in start['tape']:
        state.survey(q,cols,price)
    assert start['vision']==state.cost
    while state.next(cap,True):
        pass
    return state.output(cap,True),start['coverage']


def generate(*, replay_source=True):
    np.testing.assert_allclose(visible(np.asarray([[0,0,2,3],[1,1,2,2],[8,8,2,6]],float)),[4,2,12])
    guard = paired.bank.generation_guard()
    prior = gaze.OUT/'before_GT.json'
    source = budget.OUT/'before_GT.json'
    pin = paired.OUT/'before_GT.json'
    manifest = paired.OUT/'plan.json'
    first, packets = read(source), read(pin)
    if replay_source:
        old = read(prior)
        assert sha(source)==old['base'] and sha(pin)==old['tape'] and sha(manifest)==old['plan']
        assert not old['GT_open_attempts']
    assert sha(pin)==first['origin'] and sha(manifest)==first['plan']==packets['plan']
    assert not first['GT_open_attempts'] and not packets['GT_open_attempts']
    sources = read(paired.isolate.foil.depth.ROSTER/'sealed.json')['sources']
    assert all(first['score_sha'][k]==sha(Path(sources[k]['path'])) for k in paired.DIRECTIONS)
    units={}
    for v,u in sorted(read(manifest)['cases'].items()):
        rows_path = paired.OUT/'videos'/f'{v}.json'
        assert packets['files'][str(rows_path)]==sha(rows_path)
        tape = read(rows_path)['rows']
        queries = [x['query_id'] for x in u['queries']]
        md = paired.live.subset_metadata('Dance',v)
        cols = u['columns']
        bank = md['videos'][v]
        boxes = np.array([list(map(float,bank['lines'][i].split(',')[2:6])) for i in cols])
        visibility = visible(boxes)
        order = sorted(range(len(queries)),key=lambda q:paired.live.hash_order((v,queries[q])))
        units[v]={}
        for d in paired.DIRECTIONS:
            margin = paired.isolate.foil.depth.native_scores(d,v,md)[:,cols]
            nomination = dict(SOURCE=margin,SPECIFIC=margin-margin.mean(axis=0),
                              VISIBLE=np.tile(visibility,(len(queries),1)))
            bounds = first['units'][v]
            for m in ARMS:
                low = bounds[f'{d}/15/PAIR_224']['cap']
                cap = bounds[f'{d}/25/PAIR_224']['cap']
                result, start = replay(nomination[m],u['tracks'],queries,tape,order,low,cap)
                if m=='SOURCE' and replay_source:
                    assert result==old['units'][v][f'{d}/INTERLEAVE_RECURSIVE']
                units[v][f'{d}/{m}']=dict(result,initial=start)
        assert units[v]['C1/VISIBLE']==units[v]['C6/VISIBLE']
    assert len(units)==25 and not guard
    write(OUT/'before_GT.json',dict(units=units,original=sha(prior) if replay_source else None,
                                  direct=sha(source),plan=sha(manifest),
                                  prereg=sha(PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0))
    print('PASS visibility control in 50 direction-videos, archived source replay',replay_source,flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.diag_pf_query_information import average_precision

    f=OUT/'before_GT.json'
    s=read(f)
    manifest=paired.OUT/'plan.json'
    control=budget.OUT/'before_GT.json'
    assert s['plan']==sha(manifest) and s['direct']==sha(control) and not s['GT_open_attempts']
    raw=read(control)
    cases=read(manifest)['cases']
    by=defaultdict(list)
    for v, u in sorted(cases.items()):
        y=truth(paired.live.subset_metadata('Dance',v),'Dance',v)[:,u['columns']]
        for d in paired.DIRECTIONS:
            for m in (*ARMS,*REFERENCES):
                rec=s['units'][v][f'{d}/{m}'] if m in ARMS else raw['units'][v][f'{d}/25/{m}']
                broad=rec.get('initial',[])
                coverage=rec['coverage']
                by[d,m].append(dict(y=y.any(1),p=rec['presence'],vision=rec['vision'],
                    target=sum(bool(y[q,c].any()) for q,c in enumerate(coverage)),
                    initial_hits=sum(bool(y[q,c].any()) for q,c in enumerate(broad)),
                    initial=sum(map(len,broad)), seen=sum(map(len,coverage)),
                    confirms=sum(a['kind']=='confirm' for a in rec.get('actions',[]))))
    stats={}
    intervals={}
    draws=np.random.RandomState(0).randint(25,size=(2000,25))
    for d in paired.DIRECTIONS:
        y=np.stack([r['y'] for r in by[d,'SOURCE']])
        active=np.stack([r['p'] for r in by[d,'SPECIFIC']])
        stats[d]={}
        intervals[d]={}
        for m in (*ARMS,*REFERENCES):
            rows=by[d,m]
            p=np.stack([r['p'] for r in rows])
            a=paired.classification(y.ravel(),p.ravel(),always=True)
            a.update({k:sum(r[k] for r in rows) for k in rows[0].keys()-{'y','p'}})
            stats[d][m]=a
            if m!='SPECIFIC':
                bootstrap=[]
                for ix in draws:
                    yy=y[ix].ravel()
                    bootstrap.append(average_precision(active[ix].ravel(),yy)-average_precision(p[ix].ravel(),yy))
                intervals[d][m]=np.quantile(bootstrap,[.025,.975]).tolist()
    gate=True
    for d,c in stats.items():
        a,b,h=c['SPECIFIC'],c['SINGLE_224'],c['SINGLE_320']
        gate &= a['AP']-max(b['AP'],h['AP'])>=.03 and min(intervals[d][k][0] for k in REFERENCES)>0
        gate &= a['FP']<=b['FP']+5 and a['FN']<=b['FN']+2
    write(PUBLIC/(NAME+'.json'),dict(before_GT=sha(f),results=stats,interval=intervals,passed=gate,
          teacher_calls=0,GT_open_attempts=0))
    body = [
        '# 固定复核与反馈的首轮选址去偏',
        f'晋级 **{gate}**。C1/C6 各 25 视频、425 表达。' +
        ('SOURCE 在 50 个方向–视频上逐动作复现。' if s['original'] else '') +
        '框与同帧的归一化 margin 不使用未来帧。固定匹配只在概率封存后读取。',
        table(['方向','提名','AP','AUROC','Brier','TP','FP','FN','首轮触及真查询','最终触及真查询',
               '首轮候选','最终粗看候选','复核','视觉 token'],
              [[d,m,a['AP'],a['AUROC'],a['Brier'],a['TP'],a['FP'],a['FN'],
                a['initial_hits'] if m in ARMS else '—',a['target'],
                a['initial'] if m in ARMS else '—',a['seen'],a['confirms'],a['vision']]
               for d,rows in stats.items() for m,a in rows.items()]),
        table(['方向','SPECIFIC 减对照','AP 差','25 视频配对 95% CI'],
              [[d,m,stats[d]['SPECIFIC']['AP']-stats[d][m]['AP'],a]
               for d,rows in intervals.items() for m,a in rows.items()]),
        '可见度排序与方向无关。两方向逐视频得到相同动作，在各自的表中显示。'
        '所有结果均为首帧 DEV 诊断。新增教师和 GPU 调用为 0。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print('GATE',gate,{d:{k:[v['AP'],v['initial_hits'],v['target'],v['FP'],v['FN']] for k,v in a.items()}
                       for d,a in stats.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('generate','evaluate'))
    globals()[cli.parse_args().phase]()
