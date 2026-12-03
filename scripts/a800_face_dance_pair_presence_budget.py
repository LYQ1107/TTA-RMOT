"""Replay sealed Dance presence answers at a measured common visual cap."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_pair_presence as paired
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_dance_pair_presence_budget_20261203'
OUT = paired.OUT.with_name(NAME)
ARMS = ('SINGLE_320','SINGLE_224','PAIR_224')
BUDGETS = (15,25)
read, write, sha = paired.read, paired.write, paired.sha
live, bank = paired.live, paired.bank


def blocks(arm, r, tracks, margin):
    entries = []
    if arm.startswith('SINGLE'):
        for i, answer in enumerate(r['independent'][arm] + r['tail']):
            entries.append((float(margin[i]),tracks[i],[i],answer['vision'],1-answer['p']))
    else:
        for j,(answer,swap) in enumerate(zip(r['joint'][arm],r['swapped'],strict=True)):
            cols = [2*j,2*j+1]
            _, none = paired.pair_marginals(answer['logits'],swap)
            entries.append((float(np.max(margin[cols])),min(tracks[i] for i in cols),cols,answer['vision'],none))
        if r['tail']:
            i = len(tracks)-1
            answer = r['tail'][0]
            entries.append((float(margin[i]),tracks[i],[i],answer['vision'],1-answer['p']))
    return deque(sorted(entries,key=lambda e:(-e[0],e[1])))


def replay(order, tape, budget):
    # Each available block is considered once. The next unaffordable debit stops the tape.
    no = np.ones(len(tape))
    coverage = [[] for _ in tape]
    spent = 0
    asked = []
    order = deque(order)
    while order:
        q = order.popleft()
        _,_,cols,price,pnone = tape[q].popleft()
        if spent+price > budget:
            break
        spent += price
        no[q] *= pnone
        coverage[q].extend(cols)
        asked.append([q,cols,price])
        if tape[q]:
            order.append(q)
    return dict(vision=spent,calls=len(asked),coverage=coverage,presence=(1-no).tolist(),tape=asked,cap=budget)


def seal(protocol=None):
    guard = bank.generation_guard()
    original = paired.OUT/'before_GT.json'
    src = read(original)
    plan = paired.OUT/'plan.json'
    assert sha(plan)==src['plan'] and not src['GT_open_attempts']
    ports = paired.isolate.foil.depth.ROSTER/'sealed.json'
    scores = read(ports)['sources']
    needed = paired.DIRECTIONS
    assert all(sha(Path(scores[d]['path']))==scores[d]['sha'] for d in needed)
    predictions = {}
    for v,u in sorted(read(plan)['cases'].items()):
        f=paired.OUT/'videos'/f'{v}.json'
        assert sha(f)==src['files'][str(f)]
        raw=read(f)
        assert not raw['GT_open_attempts'] and raw['plan']==src['plan']
        md=live.subset_metadata('Dance',v)
        cols=u['columns']
        assert [q['query_id'] for q in u['queries']]==[q['query'] for q in raw['rows']]
        order=sorted(range(17),key=lambda q:live.hash_order((v,raw['rows'][q]['query'])))
        task={}
        for d in needed:
            source=paired.isolate.foil.depth.native_scores(d,v,md)[:,cols]
            for budget in BUDGETS:
                limit=100*len(cols)*17*budget//100
                for arm in ARMS:
                    tape=[blocks(arm,row,u['tracks'],m) for row,m in zip(raw['rows'],source,strict=True)]
                    assert all(sorted(j for entry in bs for j in entry[2])==list(range(len(cols))) for bs in tape)
                    task[f'{d}/{budget}/{arm}']=replay(order,tape,limit)
        predictions[v]=task
    assert len(predictions)==25 and not guard
    write(OUT/'before_GT.json',dict(units=predictions,origin=sha(original),plan=sha(plan),
          prereg=sha(protocol or PUBLIC/(NAME+'_PROTOCOL.md')),GT_open_attempts=0,
          score_sha={d:scores[d]['sha'] for d in needed}))


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.diag_pf_query_information import average_precision

    pin=OUT/'before_GT.json'
    s=read(pin)
    assert s['origin']==sha(paired.OUT/'before_GT.json') and not s['GT_open_attempts']
    plan=read(paired.OUT/'plan.json')['cases']
    per=defaultdict(list)
    for v,units in sorted(s['units'].items()):
        y=truth(live.subset_metadata('Dance',v),'Dance',v)[:,plan[v]['columns']]
        for key,r in units.items():
            covered=[bool(c) for c in r['coverage']]
            found=sum(bool(y[q,c].any()) for q,c in enumerate(r['coverage']))
            per[key].append(dict(video=v,y=y.any(1),p=r['presence'],covered=sum(covered),
                candidates=sum(map(len,r['coverage'])),discovered=found,calls=r['calls'],vision=r['vision'],cap=r['cap']))
    results={}
    for key,rows in per.items():
        y=np.concatenate([r['y'] for r in rows])
        p=np.concatenate([r['p'] for r in rows])
        metrics=paired.classification(y,p,always=True)
        results[key]=dict(metrics,**{a:sum(r[a] for r in rows)
                                    for a in ('cap','vision','calls','covered','candidates','discovered')})
    report={}
    index=np.random.RandomState(0).randint(25,size=(2000,25))
    for d in paired.DIRECTIONS:
        for budget in BUDGETS:
            key=f'{d}/{budget}'
            test,base=(per[f'{key}/{a}'] for a in ('PAIR_224','SINGLE_224'))
            y=np.stack([r['y'] for r in base])
            a=np.stack([r['p'] for r in test])
            b=np.stack([r['p'] for r in base])
            original=average_precision(a.ravel(),y.ravel())-average_precision(b.ravel(),y.ravel())
            diffs=[]
            for rows in index:
                truth_draw=y[rows].ravel()
                diffs.append(average_precision(a[rows].ravel(),truth_draw)-average_precision(b[rows].ravel(),truth_draw))
            report[key]=dict(delta=original, interval=np.quantile(diffs,[.025,.975]).tolist(),
                              max_extra_tokens=max(x['vision']-z['vision'] for x,z in zip(test,base,strict=True)))
    gate=all(report[f'{d}/25']['interval'][0]>0 and report[f'{d}/25']['max_extra_tokens']<=100
             for d in paired.DIRECTIONS)
    write(PUBLIC/(NAME+'.json'),dict(before_GT=sha(pin),metrics=results,paired=report,passed=gate,
                                    cases=25,frame_queries=425,new_gpu_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 首帧同预算双候选存在性',
        f'存在性独立推进门槛 **{gate}**。25 视频、425 查询，C1/C6 原 margin，预算上限逐视频逐臂一致。'
        '使用原封存的相同像素问答。生成后封存，再评价有无可匹配候选。新增 GPU 及教师调用为零。',
        table(['方向 / 首帧预算 / 方法','AP','AUROC','TP','FP','FN','Brier','覆盖句数',
               '触及真匹配的句数','候选覆盖','查询调用','视觉 token','总上限'],
               [[k,r['AP'],r['AUROC'],r['TP'],r['FP'],r['FN'],r['Brier'],r['covered'],
                 r['discovered'],r['candidates'],r['calls'],r['vision'],r['cap']]
                for k,r in results.items()]),
        table(['方向 / 首帧预算','双候选减等边长单图 AP','配对视频 95% CI','每视频最多额外 token'],
              [[k,r['delta'],r['interval'],r['max_extra_tokens']] for k,r in report.items()]),
        '问答复用只覆盖第 11 帧。未知查询保留最低排序；没有写入视频名单或计算 TrackEval。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ])+'\n')
    print(gate,report,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('seal','evaluate'))
    globals()[p.parse_args().phase]()
