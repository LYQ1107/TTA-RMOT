"""Spend the remainder of an exact visual cap on original-resolution confirmations."""
from argparse import ArgumentParser
from collections import defaultdict, deque
from math import prod
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_pair_presence_budget as budget
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME='face_dance_pair_refixation_20261203'
OUT=budget.OUT.with_name(NAME)
paired=budget.paired
read,write,sha=paired.read,paired.write,paired.sha
METHODS=('PAIR_REFINE','SINGLE_REFINE','PAIR_REFINE_MARGIN')


def probabilities(row, arm, coverage):
    if arm.startswith('SINGLE'):
        values = row['independent'][arm]+row['tail']
        return {i:values[i]['p'] for i in coverage}
    values={}
    size=2*len(row['swapped'])
    for i in coverage:
        if i==size:
            values[i]=row['tail'][0]['p']
        elif i%2==0:
            values[i], values[i+1]=paired.pair_marginals(
                row['joint'][arm][i//2]['logits'],row['swapped'][i//2])[0]
    assert set(values)==set(coverage)
    return values


def confirm(first, tape, query_ids, tracks, margin, cap, arm, method):
    source = np.asarray(first['presence'])
    eligible = [q for q,p in enumerate(source) if p>=.5 and first['coverage'][q]]
    order = deque(sorted(eligible,key=lambda q:(-source[q],query_ids[q])))
    queues={}
    for q in eligible:
        available=probabilities(tape[q],arm,first['coverage'][q])
        if method=='PAIR_REFINE_MARGIN':
            preference=lambda i:(-margin[q,i],tracks[i])
        else:
            preference=lambda i:(-available[i],-margin[q,i],tracks[i])
        queues[q]=deque(sorted(available,key=preference))
    total=first['vision']
    prob=[[] for _ in tape]
    selected=[[] for _ in tape]
    while order:
        q=order.popleft()
        i=queues[q].popleft()
        row=tape[q]
        original=row['independent']['SINGLE_320']+row['tail']
        p=original[i]
        assert p['vision']==100
        if total+p['vision']>cap:
            break
        total+=p['vision']
        prob[q].append(p['p'])
        selected[q].append(i)
        if queues[q]:
            order.append(q)
    scores=[min(s,1-prod(1-p for p in verified)) for s,verified in zip(source,prob,strict=True)]
    return dict(presence=scores,vision=total,calls=first['calls']+sum(map(len,selected)),
                cap=cap, first_calls=first['calls'],refocused=selected,coverage=first['coverage'])


def seal():
    guard=paired.bank.generation_guard()
    reference=budget.OUT/'before_GT.json'
    s=read(reference)
    first=paired.OUT/'before_GT.json'
    raw=read(first)
    assert s['origin']==sha(first)
    assert s['GT_open_attempts']==raw['GT_open_attempts']==0
    manifest=paired.OUT/'plan.json'
    assert sha(manifest)==s['plan']==raw['plan']
    plan=read(manifest)['cases']
    sources=read(paired.isolate.foil.depth.ROSTER/'sealed.json')['sources']
    assert all(s['score_sha'][d]==sha(Path(sources[d]['path'])) for d in paired.DIRECTIONS)
    who={}
    for v,u in sorted(plan.items()):
        path=paired.OUT/'videos'/f'{v}.json'
        assert raw['files'][str(path)]==sha(path)
        payload=read(path)
        assert not payload['GT_open_attempts'] and payload['plan']==raw['plan']
        tape=payload['rows']
        queries=[x['query'] for x in tape]
        assert queries==[q['query_id'] for q in u['queries']]
        md=paired.live.subset_metadata('Dance',v)
        units={}
        for d in paired.DIRECTIONS:
            margin=paired.isolate.foil.depth.native_scores(d,v,md)[:,u['columns']]
            limits=s['units'][v]
            for m in METHODS:
                label='SINGLE_224' if m=='SINGLE_REFINE' else 'PAIR_224'
                first_round=limits[f'{d}/15/{label}']
                cap=limits[f'{d}/25/{label}']['cap']
                result=confirm(first_round,tape,queries,u['tracks'],margin,cap,label,m)
                assert result['vision']<=cap
                assert all(set(rr)<=set(cc) for rr,cc in zip(result['refocused'],first_round['coverage'],strict=True))
                units[f'{d}/{m}']=result
        who[v]=units
    assert len(who)==25 and not guard
    write(OUT/'before_GT.json',dict(units=who,source=sha(reference),pair=sha(first),GT_open_attempts=0,
          prereg=sha(PUBLIC/(NAME+'_PROTOCOL.md'))))


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.diag_pf_query_information import average_precision

    p=OUT/'before_GT.json'
    r=read(p)
    reference=budget.OUT/'before_GT.json'
    s=read(reference)
    assert r['source']==sha(reference) and not r['GT_open_attempts']
    units=read(paired.OUT/'plan.json')['cases']
    per=defaultdict(list)
    for v,u in sorted(units.items()):
        y=truth(paired.live.subset_metadata('Dance',v),'Dance',v)[:,u['columns']]
        for d in paired.DIRECTIONS:
            rows={m:r['units'][v][f'{d}/{m}'] for m in METHODS}
            rows.update({m:s['units'][v][f'{d}/25/{m}'] for m in budget.ARMS})
            for method,prediction in rows.items():
                record=dict(y=y.any(1),p=prediction['presence'],calls=prediction['calls'],
                            vision=prediction['vision'],cap=prediction['cap'],
                            coarse_truth=sum(bool(y[q,c].any()) for q,c in enumerate(prediction['coverage'])))
                if method in METHODS:
                    rows2=prediction['refocused']
                    record.update(coarse_calls=prediction['first_calls'],
                                  refocused=sum(map(len,rows2)),
                                  foveal_truth=sum(bool(y[q,c].any()) for q,c in enumerate(rows2)))
                per[d,method].append(record)
    interval={}
    metrics={}
    draws=np.random.RandomState(0).randint(25,size=(2000,25))
    for d in paired.DIRECTIONS:
        y=np.stack([x['y'] for x in per[d,'SINGLE_224']])
        t=np.stack([x['p'] for x in per[d,'PAIR_REFINE']])
        metrics[d]={}
        for m in (*METHODS,*budget.ARMS):
            items=per[d,m]
            pp=np.stack([x['p'] for x in items])
            metrics[d][m]=paired.classification(y.ravel(),pp.ravel(),always=True)
            for k in items[0].keys()-{'y','p'}:
                metrics[d][m][k]=sum(x[k] for x in items)
            if m=='SINGLE_224':
                sample=[]
                for index in draws:
                    yy=y[index].ravel()
                    sample.append(average_precision(t[index].ravel(),yy)-average_precision(pp[index].ravel(),yy))
                interval[d]=np.quantile(sample,[.025,.975]).tolist()
    gate=True
    for d,m in metrics.items():
        new=m['PAIR_REFINE']
        old=m['SINGLE_224']
        gate &= bool(interval[d][0]>0 and new['FP']<=old['FP']+5 and new['FN']<old['FN']
                     and new['AP']>max(m[k]['AP'] for k in ('SINGLE_REFINE','PAIR_REFINE_MARGIN')))
    write(PUBLIC/(NAME+'.json'),dict(before_GT=sha(p),metrics=metrics,CI=interval,passed=gate,
                                    new_teacher_calls=0,new_gpu_jobs=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同预算先粗看再复核',
        f'晋级 **{gate}**。两向各 25 视频和 425 查询，前后均用第 11 帧真实已封存答复。'
        '使用同一首帧 25% 视觉上限。只在概率封存后读取真实匹配，验证的是早期查询存在性。',
        table(['方向','25% 读出','AP','AUROC','TP','FP','FN','Brier','前向','视觉 token','粗看触及真句',
               '复核触及真句','复核次数'],
               [[d,m,x['AP'],x['AUROC'],x['TP'],x['FP'],x['FN'],x['Brier'],x['calls'],x['vision'],
                 x['coarse_truth'],x.get('foveal_truth','—'),x.get('refocused','—')]
                for d,overall in metrics.items() for m,x in overall.items()]),
        table(['方向','PAIR_REFINE 减 SINGLE_224 AP','95% 视频聚类 CI'],
              [[d,x['PAIR_REFINE']['AP']-x['SINGLE_224']['AP'],interval[d]] for d,x in metrics.items()]),
        '原冻结模型不重算。GT 标签只用于独立诊断，新增 GPU 和教师调用为零。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ])+'\n',encoding='utf-8')
    print(gate,interval,metrics,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('seal','evaluate'))
    globals()[cli.parse_args().phase]()
