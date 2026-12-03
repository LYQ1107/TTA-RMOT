"""Audit actual shifted teacher confirmations against the already emitted route."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_paid_witness as run
from scripts.a800_face_dance_scene_switch_report import label_presence
from scripts.a800_face_measurement_tables import table

NAME=run.NAME+'_ATTRIBUTION'
gaze,read,sha,write=run.gaze,run.read,run.sha,run.write


def unit(job):
    d,v,arm,receipt,control=job
    meta=gaze.subset_metadata('Dance',v)
    obs=np.asarray(meta['videos'][v]['observations'])
    _,_,truth=label_presence(meta,v)
    p=receipt.parent
    origin=read(p/'parent.json')
    assert sha(p/'trace.json')==origin['trace']
    task,=read(receipt)['tasks']
    before=gaze.mask_from_seal(Path(control['folder']),meta)
    after=gaze.mask_from_seal(Path(task['folder']),meta)
    index={tuple(row):i for i,row in enumerate(obs)}
    covered=Counter()
    scope=defaultdict(dict)
    for r in read(p/'trace.json'):
        if 'old_q' not in r:
            continue
        f,q,tr=r['frame'],r['query'],r['track']
        before_slot=(r['old_q'],index[f,r['old_track']])
        after_slot=(q,index[f,tr])
        current=bool(before[after_slot])
        positive=bool(truth[after_slot])
        yes=r['answer']>.5
        covered.update(moved=1,current_in_before=int(current),
                       correct_at_address=int(positive),correct_already_in_before=int(current and positive),
                       correct_yes=int(yes and positive),correct_yes_already_emitted=int(yes and positive and current),
                       donor_true_emitted=int(truth[before_slot] and before[before_slot]),
                       donor_true_still_emitted=int(truth[before_slot] and after[before_slot]))
        for query,track in ((q,tr),(r['old_q'],r['old_track'])):
            earlier=scope[query].get(track)
            if earlier is None:
                scope[query][track]=f
    on_track=np.zeros_like(before)
    on_query=np.zeros_like(before)
    for q,tracks in scope.items():
        on_query[q]=obs[:,0]>=min(tracks.values())
        for tr,frame in tracks.items():
            on_track[q] |= (obs[:,1]==tr)&(obs[:,0]>=frame)
    differ={}
    for name,valid in [('candidate_identity',on_track),('same_query_other_track',on_query&~on_track),
                       ('other_query_or_prior_frame',~on_query)]:
        plus=(after&~before)&valid
        minus=(before&~after)&valid
        differ[name]=[int(x.sum()) for x in (plus&truth,minus&truth,plus&~truth,minus&~truth)]
    return d,v,arm,dict(coverage=dict(covered),membership=differ)


def main():
    pin=run.OUT/'before_GT.json'
    official=read(run.OUT/'official_receipts.json')
    refs=run.curve.collect(run.curve.OUT/'before_GT.json')
    ledger=read(pin)
    assert not ledger['GT_open_attempts'] and official['source']==sha(pin)
    assert all(sha(Path(k))==h for k,h in official['receipts'].items())
    assert all(sha(Path(k))==h for k,h in (ledger['units']|ledger['lineage']).items())
    args=[]
    for path in ledger['units']:
        p=Path(path)
        arm,d,v=p.relative_to(run.OUT).parts[:3]
        control=refs['F15',d,v,'RSI_ANY'][0]
        args.append((d,v,arm,p,control))
    assert len(args)==100
    with ProcessPoolExecutor(10) as workers:
        rows=list(workers.map(unit,args))
    directions={}
    for d in run.dual.parent.DIRECTIONS:
        directions[d]={}
        for a in run.ARMS:
            items=[z for dd,_,aa,z in rows if dd==d and aa==a]
            assert len(items)==25
            total=Counter()
            for z in items:
                total.update(z['coverage'])
            fields=items[0]['membership']
            sums={k:np.sum([r['membership'][k] for r in items],axis=0).tolist() for k in fields}
            directions[d][a]=dict(selected=total,diff=sums)
    doc=run.dual.parts.PUBLIC/NAME
    write(doc.with_suffix('.json'),dict(by_direction=directions,by_video={f'{d}/{v}/{a}':z for d,v,a,z in rows},
                                       source=sha(pin),GT_offline_only=True,new_predictions=0))
    fields=('moved','current_in_before','correct_at_address','correct_already_in_before','correct_yes',
            'correct_yes_already_emitted','donor_true_emitted','donor_true_still_emitted')
    doc.with_suffix('.md').write_text('\n\n'.join([
        '# 同轨状态提名的实际覆盖与下游名单',
        '事后诊断全部 100 套封存预测。逐候选比较原 F15 双读出与从同一预算获取新地址的输出。'
        '真匹配标签来自固定候选，未参与运行。',
        table(['方向','臂','改问','原已选','真地址','原已选真地址','真 Yes','原已选真 Yes','原址真行','原址仍选真行'],
              [[d,a,*[x['selected'].get(k,0) for k in fields]] for d,w in directions.items() for a,x in w.items()]),
        table(['方向','臂','传播范围','新增真匹配','移除真匹配','新增未匹配','移除未匹配'],
              [[d,a,kind,*numbers] for d,w in directions.items() for a,x in w.items() for kind,numbers in x['diff'].items()]),
        '范围按改问首时刻之后的序列划分，candidate_identity 包含新旧址的句子与身份组合。'
        '其他两分区追踪其余身份或表达的实际变化。这是对输出变化归属的盘点。',
        '[同预算改问官评](face_dance_paid_witness_20261203.md)'
    ])+'\n')
    print(directions,flush=True)


if __name__=='__main__':
    main()
