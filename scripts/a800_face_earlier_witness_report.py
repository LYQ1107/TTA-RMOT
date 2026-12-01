"""Evaluate previously sealed earlier-scene teacher answers in an offline process."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_earlier_witness import ARMS, BOX_NAME, BOX_OUT, ID_ARMS, NAME, OUT
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_team_side_diagnostic import binary_auc
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata


def unit(item):
    from scripts.a800_face_proxy_risk import truth

    folder,pin=item
    folder=Path(folder)
    seal=folder/'sealed.json'
    assert file_sha(seal)==pin
    z=read(seal)
    assert not z['GT_open_attempts'] and not z['cache_hits']
    archive=folder/'answers.json'
    assert z['answers']==file_sha(archive)
    d,v=folder.parts[-2:]
    schedule=OUT/'schedule'/d/(v+'.json')
    assert z['plan']==file_sha(schedule)==read(OUT/'registry.json')['units'][str(schedule)]
    plan=read(schedule)
    rows=read(archive)
    assert len(rows)==z['count']==len(plan['schedule'])
    if not rows:
        return d,v,z['wall'],z['costs'],[]
    target=plan['target']
    md=subset_metadata(target,v)
    gt=truth(md,target,v)
    observations={tuple(z):i for i,z in enumerate(md['videos'][v]['observations'])}
    results=[]
    for request,response in zip(plan['schedule'],rows,strict=True):
        for attr in ('frame','earlier','track','q','family'):
            assert request[attr]==response[attr]
        label=int(gt[request['q'],observations[request['frame'],request['track']]])
        # The current-frame label is shared across arms. The decoy is never evaluated as the target.
        results.append(dict(label=label,q=request['q'],frame=request['frame'],track=request['track'],
                            marker=request['true'],family=request['family'],
                            prob={m:a['yes_probability'] for m,a in response['responses'].items()}))
    return d,v,z['wall'],z['costs'],results


def scores(rows):
    if not rows:
        return dict(n=0,positive=0,negative=0,arms={m:{} for m in ARMS})
    y=np.array([a['label'] for a in rows],bool)
    pos,neg=int(y.sum()),int((~y).sum())
    values={}
    for m in ARMS:
        p=np.array([r['prob'][m] for r in rows])
        errors=(p-y)**2
        tp=int(((p>.5)&y).sum())
        fp=int(((p>.5)&~y).sum())
        values[m]=dict(balanced_brier=float(.5*(errors[y].mean()+errors[~y].mean())) if pos and neg else None,
                       recall=tp/pos if pos else None, fpr=fp/neg if neg else None,
                       auroc=float(binary_auc(y,p)) if pos and neg else None,
                       positives_called=tp+fp,true_positive_calls=tp,false_positive_calls=fp,
                       Brier=float(errors.mean()))
    relation={}
    observed=np.array([r['prob']['TRUE'] for r in rows])
    for m in ('BLIND','WRONG'):
        p=np.array([r['prob'][m] for r in rows])
        relation[m]=dict(mean_abs_probability_change=float(np.abs(observed-p).mean()),
                         hard_decision_changes=int(((observed>.5)!=(p>.5)).sum()),
                         mean_positive_probability_change=float((observed-p)[y].mean()) if pos else None,
                         mean_negative_probability_change=float((observed-p)[~y].mean()) if neg else None)
    return dict(n=len(rows),positive=pos,negative=neg,arms=values, contrasts=relation)


def better(z):
    val=z['arms']['TRUE'].get('balanced_brier')
    return val is not None and all(val<z['arms'][m]['balanced_brier'] for m in ('WRONG','BLIND'))


def id_scores(rows):
    true=np.array([r['prob']['ID_TRUE'] for r in rows])
    wrong=np.array([r['prob']['ID_WRONG'] for r in rows])
    n=len(true)
    if not n:
        return dict(n=0)
    label=np.r_[np.ones(n,bool),np.zeros(n,bool)]
    return dict(n=n,mean_true=float(true.mean()),mean_wrong=float(wrong.mean()),
                auroc=float(binary_auc(label,np.r_[true,wrong])),
                paired_order=float(np.mean((true>wrong)+.5*(true==wrong))),
                true_yes=float(np.mean(true>.5)),wrong_yes=float(np.mean(wrong>.5)),
                balanced_accuracy=float(.5*(np.mean(true>.5)+np.mean(wrong<=.5))))


def report(direct=False):
    src=OUT/'before_GT.json'
    pins=read(src)
    base=OUT/'registry.json'
    reg=read(base)
    assert not pins['GT_open_attempts'] and pins['registry']==file_sha(base) and len(pins['units'])==len(reg['units'])
    with ProcessPoolExecutor(8) as pool:
        inputs=list(pool.map(unit,pins['units'].items()))
    directions=sorted({d for d,_,_,_,_ in inputs})
    all_rows={d:[q for x,_,_,_,p in inputs if d==x for q in p] for d in directions}
    assert sum(len(q) for q in all_rows.values())==reg['questions']
    totals={d:scores(all_rows[d]) for d in directions}
    by_video={d+'/'+v:scores(p) for d,v,_,_,p in inputs}
    slices={d+'/'+name:scores([q for q in all_rows[d] if q['family']==name])
            for d in directions for name in sorted({q['family'] for q in all_rows[d]})}
    gate={}
    for d in ('C2','C5'):
        z=totals[d]
        gate[d]=dict(balanced_brier=better(z),recall=(z['positive']>0 and z['arms']['TRUE']['recall']>=z['arms']['BLIND']['recall']),
                     improved_videos=sum(better(r) for label,r in by_video.items() if label.startswith(d+'/')))
        a=gate[d]
        a['pass']=a['balanced_brier'] and a['recall'] and a['improved_videos']>=2
    passed=all(z['pass'] for z in gate.values())
    arms=ARMS+ID_ARMS if direct else ARMS
    cost={d:{m:Counter() for m in arms} for d in directions}
    for d,v,wall,costs,rows in inputs:
        for m in arms:
            k=cost[d][m]
            k.update({key:value for key,value in costs[m].items() if key!='peak'})
            k['peak']=max(k['peak'],costs[m].get('peak',0))
    assert all(len({v['tokens'] for v in a.values()})==1 for a in cost.values())
    identity={}
    if direct:
        identity={**{d:id_scores(all_rows[d]) for d in directions},
                  **{d+'/'+v:id_scores(p) for d,v,_,_,p in inputs},
                  **{key:id_scores([r for r in all_rows[key.split('/')[0]] if r['family']==key.split('/')[1]])
                     for key in slices}}
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(src),wall=pins['wall'],GT_open_attempts=0,
                identity=identity,
                totals=totals,by_video=by_video,slices=slices,cost=cost,gate=gate,passed=passed,
                input_counts=reg['counts'],source=str(src)))
    atomic_json(OUT/'offline_matches.json',dict(seal=file_sha(src),data={d+'/'+v:p for d,v,_,_,p in inputs}))

    def metric_table(values):
        fields=('balanced_brier','recall','fpr','auroc')
        def fmt(x):
            return '—' if x is None else f'{x:.4f}'
        return table(['数据','臂','问题','正','负','平衡 Brier','召回','误肯定率','AUROC'],
            [[label,m,z['n'],z['positive'],z['negative'],*[fmt(z['arms'][m].get(k)) for k in fields]]
             for label,z in sorted(values.items()) for m in ARMS])

    identity_fields=('mean_true','mean_wrong','auroc','paired_order','true_yes','wrong_yes','balanced_accuracy')
    identity_table=table(['方向或切面','配对',*identity_fields],
        [[k,z['n'],*[z.get(m,'—') for m in identity_fields]] for k,z in sorted(identity.items())]) if direct else ''
    rendering=('配对固定同一组原图和当前裁剪，仅过去框位置或其有无不同。两种 ID 问法以固定 MOT 的对应作弱标签，'
               '与整句臂共用像素但问题不同。ID 结果仅诊断视觉链路。' if direct else
               '各地址使用相同图数、实际视觉 token、文字 prompt 和调用数。只有周边图最下方的绑定说明不同。')
    protocol='face_earlier_witness_box_protocol_20261202.md' if direct else 'face_earlier_witness_protocol_20261202.md'
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 直接历史红框与身份读出' if direct else '# 同一当前画面下的正确、未知和错配历史身份',
        f'{reg["questions"]} 个已有地址、{reg["questions"]*len(arms)} 次独立冻结教师前向。'
        +rendering+
        'GT 只由所有答复封存后的独立进程读取；同一已有轨迹在当前帧的匹配是三臂的共同标签。'
        '分数为样本条件诊断。这里没有更新六向 HOTA。',
        'KITTI 晋级条件' + ('已满足。' if passed else '未满足。') +
        f' C2 平衡改善、保召回、改善视频数为 {gate["C2"]["balanced_brier"]}、{gate["C2"]["recall"]}、{gate["C2"]["improved_videos"]}。'
        f'C5 相应值为 {gate["C5"]["balanced_brier"]}、{gate["C5"]["recall"]}、{gate["C5"]["improved_videos"]}。',
        metric_table(totals),
        '## 按语言家族',
        metric_table(slices),
        '## 按视频',
        metric_table(by_video),
        *( ['## 双时刻身份问法', identity_table] if direct else [] ),
        '## 实际费用',
        table(['方向','臂','新样本','真实视觉 token','实测 forward 秒','分配显存峰值 GiB'],
              [[d,m,int(x['calls']),int(x['tokens']),x['seconds'],x['peak']/2**30]
               for d,vals in cost.items() for m,x in vals.items()]),
        f'共享 A800 并行，含进程启动、模型和哈希核对的购答墙钟 {pins["wall"]:.2f} 秒。'
        'KITTI 的两个方向共用这四个物理开发视频。Dance 和 Sports 的条件问题数少，结果只作外部切面。'
        '候选的已登记类别与框来自原固定 MOT。',
        f'[预登记]({protocol}) · [机器表]({NAME}.json)',
    ])+'\n')
    print({d:(z['n'],z['positive'],{k:(item.get('balanced_brier'),item.get('recall')) for k,item in z['arms'].items()})
           for d,z in totals.items()},flush=True)
    print(gate,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--direct',action='store_true')
    options=parser.parse_args()
    if options.direct:
        NAME,OUT=BOX_NAME,BOX_OUT
    report(options.direct)
