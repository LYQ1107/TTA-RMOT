"""Seal a one-call causal policy, then evaluate the fresh linked views."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.a800_face_linked_fovea import ARMS, FPS, NAME, OUT
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_team_side_diagnostic import binary_auc
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

POLICIES=('FIXED','FEEDBACK')
VISIBLE=ARMS+POLICIES


def review_inputs(questions,actions,target):
    by_address=defaultdict(list)
    for a in actions:
        by_address[a['query_id'],a['track_id']].append(a)
    horizon=round(1.2*FPS[target])
    eligible={}
    for i,q in enumerate(questions):
        t=q['frame']
        series=by_address[q['query'],q['track']]
        match=next((a for a in series if t<a['frame_id']<=t+horizon and min(a['causal_frames'])>t),None)
        if match:
            eligible[i]=dict(frame=match['frame_id'],earlier=int(min(match['causal_frames'])),
                             p=match['probability'], key=match['key'])
    return eligible


def replay(video,questions,probabilities,checks,learn,cutoff=None):
    state=defaultdict(lambda:{arm:[.5,2] for arm in ('CURRENT','LINKED')})
    order=iter(sorted(checks,key=lambda i:(checks[i]['frame'],i)))
    cursor=next(order,None)
    decisions=[]
    audit=[]
    for i,q in enumerate(questions):
        t=q['frame']
        if cutoff is not None and t>cutoff:
            break
        while cursor is not None and checks[cursor]['frame']<t:
            item=checks[cursor]
            old=decisions[cursor]
            tag=questions[cursor]['family']
            loss=(old['p']-item['p'])**2
            acc=state[tag][old['arm']]
            if learn:
                acc[0]+=loss
                acc[1]+=1
            audit.append(dict(i=cursor,validated_at=item['frame'],updated_before=t,loss=loss,arm=old['arm']))
            cursor=next(order,None)
        evidence=state[q['family']]
        rates={k:v[0]/v[1] for k,v in evidence.items()}
        tag=int(sha256(f'0/{video}/{t}/{q["query"]}/{q["track"]}'.encode()).hexdigest()[:16],16)
        explore=tag%10<2
        if explore:
            arm=('CURRENT','LINKED')[tag//10%2]
        else:
            arm=min(rates,key=rates.__getitem__) if learn else 'CURRENT'
        decisions.append(dict(frame=t,arm=arm,p=probabilities[i][arm],explore=explore,rates=rates))
    return decisions,audit


def seal_one(item):
    guard=generation_guard()
    folder,h=item
    path=Path(folder)
    assert file_sha(path/'sealed.json')==h
    d,v=path.parts[-2:]
    leaf=read(path/'sealed.json')
    assert not leaf['GT_open_attempts'] and leaf['sha']==file_sha(path/'answers.json')
    schedule=OUT/'schedule'/d/(v+'.json')
    assert leaf['schedule']==file_sha(schedule)==read(OUT/'registry.json')['units'][str(schedule)]
    design=read(schedule)
    assert file_sha(Path(design['source']))==design['source_sha']
    qs=design['questions']
    answers=read(path/'answers.json')
    assert len(qs)==leaf['count']==len(answers)
    checks=review_inputs(qs,read(Path(design['source'])),design['target'])
    scores=[]
    for q,z in zip(qs,answers,strict=True):
        assert all(q[k]==z[k] for k in ('frame','earlier','track','q'))
        assert len({m['visual_tokens'] for m in z['responses'].values()})==1
        scores.append({m:a['yes_probability'] for m,a in z['responses'].items()})
    choices={}
    validations={}
    for p in POLICIES:
        train=p=='FEEDBACK'
        choice,used=replay(v,qs,scores,checks,train)
        replaced=[{x:score[x]} for z,score in zip(choice,scores,strict=True) for x in [z['arm']]]
        assert replay(v,qs,replaced,checks,train)==(choice,used)
        split=design['prefix']
        history={i:s for i,s in checks.items() if s['frame']<=split}
        past,past_audit=replay(v,qs,scores,history,train,split)
        assert past==[z for z in choice if z['frame']<=split]
        assert past_audit==[z for z in used if z['updated_before']<=split]
        choices[p],validations[p]=choice,used
    items=[]
    for i,q in enumerate(qs):
        items.append(dict(frame=q['frame'],q=q['q'],track=q['track'],family=q['family'],
            first_id=q['first'][1],second_id=q['second'][1],present=q['previous_track_available'],
            signed_geometry_gap=q['first'][0]-q['second'][0],
            prob={**scores[i],**{p:choice[i]['p'] for p,choice in choices.items()}}))
    assert not guard
    dest=OUT/'policies'/d/(v+'.json')
    atomic_json(dest,dict(pair=d,video=v,target=design['target'],items=items,costs=leaf['costs'],
                eligible=len(checks), reviews=validations,decisions=choices,
                GT_open_attempts=0,resolved=dict(checks),answers=h))
    return str(dest),file_sha(dest)


def seal():
    guard=generation_guard()
    master=OUT/'before_GT.json'
    z=read(master)
    assert z['registry']==file_sha(OUT/'registry.json') and not z['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        paths=dict(pool.map(seal_one,z['units'].items()))
    assert not guard
    atomic_json(OUT/'policies_before_GT.json',dict(parent=file_sha(master),units=paths,GT_open_attempts=0))
    print('sealed single-answer policies',len(paths),flush=True)


def measure(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=item
    path=Path(path)
    assert file_sha(path)==pin
    z=read(path)
    assert not z['GT_open_attempts']
    if z['items']:
        tgt,v=z['target'],z['video']
        md=subset_metadata(tgt,v)
        y=truth(md,tgt,v)
        coords={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
        for a in z['items']:
            a['gt']=int(y[a['q'],coords[a['frame'],a['track']]])
    return z


def scores(rows):
    y=np.array([a['gt'] for a in rows],bool)
    pos,neg=int(y.sum()),int((~y).sum())
    if not rows:
        return dict(n=0,positive=0,negative=0,arms={m:{} for m in VISIBLE})
    arms={}
    for m in VISIBLE:
        p=np.array([a['prob'][m] for a in rows])
        e=(p-y)**2
        true_yes=int(((p>.5)&y).sum())
        false_yes=int(((p>.5)&~y).sum())
        arms[m]=dict(brier=float(e.mean()), balanced_brier=float((e[y].mean()+e[~y].mean())*.5) if pos and neg else None,
                     recall=true_yes/pos if pos else None, fpr=false_yes/neg if neg else None,
                     auc=float(binary_auc(y,p)) if pos and neg else None, correct=int(((p>.5)==y).sum()),
                     TP=true_yes,FP=false_yes)
    return dict(n=len(rows),positive=pos,negative=neg,arms=arms)


def wins(data,a,opps):
    x=data['arms'][a].get('balanced_brier')
    return x is not None and all(x<data['arms'][m]['balanced_brier'] for m in opps)


def report():
    manifest=OUT/'policies_before_GT.json'
    generation=read(manifest)
    master=OUT/'before_GT.json'
    assert generation['parent']==file_sha(master) and not generation['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        measured=list(pool.map(measure,generation['units'].items()))
    overall=defaultdict(list)
    by_vid={}
    feedback=defaultdict(Counter)
    costs=defaultdict(lambda:{m:Counter() for m in ARMS})
    slices=defaultdict(list)
    for z in measured:
        d,v=z['pair'],z['video']
        rows=z['items']
        overall[d].extend(rows)
        by_vid[d+'/'+v]=scores(rows)
        counter=feedback[d]
        counter.update(eligible=z['eligible'], validated=len(z['reviews']['FEEDBACK']),
                       chosen_past=sum(a['arm']=='LINKED' for a in z['decisions']['FEEDBACK']),
                       fixed_past=sum(a['arm']=='LINKED' for a in z['decisions']['FIXED']),
                       changed=sum(a['arm']!=b['arm'] for a,b in zip(z['decisions']['FEEDBACK'],z['decisions']['FIXED'])))
        for m,k in z['costs'].items():
            costs[d][m].update({name:value for name,value in k.items() if name!='peak'})
            costs[d][m]['peak']=max(costs[d][m]['peak'],k.get('peak',0))
        for r in rows:
            slices[d+'/'+r['family']].append(r)
    summary={d:scores(r) for d,r in overall.items()}
    small={d:scores(r) for d,r in slices.items()}
    correspondence={d:dict(eligible=sum(r['present'] for r in rows),
                           true_first=sum(r['first_id']==r['track'] for r in rows),
                           true_second=sum(r['second_id']==r['track'] for r in rows)) for d,rows in overall.items()}
    result={}
    for d in ('C2','C5'):
        z=summary[d]
        result[d]=dict(brier=wins(z,'LINKED',('CURRENT','SECOND')),
                       recall=z['positive']>0 and z['arms']['LINKED']['recall']>=z['arms']['CURRENT']['recall'],
                       videos=sum(wins(s,'LINKED',('CURRENT','SECOND')) for k,s in by_vid.items() if k.startswith(d+'/')),
                       positive_feedback=wins(z,'FEEDBACK',('FIXED',)) and feedback[d]['validated']>0)
    passed=all(z['brier'] and z['recall'] and z['videos']>=2 for z in result.values())
    tested=sum(len(a) for a in overall.values())
    assert tested==read(OUT/'registry.json')['questions']
    assert all(len({v['tokens'] for v in p.values()})==1 for p in costs.values())
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(manifest),manifest=str(manifest),metrics=summary,
                    by_video=by_vid, by_family=small, feedback=feedback,match=correspondence,
                    costs=costs,gate=result,passed=passed,wall=read(master)['wall'],GT_open_attempts=0))
    atomic_json(OUT/'offline_matches.json',dict(data={z['pair']+'/'+z['video']:z['items'] for z in measured},
                                                registered=file_sha(manifest)))

    def metric_table(values):
        labels=('balanced_brier','recall','fpr','auc','correct','TP','FP')
        rows=[]
        for label,z in sorted(values.items()):
            for m in VISIBLE:
                k=z['arms'][m]
                rows.append([label,m,z['n'],z['positive'],z['negative'],*[k.get(t,'—') for t in labels]])
        return table(['方向或子集','臂','数目','正','负','平衡 Brier','召回','误肯定率','AUROC','正确数','TP','FP'],rows)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 原预算下的经典对应和高清局部时序证据',
        f'{tested} 个新地址，{tested*3} 个真实冻结教师单样本前向。三个实际问题只改变周边右下局部视窗，'
        '共用完整高清当前裁剪和其它像素。回放决策、GT-free 证据、权重和所有读出先封存，随后独立评估。'
        '固定反馈与学习反馈两臂每个地址只读取一个已测答案，学习只消费严格更早到达的原时钟独立复核。'
        '这两臂是单问影子验证，未再收取实际推理。',
        '两向完整跟踪晋级条件' + ('通过。' if passed else '未通过。'),
        table(['方向','领先两对照 Brier','保持召回','改善视频数','反馈超固定'],
              [[d,*g.values()] for d,g in result.items()]),
        metric_table(summary),
        '## 因果复核的当前覆盖',
        table(['方向','可独立复核','在后续决策前到达','学习选过去','固定选过去','改变选择',
               '过去有同 ID','第一名同 ID','第二名同 ID'],
              [[d,*[feedback[d][key] for key in ('eligible','validated','chosen_past','fixed_past','changed')],
                 *correspondence[d].values()] for d in sorted(summary)]),
        '## 真实费用',
        table(['方向','臂','真实新问','视觉 token','GPU forward 累计秒','峰值 GiB'],[
            [d,m,k['calls'],k['tokens'],k['seconds'],k['peak']/2**30] for d,p in sorted(costs.items()) for m,k in p.items()]),
        f'购答占用共享 A800 的总墙钟为 {read(master)["wall"]:.2f} 秒。'
        '一轮真实部署只读一臂，三臂总工作量作为研究成本列出，不能用来推断已验证的端到端加速。'
        '每个方向只给物理录像范围的点估计。样本来源固定在原时钟，外部两个域支持较小。',
        '## 各语义组',
        metric_table(small),
        '## 各录像',
        metric_table(by_vid),
        '[预登记](face_linked_fovea_protocol_20261202.md) · [机器表](face_linked_fovea_20261202.json)',
    ])+'\n')
    print(result, passed, flush=True)
    print({d:{k:[p.get('balanced_brier'),p.get('recall'),p.get('fpr')] for k,p in v['arms'].items()} for d,v in summary.items()},flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('seal','report'))
    globals()[parser.parse_args().stage]()
