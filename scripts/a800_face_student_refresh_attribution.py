"""Offline attribution of the six sealed raw-image student-refresh runs."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts import a800_face_student_refresh_joined as run
from scripts.a800_face_causal_budget_error import gt_totals, paid_coverage
from scripts.a800_face_current_capacity import counts
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

NAME='face_student_refresh_attribution_20261202'
read,sha,write=run.read,run.sha,run.write


def answer_stats(answers, qids, observations, labels):
    cells={(int(f),int(t)):i for i,(f,t) in enumerate(observations)}
    tallies=Counter()
    answered={}
    for r in answers:
        addr=(r['query_id'], r['frame_id'], r['track_id'], r['view'])
        true=bool(labels[qids[addr[0]],cells[addr[1:3]]])
        probability=r['probability']
        yes=probability>.5
        tallies.update(calls=1,true_address=int(true),yes=int(yes),true_yes=int(true and yes),
                       false_yes=int(not true and yes),false_no=int(true and not yes),
                       tie=int(probability==.5),brier=(probability-true)**2)
        answered.setdefault(addr,[]).append((probability,true))
    return tallies,answered


def attribution(tasks):
    d=tasks[0]['pair']
    t=run.join.gaze.PAIRS[d][1]
    v=tasks[0]['video']
    md=run.join.gaze.subset_metadata(t,v)
    qids={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    observations=np.asarray(md['videos'][v]['observations'])
    labels=truth(md,t,v)
    masks={}
    by_method={}
    per_addresses={}
    for task in tasks:
        p=Path(task['folder'])
        rec=read(p.parent/'sealed.json')
        assert not rec['GT_open_attempts'] and sha(p.parent/'answers.json')==rec['answers_sha']
        ledger=read(p.parent/'answers.json')
        assert rec['calls']==len(ledger)
        method=task['method']
        mask=run.join.gaze.mask_from_seal(p,md)
        masks[method]=mask
        totals=gt_totals(p)
        match, hits, repeats=paid_coverage(ledger,qids,observations,labels)
        answers, per_addresses[method]=answer_stats(ledger,qids,observations,labels)
        assert hits==answers['true_address']
        by_method[method]=dict(answers=answers, row_counts=counts(np.array([totals[q] for q in qids]),
                              labels,mask,match,observations), repeated_track_queries=repeats)
    a,b=(masks[x] for x in run.MODES)
    new=b&~a
    lost=a&~b
    diffs=dict(new_true=int((new&labels).sum()),new_false=int((new&~labels).sum()),
               lost_true=int((lost&labels).sum()),lost_false=int((lost&~labels).sum()))
    x,y=(per_addresses[method] for method in run.MODES)
    shared=[(u,w) for k in x.keys()&y.keys() for u,w in zip(x[k],y[k])]
    diffs.update(shared_addresses=len(shared),shared_probability_changes=sum(u!=w for u,w in shared))
    return dict(by_method=by_method,diffs=diffs)


def main():
    p=run.OUT/'before_GT.json'
    manifest=read(p)
    official=read(run.OUT/'official.json')
    assert official['seal']==sha(p) and official['official']['status']=='PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    assert not manifest['GT_open_attempts'] and len(manifest['tasks'])==6
    tasks=defaultdict(list)
    for row in manifest['tasks']:
        parent=Path(row['folder']).parent
        assert sha(parent/'sealed.json')==manifest['units'][str(parent)]
        tasks[row['pair']].append(row)
    results={d:attribution(rows) for d,rows in sorted(tasks.items())}
    answer_rows=[]
    for d, r in results.items():
        for mode in run.MODES:
            m=r['by_method'][mode]
            a=m['answers']
            answer_rows.append([d,mode,a['calls'],a['true_address'],a['true_yes'],a['false_yes'],a['false_no'],
                                a['brier']/a['calls'],m['repeated_track_queries']])
    fields=('new_true','new_false','lost_true','lost_false','shared_addresses','shared_probability_changes')
    rows=[[d,*(r['diffs'][k] for k in fields)] for d,r in results.items()]
    public=run.join.cold.primary.PUBLIC
    write(public/(NAME+'.json'),dict(results=results,source=sha(p),mode='POST_SEAL_ORACLE_DIAGNOSTIC',
                                    teacher_calls=0,gpu_calls=0))
    (public/(NAME+'.md')).write_text('\n\n'.join((
        '# 学生间隔刷新如何改变实际问答与预测',
        '【离线 GT 诊断】仅在六个原图预测全部封存且官方评测结束后读取原固定候选的 IoU 0.5 一对一标签。'
        '全部调用使用相同冻结教师，方法端未读目标 GT。问到真地址由当前帧匹配定义。'
        '严格大于 .5 视作 Yes，Brier 使用原实答概率。重合位置的软答也可能因独立前向变化。',
        table(['方向','方法','问答','真地址','真 Yes','错 Yes','错 No','Brier','重复 q-ID'],answer_rows),
        table(['方向','新增真行','新增误行','移除真行','移除误行','共有问答','共有地址软答变化'],rows),
        '新增与移除按固定匹配，不能当成官方 TrackEval 换配后的 TP。'
        '这是两条完整政策的比较，不能单独归因给稀疏源分、选题或新教师答复。',
        '[原图速度与官方 HOTA](face_student_refresh_joined_20261202.md) · [机器表]('+NAME+'.json)',
    ))+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
