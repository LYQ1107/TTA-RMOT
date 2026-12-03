"""Audit causal duration forecasts and a one-answer oracle after schedule sealing."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_survival_debit as trial
from scripts.a800_face_proxy_risk import truth

NAME = trial.NAME+'_FIDELITY'
read, sha, write = trial.read, trial.sha, trial.write


def remaining(rows, base, now, paid, address, fps):
    _,start,q,tr,_,state,*_ = address
    count = 0
    p = rows.get((start,tr))
    active = p is not None and bool(now[q,p]==state)
    for t in range(start,start+2*fps):
        j = rows.get((t,tr))
        if j is None or (t>start and (t,q,tr) in paid) or base[q,j]!=state:
            break
        count += 1
    return count,active


def evaluate(item):
    file,pin = item
    p = Path(file)
    assert sha(p)==pin
    data = read(p)
    assert not data['GT_open_attempts'] and sha(Path(data['source']))==data['source_sha']
    origin = read(Path(data['source']))
    d,v,_,target,md,obs,base,scores = trial.clock.bank(origin['unit'])
    video = trial.clock.FPS[target]
    labels = truth(md,target,v)
    rows = {tuple(o):i for i,o in enumerate(obs)}
    paid = {(f,q,tr) for f,q,tr,*_ in origin['paid']}
    source = scores>0
    out = {}
    for arm,anchors in data['anchors'].items():
        accepted = []
        measures = Counter()
        for new,old in zip(anchors,data['anchors']['ORIGINAL'],strict=True):
            _,t,q,tr,_,state,val,risk,cost,orig_risk = new
            j = rows[t,tr]
            if bool(labels[q,j])!=bool(state):
                accepted.append(new)
            if arm=='SURVIVAL' and val>0:
                observed,aligned = remaining(rows,base,source,paid,new,video)
                expected = val/risk
                measures.update(duration=1,expected=expected,real=observed,abs_error=abs(expected-observed))
                if new[2:4]!=old[2:4]:
                    measures.update(swapped=1,swapped_expected=expected,swapped_real=observed,
                                    swapped_predictor_agrees=int(aligned))
        changed = trial.spread(obs,base,origin['paid'],accepted,video)
        # Accepted events reverse only a previously chosen reference state.
        right = (changed&(labels!=base)).sum()
        wrong = changed.sum()-right
        stats = dict(queried=len(anchors),ideal_answers=len(accepted),
                     corrected=int(right),wrong=int(wrong),net=int(right-wrong))
        stats.update(measures)
        out[arm]=stats
    return d,out


def main():
    source = trial.OUT/'before_GT.json'
    z = read(source)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    with ProcessPoolExecutor(10) as pool:
        entries = list(pool.map(evaluate,z['units'].items()))
    table,overall={},{}
    for d in trial.gaze.PAIRS:
        row={}
        for a in trial.ARMS:
            total=Counter()
            for direction,results in entries:
                if direction==d:
                    total.update(results[a])
            row[a]=dict(total)
        table[d]=row
    for a in trial.ARMS:
        counts=Counter()
        for d in table:
            counts.update(table[d][a])
        overall[a]=dict(counts)
    output = trial.PUBLIC/NAME
    write(output.with_suffix('.json'),dict(results=table,macro=overall,source=sha(source),GT_diagnostic=True))
    print({a:(x['corrected'],x['wrong'],x['net']) for a,x in overall.items()},flush=True)
    headers=['方向','计划','查询','当前理想答可改','改对','改错','净改对']
    slots=['queried','ideal_answers','corrected','wrong','net']
    counts=[[d,a,*[r[k] for k in slots]] for d,t in table.items() for a,r in t.items()]
    life=[]
    for d,t in [*table.items(),('六向合计',overall)]:
        h=t['SURVIVAL']
        n,w=h['duration'],h.get('swapped',0)
        life.append([d,n,h['expected']/max(1,n),h['real']/max(1,n),h['abs_error']/max(1,n),
                     w,h.get('swapped_expected',0)/max(1,w),h.get('swapped_real',0)/max(1,w)])
    output.with_suffix('.md').write_text('\n\n'.join((
        '# 答复生存时长与一次完美答复的误差',
        '【ORACLE，仅诊断】只把询问当前帧的真值作为理想答复。随后两秒内沿预先封存的范围传播这一个答案。'
        '同一地址重叠改动取并集。用未来标签仅统计对错。先前问答和其余名单保持，未加入撤问代价。',
        trial.table(headers,counts+[['六向合计',a,*[r[k] for k in slots]] for a,r in overall.items()]),
        trial.table(['方向','有正价值预报','平均预报帧','实际持续帧','绝对误差','改址预报数',
                     '改址预测帧','改址实际帧'],life),
        '持续帧是同一物理 ID 及原公布名单的状态仍然可用于该次改动的帧数，结束于原下一次同地址答复。'
        '即使当前理想答复正确，也可能对同一人更晚时刻的动静、方位条件判错。该表只统计行，未生成官方追踪指标。',
    ))+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
