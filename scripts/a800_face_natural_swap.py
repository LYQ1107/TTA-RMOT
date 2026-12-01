"""Count how often a real sparse foveation stream buys both sides of a native cutoff."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flex_uda.a100.mechanism import margin_bank,metadata
from scripts.a800_face_count_witness import FULL,PAIRS,PUBLIC,cases,read,file_sha,atomic_json,generation_guard
from scripts.a800_face_measurement_tables import table

OUT=FULL.parent/'face_natural_swap_20261201'


def generate_one(c):
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];model,target=PAIRS[p];md=metadata(target)
    eps=[e for e in md['episodes'] if e['video_id']==v]
    starts=np.array([e['start'] for e in eps]);ix={e['expression_id']:i for i,e in enumerate(eps)}
    obs=np.array(md['videos'][v]['observations'])
    bank=margin_bank(target,model)
    src=FULL/'ORIGINAL'/p/v
    seal=read(src/'sealed.json')
    assert file_sha(src/'actions.json')==seal['files']['actions.json'] and not seal['GT_open_attempts']
    paid=defaultdict(dict)
    actions=read(src/'actions.json')
    for a in actions:
        assert max(a['causal_frames'])<=a['frame_id']
        group=paid[a['frame_id'],ix[a['query_id']]]
        assert a['track_id'] not in group
        group[a['track_id']]=a['probability']
    counts=Counter(calls=len(actions));opportunities=[]
    for t in np.unique(obs[:,0]):
        ids=np.flatnonzero(obs[:,0]==t);tr=obs[ids,1]
        values=bank[starts[:,None]+ids]
        k=(values>0).sum(1)
        valid=(k>0)&(k<len(ids))
        counts.update(lists=len(eps),nontrivial=int(valid.sum()))
        for q in range(len(eps)):
            responses=paid.get((t,q))
            if not responses:continue
            counts['queried']+=1
            if not valid[q]:continue
            counts['queried_nontrivial']+=1
            order=np.lexsort((tr,-values[q]))
            a,b=map(int,tr[order[[k[q]-1,k[q]]]])
            counts['either']+=int(a in responses or b in responses)
            if a in responses and b in responses:
                change=responses[b]>responses[a]
                counts.update(both=1,swaps=int(change))
                opportunities.append(dict(frame=int(t),q=q,k=int(k[q]),member=a,challenger=b,
                                     scores=[responses[a],responses[b]],swap=change))
    assert not guard
    dest=OUT/p/(v+'.json')
    atomic_json(dest,dict(counts=counts,events=opportunities,source=file_sha(src/'sealed.json'),GT_open_attempts=len(guard)))
    return str(dest),file_sha(dest)


def generate():
    with ProcessPoolExecutor(8) as pool: units=dict(pool.map(generate_one,cases()))
    assert len(units)==148
    atomic_json(OUT/'before_eval.json',dict(units=units,new_calls=0))


def score_one(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v=c['pair'],c['evaluated_video']
    data=read(OUT/p/(v+'.json'));ns=Counter(data['counts']);truth=Truth(c['target'],v)
    for r in data['events']:
        if not r['swap']:continue
        g=truth.matches(r['q'],r['frame'])
        delta=int(r['challenger'] in g)-int(r['member'] in g)
        ns.update(correct=int(delta>0),harm=int(delta<0),neutral=int(delta==0),net=2*delta,F1=2*delta/(r['k']+len(g)))
    return p,v,ns


def evaluate():
    master=read(OUT/'before_eval.json')
    assert all(file_sha(Path(f))==h for f,h in master['units'].items())
    by=defaultdict(Counter);units={};rows=[]
    with ProcessPoolExecutor(8) as pool:
        for p,v,counts in pool.map(score_one,cases()):
            by[p].update(counts);units[p+'/'+v]=counts
    for p in PAIRS:
        c=by[p];rows.append([p,*[c[k] for k in ('lists','nontrivial','queried','queried_nontrivial','either','both','swaps','correct','harm','neutral','net')],f"{c['F1']/c['lists']:.7f}"])
    name='face_natural_swap_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=by,units=units,gt_free_seal=file_sha(OUT/'before_eval.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 正式预算实际覆盖了多少个可交换的身份对',
        table(['方向','有候选帧–句子','非平凡截点','曾问此句','其中非平凡','碰到任一侧','两侧均问','交换','换对','换错','无差','净正确成员','全名单 ΔF1'],rows),
        '数据来自 148 个方向–视频、14,038 个已经付费的原双视野问题；生成时复核原流 SHA 和因果帧。只有同一帧同一表达的两侧均由实际教师答过才能交换，旧答不会填补当帧缺测。名单分母包含该视频有至少一个固定候选的全部帧与表达。结果解释冻结源排序的覆盖范围；这个诊断不代表父策略按自己的后验重新排序时的覆盖率。\n\n[预注册](face_natural_swap_protocol_20261201.md) · [逐视频与封存摘要](face_natural_swap_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('step',choices=['generate','evaluate'])
    if ap.parse_args().step=='generate':generate()
    else:evaluate()
