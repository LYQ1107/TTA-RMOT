"""Separate counting from localization at equal per-list output cardinality."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import OUT, digest
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_native_grounding_gate_20261202'
MODES=('COUNT','COUNT_FIRST','RANDOM_FIRST')
COST=('visual_tokens','input_language_tokens','output_tokens','seconds')


def choose(count_answer, box_answer, enabled, candidates):
    count=count_answer['selected']
    if not (enabled and count_answer['valid'] and count and box_answer['valid']):
        return count
    eligible=sorted(box_answer['attachments'],key=lambda x:(-x[2],x[1]))
    first=[j for _,j,_ in eligible]
    used=set(first)
    ranked=first+[j for j in range(candidates) if j not in used]
    return sorted(ranked[:len(count)])


def generate():
    guard=generation_guard()
    src=OUT/'before_GT.json'
    seal=read(src)
    plan=OUT/'plan.json'
    assert seal['plan']==file_sha(plan) and not seal['GT_open_attempts']
    data=[]
    by_direction=defaultdict(list)
    for a in read(plan)['rows']:
        p=OUT/'answers'/f"{a['index']:03}.json"
        assert file_sha(p)==seal['answers'][str(p)]
        loaded=read(p)
        assert not loaded['GT_open_attempts']
        r=loaded['results']
        count=r['COUNT_DUAL']
        active=count['valid'] and bool(count['selected'])
        by_direction[a['direction']].append((a['index'],active))
        data.append((a,r,active))
    selected=set()
    for d, entries in by_direction.items():
        q=sum(active for _,active in entries)
        selected.update(i for i,_ in sorted(entries,key=lambda x:digest(f'0/{d}/{x[0]}'))[:q])
    result=[]
    for a,r,active in data:
        c,b=r['COUNT_DUAL'],r['BOX_DUAL']
        policies={'COUNT':False,'COUNT_FIRST':active,'RANDOM_FIRST':a['index'] in selected}
        n=len(a['tracks'])
        decisions={m:choose(c,b,paid,n) for m,paid in policies.items()}
        costs={m:[float(c[s])+float(b[s])*paid for s in COST] for m,paid in policies.items()}
        assert len({len(z) for z in decisions.values()})==1
        result.append(dict(index=a['index'],policies=policies,decisions=decisions,cost=costs))
    assert not guard
    atomic_json(OUT/'count_gate_before_GT.json',dict(parent=file_sha(src),rows=result,GT_open_attempts=0))
    print('sealed equal-count decisions and cost replay',len(result),flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    f=OUT/'count_gate_before_GT.json'
    z=read(f)
    src=OUT/'before_GT.json'
    plan=OUT/'plan.json'
    assert z['parent']==file_sha(src) and not z['GT_open_attempts'] and read(src)['plan']==file_sha(plan)
    stats=defaultdict(Counter)
    costs=defaultdict(Counter)
    label={}
    for a,event in zip(read(plan)['rows'],z['rows'],strict=True):
        assert a['index']==event['index']
        d,v,t=a['direction'],a['video'],a['target']
        if (t,v) not in label:
            md=subset_metadata(t,v)
            label[t,v]={q['expression_id']:i for i,q in enumerate(md['episodes'])},truth(md,t,v)
        q,y=label[t,v]
        target=y[q[a['query']],a['rows']]
        total=int(target.sum())
        for mode,decision in event['decisions'].items():
            n=len(decision)
            matches=int(target[decision].sum())
            f1=2*matches/(n+total) if n+total else 1.
            stats[d,mode].update(lists=1,gt=total,hits=matches,selected=n,f1=f1,present=int(total>0),
                                 present_f1=f1 if total else 0.,empty_false=int(not total and n>0),
                                 boxes_paid=int(event['policies'][mode]),changed=int(decision!=event['decisions']['COUNT']))
            costs[d,mode].update(dict(zip(COST,event['cost'][mode],strict=True)))
    cols=['方向','策略','列表','定位调用','名单变化','F1','有目标F1','真匹配','空名单误选','视觉token','输入语言token','输出token','累计GPU秒']
    rows=[]
    per_direction=defaultdict(dict)
    for (d,mode),x in sorted(stats.items()):
        f1=x['f1']/x['lists']
        per_direction[d][mode]=f1
        rows.append([d,mode,x['lists'],x['boxes_paid'],x['changed'],f1,x['present_f1']/max(1,x['present']),
                     x['hits'],x['empty_false'],*[costs[d,mode][k] for k in COST]])
    coupled={d:[v['COUNT_FIRST']-v[m] for m in ('COUNT','RANDOM_FIRST')] for d,v in per_direction.items()}
    atomic_json(PUBLIC/(NAME+'.json'),dict(columns=cols,rows=rows,delta=coupled,seal=file_sha(f),GT_open_attempts=0,
                new_GPU_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同人数下先计数、后定位的候选诊断',
        '这是先导结果之后的 DEV 归因。相同的计数严格固定每张名单输出量，各臂能改的只有身份。'
        '先为所有列表支付计数。按计数判断和按固定随机顺序安排的定位调用逐方向等量。'
        '这两个数据重放没有买新答，依据历史回答的累计 GPU 秒和生成 token 估算开销。',
        table(cols,rows),
        table(['方向','按计数先定位 − 直接计数','按计数先定位 − 同调用量随机'],[[d,*v] for d,v in sorted(coupled.items())]),
        '所有生成先封存，生成 GT 打开 0。新增 GPU 推理 0。本分析不作晋升判定。',
        '[登记](face_native_grounding_gate_protocol_20261202.md) · [主试验](face_native_grounding_20261202.md)',
    ])+'\n')
    print(coupled,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
