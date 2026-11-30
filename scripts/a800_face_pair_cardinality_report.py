"""Post-seal comparison of logical consistency, conditional identity, and list accuracy."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_pair_cardinality import OUT,read,file_sha,atomic_json,load_plan
from scripts.a800_face_four_state_report import gt_root,load_eval_gt,matched_pairs,overlaps,table,PUBLIC
from scripts.a800_face_measurement_tables import ci


def report():
    seal=read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts'] and all(file_sha(Path(k))==h for k,h in seal['files'].items())
    _,bank,_=load_plan();gt={};truth={};counts=defaultdict(Counter);errors=defaultdict(Counter);gains=defaultdict(lambda:defaultdict(list))
    for r in read(OUT/'decisions.json'):
        p=r['pair'];b=bank[r['id']];key=(b['target'],b['video'],b['query']);v=b['video']
        if r['id'] not in truth:
            if key not in gt:gt[key]=load_eval_gt(gt_root(key[0]),key[1],key[2])
            targets=[t for _,t in gt[key].get(b['frame'],[])]
            xy=np.array(b['boxes'],float);xy[:,2:]+=xy[:,:2]
            truth[r['id']]=(len(targets),set(matched_pairs(overlaps(xy,targets),list(range(len(xy))))))
        g,pos=truth[r['id']];old=set(r['old']);ids=r['sel'];y=np.array([i in pos for i in ids]);ntruth=int(y.sum())
        a,h=r['any'],r['both'];counts[p].update(n=1,reversed=int(h>a),any_brier=(a-y.any())**2,both_brier=(h-y.all())**2,
            n_any=int(y.any()),hit_any=int(y.any() and a>.5),n_both=int(y.all()),hit_both=int(y.all() and h>.5),
            changed=int(r['fixed']!=r['feedback']),active_both=int(r['feedback']==0),fixed_both=int(r['fixed']==0))
        def f1(s):return 2*len(s&pos)/(g+len(s)) if g+len(s) else 1.
        for m,scores in r['scores'].items():
            mask=np.array(scores)>.5;added={i for i,z in zip(ids,mask) if z};gain=f1(old|added)-f1(old)
            gains[p,m][v.split('_c')[0] if b['target']=='SportsMOT' else v].append(gain)
            for sub in ('ALL',str(ntruth)):
                errors[p,m,sub].update(n=1,calls=3 if m=='THREE_QUERY' else 2,correct=len(added&pos),wrong=len(added-pos),
                    joint=int(np.array_equal(mask,y)),f1=gain,brier=float(np.mean((np.asarray(scores)-y)**2)))
    res={};rows=[];diag=[]
    for (p,m,sub),z in sorted(errors.items()):
        n=z['n'];d=dict(n=n,calls=z['calls'],added_correct=z['correct'],added_wrong=z['wrong'],pair_accuracy=z['joint']/n,brier=z['brier']/n,gain=z['f1']/n)
        if sub=='ALL':
            vs=sorted(gains[p,m]);a=np.array([sum(gains[p,m][v])-sum(gains[p,'TWO_SINGLE'][v]) for v in vs]);ns=np.array([len(gains[p,m][v]) for v in vs]);d['delta']=a.sum()/ns.sum();d['ci']=None
            if p not in ('C2','C5'):
                ix=np.random.RandomState(0).randint(len(vs),size=(2000,len(vs)))
                d['ci']=np.percentile(a[ix].sum(1)/ns[ix].sum(1),[2.5,97.5]).tolist()
            rows.append([p,m,n,d['calls'],d['pair_accuracy'],d['brier'],z['correct'],z['wrong'],d['gain'],d['delta'],ci(d['ci'])])
        res['/'.join((p,m,sub))]=d
    for p,c in sorted(counts.items()):
        n=c['n'];diag.append([p,n,c['reversed']/n,c['any_brier']/n,c['both_brier']/n,c['n_any'],c['hit_any'],c['n_both'],c['hit_both'],c['fixed_both'],c['active_both'],c['changed']])
    atomic_json(PUBLIC/'face_pair_cardinality_20261201.json',dict(results=res,diagnostics={k:dict(v) for k,v in counts.items()},
        cost=seal['cost'],root=str(OUT),seal=file_sha(OUT/'before_GT.json'),source=seal['source']))
    (PUBLIC/'face_pair_cardinality_report_20261201.md').write_text('\n\n'.join(['# 两个二值视觉问题能否提供人数信息',
        table(['方向','名单','逻辑冲突率','任一 Brier','都符合 Brier','实际任一','任一召回数','实际都符合','复式召回数','固定问两人','反馈问两人','反馈改变选题'],diag),
        table(['方向','问法','名单','问题数','整对正确','边际 Brier','加对','加错','名单 F1 增量','对两次单人差','视频聚类区间'],rows),
        '所有图片、原始 logits、软答和决策在离线 GT 评价前封存。两次单人回答与三问方案中的四态回答来自历史实测。两种二值人数问题的新增真实调用和 GPU 成本见机器表。复式召回为真实两人都符合时原始 BOTH 概率大于 .5 的数量。两单人对照用 200 视觉 token，ANY_LOCAL 用 520，ANY_BOTH 用 840。两问的账面语义次数相等，但面板的实际视觉编码更贵。[逐候选 token 核对](face_pair_token_cost_20261201.md)。反馈只按上一帧及更早的已付费问答更新。按真实人数拆分的全部结果见机器表。[固定规则](face_pair_cardinality_protocol_20261201.md) · [结果与费用](face_pair_cardinality_20261201.json)'])+'\n')
    print(diag,flush=True)


if __name__=='__main__':report()

