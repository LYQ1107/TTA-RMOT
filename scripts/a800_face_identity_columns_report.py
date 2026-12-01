"""Independent GT evaluation of sealed representative-identity measurements."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_identity_columns import ROOT,POLICIES,READS,PAIRS,read,file_sha,atomic_json,inputs,PUBLIC,table
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps


def statistics(prob,hard,parent,truth,frame_n,ids):
    mask=np.where(prob==.5,hard,prob>.5)
    selected=int(mask.sum());tp=int((truth&mask).sum());n=int(truth.sum())
    denom=selected+n
    # Maintain the parent's exact decision for the baseline, including p==.5.
    rank=np.lexsort((ids,-prob,~mask))[:int(parent.sum())]
    return Counter(lists=1,TP=tp,FP=selected-tp,FN=n-tp,F1=(2*tp/denom if denom else 1.),
                   calibrated=float(((prob-truth)**2).sum()),candidates=len(prob),
                   count_mae=abs(selected-frame_n),at_k=int(truth[rank].sum()))


def main():
    meta=read(ROOT/'forecast_seal.json');assert meta['gt']==0
    _,bank=inputs(); totals=defaultdict(Counter);feedback=defaultdict(Counter);video=defaultdict(Counter)
    for file,(sha,meta_sha) in meta['files'].items():
        path=Path(file);v=path.parent.name;p=path.parent.parent.name
        assert file_sha(path)==sha and file_sha(path.with_suffix('.json'))==meta_sha
        data=np.load(path);row=read(path.with_suffix('.json'))
        ids=data['ids'];prior=data['prior'];parent=data['parent'];truth=[];counts=[]
        t=PAIRS[p][1];original=v.rsplit('_c',1)[0] if t=='SportsMOT' else v
        for k in data['keys']:
            r=bank[str(k)];gt=load_eval_gt(gt_root(t),v,r['query']).get(r['frame'],[])
            box=np.array(r['boxes'],float);box[:,2:]+=box[:,:2]
            truth.append(np.isin(np.arange(len(ids)),list(matched_pairs(overlaps(box,[b for _,b in gt]),list(range(len(ids)))))))
            counts.append(len(gt))
        for i,policy in enumerate(('PARENT',*POLICIES)):
            if i:
                receipt=row[policy];e=data[f'e{i-1}'];s=feedback[p,policy]
                s.update(questions=receipt['budget'],images=receipt['pictures'],frames=1,eligible=len(e),trust=receipt['w'])
                if len(e):
                    base,fixed,actual=e.T;blend=(1-receipt['w'])*base+receipt['w']*fixed
                    s.update(base_loss=float(((base-actual)**2).sum()),fixed_loss=float(((fixed-actual)**2).sum()),
                             adaptive_loss=float(((blend-actual)**2).sum()))
            modes=zip(READS,data[f'p{i-1}']) if i else [('PARENT',prior)]
            for m,matrix in modes:
                for j,prob in enumerate(matrix):
                    result=statistics(prob,parent[j],parent[j],truth[j],counts[j],ids)
                    totals[p,policy,m].update(result);video[p,original,policy,m].update(result)
    results=[];evidence=[];paired=[];gates=defaultdict(list)
    for (p,policy,m),s in sorted(totals.items()):
        n=s['lists']
        results.append([p,policy,m,n,s['F1']/n,s['at_k'],s['TP'],s['FP'],s['FN'],
                        s['calibrated']/s['candidates'],s['count_mae']/n])
    for (p,policy),s in sorted(feedback.items()):
        e=max(1,s['eligible'])
        evidence.append([p,policy,s['questions'],s['images'],s['trust']/s['frames'],s['eligible'],
                         s['base_loss']/e,s['fixed_loss']/e,s['adaptive_loss']/e])
    for p,(_,t) in PAIRS.items():
        vs=sorted({v for d,v,_,_ in video if d==p})
        cond=[]
        for alt,readout in [('PARENT','PARENT'),('SCATTER','RECURSIVE'),('UNIFORM_COLUMN','RECURSIVE'),('PIVOT_COLUMN','RECURSIVE')]:
            diff=[];counts=[]
            for v in vs:
                a=video[p,v,'FEEDBACK_COLUMN','RECURSIVE'];b=video[p,v,alt,readout]
                assert a['lists']==b['lists']
                diff.append([a['F1']-b['F1'],a['at_k']-b['at_k']]);counts.append(a['lists'])
            diff=np.array(diff);counts=np.array(counts)
            d=diff[:,0].sum()/counts.sum();hits=int(diff[:,1].sum());ci=None
            if t!='KITTI-V2':
                ix=np.random.RandomState(0).randint(len(vs),size=(2000,len(vs)))
                ci=np.quantile(diff[ix,0].sum(1)/counts[ix].sum(1),[.025,.975]).tolist()
            paired.append([p,alt,d,hits,ci])
            if alt=='PARENT':cond.append(d>0 and hits>=0)
            if alt=='SCATTER':cond.append(d>0)
        gates[t].append(all(cond))
    verdict={t:all(arms) for t,arms in gates.items()}
    name='face_identity_columns_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=results,feedback=evidence,paired=paired,gate=verdict,
                                           seal=file_sha(ROOT/'forecast_seal.json')))
    selected=[r for r in results if r[1] in ('PARENT','SCATTER','FEEDBACK_COLUMN') and r[2] in ('PARENT','RECURSIVE')]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 每次选一个人核查多句话的实际效果',
        f"198 个时刻、24 个物理视频的冻结单框答案。达到预先固定的双方向门槛的目标数为 {sum(verdict.values())}/3。",
        table(['方向','选题','读出','列表','F1','父人数真匹配','TP','FP','FN','Brier','人数 MAE'],selected),
        table(['方向','递归代表列相比','F1 差','同人数真匹配差','视频聚类95%区间'],[[p,m,d,h,str(c) if c else '四视频点估计'] for p,m,d,h,c in paired]),
        table(['方向','选题','逻辑问题','注视裁剪数','进入时平均信任','留一验证数','父预报误差','核预报误差','递归预报误差'],evidence),
        '留一预报误差指相对另外购买的教师软答的均方误差。视频内仅使用之前探针时刻学到的信任。最终评价使用官方 GT，对同一候选全集做一对一匹配。句子共享和人数分布不同，等费用策略的 GT 收益按方向分别报告。各方法都从已封存软答回放，本轮生成中 GPU 调用和 GT 读取均为零。Sports 的同一源视频片段合并后重采样。已有候选和强学生名单都出自开发集。本表不提供视频跟踪 HOTA。[全部 13 个组合的机器表](face_identity_columns_20261201.json) · [登记与公式](face_identity_columns_protocol_20261201.md)'])+'\n')


if __name__=='__main__':main()
