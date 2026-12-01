"""Score sealed empirical rectangle predictions on unseen cells and full matrices."""
from collections import defaultdict
import numpy as np

from scripts.a800_face_rectangle import ROOT,WORD,ARMS,MODES,PAIRS,PUBLIC,table,read,atomic_json,file_sha
from scripts.a800_face_attribute_probe import inputs
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps,auroc


def report():
    seal=read(ROOT/'seal.json')
    _,bank=inputs()
    truths={}
    keys=(*MODES,'DENSE')
    units={}
    costs={}
    for key,h in seal['units'].items():
        p,v=key.split('/')
        path=ROOT/'pred'/(key+'.json')
        assert file_sha(path)==h
        group=defaultdict(dict)
        budgets={arm:dict(paid=0,total=0,support=0,unasked=0,audits=0,supported_audits=0) for arm in ARMS}
        for r in read(path):
            if r.get('audit'):
                b=budgets[r['arm']]
                b['audits']+=1
                b['supported_audits']+=r['inferred']
                b['final_weight']=r['next_weight']
            else:
                group[r['key']][r['arm']]=r
        stats=defaultdict(lambda:np.zeros((6,len(keys))))
        for listkey,by in group.items():
            r=bank[listkey]
            q0=(PAIRS[p][1],v,r['query'])
            if q0 not in truths:
                truths[q0]=load_eval_gt(gt_root(q0[0]),v,r['query'])
            gt=truths[q0].get(r['frame'],[])
            boxes=np.asarray(r['boxes'],float).copy()
            boxes[:,2:]+=boxes[:,:2]
            positive=np.isin(np.arange(len(boxes)),list(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))))
            soft=np.asarray(r['probabilities']['TEACHER_CROP'])
            common=~np.logical_or.reduce([z['mask'] for z in by.values()])
            assert set(by)==set(ARMS)
            for arm,z in by.items():
                unseen=~np.array(z['mask'])
                support=unseen&(np.array(z['n'])>0)
                vals=np.column_stack((z['scores'],soft))
                b=budgets[arm]
                for k,n in [('paid',(~unseen).sum()),('total',len(soft)),('support',support.sum()),('unasked',unseen.sum())]:
                    b[k]+=int(n)
                for name,m in [('ALL',np.ones(len(soft),bool)),('COMMON',common),('SUPPORTED',support)]:
                    if not m.any():
                        continue
                    a=stats[arm+'/'+name]
                    scores,y=vals[m],positive[m]
                    a[0]+=len(y)
                    a[1]+=((scores-y[:,None])**2).sum(0)
                    a[2]+=((scores-soft[m,None])**2).sum(0)
                    if y.any() and not y.all():
                        a[3]+=1
                        ids=np.asarray(r['track_ids'])[m]
                        a[4]+=[auroc(c,y) for c in scores.T]
                        a[5]+=[y[np.lexsort((ids,-c))[0]] for c in scores.T]
        units[key]={k:a.tolist() for k,a in stats.items()}
        costs[key]=budgets
    rows,ci,resources=[],[],[]
    zero=np.zeros((6,len(keys)))
    for p in PAIRS:
        groups=defaultdict(list)
        for k in units:
            direction,v=k.split('/')
            if direction==p:
                groups[v.rsplit('_c',1)[0]].append(k)
        ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
        for arm in ARMS:
            b=[costs[k][arm] for group in groups.values() for k in group]
            resources.append([p,arm,*[sum(z[k] for z in b) for k in ('total','paid','unasked','support','audits','supported_audits')],
                              np.mean([z['final_weight'] for z in b])])
            for sl in ('ALL','COMMON','SUPPORTED'):
                def data(a):
                    return np.stack([sum(np.asarray(units[k].get(a+'/'+sl,zero)) for k in group) for group in groups.values()])
                a=data(arm)
                count,gb,tb,l,auc,r1=a.sum(0)
                for i,m in enumerate(keys):
                    rows.append([p,arm,sl,m,int(count[i]),gb[i]/count[i] if count[i] else None,tb[i]/count[i] if count[i] else None,
                                 int(l[i]),auc[i]/l[i] if l[i] else None,r1[i]/l[i] if l[i] else None])
                comparisons=[(arm,'MINOR',arm,'SOURCE'),(arm,'MINOR',arm,'ADD'),(arm,'MINOR',arm,'SHAM'),
                             (arm,'ADAPT',arm,'SOURCE'),(arm,'ADAPT',arm,'HALF')]
                if arm=='CROSS' and sl!='SUPPORTED':
                    comparisons += [(arm,'ADAPT',a0,'ADAPT') for a0 in ('RAND_CROSS','UNIFORM')]
                for aa,m,ba,other in comparisons:
                    b=a if aa==ba else data(ba)
                    for stat,ni,di,sign in [('GT Brier',1,0,-1),('Teacher Brier',2,0,-1),('AUROC',4,3,1)]:
                        j,k=keys.index(m),keys.index(other)
                        den=a[:,di,j]
                        assert np.array_equal(den,b[:,di,k])
                        if not den.sum():
                            continue
                        ds=sign*(a[:,ni,j]-b[:,ni,k])
                        z=den[ix].sum(1)
                        lo=hi=None
                        if p not in ('C2','C5') and (den>0).sum()>1:
                            lo,hi=np.percentile(ds[ix].sum(1)[z>0]/z[z>0],[2.5,97.5]).tolist()
                        ci.append([p,sl,aa,m,ba,other,stat,ds.sum()/den.sum(),lo,hi])
    name='face_rectangle_20261201'
    reach=read(PUBLIC/'face_rectangle_reach_20261201.json')
    assert sum(row[3] for row in resources)==seal['logical']
    rec=lambda rr:[[x if x is not None else '—' for x in row] for row in rr]
    atomic_json(PUBLIC/(name+'.json'),dict(cost=resources,summary=rows,intervals=ci,units=units,per_video_cost=costs,seal=file_sha(ROOT/'seal.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 三条已购软答能给另一人另一句话多少信息',
       '三个问题都需实际购得，第四格才允许用 2×2 子式推断。三种选题控制均逐帧配额相等，每帧留一次反馈问。SOURCE 与各方法在已问格都直接回填同一真实软答。COMMON 排除三种策略中任一问过的位置，SUPPORTED 限本臂未问且有见证的格。',
       table(['方向','购买','总格','付费','未问','支持未问','复核帧','有见证复核','平均终λ'],resources),
       table(['方向','购买','样本','解码','候选','GT Brier','教师 Brier','混合列表','AUROC','R@1'],rec(rows)),
       table(['方向','范围','策略','解码','对照选题','对照解码','改善指标','改善','2.5%','97.5%'],rec(ci)),
       '## 原强学生在完整 148 单元的真实时钟',
       table(['方向','实际问','首次句–人','首次且预先有三边','全部未问行','有三边未问行','首次问覆盖率','未问行覆盖率'],reach['rows']),
       '探针预算分母是抽样帧全部候选–表达格，真实时钟按累积出现的物理轨迹发放名额。覆盖比例使用预报时刻已有的数据。每方向的查询费分别计算，独立 CROP 原始语义答均已封存，本次物理前向 0。GT 在预测封存后独立读取。KITTI 四视频仅给点估计，Dance/Sports 按原视频做 2,000 次配对重采样。测试集用于开发。',
       '[事先固定的公式与计费](face_rectangle_protocol_20261201.md) · [完整数据](face_rectangle_20261201.json)'])+'\n')


if __name__=='__main__':
    report()
