"""Evaluate the sealed count and foveal decisions in a separate process."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.a800_face_count_threshold import ROOT, PARENT, PAIRS, PUBLIC, inputs, read, file_sha, atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_entailment import subset_metadata
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps

NAME='face_count_threshold_20261201'


@lru_cache(maxsize=None)
def query_gt(target, video, query):
    return load_eval_gt(gt_root(target),video,query)


@lru_cache(maxsize=None)
def graph_queries(direction,target,video):
    row=read(PARENT/direction/video/"sealed.json")
    md=subset_metadata(target,video)
    return {md["episodes"][i]["expression_id"] for edge in row["edges"] for i in edge}


def labels(bank,key):
    src=bank[key]
    gt=query_gt(src['target'],src['video'],src['query']).get(src['frame'],[])
    boxes=np.asarray(src['boxes'],float).copy()
    boxes[:,2:]+=boxes[:,:2]
    index=matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))
    return np.isin(np.arange(len(boxes)),list(index)),len(gt)


def measure(mask,truth,count):
    n=int(mask.sum());y=int(truth.sum());tp=int(np.count_nonzero(mask & truth))
    return np.array([2*tp/(n+count) if n+count else 1., abs(n-count), abs(n-y),
                     n,tp,n-tp,count-tp,2*tp/(n+y) if n+y else 1.,float(n==count)])


def sensor(rows):
    arr=np.asarray(rows,float)
    ok=arr[:,0].astype(bool);p,neg,old=arr[:,1:4].T
    strength=(p+1-neg)/2
    def avg(a):return float(np.mean(a)) if len(a) else None
    return dict(lists=len(arr),positive=int(sum(ok)),ge_brier=avg((p-ok)**2),
                lt_brier=avg((1-neg-ok)**2),dual_brier=avg((strength-ok)**2),
                prior_brier=avg((old-ok)**2),ge_sensitivity=avg((p[ok]>.5)),ge_specificity=avg((p[~ok]<=.5)),
                contradiction=avg((p>.5)==(neg>.5)),gap=avg(abs(p+neg-1)),ge_truth_bias=avg(p-ok))


def ci_for(diff,target):
    mat=np.array(list(diff.values()))
    sizes=mat[:,0];s=mat[:,1:];point=s.sum(0)/sizes.sum()
    ci=None
    if target!='KITTI-V2':
        ix=np.random.RandomState(0).randint(len(sizes),size=(2000,len(sizes)))
        ci=np.quantile(s[ix].sum(1)/sizes[ix].sum(1)[:,None],[.025,.975],axis=0).T.tolist()
    return dict(mean=point.tolist(),ci=ci,clusters=len(sizes))


def report():
    seal=read(ROOT/'forecast_seal.json');assert seal['gt']==0 and len(seal['files'])==24
    _,bank=inputs()
    # Physical observations may be evaluated under two source orders.
    metrics=defaultdict(list);obs=defaultdict(list);changes=defaultdict(list);feedback=defaultdict(list)
    diffs=defaultdict(lambda:defaultdict(lambda:np.zeros(3)));cost=defaultdict(Counter)
    for name,sha in seal['files'].items():
        path=Path(name);assert file_sha(path)==sha
        unit=read(path);assert not unit['gt'] and unit['weight']==seal['weight']
        for fr in unit['frames']:
            target=fr['target'];v=fr['video']
            cluster=v.rsplit('_c',1)[0] if target=='SportsMOT' else v
            cost[target].update(fr['cost']);cost[target].update(frames=1)
            for receipt in fr['answers']:
                cost[target]['scene_calls' if receipt['view']==-1 else 'crop_calls']+=1
            assert fr['cost']['calls']==len(fr['answers'])
            for d in fr['decisions']:
                direction=d['direction'];kind=d['kind'];h=d['h'];k=d['k'];order=d['order']
                y,g=labels(bank,d['key']);truth=y[order];n=len(order);matched=int(truth.sum())
                perfect=np.array_equal(truth,np.arange(n)<matched)
                group='PREFIX' if perfect else 'MIXED'
                base=np.arange(n)<k
                ms={arm:np.isin(np.arange(n),indices) for arm,indices in d['masks'].items()}
                np.testing.assert_array_equal(ms['PARENT'],base)
                vals={arm:measure(mask,truth,g) for arm,mask in ms.items()}
                on_graph=bank[d['key']]['query'] in graph_queries(direction,target,v)
                for arm,s in vals.items():
                    for subset in ('ALL',group,'ON_GRAPH' if on_graph else 'OFF_GRAPH'):
                        metrics[direction,kind,subset,arm].append(s)
                from flex_uda.active.count_comparison import prior,survival
                old=survival(prior(n,k,kind))[h-1]
                p,neg,crop,other=[fr['answers'][j]['p'] for j in d['links']]
                for subset in ('ALL','H_GE_2' if h>=2 else 'H_EQ_1'):
                    obs[direction,kind,subset].append([matched>=h,p,neg,old])
                feedback[direction,kind].append([d['weights']['GE'],(old-crop)**2,(p-crop)**2,
                                                  (old+d['weights']['GE']*(p-old)-crop)**2])
                nonpivot=np.arange(n)!=d['i']
                changes[direction,kind].append([np.any((ms['GE_RSI']!=base)[nonpivot]),
                        np.count_nonzero((ms['GE_RSI']!=base)[nonpivot]),
                        np.count_nonzero((ms['GE_RSI']==truth)[nonpivot])-np.count_nonzero((base==truth)[nonpivot]),
                        int(truth[d['i']])==int(crop>.5),int(truth[d['i']])==int(matched>=h)])
                for ref in ('TWO_CROPS','PARENT','GE_FIXED'):
                    diff=vals['GE_RSI']-vals[ref]
                    diffs[direction,kind,ref][cluster]+=np.r_[1.,diff[:2]]
    fields=['F1','GT_MAE','candidate_MAE','rows','TP','FP','FN','candidate_F1','exact_GT_count']
    results={};sensor_data={};paired={};state={};gates={}
    main=[];quality=[];splits=[];checks=[]
    for d,(_,t) in PAIRS.items():
        for kind in ('DIFFUSE','LOCAL'):
            tag=f'{d}/{kind}'
            entry={};results[tag]=entry
            for (dd,kk,sub,arm),rows in metrics.items():
                if dd!=d or kk!=kind:continue
                data=np.array(rows);m=data.mean(0);m[3:7]=data[:,3:7].sum(0)
                entry[sub+'/'+arm]=dict(lists=len(rows),**dict(zip(fields,m.tolist())))
            for sub in ('ALL','H_GE_2','H_EQ_1'):
                rows=obs.get((d,kind,sub),[])
                sensor_data[tag+'/'+sub]=sensor(rows) if rows else dict(lists=0)
            for ref in ('PARENT','TWO_CROPS','GE_FIXED'):
                paired[tag+'/'+ref]=ci_for(diffs[d,kind,ref],t)
            fb=np.mean(feedback[d,kind],axis=0);delta=np.array(changes[d,kind])
            state[tag]=dict(weight=fb[0],prior_checked_brier=fb[1],scene_checked_brier=fb[2],rsi_checked_brier=fb[3],
                            other_lists=int(delta[:,0].sum()),other_changes=int(delta[:,1].sum()),other_net=int(delta[:,2].sum()),
                            check_accuracy=float(delta[:,3].mean()),threshold_equals_pivotal_gt=float(delta[:,4].mean()))
            if kind=='LOCAL':
                assert state[tag]['other_changes']==0
                continue
            for sub in ('PREFIX','MIXED','OFF_GRAPH','ON_GRAPH'):
                sel=entry.get(sub+'/GE_RSI')
                if sel:
                    alt=entry[sub+'/TWO_CROPS']
                    splits.append([d,sub,sel['lists'],sel['F1']-alt['F1'],sel['GT_MAE']-alt['GT_MAE']])
            c=paired[tag+'/TWO_CROPS']
            pf,cf,ff,rf=[entry['ALL/'+a] for a in ('PARENT','TWO_CROPS','GE_FIXED','GE_RSI')]
            gains=c['mean'];gates[d]=gains[0]>0 and gains[1]<0
            main.append([d,rf['lists'],pf['F1'],cf['F1'],ff['F1'],rf['F1'],gains[0],
                         cf['GT_MAE'],rf['GT_MAE'],gains[1],gates[d]])
            for sub in ('ALL','H_GE_2'):
                s=sensor_data[tag+'/'+sub]
                if s['lists']:
                    quality.append([d,sub,s['lists'],s['positive'],s['prior_brier'],s['ge_brier'],s['lt_brier'],
                                    s['contradiction'],s['ge_sensitivity'],s['ge_specificity']])
            ci=c['ci']
            checks.append([d,state[tag]['other_lists'],state[tag]['other_changes'],state[tag]['other_net'],
                           f'[{ci[0][0]:+.3f}, {ci[0][1]:+.3f}]' if ci else '点估计',
                           f'[{ci[1][0]:+.3f}, {ci[1][1]:+.3f}]' if ci else '点估计'])
    target_gate={t:all(gates[d] for d,(m,g) in PAIRS.items() if g==t) for t in sorted(cost)}
    costs={k:dict(v) for k,v in cost.items()};path=PUBLIC/(NAME+'.json')
    atomic_json(path,dict(seal=file_sha(ROOT/'forecast_seal.json'),fields=fields,
        costs=costs,metrics=results,sensor=sensor_data,paired=paired,trust=state,
        target_gate=target_gate,direction_gate=gates,peaks=seal['peaks']))
    header=['方向','列表','父 F1','两次单框 F1','固定 F1','递归 F1','较两单框','两单框人数 MAE','递归人数 MAE','差值','通过']
    main_txt=table(header,main)
    report=['# 全部候选的人数比较与单人复核',
        f"真实冻结教师前向样本共 {sum(x['calls'] for x in cost.values()):,} 个；六方向共 {sum(x[1] for x in main):,} 个列表。达到预登记双方向扩展条件的目标数为 {sum(target_gate.values())}/3。全表使用同一帧的全部候选，F1 分母包括该表达该帧所有官方目标。",
        main_txt,table(['方向','非边界也改的列表','非边界改行','非边界正确数净增','递归减双单框 F1 的95%区间','人数 MAE 差区间'],checks),
        table(['方向','统计范围','列表','真实达到门槛','先验 Brier','至少问法 Brier','少于问法反转 Brier','互补问同答率','灵敏度','特异度'],quality),
        table(['方向','父排序前缀性质／原查询图覆盖','列表','递归相对两单框 F1','人数 MAE 差'],splits),
        table(['目标','时刻','周边人数问','中央凹单框问','前向秒','采集循环秒','图像 token','峰值 GiB'],
              [[t,x['frames'],x['scene_calls'],x['crop_calls'],x['forward_seconds'],x['wall_seconds'],x['tokens'],seal['peaks'][t]/2**30] for t,x in costs.items()]),
        '预先固定的 GE_RSI、GE_FIXED 和两次单框各用两个问题。问两种表述并加查一人为三个问题。表中物理调用包括所有真实诊断与对照，跨来源相同图片和问题去重；父方法原 25% 教师流另计。采集循环不含模型加载。每个源方向仅对应同一物理样本的一种学生顺序。GT 仅在全部封存后、独立 CPU 评测时读取。稀疏开发帧上的名单 F1 与跟踪 HOTA 有不同的分母。',
        '[先验修订、扩展条件与论文](face_count_threshold_protocol_20261201.md) · [全部人数与排序结果](face_count_threshold_20261201.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(report)+'\n')
    print(main_txt,target_gate,flush=True)


if __name__=='__main__':report()
