"""Seal mirror readouts, then match original observations in a separate process."""
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
from flex_uda.active.opposed_exchange import Trust
from scripts.a800_face_mirror_teacher import ROOT,WORD,PUBLIC,inputs,read,atomic_json,file_sha,generation_guard
from scripts.a800_face_word_counts import PAIRS,top,table
from scripts.analyze_pf_full_offline import auroc

MODES=('O','NEUTRAL_X','NEUTRAL_WRONG_X','EQUIVARIANT_MEAN','MIRROR_WRONG_MEAN','HALF','ONLINE','MEAN3')


def seal():
    guard=generation_guard()
    frames,bank=inputs()
    master=read(ROOT/'full_seal.json')
    source=read(WORD/'count_seal.json')
    byvideo=defaultdict(list)
    for key,h in master['units'].items():
        i=int(key); f=frames[i]
        d=ROOT/'frames'/key; path=d/'seal.json'; unit=read(path)
        assert file_sha(path)==h and file_sha(d/'responses.json')==unit['sha'] and unit['gt']==0
        byvideo[f['target'],f['video']].append((f['frame'],key))
    groups={}; costs=defaultdict(Counter)
    for (target,v),ordered in sorted(byvideo.items()):
        w=Trust()
        forecasts=[]
        parents={}
        for p,(_,t) in PAIRS.items():
            if t!=target:
                continue
            key=p+'/'+v
            d=WORD/'count'/(key+'.json')
            assert file_sha(d)==source['seals'][key]
            parents[p]={r['key']:r['indices'][0] for r in read(d) if r['view']=='CROP'}
        for frame,idx in sorted(ordered):
            d=ROOT/'frames'/idx
            file=read(d/'responses.json'); records=file['records']
            cost=read(d/'seal.json')['cost']; costs[target].update(cost)
            forecasts_by_list=defaultdict(list)
            before=w.weight; feedback=[]
            for item in file['links']:
                measure=[records[j] for j in item['measure']]
                assert all(row['track']==item['track'] for row in measure)
                o,s,m,e,n=[z['prob'] for z in measure]
                z=item['z']; h=n*z
                values=[o,h,n*(1-z),(o+e)/2,(o+m)/2,(o+h)/2,o+before*(h-o),(o+e+h)/3]
                forecasts_by_list[item['key']].append(dict(track=item['track'],index=item['index'],z=z,measured=[o,s,m,e,n],
                    scores=values,kind=item['kind']))
                feedback.append((o,h,e))
            w.update(*np.array(feedback).T)
            for key,rows in forecasts_by_list.items():
                rows.sort(key=lambda r:r['index'])
                assert [r['track'] for r in rows]==bank[key]['track_ids'] and bank[key]['frame']==frame
                forecasts.append(dict(key=key,rows=rows,enter_weight=before,next_weight=w.weight,
                                      parent={p:source_by_key[key] for p,source_by_key in parents.items()}))
        dst=ROOT/'locked'/target/(v+'.json')
        dst.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(dst,forecasts); groups[str(dst)]=file_sha(dst)
    assert not guard
    atomic_json(ROOT/'readout_seal.json',dict(units=groups,sensor=file_sha(ROOT/'full_seal.json'),parent=file_sha(WORD/'count_seal.json'),
             cost=costs,gt=len(guard)))


def contrast(arr,i,j,metric,den,allow_ci):
    delta=arr[:,i,metric]-arr[:,j,metric]
    div=arr[:,i,den]
    if not div.sum():
        return [None,None,None]
    point=delta.sum()/div.sum()
    if allow_ci and np.count_nonzero(div)>1:
        ix=np.random.RandomState(0).randint(len(arr),size=(2000,len(arr)))
        n=div[ix].sum(1)
        low,high=np.percentile(delta[ix].sum(1)[n>0]/n[n>0],[2.5,97.5])
        return [point,low,high]
    return [point,None,None]


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    _,bank=inputs()
    lock=read(ROOT/'readout_seal.json')
    assert lock['gt']==0 and lock['sensor']==file_sha(ROOT/'full_seal.json') and lock['parent']==file_sha(WORD/'count_seal.json')
    measurements=defaultdict(lambda:np.zeros(10))
    unit={}
    for addr,h in lock['units'].items():
        d=Path(addr); v=d.stem;t=d.parent.name
        assert file_sha(d)==h
        cached={}
        for item in read(d):
            key=item['key']; meta=bank[key]; name=meta['query']
            if name not in cached:
                cached[name]=load_eval_gt(gt_root(t),v,name)
            boxes=np.array(meta['boxes'],float)
            boxes[:,2:]+=boxes[:,:2]
            obs=cached[name].get(meta['frame'],[])
            match=matched_pairs(overlaps(boxes,[box for _,box in obs]),list(range(len(boxes))))
            y=np.isin(np.arange(len(boxes)),list(match))
            rows=item['rows']; n=len(rows)
            assert len(y)==n
            z=np.array([r['z'] for r in rows])
            o,s,m,e,_=np.array([r['measured'] for r in rows]).T
            interaction=(o-s-m+e)*(z-.5)
            typ=rows[0]['kind']
            measurements[t+'/'+v+'/'+typ]+=[n,abs(o-e).sum(),abs(o-m).sum(),abs(o-s).sum(),
                np.sum((o>.5)!=(e>.5)),(interaction>0).sum(),(interaction<0).sum(),(interaction==0).sum(),
                ((o-y)**2).sum(),((e-y)**2).sum()]
            ids=np.array(meta['track_ids']); masks={}
            for p,inds in item['parent'].items():
                base=np.isin(np.arange(n),inds)
                masks[p]=base
            for j,scores in enumerate(np.array([r['scores'] for r in rows]).T):
                hard=scores>.5; mixed=0<y.sum()<n
                winner=np.lexsort((ids,-scores))[0]
                shared=[n,((scores-y)**2).sum(),int(mixed),auroc(scores,y) if mixed else 0,int(y[winner] and mixed),
                        int((hard&y).sum()),int((hard&~y).sum()),int((~hard&y).sum())]
                for p,base in masks.items():
                    mat=unit.setdefault((p,v),np.zeros((len(MODES),14)))
                    selected=top(scores,ids,int(base.sum()))
                    mat[j]+=shared+[base.sum(),(base&y).sum(),(selected&y).sum(),(selected&~base&y).sum(),(~selected&base&y).sum(),1]
    rows=[];intervals={}; win=0; pass_brier=set()
    for p,(_,t) in PAIRS.items():
        agg=defaultdict(lambda:np.zeros((len(MODES),14)))
        for (pair,v),a in unit.items():
            if pair==p:
                agg[v.rsplit('_c',1)[0]]+=a
        if not agg:
            continue
        arr=np.stack([agg[k] for k in sorted(agg)])
        all_=arr.sum(0)
        if all_[1,1]<all_[0,1]:pass_brier.add(t)
        win+=int(all_[1,10]>=all_[0,10])
        for j,mode in enumerate(MODES):
            n,err,m,auc,rank,tp,fp,fn,chosen,old,correct,recovered,lost,nlist=all_[j]
            assert correct-old==recovered-lost
            rows.append([p,mode,int(nlist),int(n),err/n,int(m),auc/m if m else None,rank/m if m else None,
                        *map(int,(tp,fp,fn,chosen,old,correct,recovered,lost))])
            for label,num,den in [('Brier',1,0),('AUC',3,2),('R1',4,2),('fixed_precision',10,8)]:
                intervals[p+'/'+mode+'/'+label]=contrast(arr,j,0,num,den,t=='SportsMOT')
    by_kind=defaultdict(lambda:np.zeros(10))
    for key,a in measurements.items():
        t,v,kind=key.split('/')
        by_kind[t+'/'+kind]+=a
    contrast_rows=[]
    for k,a in by_kind.items():
        n,de,dm,ds,flip,pos,neg,tie,base,se=a
        contrast_rows.append([k,int(n),de/n,dm/n,ds/n,flip/n,int(pos),int(neg),int(tie),pos/n,base/n,se/n])
    gate=win==4 and pass_brier=={'KITTI-V2','SportsMOT'}
    gate_data=dict(targets_brier=sorted(pass_brier),fixed_count_nonnegative=win,pass_gate=gate)
    name='face_mirror_teacher_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,intervals=intervals,mirror=contrast_rows,scope=gate_data,cost=lock['cost'],
               parent_seal=lock['parent'],readout=file_sha(ROOT/'readout_seal.json'),units={p+'/'+v:a.tolist() for (p,v),a in unit.items()},
               mirror_by_video={k:a.tolist() for k,a in measurements.items()}))
    safe=lambda xs:[[x if x is not None else '—' for x in row] for row in xs]
    costs=[[t,*[c[k] for k in ('logical','actual','tokens','batches','forward_seconds','wall_seconds')]] for t,c in lock['cost'].items()]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 真实镜像与左右词互换对冻结教师的影响',
        f'原句完整提问与忽略左右后用框心位置还原均只用一次双视野问答。新读数在 {len(pass_brier)}/2 个目标上降低 Brier，固定原学生人数的正确匹配在 {win}/4 个方向持平或增加。按预登记规则，进入低预算完整跟踪验证的条件为 {gate}。Dance 原探针没有适用句子。',
        table(['方向','读出','列表','候选格','Brier','混合列表','AUROC','R@1','阈值TP','阈值FP','阈值FN','父人数','父真匹配','该臂真匹配','较父恢复','较父丢失'],safe(rows)),
        table(['类型','格','原与等变平均绝对差','原与只翻图差','原与只换词差','等变决定翻转率','交互与原侧同号','反号','并列','同号占比','原 GT Brier','等变 GT Brier'],contrast_rows),
        table(['目标','逻辑样本次','实际前向样本','视觉 token','批次','GPU前向秒之和','帧处理墙钟之和/秒'],costs),
        '所有图像条件均渲染同一时刻同一轨迹的两张图。E 同时镜像像素与互换词，M 仅镜像图，S 仅换词。NEUTRAL_X 把忽略位置条件后的教师概率乘以该侧框心支持度，NEUTRAL_WRONG_X 乘相反侧。两个镜像均值和 HALF 各用两问。ONLINE 在每帧输出以后用 E 作反馈更新融合系数，和 MEAN3 同用三问。重复测量出自同一教师，过往回答与 GT 的一致性另有单列审计。所有阈值误差和同人数排序在封存后用官方匹配计算。固定人数列对照父学生，扩展门槛比较同费 O。表中是已开发的探针表现，无法换算为全视频 HOTA 或冷启动速度。[机器表及按原视频聚类区间]('+name+'.json) · [预登记](face_mirror_teacher_protocol_20261201.md)'])+'\n')


if __name__=='__main__':
    {'seal':seal,'report':evaluate}[sys.argv[1]]()
