"""Post-seal evaluation of earlier same-query exemplars, including availability and purity."""
from collections import defaultdict,Counter
from functools import lru_cache
from itertools import groupby
from pathlib import Path
import numpy as np

from scripts.a800_face_labeled_examples import OUT,ARMS,PAIRS,EDGE,read,file_sha,atomic_json,choose
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_measurement_tables import PUBLIC,table


def main():
    seal=read(OUT/'forecast_seal.json');plan=read(OUT/'plan.json')
    assert seal['gt']==0 and seal['plan']==file_sha(OUT/'plan.json')
    stats=defaultdict(Counter);obs=defaultdict(list)
    for name,filehash in seal['files'].items():
        f=Path(name);d=f.parent.name;v=f.stem;target=PAIRS[d][1]
        src=plan['units'][d+'/'+v]
        assert file_sha(f)==filehash
        unit=read(f);assert unit['gt']==0 and unit['plan']==src['sha']
        orig=EDGE/'RSI'/d/v/'actions.json';assert file_sha(orig)==src['sha']
        actions=read(orig)
        stat=stats[d];stat.update(total=src['calls'],queries=src['q'],units=1,available=len(src['available']),
                                 available_queries=len(set(a['q'] for a in src['available'])))
        if not src['available']:
            assert not unit['rows']
            continue
        truth=Truth(target,v);qi={e['expression_id']:i for i,e in enumerate(truth.md['episodes'])}
        @lru_cache(maxsize=None)
        def match(q,t):
            return truth.matches(qi[q],t)
        def label(a):
            return int(a['track_id'] in match(a['query_id'],a['frame_id']))
        hist=defaultdict(lambda:({},{}));seen=[]
        for t,batch in groupby(actions,key=lambda x:x['frame_id']):
            items=list(batch)
            for a in items:
                prior=choose(hist[a['query_id']],a)
                if prior:
                    y1,y0=map(label,prior);seen.append(a['key'])
                    stat.update(available_pos_correct=y1,available_neg_correct=1-y0,
                                available_both=int(y1==1 and y0==0))
            for a in items:
                z=a['probability']
                if z>=.8 or z<=.2:hist[a['query_id']][int(z<=.2)][a['track_id']]=a
        assert seen==[a['key'] for a in src['available']]
        by_key={row['current']['key']:row for row in src['experiments']}
        for row in unit['rows']:
            exp=by_key[row['key']];a=exp['current'];y=label(a)
            pure=bool(label(exp['positive']) and not label(exp['negative']))
            m=[row['scores'][arm] for arm in ARMS]
            group=v.rsplit('_c',1)[0] if target=='SportsMOT' else v
            obs[d].append(dict(v=group,video=v,y=y,pure=pure,p=[x['p'] for x in m],
                seconds=[x['forward'] for x in m],wall=[x['wall'] for x in m],tokens=[x['tokens'] for x in m],
                original_old_delta=abs(row['historical']-m[0]['p'])))
        match.cache_clear()
    coverage=[];quality=[];cost=[];internal=[];paired={};data={};gates={}
    for d,(_,t) in PAIRS.items():
        s=stats[d];z=obs[d];a=s['available']
        coverage.append([d,s['units'],s['total'],a,s['available_queries'],s['queries'],len(z),
                         s['available_pos_correct']/a if a else None,s['available_neg_correct']/a if a else None,
                         s['available_both']/a if a else None])
        if not z:
            gates[d]=False;continue
        probs=np.array([i['p'] for i in z]);labels=np.array([i['y'] for i in z])
        loss=(probs-labels[:,None])**2;vals=loss.mean(0);pure=np.array([i['pure'] for i in z])
        quality.append([d,len(z),int(labels.sum()),*vals.tolist(),float(vals[2]-vals[1]),float(vals[2]-vals[3])])
        for good in (True,False):
            ix=pure==good
            if ix.any():internal.append([d,'双参照正确' if good else '含错参照',int(ix.sum()),*loss[ix].mean(0).tolist()])
        vs,inv=np.unique([row['v'] for row in z],return_inverse=True)
        dif=np.c_[loss[:,2]-loss[:,1],loss[:,2]-loss[:,3]];interval=None
        if t!='KITTI-V2' and len(vs)>1:
            ix=np.random.RandomState(0).randint(len(vs),size=(2000,len(vs)))
            sums=np.zeros((len(vs),2));np.add.at(sums,inv,dif)
            interval=np.quantile(sums[ix].sum(1)/np.bincount(inv)[ix].sum(1)[:,None],[.025,.975],axis=0).T.tolist()
        paired[d]=dict(differences=dif.mean(0).tolist(),ci=interval,clusters=len(vs))
        sec=np.array([i['seconds'] for i in z]).sum(0)
        tokens=np.array([i['tokens'] for i in z]).sum(0)
        cost.append([d,len(z),*sec.tolist(),int(tokens[0]),int(tokens[2])])
        hard=probs>.5
        data[d]={mode:dict(brier=float(vals[j]),TP=int(np.sum(hard[:,j]&(labels==1))),
                FP=int(np.sum(hard[:,j]&(labels==0))),FN=int(np.sum(~hard[:,j]&(labels==1))),
                tokens=int(tokens[j]),forward_sec=float(sec[j]),calls=len(z)) for j,mode in enumerate(ARMS)}
        data[d]['original_old_delta_max']=max(i['original_old_delta'] for i in z)
        gates[d]=bool(vals[2]<vals[1] and vals[2]<vals[3])
    targets={t:all(gates[d] for d,(m,domain) in PAIRS.items() if domain==t) for m,t in PAIRS.values()}
    name='face_labeled_examples_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(coverage=coverage,metrics=data,paired=paired,support_groups=internal,cost=cost,
        direction_gate=gates,target_gate=targets,source=file_sha(OUT/'forecast_seal.json')))
    num=sum(len(v) for v in obs.values())
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 有标签的历史参照能否提高新身份判断',
        f'冻结 2B 教师，在 14,038 个真实时钟名额上检查支持例可用性。对 {num} 个预定问点实际作 {4*num} 次新判断，满足扩展条件的目标为 {sum(targets.values())}/3。',
        table(['方向','视频','原问题','可放入双参照的原问题','覆盖表达','总表达','实问','肯定例正确率','否定例正确率','两例同时正确率'],coverage),
        table(['方向','实问','真实正例','原问 Brier','空板','按历史标签','互换','正确顺序减空板','正确顺序减互换'],quality),
        table(['方向','事后支持例质量','实问','原问','空板','按历史标签','互换'],internal),
        table(['方向','每臂问数','原问秒','空板秒','按历史标签秒','互换秒','原问图像 token','带参照 token'],cost),
        '正确顺序表示照原教师的标签标示，不保证与 GT 一致。相同身份可以出现在多次不同原时钟上，支持例纯度按出现次数计。示例选取、像素生成与模型前向先封存；IoU≥0.5 逐帧一对一的真实成员只在独立进程中读取。表内秒数是实际单样本前向之和。未混入全量视频 HOTA。',
        '[四臂与源视频聚类区间](face_labeled_examples_20261201.json) · [事先登记](face_labeled_examples_protocol_20261201.md)'])+'\n')


if __name__=='__main__':main()
