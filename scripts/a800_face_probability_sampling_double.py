"""Paired, distinct foveations estimate transferable same-frame count energy."""
import argparse
from collections import Counter
from itertools import groupby

import numpy as np
from scipy.special import expit

from scripts.a800_face_probability_sampling import (OUT as FIRST,PUBLIC,PAIRS,SEEDS,INVENTORY,
    inputs,read,file_sha,checked,json_rows,atomic_json,table,score,generation_guard,sub_seed)
from scripts.a800_face_probability_sampling_shrink import OUT as SINGLE, MODES as PREVIOUS

OUT=FIRST.parent/'face_count_double_20261201'
MODES=('PERIPHERAL','UNSHRUNK','HALF','LEARNED')


def contract():
    for r,p in [(np.array([.2,-.9]),np.array([.8,.2])),(np.array([.8,-.3,.1,.6]),np.array([.15,.25,.4,.2]))]:
        n=len(r);total=0.;weights=0.
        for i in range(n):
            x=r[i]/(n*p[i])
            for j in range(n):
                if i==j:continue
                z=(r[i]+(n-1)*r[j])/n
                total+=p[i]/(n-1)*x*z
                weights+=p[i]/(n-1)
        np.testing.assert_allclose([weights,total],[1,r.mean()**2],atol=1e-12)


def generate():
    contract();guard=generation_guard();OUT.mkdir(parents=True,exist_ok=True)
    records=inputs();checks={}
    for pair,(model,target) in PAIRS.items():
        data=sorted((r for r in records if r['target']==target),key=lambda r:(r['video'],r['frame'],r['query']))
        values=np.empty((len(data),len(MODES),SEEDS))
        selections=np.full((len(data),SEEDS,2),-1,dtype='int16')
        weights=np.empty((len(data),SEEDS))
        moments=np.zeros((len(data),SEEDS,2))
        for video,vgroup in groupby(enumerate(data),lambda z:z[1]['video']):
            mass=np.ones((SEEDS,4));signed=mass*0;absolute=mass*.5
            energy=np.zeros(SEEDS);total=np.ones(SEEDS);credits=Counter()
            for frame,flists in groupby(vgroup,lambda z:z[1]['frame']):
                a=np.clip(energy/total,0,1);updates=[]
                for t,r in flists:
                    q=r['query'];n=r['N'];s=expit(r['margins'][model]);b=np.minimum((s*4).astype(int),3)
                    h=np.clip(s+(signed/mass)[:,b],0,1);base=h.sum(1)
                    weights[t]=a;credits[q]+=1
                    if credits[q]%2:
                        values[t]=base
                        continue
                    weight=(absolute/mass)[:,b];p=.5/n+.5*weight/weight.sum(1,keepdims=True)
                    lid=r['list_id']
                    u=np.random.RandomState(sub_seed(lid)).uniform(size=SEEDS)
                    v=np.random.RandomState(sub_seed(lid+'|second')).uniform(size=SEEDS)
                    i=np.minimum((p.cumsum(1)<=u[:,None]).sum(1),n-1)
                    j=(v*(n-1)).astype(int);j+=j>=i
                    assert np.all(i!=j)
                    si=np.arange(SEEDS);ix=(si,i)
                    p1=p[ix]
                    def buy(cols):
                        return np.array([r['probabilities']['TEACHER_CROP'][int(k)] for k in cols])
                    yi,yj=buy(i),buy(j);ri=yi-h[ix];rj=yj-h[si,j]
                    x=ri/(n*p1);z=(ri+(n-1)*rj)/n;average=(x+z)/2
                    values[t]=np.stack((base,base+n*average,base+.5*n*average,base+a*n*average))
                    selections[t]=np.stack((i,j),axis=1)
                    moments[t]=np.stack((x*z,average**2),axis=1)
                    updates.append((b[i],1/(n*p1),yi-s[i],abs(ri),x*z,average**2))
                for k,w,err,mag,signal,noise in updates:
                    ix=(np.arange(SEEDS),k)
                    mass[ix]+=w;signed[ix]+=w*err;absolute[ix]+=w*mag
                    energy+=signal;total+=noise
        dest=OUT/(pair+'.npz')
        np.savez_compressed(dest,ids=np.array([r['list_id'] for r in data]),estimates=values,
                            weights=weights,selections=selections,moments=moments)
        checks[pair]=file_sha(dest)
    assert not guard
    atomic_json(OUT/'before_eval.json',dict(units=checks,runtime=read(INVENTORY)['runtime'],new_calls=0,GT_open_attempts=len(guard)))


def evaluate():
    seal=read(OUT/'before_eval.json');prior=read(SINGLE/'before_eval.json')
    for p in PAIRS:
        for d,z in [(SINGLE,prior),(OUT,seal)]:assert file_sha(d/(p+'.npz'))==z['units'][p]
    labels={r['list_id']:r for r in json_rows(checked(read(checked(read(INVENTORY)['post_search_GT_labels_seal']))['labels']))}
    records={r['list_id']:r for r in inputs()};rows=[];summary=[];results={}
    keys=[*MODES,'SINGLE_HALF','SINGLE_LEARNED']
    for pair,(model,target) in PAIRS.items():
        with np.load(OUT/(pair+'.npz')) as f:
            ids=f['ids'];est=f['estimates'];pick=f['selections'];weights=f['weights']
        with np.load(SINGLE/(pair+'.npz')) as f:
            np.testing.assert_array_equal(ids,f['ids']);other=f['estimates'][:,[PREVIOUS.index(k) for k in ('HALF','LEARNED')]]
        est=np.concatenate((est,other),axis=1)
        paid=(pick[:,:,0]>=0)
        assert np.all(paid==paid[:,:1]) and np.all((pick[:,:,0]!=pick[:,:,1])==paid)
        calls=2*int(paid[:,0].sum());assert calls<=len(ids)
        sums=np.zeros((2,len(keys),SEEDS,7));size=np.zeros(2)
        for t,lid in enumerate(ids):
            r=records[lid];lab=labels[lid];g=lab['g']
            order=np.lexsort((r['track_ids'],-np.array(r['margins'][model])))
            val=score(est[t],sum(r['probabilities']['TEACHER_CROP']),g,np.array(lab['labels'])[order],None)
            sums[0]+=val;size[0]+=1
            if g:sums[1]+=val;size[1]+=1
        scores=sums/size[:,None,None,None];scores[:,:,:,[2,5]]=np.sqrt(scores[:,:,:,[2,5]])
        scores=scores.mean(2)
        metrics={m:dict(all=scores[0,k].tolist(),gpos=scores[1,k].tolist()) for k,m in enumerate(keys)}
        a=float(weights[paid].mean())
        results[pair]=dict(metrics=metrics,lists=len(ids),logical_calls=calls,mean_alpha_paid=a)
        for k,m in enumerate(keys):
            rows.append([pair,m,*scores[0,k,[2,5,6]].tolist(),scores[1,k,6]])
        k=keys.index('LEARNED')
        summary.append([pair,calls,len(ids),a,*[scores[0,k,5]-scores[0,keys.index(m),5] for m in ('HALF','SINGLE_HALF','SINGLE_LEARNED')]])
    name='face_count_double_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,metric_order=['teacher_bias','teacher_MAE','teacher_RMSE','GT_bias','GT_MAE','GT_RMSE','GT_F1'],
                                        archive=str(OUT),seal=file_sha(OUT/'before_eval.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同帧跨身份估计的递归收缩',table(['方向','双注视支出','单注视支出','付费帧平均 a','GT RMSE 较双注视固定半修正','较单注视固定半修正','较单注视历史收缩'],summary),
         table(['方向','读出','教师数量 RMSE','GT 数量 RMSE','GT F1','有 GT F1'],rows),
         '估计全过程仅消费已选中的一对不同身份。相同视频同一句的奇数次观测将名额留到下一次。统计包含所有未付款帧。不同视频无状态继承。差值为配对 16 条流逐种子 RMSE 的均值；负数表示人数误差降低。表中单、双注视的正例排序始终相同。',
         '[预注册和二阶矩推导](face_count_double_protocol_20261201.md) · [全部分组指标](face_count_double_20261201.json)'])+'\n')
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['generate','evaluate'])
    if parser.parse_args().step=='generate':generate()
    else:evaluate()
