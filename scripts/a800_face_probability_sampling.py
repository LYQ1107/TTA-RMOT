"""Replay one paid foveation per probe list with known inclusion probabilities."""
import argparse
import os
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.a800_face_count_witness import FULL, PAIRS, PUBLIC, atomic_json, file_sha, read
from flex_uda.a100.mechanism import generation_guard as runtime_guard
from scripts.search_feasibility_common import checked, json_rows, sub_seed
from scripts.a800_face_measurement_tables import table

OUT = FULL.parent/'face_count_sampling_20261201'
INVENTORY = Path('results/search_feasibility/input_output_paths.json')
POLICIES = ('UNIFORM','FIXED','RECURSIVE')
READS = ('DIRECT','PERIPHERAL','DIFFERENCE','LOCAL')
SEEDS = 16


def generation_guard():
    attempts = runtime_guard()
    def forbid_probe_truth(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0]))
            if path.name in ('labels.jsonl.gz','labels_seal.json') or 'offline' in path.parts:
                attempts.append(str(path))
                raise PermissionError('Probe evaluation data is inaccessible during acquisition')
    sys.addaudithook(forbid_probe_truth)
    return attempts


def inputs():
    return list(json_rows(checked(read(INVENTORY)['runtime'])))


def trial(source, bins, mass, signed, absolute, quantiles, policy, buy):
    n = len(source)
    h = np.broadcast_to(source, (SEEDS,n)).copy()
    if policy == 'RECURSIVE':
        h = np.clip(h + (signed/mass)[:,bins],0,1)
        weight = (absolute/mass)[:,bins]
    elif policy == 'FIXED':
        weight = np.broadcast_to(np.sqrt(source*(1-source)), h.shape)
    else:
        weight = np.ones_like(h)
    normalized = np.divide(weight,weight.sum(1,keepdims=True),out=np.full_like(h,1/n),
                           where=weight.sum(1,keepdims=True)>0)
    prob = .5/n + .5*normalized
    col = np.minimum((prob.cumsum(1) <= quantiles[:,None]).sum(1),n-1)
    seeds = np.arange(SEEDS)
    p = prob[seeds,col]
    paid = buy(col)
    residual = paid - h[seeds,col]
    base = h.sum(1)
    estimates = np.stack((n*paid,base,base+residual/p,base+residual),axis=-1)
    return estimates, col, p, (col, 1/(n*p), paid-source[col], abs(residual))


def contract():
    source=np.array([.1,.2,.9]);answers=np.array([1.,.3,.1])
    for probabilities in [np.array([1.,1.,1.])/3,np.array([.2,.65,.15])]:
        possible=source.sum()+(answers-source)/probabilities
        np.testing.assert_allclose(probabilities@possible,answers.sum())
    h=np.ones((SEEDS,4))
    opts=[]
    def buy(col):
        opts.append(col.copy())
        return answers[col]
    estimates,col,p,_=trial(source,(source*4).astype(int),h,h*0,h/2,np.arange(SEEDS)/SEEDS,'UNIFORM',buy)
    assert len(opts)==1
    np.testing.assert_allclose(p,1/3)
    np.testing.assert_allclose(estimates[:,2],source.sum()+3*(answers[col]-source[col]))


def generate():
    contract()
    guard = generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    rows = inputs()
    seals = {}
    for pair,(model,target) in PAIRS.items():
        data = sorted((r for r in rows if r['target']==target), key=lambda r:(r['video'],r['frame'],r['query']))
        estimates=np.zeros((len(data),len(POLICIES),SEEDS,len(READS)))
        picks=np.zeros(estimates.shape[:-1],dtype='int16')
        probs=np.zeros_like(picks,dtype=float)
        for video,video_lists in groupby(enumerate(data),lambda x:x[1]['video']):
            mass=np.ones((SEEDS,4));signed=mass*0;absolute=mass*.5
            for frame,lists in groupby(video_lists,lambda x:x[1]['frame']):
                updates=[]
                for j,r in lists:
                    s=expit(r['margins'][model]);bins=np.minimum((s*4).astype(int),3)
                    assert len(s)==r['N'] and len(s)>=2
                    # Common random numbers across policies and source models, independent of all answers.
                    u=np.random.RandomState(sub_seed(r['list_id'])).uniform(size=SEEDS)
                    def buy(col):
                        return np.array([r['probabilities']['TEACHER_CROP'][int(i)] for i in col])
                    for a,name in enumerate(POLICIES):
                        e,col,p,update=trial(s,bins,mass,signed,absolute,u,name,buy)
                        estimates[j,a]=e;picks[j,a]=col;probs[j,a]=p
                        if name=='RECURSIVE':
                            k,weight,err,mag=update
                            updates.append((bins[k],weight,err,mag))
                for b,weight,err,mag in updates:
                    index=(np.arange(SEEDS),b)
                    mass[index]+=weight;signed[index]+=weight*err;absolute[index]+=weight*mag
        path=OUT/(pair+'.npz')
        np.savez_compressed(path,ids=np.array([r['list_id'] for r in data]),estimate=estimates,col=picks,prob=probs)
        seals[pair]=file_sha(path)
    assert not guard
    atomic_json(OUT/'before_eval.json',dict(units=seals, runtime=read(INVENTORY)['runtime'],GT_open_attempts=len(guard),
                 qwen_new_calls=0,seeds=SEEDS))


def score(e,teacher,g,ordered_truth,floor_count):
    n=len(ordered_truth)
    prefix=np.r_[0,np.cumsum(ordered_truth)]
    k=np.clip(np.floor(e+.5),0,n).astype(int) if floor_count is None else floor_count
    positive=prefix[k]
    den=k+prefix[-1]
    f1=np.divide(2.*positive,den,out=np.full(np.shape(e),float(g==0)),where=den>0)
    return np.stack([e-teacher,abs(e-teacher),(e-teacher)**2,e-g,abs(e-g),(e-g)**2,f1],axis=-1)


def evaluate():
    seal=read(OUT/'before_eval.json')
    assert len(seal['units'])==6 and not seal['GT_open_attempts']
    for p,h in seal['units'].items():assert file_sha(OUT/(p+'.npz'))==h
    origin=read(INVENTORY)
    lab_seal=read(checked(origin['post_search_GT_labels_seal']))
    labels={r['list_id']:r for r in json_rows(checked(lab_seal['labels']))}
    rows={r['list_id']:r for r in inputs()}
    results={};main=[];n_calls={}
    for pair,(model,target) in PAIRS.items():
        with np.load(OUT/(pair+'.npz')) as f:
            ids=f['ids'];est=f['estimate']
        results[pair]={};n_calls[pair]=len(ids)
        methods=[a+'/'+m for a in POLICIES for m in READS]+['NATIVE','DENSE_CROP']
        total=np.zeros((2,len(methods),SEEDS,7));size=np.array([0,0])
        for j,lid in enumerate(ids):
            r=rows[lid];lab=labels[lid];g=lab['g'];n=r['N']
            truth=np.array(lab['labels'],dtype=int)[np.lexsort((r['track_ids'],-np.array(r['margins'][model])))]
            teacher=sum(r['probabilities']['TEACHER_CROP']);native=sum(x>0 for x in r['margins'][model])
            es=np.concatenate([est[j].transpose(0,2,1).reshape(-1,SEEDS),np.full((1,SEEDS),native),np.full((1,SEEDS),teacher)])
            val=score(es,teacher,g,truth,None)
            total[0]+=val;size[0]+=1
            if g:total[1]+=val;size[1]+=1
        for group,groupvals in zip(('all','gpos'),total/size[:,None,None,None],strict=True):
            groupvals=groupvals.copy()
            groupvals[:,:,[2,5]]=np.sqrt(groupvals[:,:,[2,5]])
            results[pair][group]=dict(zip(methods,[dict(zip(('teacher_bias','teacher_MAE','teacher_RMSE','GT_bias','GT_MAE','GT_RMSE','F1'),x.mean(0).tolist())) for x in groupvals]))
        main.extend([[pair,m,*[results[pair]['all'][m][k] for k in ('teacher_RMSE','GT_RMSE','F1')],results[pair]['gpos'][m]['F1']] for m in methods])
    name='face_count_sampling_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,lists=n_calls,seeds=SEEDS,path=str(OUT),
                runtime=seal['runtime'],score_seal=file_sha(OUT/'before_eval.json'),labels=lab_seal['labels']))
    compare=[]
    for p,d in results.items():
        base=d['all']['RECURSIVE/PERIPHERAL'];change=d['all']['RECURSIVE/DIFFERENCE']
        compare.append([p,n_calls[p],*[change[k]-base[k] for k in ('teacher_RMSE','GT_RMSE','F1')],d['all']['DENSE_CROP']['GT_RMSE']])
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 一次中央凹抽样能把人数估准多少',
        '每名单单次已购软答，16 条配对随机流。表中为同一次递归选题、以已知抽样概率做差分修正相对仅使用此前已校准的周边预报的差。RMSE 降低代表更好。',
        table(['方向','探针名单','教师总数 RMSE 差','GT 个数 RMSE 差','GT 候选 F1 差','全量教师软总数对 GT 的 RMSE'],compare),
        table(['方向','方法','教师总数 RMSE','GT 个数 RMSE','全体 F1','有 GT 的 F1'],main),
        '所有方法保持源学生原排序。RMSE 在每条种子流上先计算，再平均。稀疏询问只针对候选总数，全量教师这一行也保持学生排序。F1 相对于可匹配候选身份计算，GT 实际个数用于人数误差。所有教师回答均取自旧 CROP 探针。生成进程打开 GT 次数为零，GT 与全量教师目标量在封存后的评价进程中计算。完整 bias、MAE 和 RMSE 见机器文件。',
        '[预注册](face_count_sampling_protocol_20261201.md) · [各方向与有目标名单的全部指标](face_count_sampling_20261201.json)'])+'\n')
    print(compare,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['generate','evaluate'])
    if parser.parse_args().step=='generate':generate()
    else:evaluate()
