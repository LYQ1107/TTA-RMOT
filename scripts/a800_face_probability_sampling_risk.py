"""Exact conditional risk after all outputs are sealed; no model or design choices."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.a800_face_probability_sampling import (INVENTORY, OUT, PAIRS, PUBLIC, SEEDS, POLICIES,
    inputs, read, file_sha, checked, json_rows, atomic_json, table)


def report():
    records={r['list_id']:r for r in inputs()}
    lab=read(checked(read(INVENTORY)['post_search_GT_labels_seal']))
    labels={r['list_id']:r for r in json_rows(checked(lab['labels']))}
    seal=read(OUT/'before_eval.json')
    assert all(file_sha(OUT/(p+'.npz'))==h for p,h in seal['units'].items())
    rows=[];data={}
    for pair,(model,target) in PAIRS.items():
        with np.load(OUT/(pair+'.npz')) as state:
            ids=state['ids'];chosen=state['col'];prop=state['prob'];stored=state['estimate']
        values=defaultdict(list)
        for video,vgroup in groupby(enumerate(ids),lambda z:records[z[1]]['video']):
            mass=np.ones((SEEDS,4));signed=np.zeros_like(mass);absolute=mass*.5
            for frame,fgroup in groupby(vgroup,lambda z:records[z[1]]['frame']):
                updates=[]
                for i,idx in fgroup:
                    r=records[idx];g=labels[idx]['g']
                    s=expit(r['margins'][model]);b=np.minimum((s*4).astype(int),3)
                    y=np.array(r['probabilities']['TEACHER_CROP']);n=len(y)
                    for a,policy in enumerate(POLICIES):
                        h=np.broadcast_to(s,(SEEDS,n)).copy()
                        weight=np.ones_like(h)
                        if policy=='RECURSIVE':
                            h=np.clip(h+(signed/mass)[:,b],0,1);weight=(absolute/mass)[:,b]
                        elif policy=='FIXED':
                            weight=np.broadcast_to(np.sqrt(s*(1-s)),h.shape)
                        p=.5/n+.5*np.divide(weight,weight.sum(1,keepdims=True),out=np.full_like(h,1/n),where=weight.sum(1,keepdims=True)>0)
                        k=chosen[i,a];ix=(np.arange(SEEDS),k);delta=y-h
                        np.testing.assert_allclose(p[ix],prop[i,a])
                        estimate=h.sum(1)[:,None]+delta/p
                        np.testing.assert_allclose(estimate[ix],stored[i,a,:,2])
                        np.testing.assert_allclose((p*estimate).sum(1),y.sum(),atol=1e-11)
                        v=(p*(estimate-y.sum())**2).sum(1)
                        base=(h.sum(1)-g)**2
                        floor=(y.sum()-g)**2
                        values[policy].append([float(base.mean()),float(floor),float(v.mean()),float((base>floor).mean())])
                        if policy=='RECURSIVE':
                            w=1/(n*p[ix]);updates.append((b[k],w,y[k]-s[k],abs(delta[ix])))
                for k,w,e,mag in updates:
                    ix=(np.arange(SEEDS),k)
                    mass[ix]+=w;signed[ix]+=w*e;absolute[ix]+=w*mag
        data[pair]={}
        for policy in POLICIES:
            base,floor,variance,fraction=np.mean(values[policy],axis=0)
            gap=base-floor
            required=int(np.floor(variance/gap)+1) if gap>0 else None
            data[pair][policy]=dict(plugin_mse=base,dense_teacher_mse=floor,sampling_variance=variance,
                                 dense_improves_fraction=fraction,independent_draws=required)
            rows.append([pair,policy,base,floor,variance,np.sqrt(floor+variance),
                         required if required is not None else '全量教师仍无均方优势',100*fraction])
    name='face_count_sampling_risk_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=data,seal=file_sha(OUT/'before_eval.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 把人数误差分成教师自身误差与抽样方差',
       '封存后的事后诊断。条件在每条真实随机流已经累积的历史上，对当前帧下一次可能选中的每一个人精确枚举。每个实际选中位置的预报与封存值一致，枚举的差分估计期望在每个名单上复现全量教师软人数。',
       table(['方向','抽样','周边 GT MSE','全量教师 GT MSE','一次注视方差','一次注视 GT RMSE','超过周边所需独立抽数','教师较周边好占比 %'],rows),
       '等式为 E[(估计−GT)²]=(教师总数−GT)²+抽样方差。列中的抽数令平均方差除以 m，是在同一帧、同一固定历史下独立有放回抽取时的严格均方比较。它描述该测量设计的精度与代价，不是流式部署的新增预算，也不代表不放回设计的最优下限。全部数字均针对旧单框 CROP 探针和源排序，GT 仅参与这项事后计算。',
       '[随机流的实测误差与有目标分组](face_count_sampling_20261201.md)'])+'\n')
    print(rows[2::3],flush=True)


if __name__=='__main__':report()
