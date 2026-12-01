"""Estimate transferable paid evidence from only previously observed random foveations."""
import argparse
from itertools import groupby
import numpy as np
from scripts.a800_face_probability_sampling import (OUT as ACTIONS, PUBLIC, PAIRS, SEEDS, INVENTORY,
    inputs, read, file_sha, checked, json_rows, atomic_json, table, score, generation_guard)

OUT=ACTIONS.parent/'face_count_shrink_20261201'
MODES=('PERIPHERAL','DIFFERENCE','HALF','LEARNED','DELAYED','LOCAL')


def generate():
    guard=generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    seal=read(ACTIONS/'before_eval.json');checks={};records={r['list_id']:r for r in inputs()}
    for pair,h in seal['units'].items():
        path=ACTIONS/(pair+'.npz')
        assert file_sha(path)==h
        with np.load(path) as f:
            ids=f['ids']; e=f['estimate'][:,2]; bought=f['col'][:,2]
        values=np.empty((len(ids),len(MODES),SEEDS));counts=np.zeros((2,2))
        weights=np.empty((len(ids),SEEDS))
        for _,vgroup in groupby(enumerate(ids),lambda z:records[z[1]]['video']):
            num=np.zeros(SEEDS);den=np.ones(SEEDS);past={}
            for frame,fgroup in groupby(vgroup,lambda z:records[z[1]]['frame']):
                a=np.clip(num/den,0,1)
                updates=[]
                for j,lid in fgroup:
                    r=records[lid];q=r['query'];n=r['N'];tr=np.asarray(r['track_ids'])[bought[j]]
                    _,base,diff,local=e[j].T
                    x=(diff-base)/n
                    old=np.zeros(SEEDS)
                    if q in past:
                        old,oldtr,last=past[q]
                        assert last<frame
                        change=x**2-(x-a*old)**2
                        for k,group in enumerate((tr==oldtr,tr!=oldtr)):
                            counts[k]+=np.array([np.sum(group),change[group].sum()])
                        num+=old*x;den+=old**2
                    updates.append((q,(x.copy(),tr,frame)))
                    values[j]=np.stack((base,diff,base+(diff-base)*.5,base+(diff-base)*a,base+n*a*old,local))
                    weights[j]=a
                past.update(updates)
        dest=OUT/(pair+'.npz')
        np.savez_compressed(dest,ids=ids,estimates=values,weights=weights,feedback=counts)
        checks[pair]=file_sha(dest)
    assert not guard
    atomic_json(OUT/'before_eval.json',dict(units=checks,parent=file_sha(ACTIONS/'before_eval.json'),new_calls=0,
                                            GT_open_attempts=len(guard)))


def evaluate():
    seal=read(OUT/'before_eval.json')
    assert all(file_sha(OUT/(p+'.npz'))==h for p,h in seal['units'].items())
    labels={r['list_id']:r for r in json_rows(checked(read(checked(read(INVENTORY)['post_search_GT_labels_seal']))['labels']))}
    records={r['list_id']:r for r in inputs()}
    rows=[];feedback=[];data={}
    for p,(model,target) in PAIRS.items():
        with np.load(OUT/(p+'.npz')) as f:
            ids=f['ids'];est=f['estimates'];cnt=f['feedback'];weights=f['weights']
        totals=np.zeros((2,len(MODES),SEEDS,7));ns=np.zeros(2)
        for j,lid in enumerate(ids):
            r=records[lid];lab=labels[lid]
            order=np.lexsort((r['track_ids'],-np.array(r['margins'][model])))
            vals=score(est[j],sum(r['probabilities']['TEACHER_CROP']),lab['g'],np.array(lab['labels'])[order],None)
            totals[0]+=vals;ns[0]+=1
            if lab['g']:
                totals[1]+=vals;ns[1]+=1
        by=totals/ns[:,None,None,None];by[:,:,:,[2,5]]=np.sqrt(by[:,:,:,[2,5]])
        result=by.mean(2)
        data[p]=dict(metrics={k:{m:v.tolist() for m,v in zip(MODES,x)} for k,x in zip(('ALL','PRESENT'),result)},feedback=cnt.tolist(),mean_alpha=float(weights.mean()))
        for i,m in enumerate(MODES):
            rows.append([p,m,*result[0,i,[2,5,6]].tolist(),result[1,i,6]])
        feedback.append([p,float(weights.mean()),*[v for n,s in cnt for v in (int(n),s/n if n else '无')]])
    name='face_count_shrink_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=data,metric_order=['teacher_bias','teacher_MAE','teacher_RMSE','GT_bias','GT_MAE','GT_RMSE','GT_F1'],
                                      archive=str(OUT),seal=file_sha(OUT/'before_eval.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 已购证据在下一帧能保留多少',
        '完全相同的随机注视、软答与候选排序。每次预报和递归权重在当帧教师答复到来前固定。下表记录教师总数与真实人数的误差，以及按同一学生排序输出的集合质量。',
        table(['方向','读出','教师数量 RMSE','GT 数量 RMSE','GT F1','GT 有目标 F1'],rows),
        table(['方向','均值 a','同 ID 次数','同 ID 残差预报 MSE 降低','不同 ID 次数','不同 ID 残差预报 MSE 降低'],feedback),
        '最后一表比较 a·x_old 与零预报对本次实际付费残差的预报，正值表示平方误差下降。次数跨 16 次随机模拟汇总。各次抽样共享实际冻结教师的原始回答库，统计时以视频作为独立单位。此项只验证递归信号能否在不同身份间实测和能否改善数量，未进行直播视频 HOTA 评测。',
        '[预注册](face_count_shrink_protocol_20261201.md) · [逐臂分组结果](face_count_shrink_20261201.json)'])+'\n')
    print(feedback,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['generate','evaluate'])
    if parser.parse_args().step=='generate':generate()
    else:evaluate()
