"""Separate teacher proxy error at fixed actions from the sampled population difference."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from scripts.a800_face_visual_conjunction import OUT as PARENT, PAIRS, cohort, stack, predict, generation_guard, atomic_json, file_sha, read
from scripts.a800_face_example_coverage import DONOR, donor, subset_metadata
from scripts.a800_face_measurement_tables import PUBLIC, table, ci

OUT=PARENT.parent/'face_proxy_risk_20261201'


def replay(case):
    guard=generation_guard();d,v=case['pair'],case['evaluated_video']
    path=OUT/d/v;path.mkdir(parents=True,exist_ok=True)
    data=stack(case);paid=data[7];shape=data[4].shape
    parent=np.empty(shape);change=np.empty(shape);purchased=[]
    def record(frame,ids,ix,last,source,base,delta,w):
        signs=source.copy();positions=[];past=[]
        for j,tr in enumerate(ids):
            old=last.get(int(tr))
            if old and old[0]==frame-1:positions.append(j);past.append(old[1])
        if positions:
            val=abs(signs[:,positions])
            signs[:,positions]=np.where(base[:,past],val,-val)
        b=expit(signs);r=b+w*(expit(signs+delta)-b)
        parent[:,ix]=b;change[:,ix]=r-b
        lookup=dict(zip(ids,ix,strict=True))
        for q,tr,y in paid.get(frame,[]):purchased.append((q,lookup[tr],y))
    _,events=predict(data,observer=record);src=PARENT/d/v/'sealed.json'
    assert read(PARENT/'full_seal.json')['units'][str(src.parent)]==file_sha(src)
    assert events==read(src)['events']
    audit=np.asarray(purchased).reshape(-1,3);q,p=audit[:,:2].astype(int).T;y=audit[:,2]
    a=parent[q,p];delta=change[q,p]
    np.testing.assert_allclose(((a-y)**2).sum(),sum(x['base_loss'] for x in events),atol=1e-10)
    np.testing.assert_allclose(((a+delta-y)**2).sum(),sum(x['recursive_loss'] for x in events),atol=1e-10)
    f=path/'forecasts.npz';np.savez_compressed(f,base=parent,change=change,paid=audit)
    assert not guard
    atomic_json(path/'seal.json',dict(sha=file_sha(f),parent=file_sha(src),gt=len(guard)))
    return str(path),file_sha(path/'seal.json')


def generate():
    with ProcessPoolExecutor(10) as pool:records=dict(pool.map(replay,cohort('full')))
    assert len(records)==148
    atomic_json(OUT/'before_GT.json',dict(units=records,original=file_sha(PARENT/'full_seal.json')))


def truth(md,target,v):
    gold=DONOR/'oracle'/target/v
    f=gold/'predictions_seal.json'
    assert file_sha(f)==donor()[str(gold)]['pred']
    addr={line:i for i,line in enumerate(md['videos'][v]['lines'])}
    y=np.zeros((len(md['episodes']),len(addr)),bool)
    for j,(x,e) in enumerate(zip(read(f)['episodes'],md['episodes'],strict=True)):
        assert x['expression']==e['expression_id']
        path=Path(x['prediction_path']);assert file_sha(path)==x['prediction_sha256']
        y[j,[addr[row] for row in path.read_text().splitlines()]]=True
    return y


def unit(case):
    d,t,v=case['pair'],case['target'],case['evaluated_video']
    p=OUT/d/v;src=p/'forecasts.npz';seal=p/'seal.json'
    assert read(OUT/'before_GT.json')['units'][str(p)]==file_sha(seal)
    assert read(seal)['gt']==0 and file_sha(src)==read(seal)['sha']
    y=truth(subset_metadata(t,v),t,v)
    with np.load(src) as f:b=f['base'];delta=f['change'];paid=f['paid']
    g=delta*(2*y.astype(float)-2*b-delta)
    q,i=paid[:,:2].astype(int).T;teacher=paid[:,2]
    pg=g[q,i];ty=y[q,i];td=delta[q,i];tb=b[q,i]
    gt=td*(2*teacher-2*tb-td);bias=2*td*(teacher-ty)
    np.testing.assert_allclose(gt-pg,bias,atol=1e-14)
    return d,v,np.array([y.size,g.sum(),len(teacher),gt.sum(),pg.sum(),bias.sum(),y.sum(),g[y].sum(),
                         ty.sum(),gt[ty].sum(),pg[ty].sum(),(teacher-ty).sum()],float)


def ratios(s):
    total,gg,n,gt,gp,proxy,positive,pos_gain,pp,tt,pt,err=s.T
    div=lambda a,b:np.divide(a,b,out=np.full(np.shape(a),np.nan,float),where=b!=0)
    a,g,sel=gt/n,gg/total,gp/n
    return np.array([a,sel,g,proxy/n,sel-g,a-g,div(pos_gain,positive),div(gg-pos_gain,total-positive),
                     div(tt,pp),div(pt,pp),div(gt-tt,n-pp),div(gp-pt,n-pp),err/n]).T


def report():
    with ProcessPoolExecutor(12) as pool:units=list(pool.map(unit,cohort('full')))
    names=['paid_teacher','paid_gt','all_gt','teacher_discrepancy','population_difference','total_difference',
           'all_positive_gt','all_negative_gt','paid_positive_teacher','paid_positive_gt','paid_negative_teacher','paid_negative_gt','mean_teacher_minus_gt_paid']
    rows=[];strata=[];results={}
    for d in PAIRS:
        groups=defaultdict(lambda:np.zeros(12))
        for direction,v,s in units:
            if direction==d:groups[v.rsplit('_c',1)[0]]+=s
        groups=np.stack(list(groups.values()));total=groups.sum(0)
        vals=ratios(total);assert abs(vals[3]+vals[4]-vals[5])<1e-12
        intervals={}
        if d not in ('C2','C5'):
            pick=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            res=ratios(groups[pick].sum(1))
            intervals={k:np.nanquantile(res[:,j],[.025,.975]).tolist() for j,k in enumerate(names)}
        results[d]=dict(rows=int(total[0]),paid=int(total[2]),values=dict(zip(names,vals.tolist())),intervals=intervals)
        rows.append([d,int(total[0]),int(total[2]),*vals[:6],ci(intervals.get('all_gt'))])
        strata.append([d,*vals[6:]])
    name='face_proxy_risk_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 下一笔教师核查与全部真实候选的误差差在何处',
        '比较原父模型和视觉属性递归模型的问前平方损失。正值为递归降低 Brier，保留全部 148 个方向–视频。GT 仅在问前概率与付费地址全部封存后通过独立评测载入。逐帧对所有人都使用同一问前上下文；实现复现了原实付点的两套全量损失。',
        table(['方向','全部行','实问','实问教师增益','实问 GT 增益','全体 GT 增益','教师差','人群差','总差','全体 GT 95% CI'],rows),
        table(['方向','全体 GT 阳性','全体 GT 阴性','实问阳性教师','实问阳性 GT','实问阴性教师','实问阴性 GT','教师减 GT 均值'],strata),
        '教师差在同一批人上比较两种标签，人群差在同一 GT 口径下比较实问与全部人。两项恰好加到总差。二者源于既定选题和观测人群，不能解释为随机改变选题的因果效应。表中按方向汇总全部行，Sports 按原视频、Dance 按视频重抽 2,000 次，KITTI 四视频只给点估计。新增教师调用为 0，部署教师流仍为 14,038 次。所有验证数据已用于开发。[完整精度与区间](face_proxy_risk_20261201.json) · [预注册](face_response_key_protocol_20261201.md)'])+'\n')


if __name__=='__main__':globals()[sys.argv[1]]()
