"""Use sealed global Yes/No scores to test existence and count separately from identities."""
import argparse
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
from scripts.diag_pf_query_information import auroc, average_precision

from scripts.a800_face_token_attention import OUT as ATT, PUBLIC, generation_guard, subset_metadata, read, file_sha, atomic_json
from scripts.a800_face_token_attention_report import PAIRS, MODELS, runtime, matched_pairs, overlaps, load_eval_gt, gt_root, table, ci
from scripts.a800_face_pair_visual_full import OUT as PRIMARY, mask_from_seal

OUT=ATT.parent/'face_scene_count_20261201'
METHODS=('DEPLOYED','FUSED_OLD_K','FUSED_GATE_K','FUSED_OR_K','FUSED_NATIVE_K','SOURCE_NATIVE')


def or_count(margins, logodds):
    # Summed softplus is -log(P(no candidate matches)); the target is strictly positive.
    target=np.logaddexp(0.,logodds)
    m=np.asarray(margins,float)
    lo=-abs(logodds)-np.max(m)-np.log(len(m))-40.
    hi=abs(logodds)-np.min(m)+40.
    for _ in range(55):
        mid=(lo+hi)*.5
        if np.logaddexp(0.,m+mid).sum()>target:hi=mid
        else:lo=mid
    x=(lo+hi)*.5
    assert np.isclose(np.logaddexp(0.,m+x).sum(),target,rtol=1e-8,atol=1e-12)
    return int(np.floor(expit(m+x).sum()+.5))


def generate():
    guard=generation_guard()
    bank={r['list_id']:r for r in runtime()}
    master=read(ATT/'before_GT.json')
    assert all(file_sha(Path(f))==h for f,h in master['files'].items())
    records=[]
    for (target,v),group in groupby(enumerate(read(ATT/'inputs.json')),lambda z:(z[1]['target'],z[1]['video'])):
        group=list(group);md=subset_metadata(target,v)
        obs=np.asarray(md['videos'][v]['observations'])
        qi={q['expression_id']:i for i,q in enumerate(md['episodes'])}
        for p,(_,t) in PAIRS.items():
            if t!=target:continue
            deployed=mask_from_seal(PRIMARY/p/v/'VISUAL',md)
            for i,f in group:
                indices=np.flatnonzero(obs[:,0]==f['t']);ix={int(obs[j,1]):j for j in indices}
                cols=[ix[track] for track in f['track_ids']]
                answers=read(ATT/'frames'/f'{i}.json')['rows']
                neutral=np.log(np.maximum(answers[0]['scores']['selected'],1e-12))
                for q,a in zip(f['queries'],answers[1:],strict=True):
                    b=bank[q['id']];m=np.asarray(b['margins'][MODELS[p]],float)
                    assert b['track_ids']==f['track_ids'] and q['text']==a['text']
                    base=np.flatnonzero(deployed[qi[q['query']],cols])
                    k=len(base);signal=np.log(np.maximum(a['scores']['selected'],1e-12))-neutral
                    order=np.lexsort((b['track_ids'],-(rankdata(signal)+rankdata(m))))
                    logodds=a['yes']-a['no']
                    sizes=(k,max(1,k) if logodds>=0 else 0,or_count(m,logodds),int((m>0).sum()))
                    masks=[base.tolist(),*[order[:n].tolist() for n in sizes],np.flatnonzero(m>0).tolist()]
                    records.append(dict(id=q['id'],p=p,masks=masks,scene=logodds,maximum=float(m.max()),or_mass=float(np.logaddexp(0.,m).sum())))
    assert not guard and len(records)==7412
    OUT.mkdir(exist_ok=True,parents=True);path=OUT/'counts.json'
    atomic_json(path,records);atomic_json(OUT/'before_GT.json',dict(counts=file_sha(path),scene_seal=file_sha(ATT/'before_GT.json'),GT_open_attempts=len(guard)))


def report():
    seal=read(OUT/'before_GT.json');f=OUT/'counts.json'
    assert file_sha(f)==seal['counts'] and not seal['GT_open_attempts']
    bank={r['list_id']:r for r in runtime()}
    obs=defaultdict(list);gts={}
    for z in read(f):
        r=bank[z['id']];t,v,q=r['target'],r['video'],r['query'];key=t,v,q
        if key not in gts:gts[key]=load_eval_gt(gt_root(t),v,q)
        gt=[b for _,b in gts[key].get(r['frame'],[])]
        boxes=np.asarray(r['boxes'],float).copy();boxes[:,2:]+=boxes[:,:2]
        positive=set(matched_pairs(overlaps(boxes,gt),list(range(len(boxes)))))
        val=[]
        for mask in z['masks']:
            n=len(mask);correct=len(positive.intersection(mask))
            val.append([abs(n-len(gt)),n if not gt else 0,int(bool(gt) and not n),correct,2*correct/(len(gt)+n) if n+len(gt) else 1])
        # Use the pre-sigmoid score for ranking, including when raw probabilities saturate.
        obs[z['p']].append((v.split('_c')[0] if t=='SportsMOT' else v,v,bool(gt),bool(positive),np.array(val),
            [z['scene'],z['maximum'],z['or_mass']]))
    tables=[];scores=[];segments=[];results={}
    for p,rows in sorted(obs.items()):
        names,idx=np.unique([d[0] for d in rows],return_inverse=True);n=len(names)
        boot=np.random.RandomState(0).randint(n,size=(2000,n))
        raw=np.asarray([d[4] for d in rows]);forecast=np.asarray([d[5] for d in rows])
        probabilities=np.column_stack((expit(forecast[:,0]),expit(forecast[:,1]),-np.expm1(-forecast[:,2])))
        detail={};presence={}
        for field,i in [('official',2),('retrievable',3)]:
            y=np.asarray([d[i] for d in rows],int)
            for j,name in enumerate(('scene','source_max','source_or')):
                vals=[auroc(forecast[:,j],y),average_precision(forecast[:,j],y),float(np.mean((probabilities[:,j]-y)**2))]
                scores.append([p,field,name,len(y),int(y.sum()),*vals]);presence[field+'/'+name]=vals
        for j,name in enumerate(METHODS):
            a=raw[:,j,:];metric=[*np.r_[a[:,0].mean(),a[:,1:4].sum(0),a[:,4].mean()].tolist()]
            detail[name]=metric;tables.append([p,name,*metric])
        deltas={}
        for j in (2,3):
            diff=raw[:,j][:,[0,4]]-raw[:,1][:,[0,4]]
            inter=None
            if p not in ('C2','C5'):
                sums=np.zeros((n,2));np.add.at(sums,idx,diff);count=np.bincount(idx)
                inter=np.percentile(sums[boot].sum(1)/count[boot].sum(1)[:,None],[2.5,97.5],axis=0).T.tolist()
            mean=diff.mean(0).tolist()
            deltas[METHODS[j]]=dict(mean=mean,ci=inter)
            segments.append([p,METHODS[j],mean[0],ci(inter[0] if inter else None),mean[1],ci(inter[1] if inter else None)])
        results[p]=dict(arms=detail,presence=presence,changes=deltas)
    atomic_json(PUBLIC/'face_scene_count_20261201.json',dict(results=results,seal=seal,root=str(OUT),methods=METHODS))
    (PUBLIC/'face_scene_count_report_20261201.md').write_text('\n\n'.join([
        '# 全景存在证据能否决定跟踪人数',
        '3,706 个真实列表各保留全部候选，两个跨域源方向分别计分。原始 Yes/No 与完整名单均已封存。数量与存在性分开计分；ROC 的 noisy-OR 用负对数空集概率避免数值饱和。',
        table(['方向','正例口径','存在分数','列表','其中非空','AUROC','AUPRC','Brier'],scores),
        table(['方向','人数与排序','数量 MAE','GT 空帧输出行','有 GT 却无输出帧','正确候选观测','列表平均 F1'],tables),
        table(['方向','相对相同排序原人数','Δ MAE','95% CI','Δ F1','95% CI'],segments),
        'GATE 在场景回答 No 时判空，Yes 时至少选 1 人并保留已有的较大人数。OR 用独立候选的共同截距匹配场景 P(空)。部署流已使用其预算；另加全景回答是诊断性读出，未计作同费正式 HOTA。[注册口径](face_scene_count_protocol_20261201.md) · [机器表](face_scene_count_20261201.json)'])+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('phase',choices=['generate','report']);globals()[a.parse_args().phase]()

