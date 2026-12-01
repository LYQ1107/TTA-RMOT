"""Evaluate immutable measurements and quantify reuse on the actual 25% purchase stream."""
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from scripts.analyze_pf_full_offline import auroc

from scripts.a800_face_visual_prefix import PREV,DOMAINS,agreement
from scripts.a800_face_point_glance import PAIRS,WORD,PUBLIC,inputs,read,file_sha,atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_spatial_factor import EDGE,cohort
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps

ROOT=PREV.parent/'face_shared_vision_pixels_20261201'
OLD=ROOT.parent/'face_visual_prefix_pixels_20261201'
NUM=ROOT.parent/'face_prefix_numerics_pixels_20261201'


def purchases():
    rows=defaultdict(Counter)
    for c in cohort('full'):
        p=c['pair'];v=c['evaluated_video']
        src=EDGE/'RSI'/p/v
        assert file_sha(src/'actions.json')==read(src/'sealed.json')['files']['actions.json']
        actions=read(src/'actions.json')
        frames={a['frame_id'] for a in actions}
        ids={(a['frame_id'],a['track_id']) for a in actions}
        rows[p].update(units=1,calls=len(actions),frames=len(frames),identities=len(ids))
    return [[p,r['units'],r['calls'],r['frames'],r['identities'],r['calls']-r['identities'],
             1-r['identities']/r['calls']] for p,r in sorted(rows.items())]


def scores(p,y,n,ids,parent_k):
    mask=p>.5
    k=int(mask.sum()); gt=int(y.sum())
    a=int((mask&y).sum()); f1=2*a/(k+gt) if k+gt else 1.
    selected=np.lexsort((ids,-p))[:parent_k]
    return Counter(lists=1, candidates=len(y), TP=a,FP=k-a,FN=gt-a,F1=f1,MAE=abs(k-n),
                   presence=int((k>0)==(n>0)),matched_at_parent_k=int(y[selected].sum()))


def evaluate():
    seal=read(ROOT/'forecast_seal.json')
    donor=read(WORD/'count_seal.json')
    for f,h in seal['worker_receipts'].items():
        path=Path(f);assert file_sha(path)==h and read(path)['gt']==0
    _,bank=inputs(); quality=defaultdict(Counter); aggregate=defaultdict(list); money=defaultdict(Counter)
    numerics=defaultdict(list); physical=defaultdict(Counter);byvideo=defaultdict(list)
    for name,sha in seal['sha'].items():
        path=Path(name);assert file_sha(path)==sha
        u=read(path);t=u['target'];v=u['video']
        agreement(u)
        for mode,arm in u['arms'].items():
            money[t,mode].update({k:x for k,x in arm['costs'].items() if k!='peak_bytes'})
            money[t,mode]['peak_bytes']=max(money[t,mode]['peak_bytes'],arm['costs']['peak_bytes'])
        parents={}
        for p,(_,target) in PAIRS.items():
            if t!=target:continue
            file=WORD/'count'/p/(v+'.json')
            assert file_sha(file)==donor['seals'][p+'/'+v]
            parents[p]={r['key']:r['indices'][0] for r in read(file) if r['view']=='CROP'}
        source=u['arms']['crop_direct']['answers']
        physical[t].update(videos=1,lists=len(source))
        for k in source:
            r=bank[k];ids=np.array(r['track_ids'])
            gt=load_eval_gt(gt_root(t),v,r['query']).get(r['frame'],[])
            box=np.array(r['boxes'],float);box[:,2:]+=box[:,:2]
            y=np.isin(np.arange(len(ids)),list(matched_pairs(overlaps(box,[b for _,b in gt]),list(range(len(ids))))))
            probs={mode:np.array([arm['answers'][k][str(i)]['p'] for i in ids]) for mode,arm in u['arms'].items()}
            for view in ('panel','crop'):
                a=probs[view+'_direct'];b=probs[view+'_shared']
                numerics[t,view].extend(zip(a,b));aggregate[t,view].extend(zip(b,y))
            for p,lookup in parents.items():
                parent=np.isin(np.arange(len(ids)),lookup[k]); n=len(gt)
                m={'parent':parent.astype(float),**{z:probs[z+'_shared'] for z in ('crop','panel')}}
                pair_counts=[]
                for method,prob in m.items():
                    stats=scores(prob,y,n,ids,int(parent.sum()))
                    quality[p,method].update(stats)
                    pair_counts.append(stats['matched_at_parent_k'])
                byvideo[p,(v.rsplit('_c',1)[0] if t=='SportsMOT' else v)].append(pair_counts[2]-pair_counts[1])
    costs=[]
    for (t,m),z in sorted(money.items()):
        costs.append([t,m,z['questions'],z['prefixes'],z['visual_tokens'],z['model_s'],z['wall'],
                      z['wall']-z['model_s'],z['peak_bytes']/2**30])
    results=[];passing=defaultdict(list)
    for (p,m),stats in sorted(quality.items()):
        cnt=stats['lists'];t=PAIRS[p][1]
        auc=None
        if m!='parent':
            score,y=np.array(aggregate[t,m]).T
            auc=float(auroc(score,y.astype(bool))) if y.min()!=y.max() else None
        results.append([p,m,cnt,stats['F1']/cnt,stats['TP'],stats['FP'],stats['FN'],
                        stats['presence']/cnt,stats['MAE']/cnt,stats['matched_at_parent_k'],auc])
        if m=='panel':
            hits=stats['matched_at_parent_k']-quality[p,'crop']['matched_at_parent_k']
            passing[t].append(hits>0 and money[t,'panel_shared']['wall']<=money[t,'crop_shared']['wall'])
    paired=[]
    for p in PAIRS:
        values=np.array([sum(x) for (pp,v),x in sorted(byvideo.items()) if pp==p])
        ci=None
        if PAIRS[p][1]!='KITTI-V2':
            rng=np.random.RandomState(0);sample=rng.randint(len(values),size=(2000,len(values)))
            ci=np.quantile(values[sample].sum(1),[.025,.975]).tolist()
        paired.append([p,len(values),int(values.sum()),ci])
    def errors(pairs):
        a,b=np.array(pairs).T;d=abs(a-b)
        return [len(d),float(d.mean()),float(np.quantile(d,.95)),float(d.max()),int(((a>.5)!=(b>.5)).sum())]
    nums=[[t,m,*errors(x)] for (t,m),x in sorted(numerics.items())]
    probe=read(NUM/'checks.json');assert probe['gt']==0
    comparisons=defaultdict(list)
    for row in probe['tests']:
        assert row['positions_exact']
        for mode,values in row['modes'].items():
            if mode!='direct':comparisons[mode].extend((a['p'],b['p']) for a,b in zip(row['modes']['direct'],values))
    controls=[[mode,*errors(pred)] for mode,pred in sorted(comparisons.items())]
    original=read(OLD/'pilot_check.json')
    name='face_visual_prefix_20261201'
    stream=purchases()
    scope={t:all(passing[t]) for t in DOMAINS}
    prev=read(PREV/'forecast_seal.json')
    reference=defaultdict(list)
    for pat,h in prev['units'].items():
        path=Path(pat);assert file_sha(path)==h
        new=read(ROOT/'raw'/path.parent.name/path.name)['arms']['crop_direct']['answers']
        for row in read(path)['items']:
            ids=bank[row['key']]['track_ids']
            for identity,old in zip(ids,row['dense']['rows']):
                reference[path.parent.name].append((old['p'],new[row['key']][str(identity)]['p']))
    old_ref=[[t,*errors(a)] for t,a in sorted(reference.items())]
    atomic_json(PUBLIC/(name+'.json'),dict(quality=results,costs=costs,agreement=nums,numerical_controls=controls,
        earlier_pilot=original,original_crop_comparison=old_ref,source_purchases=stream,effect=paired,
        gate=scope,seal=file_sha(ROOT/'forecast_seal.json'),numeric_seal=file_sha(NUM/'checks.json')))
    body=['# 相同视觉前缀上的独立指代判断',
        f"24 个物理视频各一帧。达到同人数真匹配及实测时间双重门槛的目标为 {sum(scope.values())}/3。"
        f"完整语言 KV 先导 {original['decisions']} 个判断翻转 {round(original['decisions']*original['flip'])} 个，平均概率绝对差 {original['mae']:.5f}。"
        "视觉塔复用在原始语言批次上重新测试。",
        '原先将逐帧元数据的归一化 xyxy 当作像素 xywh，输出已撤回。下表所有计时和质量指标均来自重新运行的像素框版本。每个框在进入裁剪前都已核对同帧各句的官方 MOT ID、像素 xywh 与归一化角点。[坐标修正记录](face_visual_prefix_coordinate_correction_20261201.md)',
        table(['目标','实现','逻辑问题','实际编码图数','视觉 token','模型秒','含输入墙钟秒','其余秒','显存峰值 GiB'],costs),
        table(['方向','方法','列表','F1','TP','FP','FN','存在正确率','人数 MAE','父人数真匹配','候选 AUROC'],results),
        table(['方向','视频','双视野减单框的同人数真匹配','配对视频重采样 95% 区间'],[[p,n,d,str(ci) if ci else '四视频点估计'] for p,n,d,ci in paired]),
        table(['域','输入','逐格数','平均绝对差','p95','最大差','翻转'],nums),
        table(['工程对照','逐格数','平均绝对差','p95','最大差','翻转'],controls),
        table(['旧官方单框对当前单框直接路径','逐格数','平均绝对差','p95','最大差','翻转'],old_ref),
        table(['当前25%运行','单元','已付问题','付费帧','不同帧–身份','同人额外问题','同帧同人可省视觉样本上限'],stream),
        '冷图在每个新视野、新臂重建，图内相同问题前缀的复用计入实际费用。共享视觉塔保留原批大小和完整语言序列。不同框仍有各自的输入，表中按帧–身份计算的上限假定同人能采用相同视野。其值衡量当前选题在单框接口的可复用机会。此前单框参考按同一句跨人批处理，本轮按同一人跨句批处理，完整保留二者的 BF16 差异。三域各取最早探针帧，不能由此推出视频 HOTA 或零缓存跟踪加速。所有新预测先封存，后读取开发验证集 GT。候选 F1 中双方为空记 1，人数 MAE 用评测 GT 总数。原生模型权重和每域加载秒数见封存收据。[原登记](face_visual_prefix_protocol_20261201.md) · [数值修订](face_visual_prefix_numerics_20261201.md) · [机器表](face_visual_prefix_20261201.json)']
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(body)+'\n')


if __name__=='__main__':evaluate()
