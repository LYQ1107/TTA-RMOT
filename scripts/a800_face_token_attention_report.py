"""Score pre-sealed spatial attention against independent dense probes and official one-to-one matches."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

from scripts.a800_face_token_attention import OUT,PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_transfer_dense_probe import runtime
from scripts.a800_face_conditional_transfer import PAIRS
from scripts.a800_face_measurement_tables import table,ci
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
from scripts.a100_mechanism_offline import gt_root

KEYS=('SOURCE','RAW','REL','ALL','RANDOM','WRONG_QUERY','FUSION','CROP')
MODELS={'C1':'V2-best','C2':'Dance-best','C3':'V2-best','C4':'Dance-best','C5':'LaMOT-best','C6':'LaMOT-best'}


def scores(raw,truth,ids):
    pos=int(truth.sum());neg=len(truth)-pos
    ranks=rankdata(raw)
    return np.array([(ranks[truth].sum()-pos*(pos+1)/2)/(pos*neg),float(truth[np.lexsort((ids,-np.asarray(raw)))[0]])])


def summarize():
    master=read(OUT/'before_GT.json')
    assert not master['GT_open_attempts'] and all(file_sha(Path(f))==h for f,h in master['files'].items())
    records={r['list_id']:r for r in runtime()}
    measured=defaultdict(list);full_cost=0
    caches={};nq=defaultdict(int);mixed=defaultdict(int)
    for i,frame in enumerate(read(OUT/'inputs.json')):
        tgt,v,no=frame['target'],frame['video'],frame['frame']
        stored=read(OUT/'frames'/f'{i}.json')['rows'];neutral=stored[0]['scores'];answers=stored[1:]
        qs=frame['queries']
        order=sorted(range(len(qs)),key=lambda j:qs[j]['id'])
        next_idx={x:order[(j+1)%len(order)] for j,x in enumerate(order)}
        for j,(q,response) in enumerate(zip(qs,answers,strict=True)):
            r=records[q['id']]
            assert r['track_ids']==frame['track_ids'] and response['text']==q['text']
            gtkey=tgt,v,r['query']
            if gtkey not in caches:caches[gtkey]=load_eval_gt(gt_root(tgt),v,r['query'])
            boxes=np.asarray(r['boxes'],float).copy();boxes[:,2:]+=boxes[:,:2]
            b=[x for _,x in caches[gtkey].get(no,[])]
            labels=matched_pairs(overlaps(boxes,b),list(range(len(boxes))))
            truth=np.array([m in labels for m in range(len(boxes))],bool)
            full_cost+=len(truth);nq[tgt]+=1
            if not truth.any() or truth.all():continue
            mixed[tgt]+=1
            def relative(group,entry):
                return np.log(np.maximum(entry['scores'][group],1e-12))-np.log(np.maximum(neutral[group],1e-12))
            local=dict(RAW=np.array(response['scores']['selected']),REL=relative('selected',response),
                ALL=relative('all',response),RANDOM=relative('random',response),
                WRONG_QUERY=relative('selected',answers[next_idx[j]]),CROP=np.asarray(r['probabilities']['TEACHER_CROP']))
            for p,(_,target) in PAIRS.items():
                if target!=tgt:continue
                source=np.asarray(r['margins'][MODELS[p]])
                candidates=dict(**local,SOURCE=source,FUSION=rankdata(source)+rankdata(local['REL']))
                measured[p].append((v,np.stack([scores(candidates[k],truth,frame['track_ids']) for k in KEYS])))
    table1=[];table2=[];table3=[];results={}
    for p,obs in sorted(measured.items()):
        tgt=PAIRS[p][1]
        keys=[v.rsplit('_c',1)[0] if tgt=='SportsMOT' else v for v,_ in obs]
        names,idx=np.unique(keys,return_inverse=True)
        values=np.stack([x for _,x in obs])
        means=values.mean(0);d={k:dict(AUROC=m[0],R1=m[1]) for k,m in zip(KEYS,means)}
        table1.append([p,len(names),len(obs),*[d[k]['AUROC'] for k in KEYS]])
        table2.append([p,*[d[k]['R1'] for k in KEYS]])
        delta={}
        for l,r in [('REL','WRONG_QUERY'),('REL','ALL'),('REL','RANDOM'),('FUSION','SOURCE'),('REL','CROP')]:
            dif=values[:,KEYS.index(l)]-values[:,KEYS.index(r)]
            interval=None
            if tgt!='KITTI-V2':
                n=len(names);sums=np.zeros((n,2));np.add.at(sums,idx,dif)
                counts=np.bincount(idx,minlength=n)
                sample=np.random.RandomState(0).randint(n,size=(2000,n))
                z=sums[sample].sum(1)/counts[sample].sum(1)[:,None]
                interval=np.percentile(z,[2.5,97.5],axis=0).T.tolist()
            delta[l+' minus '+r]=dict(mean=dif.mean(0).tolist(),CI=interval)
            if l=='FUSION' or r=='WRONG_QUERY':
                table3.append([p,l+' − '+r,*[x for j in range(2) for x in (dif[:,j].mean(),ci(interval[j] if interval else None))]])
        results[p]=dict(metrics=d,contrasts=delta,mixed=len(obs),videos=list(names),all_lists=nq[tgt])
    synthetic=read(OUT/'calibration.json')
    recovery=read(Path('a100_runs/face_token_attention_logs_20261201/recovery.json'))
    assert sum(r['complete_but_unsealed_examples'] for r in recovery)==0
    recovery_note='四个 worker 首次遇到句末句点与问号合并为同一个 BPE token，在模型前置读取处中止。四批合计 16 个输入已预处理、未进入网络，未封存的成功前向数为零。保留 78 个已封存帧，按原提示的字符区间对齐并为后续批次增加收据，恢复余下 120 帧。'
    headrows=[[s,k,c['R1'],c['AUC']] for s,z in synthetic['stages'].items() for k,c in z['metrics'].items()]
    atomic_json(PUBLIC/'face_token_attention_20261201.json',dict(results=results,synthetic=synthetic['stages'],heads=synthetic['groups']['selected'],
        real_cost=master,recovery=recovery,crop_equivalent_pairs=full_cost,all_lists=nq,mixed_lists=mixed,seal=file_sha(OUT/'before_GT.json'),root=str(OUT)))
    (PUBLIC/'face_token_attention_report_20261201.md').write_text('\n\n'.join([
        '# 同一次冻结教师周边观察能定位哪些候选',
        '合成有色物体用于选择注意力头，仅从原图和查询前向读取现有的 Q/K 张量。冻结 Qwen 无更新，插入读取路径前后的同批原始 Yes、No logits 逐项相等。确认集使用独立布局。真实场景的文本、候选和读出全部在官方 GT 评测前封存。',
        table(['合成集合','选头法','四选一 R@1','成对 AUROC'],headrows),
        '## 有匹配且有负候选的同帧列表',
        table(['方向','物理来源视频','混合列表',*KEYS],table1),
        '上表为列表等权 AUROC，下表为同帧 R@1，完全并列时按 track ID。不同的源模型共用相同的目标图像、查询和注意力；两条源方向提供不同的 SOURCE 及 FUSION 基线。',
        table(['方向',*KEYS],table2),
        table(['方向','比较','AUROC 差','95% CI','R@1 差','95% CI'],table3),
        'RAW 为合成选头的候选框平均密度。REL 对相同头在同一张图的中性句密度取对数比；ALL、RANDOM 对应全部头、等数量固定随机头；WRONG_QUERY 在同一帧按查询 ID 轮转文本。FUSION 为源模型与 REL 的等权百分位秩融合。CROP 为早先已封存的逐人教师问答。该试验测量同帧身份排序能力，单帧候选集合的输出人数和完整 HOTA 需要单独实验。',
        recovery_note,
        f"实际调用：原始 {sum(nq.values())} 个列表 + 198 次中性文本 = {master['real_calls']} 次真实场景前向样本，另有合成与数值一致性检查 {master['synthetic_calls']} 次；真实场景视觉输入共 {master['real_tokens']:,} 个 token，含读图注意力的批 forward 累计 {master['real_forward']:.1f} 秒。对这些列表逐人问 CROP 的逻辑费用为 {full_cost:,} 次。真实数据的每次调用使用无标记全帧，两种输入的 token 数与覆盖范围不同。未把调用比当作端到端提速。[预注册与原始论文](face_token_attention_protocol_20261201.md) · [方向指标与封存位置](face_token_attention_20261201.json)"])+'\n')


if __name__=='__main__':summarize()

