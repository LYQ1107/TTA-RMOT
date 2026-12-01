"""Causal query scoring with a separately metered binary-answer broker."""
from collections import Counter,defaultdict
from hashlib import sha256
from multiprocessing import get_context
import sys

import numpy as np
from scipy.special import expit
from flex_uda.a100.mechanism import PAIRS
from scripts.a800_face_word_sensor import (ROOT,PUBLIC,VIEWS,words,inputs,official_queries,
                                          generation_guard,atomic_json,file_sha,read)
from scripts.a800_face_measurement_tables import table

MODES = ('SOURCE','ABS','REL','SHAM','HALF','ACTIVE','RANDOM')


def prepare():
    guard = generation_guard()
    frames,bank = inputs()
    atomic_json(ROOT/'forecast_input.json',dict(frames=frames,margins={k:r['margins'] for k,r in bank.items()}))
    atomic_json(ROOT/'answer_bank.json',{k:r['probabilities']['TEACHER_CROP'] for k,r in bank.items()})
    assert not guard
    atomic_json(ROOT/'ledger.json',{f:file_sha(ROOT/f) for f in ('forecast_input.json','answer_bank.json')})


def answer_service(conn):
    guard = generation_guard()
    assert file_sha(ROOT/'answer_bank.json')==read(ROOT/'ledger.json')['answer_bank.json']
    oracle = read(ROOT/'answer_bank.json')
    seen=set()
    while True:
        req=conn.recv()
        if req is None:
            break
        arm,frame,key,j=req
        assert (arm,frame) not in seen
        seen.add((arm,frame))
        conn.send(float(oracle[key][j]))
    assert not guard
    conn.send(len(seen))
    conn.close()


def design(queries,all_texts,mapping):
    full=[set(words(t)) for t in all_texts]
    vocab=[w for w,ids in mapping.items() if ids]
    counts=[Counter(words(r['text'])) for r in queries]
    idf=np.array([1+np.log((1+len(full))/(1+sum(w in doc for doc in full))) for w in vocab])
    a=np.array([[c[w] for w in vocab] for c in counts],float)*idf
    weights=a/np.maximum(1e-12,a.sum(1,keepdims=True))
    # The query-query kernel includes words even when the teacher cannot emit them in one token.
    all_words=sorted(set().union(*counts))
    sim=np.array([[c[w] for w in all_words] for c in counts],float)
    sim*=np.array([1+np.log((1+len(full))/(1+sum(w in doc for doc in full))) for w in all_words])
    sim/=np.maximum(1e-12,np.linalg.norm(sim,axis=1,keepdims=True))
    return weights,(sim@sim.T)**2


def frame_policy(raw,rel,num,den,ids,seed):
    d=rel-raw
    preds=raw+np.clip(num/den,0,1)[:,:,None]*d
    priority=d**2/den[0,:,None]
    perm=np.argsort(ids)
    qi,j=np.unravel_index(np.argmax(priority[:,perm]),priority.shape)
    rand=np.random.RandomState(seed).randint(raw.size)
    qr,jr=np.unravel_index(rand,raw.shape)
    return preds,[(int(qi),int(perm[j])),(int(qr),int(perm[jr]))]


def generate():
    guard = generation_guard()
    assert file_sha(ROOT/'forecast_input.json')==read(ROOT/'ledger.json')['forecast_input.json']
    data=read(ROOT/'forecast_input.json')
    sealed=read(ROOT/'full_seal.json')['seals']
    texts=official_queries()
    context=get_context('spawn')
    client,server=context.Pipe()
    proc=context.Process(target=answer_service,args=(server,))
    proc.start()
    server.close()
    receipts={}
    total=0
    try:
        for pair,(model,target) in PAIRS.items():
            videos=defaultdict(list)
            for i,f in enumerate(data['frames']):
                if f['target']==target:
                    videos[f['video']].append((f['frame'],i,f))
            for v,frames in videos.items():
                rows=[]
                for view in VIEWS:
                    accum={}
                    for frame,i,f in sorted(frames):
                        d=ROOT/'frames'/str(i)
                        rec=read(d/'seal.json')
                        assert file_sha(d/'seal.json')==sealed[str(i)] and file_sha(d/'words.npz')==rec['sha']
                        groups=sorted(f['queries'],key=lambda x:x['query'])
                        ids=np.asarray(rec['track_ids'])
                        assert ids.tolist()==f['track_ids']
                        weights,sim=design(groups,texts[target,v],rec['mapping'])
                        with np.load(d/'words.npz') as z:
                            actual=z[view].astype(float)
                            prior=z[view+'_gray'].astype(float)
                        rel=expit(weights@(actual-actual.mean(0)).T)
                        absolute=expit(weights@(actual-prior).T)
                        raw=expit(np.array([data['margins'][g['id']][model] for g in groups],float))
                        names=[g['query'] for g in groups]
                        past=[accum.get(q,([.5,.5],[1.,1.])) for q in names]
                        num=np.array([x[0] for x in past]).T
                        den=np.array([x[1] for x in past]).T
                        seed=int.from_bytes(sha256(f'{target}/{v}/{frame}'.encode()).digest()[:4],'big')
                        learned,loc=frame_policy(raw,rel,num,den,ids,seed)
                        order=np.argsort(ids)
                        sham=np.empty_like(order)
                        sham[order]=np.roll(order,-1)
                        forecast=np.stack([raw,absolute,rel,rel[:,sham],.5*(raw+rel),*learned],axis=2)
                        # Serialize forecasts before disclosing the answer. Updates apply at the next time point.
                        for q,g in enumerate(groups):
                            rows.append(dict(view=view,key=g['id'],scores=forecast[q].tolist(),
                                             asked=[j for qi,j in loc if qi==q],vocab=bool(weights[q].any())))
                        for k,(q,j) in enumerate(loc):
                            client.send(((pair,v,view,k),frame,groups[q]['id'],j))
                            y=client.recv()
                            diff=rel[q,j]-raw[q,j]
                            num[k]+=sim[:,q]*diff*(y-raw[q,j])
                            den[k]+=sim[:,q]*diff**2
                            rows.append(dict(probe=True,view=view,frame=frame,policy=('ACTIVE','RANDOM')[k],
                                             key=groups[q]['id'],index=j,physical=int(ids[j]),reply=y))
                            total+=1
                        for qi,q in enumerate(names):
                            accum[q]=(num[:,qi].tolist(),den[:,qi].tolist())
                dst=ROOT/'pred'/pair/(v+'.json')
                dst.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(dst,rows)
                receipts[pair+'/'+v]=file_sha(dst)
        client.send(None)
        assert client.recv()==total==198*2*2*2
        proc.join()
        assert proc.exitcode==0 and not guard
    finally:
        client.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
    atomic_json(ROOT/'prediction_seal.json',dict(pred=receipts,gt=0,logical_binary_calls=total,
                      sensor=file_sha(ROOT/'full_seal.json'),ledger=file_sha(ROOT/'ledger.json')))


def metric_report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs,auroc
    frames,bank=inputs()
    seals=read(ROOT/'prediction_seal.json')
    assert seals['sensor']==file_sha(ROOT/'full_seal.json')
    keys=(*MODES,'DENSE_CROP')
    truths={}
    videos={}
    cost=defaultdict(Counter)
    cover=defaultdict(Counter)
    for i,f in enumerate(frames):
        r=read(ROOT/'frames'/str(i)/'seal.json')
        cover[f['target']].update(dict(distinct_words_per_frame=len(r['mapping']),representable_per_frame=sum(bool(x) for x in r['mapping'].values())))
        for view,c in r['cost'].items():
            cost[view].update({k:c[k] for k in ('samples','seconds','tokens')})
    gray=Counter()
    for path in (ROOT/'gray').glob('*/seal.json'):
        r=read(path)
        gray.update(dict(samples=1,tokens=r['tokens'],seconds=r['seconds']))
    for key,digest in seals['pred'].items():
        p,v=key.split('/')
        target=PAIRS[p][1]
        path=ROOT/'pred'/(key+'.json')
        assert file_sha(path)==digest
        stat=defaultdict(lambda:np.zeros((6,len(keys))))
        for item in read(path):
            if item.get('probe'):
                continue
            r=bank[item['key']]
            query=(target,v,r['query'])
            if query not in truths:
                truths[query]=load_eval_gt(gt_root(target),v,r['query'])
            gt=truths[query].get(r['frame'],[])
            boxes=np.array(r['boxes'],float)
            boxes[:,2:]+=boxes[:,:2]
            y=np.isin(np.arange(len(boxes)),list(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))))
            teacher=np.array(r['probabilities']['TEACHER_CROP'])
            s=np.column_stack((item['scores'],teacher))
            for sl,mask in [('ALL',np.ones(len(y),bool)),('UNASKED',~np.isin(np.arange(len(y)),item['asked']))]:
                if not mask.any():
                    continue
                sc,gt_,soft=s[mask],y[mask],teacher[mask]
                a=stat[item['view']+'/'+sl]
                a[0]+=len(sc)
                a[1]+=((sc-gt_[:,None])**2).sum(0)
                a[2]+=((sc-soft[:,None])**2).sum(0)
                if gt_.any() and not gt_.all():
                    a[3]+=1
                    ids=np.asarray(r['track_ids'])[mask]
                    a[4]+=[auroc(s_,gt_) for s_ in sc.T]
                    a[5]+=[gt_[np.lexsort((ids,-s_))[0]] for s_ in sc.T]
        videos[key]={k:a.tolist() for k,a in stat.items()}
    rows,intervals=[],[]
    for p in PAIRS:
        for view in VIEWS:
            for sl in ('ALL','UNASKED'):
                group=defaultdict(list)
                for k,unit in videos.items():
                    pair,v=k.split('/')
                    if pair==p:
                        group[v.rsplit('_c',1)[0]].append(np.array(unit[view+'/'+sl]))
                a=np.stack([sum(z) for z in group.values()])
                n,gb,tb,l,auc,r1=a.sum(0)
                ix=np.random.RandomState(0).randint(len(a),size=(2000,len(a)))
                for j,m in enumerate(keys):
                    rows.append([p,view,sl,m,int(n[j]),float(gb[j]/n[j]),float(tb[j]/n[j]),int(l[j]),float(auc[j]/l[j]),float(r1[j]/l[j])])
                for u,w in [('REL','SHAM'),('REL','SOURCE'),('ABS','SOURCE'),('ACTIVE','SOURCE'),('ACTIVE','HALF'),('ACTIVE','RANDOM'),('HALF','SOURCE')]:
                    j,k=keys.index(u),keys.index(w)
                    for label,idx,count,sign in [('Brier',1,0,-1),('AUROC',4,3,1),('R@1',5,3,1)]:
                        delta=sign*(a[:,idx,j]-a[:,idx,k])
                        den=a[:,count,j]
                        totals=den[ix].sum(1)
                        interval=[None,None]
                        if p not in ('C2','C5') and (den>0).sum()>1:
                            interval=np.percentile(delta[ix].sum(1)[totals>0]/totals[totals>0],[2.5,97.5]).tolist()
                        intervals.append([p,view,sl,u,w,label,delta.sum()/den.sum(),*interval])
    name='face_word_evidence_20261201'
    data=dict(rows=rows,intervals=intervals,units=videos,costs=dict(cost),gray=dict(gray),coverage=dict(cover),
              binary_calls=seals['logical_binary_calls'],sealed=file_sha(ROOT/'prediction_seal.json'),GT_open_attempts=0)
    atomic_json(PUBLIC/(name+'.json'),data)
    pretty=lambda rs:[[x if x is not None else '—' for x in row] for row in rs]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 一次视觉观察可为多少句指代提供证据',
        '198 帧，1,904 个候选，3,706 个表达列表。每个候选在两个视路中各做一次真实的冻结教师语言前向。预报在该帧整句软答揭示之前锁定。两种策略各逻辑购买一条已有 CROP 软答；同帧未复核的公共子集排除两种策略任一选择的位置。全量整句 CROP 列仅在封存后的评测进程读取。',
        table(['方向','视路','范围','方法','候选行','GT Brier','教师 Brier','混合列表','同帧 AUROC','同帧 R@1'],rows),
        table(['方向','视路','范围','策略','对照','指标','改善','2.5%','97.5%'],pretty(intervals)),
        table(['视路','新语义前向样本','合并视觉 token','GPU 前向秒'],[[v,c['samples'],c['tokens'],c['seconds']] for v,c in [*cost.items(),('灰图',gray)]]),
        '时间只计该传感器的模型前向；调用粒度、输入 token 与包含磁盘加载和预处理的墙钟需分别衡量。区间按原视频聚类，2000 次、seed 0；KITTI 四视频仅报点估计。全部目标域均用于开发。词袋忽略词序和否定组合。这里评估的是同帧选择。',
        '[预登记](face_word_evidence_protocol_20261201.md) · [逐视频统计及完整区间]('+name+'.json)'])+'\n')


if __name__=='__main__':
    {'prepare':prepare,'generate':generate,'report':metric_report}[sys.argv[1]]()
