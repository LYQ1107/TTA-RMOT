"""Compare one-word nominations with spending their entire call budget on binary checks."""
from collections import defaultdict
from multiprocessing import get_context
import sys

import numpy as np
from scripts.a800_face_word_swap import ROOT,PUBLIC,VIEWS,PAIRS,read,file_sha,atomic_json,generation_guard,answer_service,table,inputs,OUT as SWAP

OUT=ROOT.parent/'face_word_budget_20261201'


def checks(groups,ids,scores,masks):
    pairs=[]
    extra=[]
    for q,(s,m) in enumerate(zip(scores,masks,strict=True)):
        inside=np.flatnonzero(m)
        outside=np.flatnonzero(~m)
        inside=inside[np.lexsort((ids[inside],s[inside]))]
        outside=outside[np.lexsort((ids[outside],-s[outside]))]
        for a,b in zip(outside,inside):
            pairs.append((s[b]-s[a],q,int(ids[a]),int(ids[b]),int(a),int(b)))
        for j in range(len(s)):
            disagreement=s[j] if not m[j] else 1-s[j]
            extra.append((-disagreement,q,int(ids[j]),j))
    budget=len(ids)+2*bool(pairs)
    chosen=[]
    for _,q,_,_,a,b in sorted(pairs):
        if len(chosen)+2>budget:
            break
        chosen.extend([(q,a),(q,b)])
    seen=set(chosen)
    for _,q,_,j in sorted(extra):
        if len(chosen)==budget:
            break
        if (q,j) not in seen:
            chosen.append((q,j))
            seen.add((q,j))
    assert len(set(chosen))==len(chosen)==min(budget,len(ids)*len(groups))
    return budget,chosen


def generate():
    guard=generation_guard()
    frames=defaultdict(list)
    for f in read(ROOT/'forecast_input.json')['frames']:
        frames[f['target'],f['video']].append(f)
    ss=read(ROOT/'prediction_seal.json')['pred']
    cc=read(ROOT/'count_seal.json')['seals']
    ctx=get_context('spawn')
    client,server=ctx.Pipe()
    proc=ctx.Process(target=answer_service,args=(server,))
    proc.start()
    server.close()
    receipts={}
    total=0
    try:
        for key,sha in ss.items():
            p,v=key.split('/')
            score=ROOT/'pred'/(key+'.json')
            count=ROOT/'count'/(key+'.json')
            assert file_sha(score)==sha and file_sha(count)==cc[key]
            preds={r['key']:np.array(r['scores'])[:,0] for r in read(score) if not r.get('probe') and r['view']=='CROP'}
            old={r['key']:r['indices'][0] for r in read(count) if r['view']=='CROP'}
            records=[]
            for f in sorted(frames[PAIRS[p][1],v],key=lambda f:f['frame']):
                groups=sorted(f['queries'],key=lambda r:r['query'])
                ids=np.asarray(f['track_ids'])
                masks=np.array([np.isin(np.arange(len(ids)),old[g['id']]) for g in groups])
                scores=np.stack([preds[g['id']] for g in groups])
                budget,chosen=checks(groups,ids,scores,masks)
                new=defaultdict(list)
                bought=[]
                for index,(q,j) in enumerate(chosen):
                    client.send(((p,v,index),f['frame'],groups[q]['id'],j))
                    y=client.recv()
                    new[q].append((j,y))
                    bought.append([groups[q]['id'],j,y])
                edits=[]
                for q,qs in new.items():
                    add=sorted((-y,int(ids[j]),j) for j,y in qs if not masks[q,j] and y>.5)
                    remove=sorted((y,int(ids[j]),j) for j,y in qs if masks[q,j] and y<.5)
                    edits.extend([groups[q]['id'],a[2],b[2]] for a,b in zip(add,remove))
                records.append(dict(frame=f['frame'],budget=int(budget),bought=bought,edits=edits))
                total+=len(chosen)
            dst=OUT/(key+'.json')
            dst.parent.mkdir(exist_ok=True,parents=True)
            atomic_json(dst,records)
            receipts[key]=file_sha(dst)
        client.send(None)
        assert client.recv()==total
        proc.join()
        assert proc.exitcode==0 and not guard
    finally:
        client.close()
        if proc.is_alive():
            proc.terminate()
            proc.join()
    atomic_json(OUT/'seal.json',dict(units=receipts,calls=total,gt=len(guard),donor=file_sha(ROOT/'count_seal.json')))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    frames,bank=inputs()
    ss=read(OUT/'seal.json')
    s0=read(SWAP/'seal.json')
    src={};units={}
    for k,digest in ss['units'].items():
        p,v=k.split('/')
        t=PAIRS[p][1]
        path=OUT/(k+'.json')
        swap=SWAP/(k+'.json')
        assert digest==file_sha(path) and file_sha(swap)==s0['units'][k]
        def diff(triplet):
            key,a,b=triplet
            r=bank[key]
            q=(t,v,r['query'])
            if q not in src:
                src[q]=load_eval_gt(gt_root(t),v,r['query'])
            gt=src[q].get(r['frame'],[])
            boxes=np.array(r['boxes'],float)
            boxes[:,2:]+=boxes[:,:2]
            lab=set(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes)))))
            return int(a in lab),int(b in lab)
        stats=defaultdict(lambda:np.zeros(5,int))
        descriptors=sum(len(f['track_ids']) for f in frames if f['target']==t and f['video']==v)
        for r in read(path):
            a,b=np.array([diff(x) for x in r['edits']],int).reshape(-1,2).sum(0)
            stats['BINARY']+=np.array([r['budget'],len(r['bought']),len(r['edits']),a,b])
        for view in VIEWS:
            for arm in ('SOURCE','HALF','RECURSIVE','SHAM'):
                name=view+'/'+arm
                stats[name][0:2]=descriptors if arm!='SOURCE' else 0
        for r in read(swap):
            if r['arm']=='REL':
                continue
            stat=stats[r['view']+'/'+r['arm']]
            stat[:2]+=2
            if r['exchange']:
                a,b=diff((r['key'],*r['indices']))
                stat[2:]+=[1,a,b]
        assert stats['BINARY'][0]==stats['CROP/RECURSIVE'][0]
        units[k]={m:a.tolist() for m,a in stats.items()}
    rows=[]
    for p in PAIRS:
        group=defaultdict(list)
        for k,t in units.items():
            pair,v=k.split('/')
            if pair==p:
                group[v.rsplit('_c',1)[0]].append(t)
        names=list(next(iter(group.values()))[0])
        ix=np.random.RandomState(0).randint(len(group),size=(2000,len(group)))
        for m in names:
            stats=np.stack([sum(np.asarray(t[m]) for t in vals) for vals in group.values()])
            base=np.stack([sum(np.asarray(t['BINARY']) for t in vals) for vals in group.values()])
            budget,paid,swaps,add,rem=stats.sum(0)
            delta=stats[:,3]-stats[:,4]-base[:,3]+base[:,4]
            den=base[:,0]
            lo=hi=None
            if p not in ('C2','C5'):
                q=den[ix].sum(1)
                lo,hi=np.percentile(100*delta[ix].sum(1)[q>0]/q[q>0],[2.5,97.5]).tolist()
            rows.append([p,m,int(budget),int(paid),int(swaps),int(add),int(rem),int(add-rem),int(delta.sum()),lo,hi])
    name='face_word_budget_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=units,seal=file_sha(OUT/'seal.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 将描述词和二值问答全部计费的交换对照',
        'BINARY 把当帧的全部语义前向名额用于原整句软答；其余臂均保留上一研究中的原封存决定。SOURCE 只付两问。其它视觉臂还支付每个在场人一次的单词前向。所有标签在封存后进行一对一匹配，按帧保持原人数。',
        table(['方向','策略','名额','实用逻辑问','交换数','换入真匹配','换出真匹配','净恢复','净恢复减 BINARY','差/百名额 2.5%','97.5%'],[[x if x is not None else '—' for x in r] for r in rows]),
        '固定帧探针，使用同数前向的对照。双视野每次承担更多视觉 token。二值教师全部复用已封存的真实软答。区间按原视频聚类，KITTI 四个视频只报告点估计。',
        '[预登记](face_word_budget_protocol_20261201.md) · [机器结果]('+name+'.json)'])+'\n')


if __name__=='__main__':
    {'generate':generate,'report':evaluate}[sys.argv[1]]()
