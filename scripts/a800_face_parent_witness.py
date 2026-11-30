"""Transfer current output upward through strict text entailments at the same physical identity."""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.sparse import csr_matrix
from flex_uda.active.query_consistency import relations
from flex_uda.a100.mechanism import margin_bank
from scripts.a800_face_chromatic import (OUT as COLOR,cases,source,subset_metadata,mask_from_seal,PAIRS,
    file_sha,read,atomic_json,generation_guard,seal_mask,verify_predictions)
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci

OUT=COLOR.parent/'face_parent_witness_20261201'
ARMS=('ALL','HALF','LEARN','SHUFFLE')


def graph(texts):
    _,edges,_=relations(texts)
    e={tuple(edge) for edge in edges}
    keep=sorted((p,c) for c,p in e if (p,c) not in e)
    left,right=zip(*keep) if keep else ([],[])
    return csr_matrix((np.ones(len(keep),np.int32),(left,right)),shape=(len(texts),len(texts)))


class ParentMemory:
    def __init__(self,edge):
        self.edge=edge;self.prev={};self.checked=set()
        self.num=np.ones(edge.shape[0]);self.den=np.full(edge.shape[0],2.)
        self.cost=Counter()

    def process(self,base,tids,parent_margin,answers):
        predictions={}
        samples=[(q,tr,y) for q,tr,y in answers if tr in self.prev and self.prev[tr][q] and (q,tr) not in self.checked]
        assert len({(q,tr) for q,tr,y in samples})==len(samples)
        for q,tr,y in samples:
            self.checked.add((q,tr));self.num[q]+=y;self.den[q]+=1
        self.cost['trials']+=len(samples)
        self.cost['soft_yes']+=sum(y for _,_,y in samples)
        votes=self.edge@base.astype(np.int32)
        add=(votes>0)&~base
        self.prev.update({tr:add[:,k].copy() for k,tr in enumerate(tids)})
        order=np.argsort(tids,kind='stable');perm=np.empty_like(order);perm[order]=np.roll(order,1)
        predictions['ALL']=base|add;predictions['SHUFFLE']=base|(votes[:,perm]>0)
        rank_key=np.where(add,votes,0)
        order=np.lexsort((np.broadcast_to(tids,base.shape),-parent_margin,-rank_key),axis=1)
        rank=np.argsort(order,axis=1)
        for name,w in [('HALF',.5),('LEARN',self.num/self.den)]:
            k=np.floor(add.sum(1)*w+.5).astype(int)
            predictions[name]=base|(add&(rank<k[:,None]))
        for name,z in predictions.items():
            self.cost[name]+=int((z&~base).sum())
        return predictions


def unit(c):
    guard=generation_guard();p,v=c['pair'],c['evaluated_video']
    folder=OUT/p/v;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'sealed.json').is_file():
        s=read(folder/'sealed.json')
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return str(folder),file_sha(folder/'sealed.json')
    src=COLOR/'replay'/p/v
    old=read(src/'sealed.json')
    path=source(c)/'answers.jsonl'
    assert file_sha(path)==old['input_answers_sha']
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    assert all(max(s['causal_frames'])<=s['frame_id'] and not s['cache_hit'] for s in rows)
    qs=read(Path(c['temporal_queries']))['queries']
    md=subset_metadata(c['target'],v);eps=md['episodes']
    qi={q['query_id']:i for i,q in enumerate(qs)}
    assert list(qi)==[e['expression_id'] for e in eps]
    edge=graph([q['query_text'] for q in qs]);memory=ParentMemory(edge)
    base=mask_from_seal(src/'COLOR',md);masks={k:base.copy() for k in ARMS}
    if edge.nnz:
        obs=np.asarray(md['videos'][v]['observations'])
        by=defaultdict(list);asked=defaultdict(list)
        for j,(f,tr) in enumerate(obs):by[f].append(j)
        for a in rows:asked[a['frame_id']].append((qi[a['query_id']],a['track_id'],a['probability']))
        from flex_uda.a100.mechanism import metadata
        starts=np.array([e['start'] for e in metadata(c['target'])['episodes'] if e['video_id']==v])
        bank=margin_bank(c['target'],PAIRS[p][0])
        for f,ij in sorted(by.items()):
            index=np.array(ij)
            z=memory.process(base[:,index],obs[index,1],bank[starts[:,None]+index],asked[f])
            for k,bits in z.items():masks[k][:,index]=bits
    tasks=[next(t for t in old['tasks'] if t['method']=='COLOR')]
    for k,bits in masks.items():
        assert not (base&~bits).any() and (bits&~base).sum()==memory.cost[k]
        if np.array_equal(base,bits):dst=src/'COLOR'
        else:
            dst=folder/k;dst.mkdir(exist_ok=True)
            seal_mask(dst,md,bits.ravel(),target=c['target'],model=PAIRS[p][0],method=k,GT_open_attempts=len(guard))
        tasks.append(dict(pair=p,video=v,method=k,folder=str(dst)))
    assert not guard
    atomic_json(folder/'sealed.json',dict(tasks=tasks,GT_open_attempts=0,calls=len(rows),new=0,changes=memory.cost,edges=int(edge.nnz),
        answered=len(memory.checked),journal=file_sha(path),previous=file_sha(src/'sealed.json')))
    return str(folder),file_sha(folder/'sealed.json')


def results():
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_identity_witness_report import aggregates
    master=read(OUT/'before_GT.json');pred=read(PUBLIC/'face_chromatic_20261201.json')['results']['full']
    out={};rows=[];audit=[]
    for p in sorted(pred):
        us=[read(Path(k)/'sealed.json') for k in master if Path(k).parent.name==p]
        us.sort(key=lambda s:s['tasks'][0]['video'])
        vids=[s['tasks'][0]['video'] for s in us];parent=[v.rsplit('_c',1)[0] if p in ['C3','C4'] else v for v in vids]
        ids,ix=np.unique(parent,return_inverse=True)
        w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,ix]
        mm={};bs={}
        for k in ('COLOR',*ARMS):
            tasks=[next(t for t in s['tasks'] if t['method']==k) for s in us]
            stats=np.stack([official([t]) for t in tasks])
            mm[k]=full_metrics(tasks)
            assert abs(mm[k]['HOTA']-aggregates(tasks))<1e-10
            if p not in ('C2','C5'):bs[k]=hota(np.einsum('ij,jkl->ikl',w,stats))
        assert abs(mm['COLOR']['HOTA']-pred[p]['metrics']['replay/COLOR']['HOTA'])<1e-10
        cost=Counter()
        for s in us:cost.update(s['changes'])
        cis={k:np.percentile(bs['LEARN']-bs[k],[2.5,97.5]).tolist() for k in ('COLOR','ALL','HALF','SHUFFLE') if bs}
        kd=max(pred[p]['metrics'][k]['HOTA'] for k in ('SINGLE','FACE','POOLED'))
        rows.append([p,*[mm[k]['HOTA'] for k in ('COLOR','SHUFFLE','ALL','HALF','LEARN')],kd,ci(cis.get('COLOR'))])
        audit.append([p,sum(s['edges']>0 for s in us),cost['trials'],cost['soft_yes']/max(1,cost['trials']),*[cost[k] for k in ARMS]])
        out[p]=dict(metrics=mm,intervals=cis,changes=cost,kd=kd,edges_per_video={v:s['edges'] for v,s in zip(vids,us)})
    rows.append(['六方向等权',*[mean(x) for x in zip(*(r[1:7] for r in rows))],'—'])
    blocks=['# 特定服饰或角色的同一身份能否恢复泛称查询',table(['方向','颜色参照','错配身份全收','同人全收','固定一半','按教师校准','强 KD','校准减颜色 95% CI'],rows),
        table(['方向','有严格边的视频','被教师复核的新增候选','平均教师软 Yes','全收新增行','固定一半新增行','校准新增行','错配新增行'],audit),
        '全量 148 单元、3,506 个查询。使用已有因果颜色输出，对每帧内的父句增补进行独立封存；沿用原动作及实际付费 14,038 次，新增教师调用和生成 GT 打开均为零。在线校准只使用此前分歧且本次真的问到的父句和同一轨迹。这里的区间使用源视频聚类 2,000 次，seed 0。已开发验证集，KITTI 四个视频只报点估计。',
        '[全部指标与三种对照的区间](face_parent_witness_20261201.json)']
    atomic_json(PUBLIC/'face_parent_witness_20261201.json',dict(results=out,root=str(OUT),master=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_parent_witness_report_20261201.md').write_text('\n\n'.join(blocks)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['contract','generate','evaluate','report']);a=ap.parse_args()
    if a.phase=='contract':
        edge=graph(['basketball player','basketball player in white','referee'])
        assert edge[0,1]==1 and edge[1,0]==0 and edge[0,2]==0
        m=ParentMemory(edge);x=np.array([[0,0],[1,0],[0,0]],bool);t=np.array([7,9]);score=np.zeros(x.shape)
        f=m.process(x,t,score,[(0,7,0.)])
        assert not m.checked and f['ALL'][0,0] and f['SHUFFLE'][0,1]
        f=m.process(x,t,score,[(0,7,0.)]);assert len(m.checked)==1 and not f['LEARN'][0,0]
        f=m.process(x,t,score,[(0,7,1.)]);assert m.den[0]==3
    elif a.phase=='generate':
        with ProcessPoolExecutor(10) as w:master=dict(w.map(unit,cases()))
        assert len(master)==148
        atomic_json(OUT/'before_GT.json',master)
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        tasks={}
        for d,h in read(OUT/'before_GT.json').items():
            s=Path(d)/'sealed.json';assert file_sha(s)==h
            for t in read(s)['tasks']:tasks[t['folder']]=t
        atomic_json(OUT/'official_eval.json',evaluate_many(list(tasks.values()),max_workers=12))
    else:results()

