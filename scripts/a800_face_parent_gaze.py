"""Causal, cost-matched experiment in buying evidence about proposed parent-query additions."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
import time

import numpy as np
import torch

from scripts.a800_face_chromatic import (
    OUT as COLOR,ChromaticGaze,Reader,source,sample,stream,FEATURES,V6,read,file_sha,atomic_json,
    generation_guard,subset_metadata,mask_from_seal,seal_mask,verify_predictions,PAIRS,
    CurrentFrameTeacher,configure_worker,EXPECTED_WEIGHT_SHA)
from scripts.a800_face_parent_witness import graph,ParentMemory
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci

OUT=COLOR.parent/'face_parent_gaze_20261201'


class VerifyingGaze(ChromaticGaze):
    def __init__(self,texts,*args,active,**kwargs):
        super().__init__(texts,*args,**kwargs)
        self.parents=ParentMemory(graph(texts))
        self.active=active
        self.changed=0
        self.forecasts=[]

    def descriptors_for_frame(self,frame,tracks,*args):
        self.tids=tracks
        self.to_update=[]
        return super().descriptors_for_frame(frame,tracks,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        state=self.parents
        before=np.column_stack([state.prev.get(tr,np.zeros(len(margin),bool)) for tr in tracks])
        left=before.copy()
        for col,tr in enumerate(tracks):
            for parent in np.flatnonzero(left[:,col]):
                if (parent,tr) in state.checked:left[parent,col]=False
        left[q[:-1],k[:-1]]=False
        if self.active and np.any(left):
            u,v=np.nonzero(left)
            # Order first so exact utilities break ties by parent and physical ID.
            order=np.lexsort((tracks[v],u));u,v=u[order],v[order]
            frac=state.num/state.den
            variance=sum(w*s.variance(c,u,v) for w,s,c in zip(mix,self.streams,crosses))
            value=variance*(left.sum(1)**2*frac*(1-frac)/(state.den+1)**2)[u]
            j=int(np.argmax(value))
            if value[j]>0 and (u[j],v[j])!=(q[-1],k[-1]):
                self.changed+=1;q,k=q.copy(),k.copy();q[-1],k[-1]=u[j],v[j]
                pairs=set(zip(q,k))
                self.selected_pairs=[(a,b,c) for a,b,c in self.selected_pairs if (a,b) in pairs and (a,c) in pairs]
        self.pending=[dict(frame=int(frame),q=int(a),track=int(tracks[b]),proposed=bool(before[a,b]),
            fresh=(int(a),int(tracks[b])) not in state.checked,parent_mean=float(state.num[a]/state.den[a])) for a,b in zip(q,k)]
        return q,k

    def check_evidence(self,frame,tracks,q,k,margin,prediction,y):
        for a,tr,outcome,record in zip(q,tracks[k],y,self.pending):
            assert (record['q'],record['track'],record['frame'])==(a,tr,frame)
            self.forecasts.append(dict(**record,y=float(outcome)))
            self.to_update.append((int(a),int(tr),float(outcome)))
        super().check_evidence(frame,tracks,q,k,margin,prediction,y)

    def emit(self,margin,pred):
        z=super().emit(margin,pred)
        masks=self.parents.process(z>0,self.tids,margin,self.to_update)
        self.readouts={'COLOR':z,'ALL':np.where(masks['ALL'],1.,-1.),'HALF':np.where(masks['HALF'],1.,-1.)}
        return np.where(masks['LEARN'],1.,-1.)


def one(c,active,teacher,guard,*,root=OUT,original_clock=False):
    p,v=c['pair'],c['evaluated_video'];mode='active' if active else 'reference'
    folder=root/mode/p/v;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'sealed.json').exists():
        s=read(folder/'sealed.json')
        for fn,h in s['files'].items():assert file_sha(folder/fn)==h
        for t in s['tasks']:verify_predictions(Path(t['folder']))
        return s['calls']
    prev=source(c) if original_clock else COLOR/'live'/p/v
    s=read(prev/'sealed.json')
    expected_weight=s['weight_sha'] if original_clock else s['weight']
    expected_journal=s['answers_sha'] if original_clock else s['files']['answers.jsonl']
    assert not s['GT_open_attempts'] and expected_weight==EXPECTED_WEIGHT_SHA and file_sha(prev/'answers.jsonl')==expected_journal
    rows=[json.loads(l) for l in (prev/'answers.jsonl').read_text().splitlines()]
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in rows)
    md=subset_metadata(c['target'],v);reader=Reader(c)
    held=[];extra={}
    def build(*args):
        alg=VerifyingGaze(*args,batches=None,reader=reader,active=active);held.append(alg);return alg
    if teacher:teacher.batches=[]
    start=time.perf_counter()
    z,answers,stats=stream(c,teacher,folder,journal=None if teacher is not None else rows,ranker_class=build,
        feature_root=FEATURES,external_budget=False,extra_readouts=extra)
    elapsed=time.perf_counter()-start
    h,=held
    assert not guard and stats['actual_calls']==len(rows)==len(h.forecasts)
    assert sum(r['fresh'] and r['proposed'] for r in h.forecasts)==h.parents.cost['trials']
    extra.pop('diagnostic');extra['LEARN']=z
    files=['forecasts.jsonl']
    if teacher is not None:
        assert len(answers)==len(rows) and all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in answers)
        assert [a['frame_id'] for a in answers]==[a['frame_id'] for a in rows]
        assert [a['key'] for a in answers]==[k for b in teacher.batches for k in b['keys']]
        (folder/'answers.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in answers))
        atomic_json(folder/'batches.json',teacher.batches)
        files+=['answers.jsonl','batches.json']
    else:
        assert not answers
        np.testing.assert_array_equal(extra['COLOR']>0,mask_from_seal(prev/'COLOR',md))
    tasks=[]
    for k,sc in extra.items():
        dst=folder/k;dst.mkdir(exist_ok=True)
        seal_mask(dst,md,(sc>0).ravel(),target=c['target'],model=PAIRS[p][0],method=k,GT_open_attempts=0)
        tasks.append(dict(pair=p,video=v,method=k,folder=str(dst)))
    (folder/'forecasts.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in h.forecasts))
    atomic_json(folder/'sealed.json',dict(tasks=tasks,calls=len(rows),fresh=len(answers),switched=h.changed,
        changes=h.parents.cost,weight=EXPECTED_WEIGHT_SHA,GT_open_attempts=0,cache_hits=0,
        seconds=elapsed,stats=stats,forward=sum(b['batch_forward_sec'] for b in teacher.batches) if teacher else 0.,
        files={k:file_sha(folder/k) for k in files},reference_sha=file_sha(prev/'sealed.json')))
    return len(rows)


def reference(c):
    torch.set_num_threads(1)
    return one(c,False,None,generation_guard())


def worker(shard,n):
    configure_worker();guard=generation_guard();teacher=CurrentFrameTeacher(OUT/f'worker{shard}.sqlite')
    bins=[[] for _ in range(n)];loads=np.zeros(n)
    for c in sorted(sample(),key=lambda c:-c['logical_budget']):
        j=loads.argmin();bins[j].append(c);loads[j]+=c['logical_budget']+100
    for c in bins[shard]:
        print(c['pair'],c['evaluated_video'],one(c,True,teacher,guard),flush=True)
    if teacher.client:teacher.client.close()


def summary():
    from scripts.a800_face_stream25_report import official,hota
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_identity_witness_report import aggregates
    master=read(OUT/'before_GT.json');prior=read(PUBLIC/'face_chromatic_20261201.json')['results']['pilot']
    data={};rows=[];cost_rows=[]
    for p in sorted(prior):
        out={};bs={};cost={}
        for arm in ('reference','active'):
            ds=sorted(Path(k) for k in master if Path(k).parents[1].name==arm and Path(k).parent.name==p)
            parents=[d.name.rsplit('_c',1)[0] if p in ('C3','C4') else d.name for d in ds]
            ids,ix=np.unique(parents,return_inverse=True)
            w=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,ix]
            us=[read(d/'sealed.json') for d in ds]
            nums=Counter()
            for s in us:
                nums.update({k:s[k] for k in ['fresh','calls','switched','seconds','forward']})
                nums.update(s['changes'])
            cost[arm]=nums
            for k in ('ALL','HALF','COLOR','LEARN'):
                ts=[next(t for t in s['tasks'] if t['method']==k) for s in us]
                stats=np.stack([official([t]) for t in ts]);m=full_metrics(ts)
                assert abs(m['HOTA']-aggregates(ts))<1e-10
                tag=arm+'/'+k;out[tag]=m
                if p not in ('C2','C5') and len(ids)>2:bs[tag]=hota(np.einsum('ij,jkl->ikl',w,stats))
        assert abs(out['reference/COLOR']['HOTA']-prior[p]['metrics']['live/COLOR']['HOTA'])<1e-10
        cis={k:np.percentile(bs['active/'+k]-bs['reference/'+k],[2.5,97.5]).tolist() for k in ('COLOR','ALL','HALF','LEARN') if bs}
        kd=max(prior[p]['metrics'][k]['HOTA'] for k in ['SINGLE','FACE','POOLED'])
        rows.append([p,*[out[a+'/'+k]['HOTA'] for a in ('reference','active') for k in ('COLOR','ALL','LEARN')],kd,ci(cis.get('LEARN'))])
        cost_rows.append([p,cost['active']['fresh'],cost['active']['switched'],cost['reference']['trials'],cost['active']['trials']])
        data[p]=dict(metrics=out,intervals=cis,cost=cost,kd=kd)
    rows.append(['六方向等权',*[mean(x) for x in zip(*(r[1:8] for r in rows))],'—'])
    atomic_json(PUBLIC/'face_parent_gaze_20261201.json',dict(results=data,root=str(OUT),master=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_parent_gaze_report_20261201.md').write_text('\n\n'.join(['# 直接付费核查泛称增补的预定先导',
        table(['方向','原动作颜色','原动作全收','原动作校准','新动作颜色','新动作全收','新动作校准','同费最强 KD','同校准读出动作差 95% CI'],rows),
        table(['方向','新付费','替换末问','原动作有效复核','新动作有效复核'],cost_rows),
        '使用同一预定 20 个单元、相同帧时钟、逐视频相同总调用数。原动作由代码独立重现，真实新增的 3,204 个冻结老师回答缓存命中为 0。生成与预测封存发生在独立官方评测前，GT 打开为 0。先导与全量人群分开统计。区间按来源视频聚类，2,000 次、seed 0；KITTI 及先导视频数过少的方向只报点估计。'])+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['contract','reference','active','seal','evaluate','report'])
    ap.add_argument('--shard',type=int,default=0);ap.add_argument('--workers',type=int,default=6);a=ap.parse_args()
    if a.phase=='contract':
        from flex_uda.active.chromatic_evidence import observe
        img=np.full((40,40,3),75,np.uint8)
        hist=observe(img,np.array([[1,1,5,15],[8,2,5,16],[15,2,7,12]]))
        def run(n):
            rng=np.random.RandomState(17)
            g=VerifyingGaze(['basketball player','basketball player in red','referee'],rng.rand(3,4,64),None,
                active=True,reader=lambda f,tr:hist,batches=None)
            vals=[]
            for t in range(n):
                ts=np.arange(3)+t//2
                vals.append(g.step(t+1,ts,rng.rand(3,4),rng.rand(3,768),np.ones(3,bool),rng.randn(3,3),lambda q,k:(q+k+1)%2))
            return vals,g
        full,g=run(15);small,_=run(8)
        assert all(np.array_equal(x,y) for x,y in zip(full,small)) and g.count==len(g.forecasts)
    elif a.phase=='reference':
        with ProcessPoolExecutor(8) as w:assert sum(w.map(reference,sample()))==3204
    elif a.phase=='active':worker(a.shard,a.workers)
    elif a.phase=='seal':
        m={}
        for arm in ('reference','active'):
            for c in sample():
                d=OUT/arm/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
                for k,h in s['files'].items():assert file_sha(d/k)==h
                for t in s['tasks']:verify_predictions(Path(t['folder']))
                assert not s['GT_open_attempts'] and not s['cache_hits']
                m[str(d)]=file_sha(d/'sealed.json')
        atomic_json(OUT/'before_GT.json',m)
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        ts=[]
        for k,h in read(OUT/'before_GT.json').items():
            p=Path(k)/'sealed.json';assert file_sha(p)==h
            ts+=read(p)['tasks']
        atomic_json(OUT/'official_eval.json',evaluate_many(ts,max_workers=12))
    else:summary()

