"""Apply only count evidence observable on the original paid double-fixation stream."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
import numpy as np
from scripts.a800_face_delayed_aligned import PREVIOUS,PAIRS,read,file_sha,atomic_json,metadata,margin_bank,subset_metadata,cases,mask_from_seal,seal_mask,verify_predictions,generation_guard
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_shared_scene_report import task,metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table,ci

OUT=PREVIOUS.parent/'face_paid_pair_count_20261201'
NAMES=('PAID_LOCAL','SCENE_FIXED','SCENE_VERIFIED')


def top_count(selected,margins,tracks,k):
    order=np.lexsort((tracks,-margins,-np.asarray(selected,dtype=int)))
    bits=np.zeros(len(tracks),bool);bits[order[:k]]=True
    return bits


def run(c):
    g=generation_guard();start=time.perf_counter()
    p,v,t=c['pair'],c['evaluated_video'],c['target'];src=PREVIOUS/'online'/'B0'/p/v;d=OUT/p/v
    if (d/'sealed.json').exists():
        s=read(d/'sealed.json')
        for x in s['tasks']:verify_predictions(x['folder'])
        return str(d),file_sha(d/'sealed.json'),s['tasks']
    prior=read(src/'sealed.json');assert file_sha(src/'actions.json')==prior['files']['actions.json']
    md=subset_metadata(t,v);eps=[e for e in metadata(t)['episodes'] if e['video_id']==v];scores=margin_bank(t,PAIRS[p][0])
    marg=np.stack([scores[e['start']:e['stop']] for e in eps]);qix={e['expression_id']:i for i,e in enumerate(eps)}
    obs=np.asarray(md['videos'][v]['observations']);vis=mask_from_seal(src/'VISUAL',md)
    masks={k:vis.copy() for k in NAMES};frames=defaultdict(list);paid=defaultdict(lambda:defaultdict(list))
    for j,(f,tr) in enumerate(obs):frames[f].append(j)
    for a in read(src/'actions.json'):
        assert max(a['causal_frames'])<=a['frame_id']
        paid[a['frame_id']][qix[a['query_id']]].append((a['track_id'],float(a['probability'])))
    num=0.;den=1.;last={};cnt=Counter();trace=[]
    for f,ix in sorted(frames.items()):
        ix=np.asarray(ix);tracks=obs[ix,1];where=dict(zip(tracks,range(len(ix))));gain=float(np.clip(num/den,0,1))
        for q,(when,delta,_) in last.items():
            assert when<f
            selected=vis[q,ix];k=selected.sum();cnt['available_query_frames']+=1;cnt['supported_rows']+=len(ix)
            for method,w in (('SCENE_FIXED',1.),('SCENE_VERIFIED',gain)):
                n=int(np.clip(np.floor(k+w*delta+.5),0,len(ix)))
                if n!=k:masks[method][q,ix]=top_count(selected,marg[q,ix],tracks,n)
        update={};verified=[]
        for q,answers in paid.get(f,{}).items():
            donors=set();deltas=[]
            for j in range(0,len(answers)-1,2):
                a,b=answers[j:j+2];assert a[0]!=b[0]
                who={a[0],b[0]};indices=ix[[where[a[0]],where[b[0]]]]
                old=vis[q,indices];mu=a[1]+b[1];delta=mu-int(old.sum());deltas.append(delta);donors.update(who);cnt['pairs']+=1
                masks['PAID_LOCAL'][q,indices]=top_count(old,marg[q,indices],obs[indices,1],int(np.floor(mu+.5)))
                if q in last and not (last[q][2]&who):
                    verified.append((last[q][1],delta))
                    trace.append(dict(frame=int(f),q=int(q),previous=int(last[q][0]),predicted=last[q][1],actual=delta,gain_before=gain))
            if deltas:update[q]=(f,float(np.mean(deltas)),donors)
        for x,y in verified:num+=x*y;den+=x*x
        last.update(update)
    ts=[]
    for name,m in masks.items():
        f=d/name;seal_mask(f,md,m.ravel(),target=t,model=PAIRS[p][0],method=name,GT_open_attempts=len(g))
        ts.append(dict(pair=p,video=v,method=name,folder=str(f)));cnt[name+'_changes']=int(np.count_nonzero(vis!=m))
    assert not g
    log=d/'prequential_pairs.json';atomic_json(log,trace)
    cnt.update(paid=prior['original_calls'],verified=len(trace),seconds=time.perf_counter()-start)
    atomic_json(d/'sealed.json',dict(tasks=ts,GT_open_attempts=0,cost=dict(cnt),new_calls=0,source=file_sha(src/'sealed.json'),feedback_sha=file_sha(log)))
    return str(d),file_sha(d/'sealed.json'),ts


def report():
    ma=read(OUT/'before_GT.json');evaluation=read(OUT/'eval.json');assert len(ma['units'])==148
    assert all(file_sha(Path(k)/'sealed.json')==s for k,s in ma['units'].items())
    prev=read(PUBLIC/'face_delayed_aligned_20261201.json')['results'];data={};rows=[];cost=[];cis=[]
    for p in PAIRS:
        vs=prev[p]['videos'];ds=[OUT/p/v for v in vs]
        ids,idx=np.unique([v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vs],return_inverse=True)
        picks=np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)));w=np.eye(len(ids))[picks].sum(1)[:,idx]
        ms={};bs={}
        for k in ('VISUAL',*NAMES):
            loc=[PREVIOUS/'online'/'B0'/p/v for v in vs] if k=='VISUAL' else ds
            ts=[task(d,k) for d in loc];ms[k]=metrics(ts)
            z=np.stack([official([t]) for t in ts]);ms[k]['per_video']=hota(z).tolist()
            if len(ids)>4:bs[k]=hota(np.einsum('nv,vij->nij',w,z))
        intervals={k:np.percentile(bs[k]-bs['VISUAL'],[2.5,97.5]).tolist() for k in NAMES} if bs else {}
        counter=Counter()
        for d in ds:counter.update(read(d/'sealed.json')['cost'])
        h=[ms[k]['HOTA'] for k in ('VISUAL',*NAMES)];kd=prev[p]['controls'];m=max(z for k,z in kd.items() if k.startswith('25/'));full=max(z for k,z in kd.items() if k.startswith('100/'))
        rows.append([p,*h,m,full,h[-1]-h[0],h[-1]-m,h[-1]-full])
        cost.append([p,*[counter[k] for k in ('paid','pairs','verified','available_query_frames','supported_rows','PAID_LOCAL_changes','SCENE_FIXED_changes','SCENE_VERIFIED_changes','seconds')]])
        cis.append([p,*[ci(intervals.get(k)) for k in NAMES]])
        data[p]=dict(videos=vs,metrics=ms,CIs=intervals,cost=dict(counter),controls=kd)
    rows.append(['六方向等权',*np.mean([r[1:] for r in rows],0).tolist()])
    atomic_json(PUBLIC/'face_paid_pair_count_20261201.json',dict(results=data,seal=file_sha(OUT/'before_GT.json'),official=evaluation,root=str(OUT)))
    sections=['# 真实原付费时钟下的双人数量修正',table(['方向','原 V','当帧双人局部','上一双人传播','付费复核传播','同费最强','满费最强','复核减 V','复核减同费','复核减满费'],rows),
        table(['方向','真实方法预算','同帧双人','历史预测遇到两名其他人','受支持查询–帧','受支持行','局部改行','固定传播改行','复核传播改行','循环秒'],cost),
        table(['方向','局部减原 95% CI','固定传播减原 95% CI','复核传播减原 95% CI'],cis),
        '同一源视频的 Sports 片段按源视频聚类。完整预测先封存后独立官方评测。真实问答来自逐帧核对的原注视时钟，新增调用为零。这里检验固定选题下改变人数的效果；没有从诊断探针借用问答，也没有实测新读出的冷启动加速。[机器表](face_paid_pair_count_20261201.json)']
    (PUBLIC/'face_paid_pair_count_20261201.md').write_text('\n\n'.join(sections)+'\n')
    print(sections[1],flush=True)


if __name__=='__main__':
    import sys
    if len(sys.argv)>1 and sys.argv[1]=='report':report()
    else:
        x=np.array([0,1,0],bool);assert np.array_equal(top_count(x,np.zeros(3),np.arange(3),1),x)
        with ProcessPoolExecutor(8) as pool:out=list(pool.map(run,cases()))
        tasks=[t for _,_,ts in out for t in ts]
        assert len(tasks)==444 and sum(read(Path(d)/'sealed.json')['cost']['paid'] for d,_,_ in out)==14038
        assert sum(read(Path(d)/'sealed.json')['cost'].get('pairs',0) for d,_,_ in out)==1291
        atomic_json(OUT/'before_GT.json',dict(tasks=tasks,units={d:h for d,h,_ in out},GT_open_attempts=0))
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        atomic_json(OUT/'eval.json',evaluate_many(tasks,max_workers=10))
