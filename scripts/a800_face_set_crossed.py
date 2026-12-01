"""Cross selected gaze and posterior weights on the same two physical candidates."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from flex_uda.active.set_decision import inspect_candidate,observe
from scripts.a800_face_set_decision import OUT as PREVIOUS,HISTORY,PAIRS,PUBLIC,read,file_sha,atomic_json,generation_guard,mask_from_seal,subset_metadata,metadata,margin_bank,cases,table

OUT=PREVIOUS.parent/'face_set_crossed_20261201'
NAMES=('FIXED','RECURSIVE')


def one(c):
    guard=generation_guard()
    pair,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/pair/v;d.mkdir(parents=True,exist_ok=True)
    src=PREVIOUS/pair/v
    assert read(src/'sealed.json')['sha']==file_sha(src/'forecasts.json')
    md=subset_metadata(t,v);obs=np.asarray(md['videos'][v]['observations'])
    native=margin_bank(t,PAIRS[pair][0]);starts=[a['start'] for a in metadata(t)['episodes'] if a['video_id']==v]
    visual=mask_from_seal(HISTORY/'online'/'B0'/pair/v/'VISUAL',md)
    frame_groups=defaultdict(list);jobs=defaultdict(list)
    for j,(f,tr) in enumerate(obs):frame_groups[f].append(j)
    for r in read(src/'forecasts.json'):jobs[r['frame']].append(r)
    previous={};out=[]
    for f,ix in sorted(frame_groups.items()):
        ix=np.asarray(ix);tr=obs[ix,1];cols={int(track):j for j,track in enumerate(tr)}
        for item in jobs.get(f,[]):
            models=item['models'];q=item['q'];base=models['FIXED']
            physical=[base['asked'],base['held']]
            if base['slot']==1:physical.reverse()
            ids=[cols[track] for track in physical]
            raw=expit(np.asarray(native[starts[q]+ix],float)).clip(1e-8,1-1e-8)
            past=np.array([.2+.6*visual[q,previous[tau]] if tau in previous else raw[j] for j,tau in enumerate(tr)])
            comp=np.stack([raw,past])
            forecast={}
            for inference,record in models.items():
                w=np.array([1-record['weight'],record['weight']])
                values=[inspect_candidate(w,comp,ids[j],ids[1-j])[0] for j in (0,1)]
                chosen=min((0,1),key=lambda j:(-values[j],physical[j]))
                assert chosen==record['slot'] and physical[chosen]==record['asked']
                assert abs(values[chosen]-record['expected'])<1e-12
                forecast[inference+'/PRIOR']=(w@comp[:,ids]).tolist()
                for gaze,action in models.items():
                    j=cols[action['asked']]
                    prob=action['answer']
                    after=np.zeros(2)
                    for yes,weight in ((False,1-prob),(True,prob)):
                        post,partial,_=observe(w,comp,j,yes)
                        after+=weight*(post@partial[:,ids])
                    if gaze==inference:
                        assert abs(after[1-record['slot']]-record['posterior'])<1e-12
                    forecast[inference+'/'+gaze]=after.tolist()
            out.append(dict(frame=int(f),q=q,tracks=physical,scores=forecast))
        previous={int(obs[j,1]):j for j in ix}
    assert not guard
    atomic_json(d/'forecasts.json',out)
    atomic_json(d/'sealed.json',dict(sha=file_sha(d/'forecasts.json'),prior=file_sha(src/'sealed.json'),
        GT_open_attempts=0,new_teacher_calls=0))
    return str(d),file_sha(d/'sealed.json')


def measure(c):
    from scripts.a800_face_delayed_diagnose import Truth
    pair,v,t=c['pair'],c['evaluated_video'],c['target'];d=OUT/pair/v
    rows=read(d/'forecasts.json');assert file_sha(d/'forecasts.json')==read(d/'sealed.json')['sha']
    truth=Truth(t,v) if rows else None
    errors=defaultdict(float)
    for row in rows:
        matched=truth.matches(row['q'],row['frame'])
        expected=np.array([tr in matched for tr in row['tracks']])
        for key,p in row['scores'].items():errors[key]+=float(((np.asarray(p)-expected)**2).sum())
    return v,(2*len(rows),dict(errors))


def main(mode):
    sample=cases();master=OUT/'before_GT.json'
    if mode=='generate':
        with ProcessPoolExecutor(10) as pool:seals=dict(pool.map(one,sample))
        assert len(seals)==148
        atomic_json(master,dict(seals=seals,new_teacher_calls=0,GT_open_attempts=0))
        return
    assert all(file_sha(Path(d)/'sealed.json')==s for d,s in read(master)['seals'].items())
    rows=[];results={}
    keys=[a+'/'+b for a in NAMES for b in ('PRIOR',*NAMES)]
    contrasts=[('FIXED/RECURSIVE','FIXED/FIXED'),('RECURSIVE/FIXED','FIXED/FIXED'),('RECURSIVE/RECURSIVE','FIXED/FIXED')]
    diffs=[]
    for pair in PAIRS:
        with ProcessPoolExecutor(8) as pool:by=dict(pool.map(measure,[c for c in sample if c['pair']==pair]))
        vids=sorted(by)
        count=np.array([by[v][0] for v in vids]);errors={k:np.array([by[v][1].get(k,0) for v in vids]) for k in keys}
        scores={k:float(s.sum()/count.sum()) for k,s in errors.items()}
        rows.append([pair,int(count.sum()//2),*[scores[k] for k in keys]])
        labels,idx=np.unique([v.rsplit('_c',1)[0] if pair in ('C3','C4') else v for v in vids],return_inverse=True)
        w=np.eye(len(labels))[np.random.RandomState(0).randint(len(labels),size=(2000,len(labels)))].sum(1)[:,idx]
        denom=w@count;ok=denom>0
        comparisons={}
        for l,r in contrasts:
            delta=scores[l]-scores[r]
            intervals=np.percentile((w[ok]@(errors[l]-errors[r]))/denom[ok],[2.5,97.5]).tolist() if pair not in ('C2','C5') else None
            diffs.append([pair,l+' − '+r,delta,*intervals] if intervals else [pair,l+' − '+r,delta,'—','—'])
            comparisons[l+' minus '+r]=dict(delta=delta,ci=intervals)
        results[pair]=dict(scores=scores,comparisons=comparisons,units=by)
    assert sum(x[1] for x in rows)==1291
    stem=PUBLIC/'face_set_crossed_20261201'
    atomic_json(stem.with_suffix('.json'),dict(results=results,seal=file_sha(master),new_teacher_calls=0))
    stem.with_suffix('.md').write_text('\n\n'.join(['# 让所有注视策略对同样的两个人负责',
        '每对的固定和递归选题使用各自原先提交的目标，相同输入重算逐项复现。以下的 GT Brier 同时评分两人，越低越好。列名依次为解释权重 / 注视位置，PRIOR 为两人问前预报。',
        table(['方向','双人对',*keys],rows),table(['方向','比较','Brier差','95%下限','95%上限'],[[p,tag,*[format(x,'+.5f') if isinstance(x,float) else x for x in values]] for p,tag,*values in diffs]),
        '两人均有已付费原答，每个反事实只向推断器透露其中一个回答。置信区间按来源视频聚类 2,000 次，seed 0；仅对有双人对的重采样计算比率，KITTI 仅有四个视频。原时钟回放，全视频闭环和官方 HOTA 需独立检验。','[预注册](face_set_crossed_protocol_20261201.md) · [真实留出回答](face_set_decision_20261201.md)'])+'\n')
    print(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['generate','audit'])
    main(ap.parse_args().mode)

