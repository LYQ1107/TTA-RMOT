"""Buy paired later pixel observations without feeding the diagnostic answers to the student."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.special import expit

from flex_uda.active.delayed_gaze import TrackAge, DelayedGain, transported, value, contract
from flex_uda.a100.mechanism import metadata, margin_bank
from scripts.a800_face_membership_value import OUT as PREVIOUS, PAIRS, cases, read, file_sha, atomic_json, CurrentFrameTeacher, configure_worker, generation_guard, EXPECTED_WEIGHT_SHA
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_membership_cold import devices

OUT=PREVIOUS.parent/'face_delayed_gaze_20261201'
HORIZONS=(.25,1.,2.)


def coordinates():
    attempts=generation_guard()
    master=read(PREVIOUS/'before_GT.json')
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        src=PREVIOUS/'ORIGINAL'/p/v
        assert file_sha(src/'sealed.json')==master['units'][str(src)]
        s=read(src/'sealed.json');f=src/'actions.json'
        assert file_sha(f)==s['files'][f.name]
        frames={}
        for event in read(f):frames.setdefault(str(event['frame_id']),[event['query_id'],event['track_id']])
        d=OUT/'coordinates'/p;d.mkdir(parents=True,exist_ok=True)
        atomic_json(d/(v+'.json'),frames)
    assert not attempts


def study(c,teacher,guard):
    p,v,target=c['pair'],c['evaluated_video'],c['target']
    folder=OUT/'panel'/p/v;folder.mkdir(parents=True,exist_ok=True)
    seal=folder/'sealed.json'
    if seal.exists():
        s=read(seal);assert all(file_sha(folder/k)==h for k,h in s['files'].items())
        return
    started=time.perf_counter()
    clock_file=OUT/'coordinates'/p/(v+'.json');clock=read(clock_file)
    assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
    queries=read(Path(c['temporal_queries']))['queries']
    query_ids={e['query_id']:i for i,e in enumerate(queries)}
    md=metadata(target);bank=md['videos'][v];obs=np.asarray(bank['observations'])
    episodes=[e for e in md['episodes'] if e['video_id']==v]
    assert list(query_ids)==[e['expression_id'] for e in episodes]
    native=margin_bank(target,PAIRS[p][0])
    fps=FPS[target];delay=[int(np.floor(fps*h+.5)) for h in HORIZONS]
    history=[];spec=dict(target=target,video_id=v,image_root=bank['image_root'],observations=history,image_offset=0,
        extension='.jpg' if target=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])
    groups=defaultdict(list)
    for j,(f,tr) in enumerate(obs):groups[int(f)].append(j)
    watch=defaultdict(list);memory=TrackAge();states=[DelayedGain() for _ in delay]
    anchors=[];observed=[];physical=0;forward=0.;peak=0;tokens=0;files={}
    for frame,indices in sorted(groups.items()):
        ix=np.asarray(indices)
        tracks=obs[ix,1];where={int(tr):k for k,tr in enumerate(tracks)}
        ages=memory.observe(frame,tracks)
        boxes=[list(map(float,bank['lines'][j].split(',')[2:6])) for j in indices]
        history.extend(dict(frame_id=frame,track_id=int(tr),bbox_xywh=box) for tr,box in zip(tracks,boxes))
        events=[]
        if str(frame) in clock and len(tracks)>1 and len(anchors)<3 and (not anchors or frame-anchors[-1]['frame']>=2*fps):
            qid,tr=clock[str(frame)];q=query_ids[qid];old=where[tr]
            scores=expit(native[episodes[q]['start']+ix].astype(float))
            u=value(scores,ages,fps)
            alt=min((k for k in range(len(tracks)) if k!=old),key=lambda k:(-u[k],tracks[k]))
            owner=len(anchors);anchors.append(dict(frame=frame,q=q,query=qid))
            for role,k in [('original',old),('alternative',alt)]:
                track=int(tracks[k])
                record=dict(anchor=owner,role=role,frame=frame,q=q,track=track,base=float(scores[k]),
                            age=int(ages[k]),utility=float(u[k]),h=-1)
                events.append(record)
        for initial,h in watch.pop(frame,[]):
            track=initial['track']
            if track not in where:continue
            q=initial['q'];j=indices[where[track]]
            base=float(expit(float(native[episodes[q]['start']+j])))
            d=initial['answer']-initial['base'];gain=states[h].gain
            events.append(dict(anchor=initial['anchor'],role=initial['role'],frame=frame,q=q,track=track,h=h,
                base=base,hold=initial['answer'],innovation=d,gain=gain,full=float(transported(base,d,1.)),
                online=float(transported(base,d,gain))))
        if events:
            before=folder/f'forecast_{frame}.json';atomic_json(before,events);files[before.name]=file_sha(before)
            wanted=list(dict.fromkeys((r['q'],r['track']) for r in events))
            answers={};batches=[]
            for j in range(0,len(wanted),4):
                keys=wanted[j:j+4]
                req=[dict(target=target,video_id=v,frame_id=frame,track_id=tr,query_id=queries[q]['query_id'],
                    query_text=queries[q]['query_text'],view=queries[q]['view']) for q,tr in keys]
                raw=teacher.ask(spec,req);physical+=len(raw);forward+=raw[0]['batch_forward_seconds']
                peak=max(peak,raw[0]['allocated_peak_bytes'])
                assert all(not r['cache_hit'] and max(r['clip']['causal_frames'])<=frame for r in raw)
                tokens+=sum(r['visual_tokens'] for r in raw)
                batches.append([dict(key=r['request_id'],logits=[r['yes_logit'],r['no_logit']],p=r['yes_probability'],
                    clip=r['clip'],tokens=r['visual_tokens']) for r in raw])
                answers.update({k:(r['yes_probability'],r['request_id']) for k,r in zip(keys,raw,strict=True)})
            for r in events:
                r['answer'],r['key']=answers[r['q'],r['track']]
                if r['h']==-1:
                    for h,dt in enumerate(delay):watch[frame+dt].append((r,h))
                else:states[r['h']].observe(r['innovation'],r['base'],r['answer'])
            path=folder/f'answers_{frame}.json';atomic_json(path,batches);files[path.name]=file_sha(path)
            observed.extend(events)
        if len(anchors)==3 and frame>=anchors[-1]['frame']+max(delay):break
    f=folder/'panel.json';atomic_json(f,dict(anchors=anchors,events=observed));files[f.name]=file_sha(f)
    assert not guard
    atomic_json(seal,dict(pair=p,video=v,anchors=len(anchors),queries=len(queries),calls=physical,seconds=time.perf_counter()-started,
        forward_seconds=forward,peak_bytes=peak,tokens=tokens,coordinate_sha=file_sha(clock_file),files=files,
        GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA,cache_hits=0))


def worker(shard,n):
    configure_worker();guard=generation_guard();OUT.mkdir(parents=True,exist_ok=True)
    teacher=CurrentFrameTeacher(OUT/f'panel{shard}.sqlite')
    for c in sorted(cases(),key=lambda c:(c['evaluated_video'],c['pair']))[shard::n]:study(c,teacher,guard)
    if teacher.client:teacher.client.close()


def admit():
    snap=devices();cards=[]
    for row in snap['cards']:
        n,uid,free,util=row.split(', ')
        if int(free)>25000:cards.append((sum(a.startswith(uid+',') for a in snap['apps']),int(util),-int(free),n))
    return [r[-1] for r in sorted(cards)],snap


def launch():
    contract();coordinates()
    gpus,snap=admit();assert gpus
    log=OUT/'logs';log.mkdir(exist_ok=True)
    atomic_json(log/'panel_admission.json',dict(cards=gpus,snapshot=snap,limit=.16))
    def run(item):
        i,gpu=item
        with (log/f'panel{i}.log').open('w') as f:
            subprocess.run([sys.executable,'-m','scripts.a800_face_delayed_panel','worker','--shard',str(i),'--workers',str(len(gpus))],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(gpus)) as pool:list(pool.map(run,enumerate(gpus)))
    seals={};nq=0
    for c in cases():
        d=OUT/'panel'/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
        assert all(file_sha(d/k)==h for k,h in s['files'].items()) and not s['GT_open_attempts']
        seals[str(d)]=file_sha(d/'sealed.json');nq+=s['queries']
    assert len(seals)==148 and nq==3506
    atomic_json(OUT/'panel_before_GT.json',dict(units=seals,available_queries=nq,GT_open_attempts=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=['launch','worker','contract'])
    ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.cmd=='worker':worker(a.shard,a.workers)
    elif a.cmd=='contract':contract()
    else:launch()

