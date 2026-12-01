"""Refresh the actual frozen student intermittently and track which computations remain."""
import argparse
import os
import subprocess
from pathlib import Path
import time
import numpy as np
import torch
from scripts.a800_face_set_public_inputs import OUT as FULL, VIDEO, VENDOR, multidomain_kitti_scores, multidomain_sports_smoke
from flex_uda.a100.runtime import load_student
from flex_uda.a100.mechanism import PAIRS,metadata,generation_guard
from scripts.presence_export_target import export_video
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from scripts.a800_face_set_public_inputs import read_receipt as read
from scripts.a800_face_measurement_tables import table

OUT=FULL.parent/'face_student_refresh_20261201'


def devices():
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True).splitlines()


def schedule(obs):
    chosen=[]
    previous=set()
    previous_time=None
    since=0
    for f in np.unique(obs[:,0]):
        current=set(map(int,obs[obs[:,0]==f,1]))
        since+=1
        if f!=previous_time or current-previous or since==4:
            chosen.append(int(f));since=0
        previous=current;previous_time=int(f)+1
    return chosen


def score(p):
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.20)
    guard=generation_guard()
    v=VIDEO[p];m,t=PAIRS[p]
    d=OUT/p;d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').is_file():return
    md=metadata(t)
    obs=np.array(md['videos'][v]['observations'])
    multidomain_kitti_scores.VENDOR=VENDOR
    multidomain_sports_smoke.VENDOR=VENDOR
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    assert read(FULL/p/'raw_cost.json')['gpu']==gpu
    before=devices()
    timer=d/'timing.json'
    folder=d/'export'/'videos'/v
    if not timer.exists():
        assert not (folder/'seal.json').exists()
        begin=time.perf_counter();chosen=schedule(obs)
        dev=torch.device('cuda:0')
        net,tok,transform,receipt=load_student(d/'student',dev,model_name=m,target=t)
        model_loaded=time.perf_counter()
        sparse=export_video(net,tok,transform,dev,md,v,t,m,d/'export',None,False,frame_ids=chosen)
        torch.cuda.synchronize()
        wall=time.perf_counter()-begin
        del net
        atomic_json(timer,dict(wall_s=wall,load_s=model_loaded-begin,gpu=gpu,checkpoint=receipt,
                                before=before,after=devices(),active_frames=chosen,
                                cache=sparse['cache'],seal=file_sha(folder/'seal.json')))
    timing=read(timer);chosen=timing['active_frames']
    assert file_sha(folder/'seal.json')==timing['seal']
    reference=FULL/p/'export'/'videos'/v
    info=read(reference/'metadata.json')
    assert [q['expression_id'] for q in info['queries']]==[q['expression_id'] for q in read(folder/'metadata.json')['queries']]
    np.testing.assert_array_equal(obs,np.load(reference/'observations.npy'))
    dense=np.load(reference/'margin.npy').reshape(len(info['queries']),len(obs))
    selected=np.isin(obs[:,0],chosen)
    so=np.load(folder/'observations.npy')
    np.testing.assert_array_equal(obs[selected],so)
    scores=np.load(folder/'margin.npy').reshape(len(info['queries']),-1)
    source_idx={tuple(x):i for i,x in enumerate(so)}
    prior={};previous=None
    filled=np.empty_like(dense)
    for f in np.unique(obs[:,0]):
        ix=np.flatnonzero(obs[:,0]==f)
        if previous!=f-1:prior={}
        if f in chosen:prior={int(obs[i,1]):source_idx[tuple(obs[i])] for i in ix}
        prior={int(obs[i,1]):prior[int(obs[i,1])] for i in ix}
        rows=np.array([prior[int(tr)] for tr in obs[ix,1]])
        assert np.all(so[rows,0]<=f) and np.array_equal(so[rows,1],obs[ix,1])
        filled[:,ix]=scores[:,rows]
        previous=f
    assert not guard
    md1=subset_metadata(t,v)
    tasks=[]
    for name,values in [('DENSE',dense),('HELD',filled)]:
        dst=d/name;dst.mkdir(exist_ok=True)
        seal_mask(dst,md1,(values>0).ravel(),target=t,model=m,method=name,GT_open_attempts=len(guard))
        verify_predictions(dst)
        tasks.append(dict(folder=str(dst),video=v,pair=p,method=name))
    dense_truth=read(reference/'seal.json')
    atomic_json(d/'sealed.json',dict(tasks=tasks,timing=timing,dense_time=read(FULL/p/'raw_cost.json')['wall_seconds'],
        frames=len(np.unique(obs[:,0])),refresh_frames=len(chosen),changed_rows=int(np.sum((filled>0)!=(dense>0))),
        refresh_margin_max_abs=float(np.max(np.abs(scores-dense[:,selected]))),rows=int(filled.size),
        full_backbone_calls=dense_truth['cache']['backbone_calls'],GT_open_attempts=len(guard)))


def evaluate():
    from scripts.a800_face_shared_scene_report import metrics,PUBLIC
    ss={p:read(OUT/p/'sealed.json') for p in VIDEO}
    tasks=[t for s in ss.values() for t in s['tasks']]
    for t in tasks:verify_predictions(Path(t['folder']))
    atomic_json(OUT/'before_GT.json',{p:file_sha(OUT/p/'sealed.json') for p in VIDEO})
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=3))
    data={};rows=[]
    for p,s in ss.items():
        a,b=(metrics([t]) for t in s['tasks'])
        timer=s['timing']
        rows.append([p,s['frames'],s['refresh_frames'],s['full_backbone_calls'],timer['cache']['backbone_calls'],
                     s['dense_time'],timer['wall_s'],s['dense_time']/timer['wall_s'],a['HOTA'],b['HOTA'],b['HOTA']-a['HOTA'],s['changed_rows']])
        data[p]=dict(dense=a,held=b,**s)
    atomic_json(PUBLIC/'face_student_refresh_20261201.json',data)
    (PUBLIC/'face_student_refresh_20261201.md').write_text('# 跳过部分学生刷新，能省多少真实计算\n\n'+table(
        ['方向','有候选帧','刷新帧','全量 backbone 调用','跳帧 backbone 调用','全量秒','跳帧秒','倍率','原生 HOTA','持有 HOTA','差值','改变的行数'],rows)+
        '\n\n各方向两项都从原图及同一源 checkpoint 开始，在同一张物理卡上执行，保留并发负载；耗时包含学生加载和特征导出。单帧查询的短时历史仍需读取先前图像。三个域各测一个预先固定的视频。此表的 HOTA 评估原生 margin>0；教师、注视和适配的总加速需要另行端到端验证。[预注册](face_student_refresh_protocol_20261201.md)\n')
    print(rows,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=[*VIDEO,'evaluate']);a=ap.parse_args()
    if a.mode=='evaluate':evaluate()
    else:score(a.mode)
