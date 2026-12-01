"""Three frozen-student-only visual probes and independent, empty-cache timings."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from scripts.a800_face_set_online import (SetGaze, Reader, OUT as FULL, Teacher, read, stream, cases, file_sha,
    configure_worker, generation_guard, PAIRS, subset_metadata, seal_mask, verify_predictions, atomic_json)
from scripts.a800_face_shared_scene_report import PUBLIC, metrics
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_membership_cold import one as timed, prepare, devices
from scripts.a800_face_identity_witness import CurrentPCD
from scripts.a800_face_measurement_tables import table

OUT=FULL.parent/'face_set_checks_20261201'
TARGETS=('C1','C2','C3')
TIMED=('RECURSIVE','SINGLE','FACE')


def cores():
    return [c for c in cases() if c['pair'] in TARGETS and c['evaluated_video']==CORE[c['target']]]


def build(c,*args):
    return SetGaze(*args,reader=Reader(c),arm='RECURSIVE')


def student_features(c):
    target,v=c['target'],c['evaluated_video']
    md=subset_metadata(target,v)
    queries=[q['expression_id'] for q in md['episodes']]
    pcd=CurrentPCD(c['pair'],v,queries)
    obs=np.asarray(md['videos'][v]['observations'])
    folder=OUT/'student'/c['pair']/target/v
    folder.mkdir(parents=True,exist_ok=True)
    files=('features.npy','observations.npy','valid.npy')
    if (folder/'sealed.json').exists():
        assert all(file_sha(folder/k)==val for k,val in read(folder/'sealed.json').items())
        return
    values=np.empty((len(obs),768),dtype=np.float32)
    for frame in np.unique(obs[:,0]):
        idx=np.flatnonzero(obs[:,0]==frame)
        values[idx]=pcd.frame(int(frame),obs[idx,1]).mean(0,dtype=np.float64)
    assert np.isfinite(values).all()
    np.save(folder/files[0],values)
    np.save(folder/files[1],obs)
    np.save(folder/files[2],np.any(values!=0,axis=1))
    atomic_json(folder/'sealed.json',{name:file_sha(folder/name) for name in files})


def probe():
    configure_worker()
    guard=generation_guard()
    for c in cores():
        p,v=c['pair'],c['evaluated_video']
        d=OUT/'probe'/p/v
        if (d/'sealed.json').exists():continue
        d.mkdir(parents=True,exist_ok=True)
        student_features(c)
        teacher=Teacher(d/'fresh.sqlite')
        teacher.begin(d)
        start=time.perf_counter()
        scores,paid,stats=stream(c,teacher,d,ranker_class=lambda *args:build(c,*args),
            feature_root=OUT/'student'/p,external_budget=False)
        seconds=time.perf_counter()-start
        assert all(max(row['causal_frames'])<=row['frame_id'] for row in paid)
        teacher.client.close()
        md=subset_metadata(c['target'],v)
        pred=d/'MEMORY'
        pred.mkdir(exist_ok=True)
        seal_mask(pred,md,(scores>0).ravel(),target=c['target'],model=PAIRS[p][0],method='MEMORY',GT_open_attempts=len(guard))
        atomic_json(d/'actions.json',paid)
        assert not guard
        atomic_json(d/'sealed.json',dict(task=dict(pair=p,video=v,folder=str(pred),method='MEMORY'),
            actions=file_sha(d/'actions.json'),calls=len(paid),hits=sum(x['cache_hit'] for x in paid),seconds=seconds,
            fit=stats['adapt_and_emit_sec'],generation_gt_attempts=len(guard)))
        print(p,'student-only sealed',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_membership_value import mask_from_seal
    tasks=[]; seals={}
    for c in cores():
        p,v=c['pair'],c['evaluated_video']
        path=OUT/'probe'/p/v
        s=read(path/'sealed.json')
        assert file_sha(path/'actions.json')==s['actions']
        verify_predictions(Path(s['task']['folder']))
        seals[p]=file_sha(path/'sealed.json')
        tasks.append(s['task'])
    atomic_json(OUT/'before_GT.json',seals)
    evaluate_many(tasks,max_workers=3)
    rows=[];details={}
    for job in tasks:
        p,v=job['pair'],job['video']
        old=FULL/'RECURSIVE'/p/v
        d=Path(job['folder']).parent
        ref=next(t for t in read(old/'sealed.json')['tasks'] if t['method']=='MEMORY')
        md=subset_metadata(PAIRS[p][1],v)
        a,b=(mask_from_seal(Path(t['folder']),md) for t in (ref,job))
        x,y=(read(path/'actions.json') for path in (old,d))
        assert len(x)==len(y) and [r['frame_id'] for r in x]==[r['frame_id'] for r in y]
        changes=sum(u['key']!=w['key'] for u,w in zip(x,y))
        orig,new=metrics([ref]),metrics([job])
        add=int(np.sum(b&~a));drop=int(np.sum(a&~b))
        rows.append([p,v,orig['HOTA'],new['HOTA'],new['HOTA']-orig['HOTA'],len(y),changes,add,drop])
        details[p]=dict(original=orig,student=new,added=add,removed=drop,calls=len(y),changed_actions=changes,seal=seals[p])
    atomic_json(PUBLIC/'face_set_student_20261201.json',details)
    (PUBLIC/'face_set_student_20261201.md').write_text('# 仅用冻结 FlexHook 的外观输入\n\n'+
        table(['方向','视频','DINO 公用外观','FlexHook PCD','差值','问数','换问题','新增行','删除行'],rows)+
        '\n\n教师仍为冻结的 Qwen3-VL-2B。表中每行只代表一个视频。GT 在三个新预测全部封存后供官方评测使用。[口径](face_set_transfer_20261201.md)\n')


def cold():
    prepare(OUT)
    for j,p in enumerate(TARGETS):
        for arm in TIMED[j:]+TIMED[:j]:
            parent=OUT/'timing'/p/arm
            parent.mkdir(parents=True,exist_ok=True)
            if list(parent.glob('*/timing.json')):continue
            snap=devices()
            gpu=os.environ['CUDA_VISIBLE_DEVICES']
            row=next(r.split(', ') for r in snap['cards'] if r.split(', ')[0]==gpu)
            if int(row[2])<16000:raise RuntimeError('insufficient free memory on timing card')
            path=parent/str(time.time_ns())
            with (parent/(path.name+'.log')).open('w') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_set_checks','timed',p,arm,str(path)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
            print('timed',p,arm,flush=True)
    rows=[];details={}
    for p in TARGETS:
        group={a:read(next((OUT/'timing'/p/a).glob('*/timing.json'))) for a in TIMED}
        details[p]=group
        for a,t in group.items():
            rows.append([p,a,t['calls'],t['hits'],t['max_batch'],t['fit_s'],t['wall_s'],t['wall_s']/group['RECURSIVE']['wall_s'],t['changed_predictions']])
    atomic_json(PUBLIC/'face_set_cold_20261201.json',details)
    (PUBLIC/'face_set_cold_20261201.md').write_text('# 同卡 A800 实测，25% 递归注视与 100% 蒸馏\n\n'+
        table(['方向','方案','实问','缓存命中','最大实批','适配秒','含加载墙钟秒','相对主方案耗时','复跑不同预测行'],rows)+
        '\n\n该墙钟覆盖已准备的学生输入到输出，含教师加载、实际图像解码与新的教师前向。公共学生特征预计算；这些倍率不能直接用作原始图像到最终预测的加速比。KD 每次重新训练 4,800 步，使用全部 9,352 维。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('step',choices=['probe','evaluate','cold','timed'])
    ap.add_argument('other',nargs='*')
    args=ap.parse_args()
    if args.step=='timed':
        p,a,path=args.other
        timed(p,a,Path(path),gaze_factory=build if a=='RECURSIVE' else None,
              reference=FULL/'RECURSIVE',coordinates=OUT)
    else:
        {'probe':probe,'evaluate':evaluate,'cold':cold}[args.step]()
