"""Measure same-card empty-answer-cache runtime from the shared prepaid features."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

from scripts.a800_face_membership_value import (
    OUT as MAIN, Gaze, CurrentFrameTeacher, Reader, FEATURES, cases, stream, configure_worker,
    read, atomic_json, file_sha, generation_guard, subset_metadata, mask_from_seal, EXPECTED_WEIGHT_SHA)
from scripts.a800_face_prefix_pilot import ROOT
from scripts.a800_face_v6_fixed_kd import OUT as V6, _fit_ordinary_from_subset, _subsample_uniform, probability_scores
from scripts.a800_face_full_budget_fixed4800 import OUT as KD100, INVENTORY
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_shared_scene_report import task
from scripts.a800_face_measurement_tables import table

OUT=MAIN.parent/'face_membership_cold_20261201'
ARMS=('VALUE','SINGLE','FACE')


def devices():
    def query(kind,fields):
        return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+fields,'--format=csv,noheader,nounits'],text=True).splitlines()
    return dict(cards=query('gpu','index,uuid,memory.free,utilization.gpu'),apps=query('compute-apps','gpu_uuid,pid,used_memory'))


def prepare(destination=OUT):
    bank=read(INVENTORY)['units']
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        if p not in ('C1','C2','C3') or v!=CORE[c['target']]:continue
        coords=None
        for row in bank[p+'/'+v]['uniform'].values():
            f=Path(row['path']);assert file_sha(f)==row['sha256']
            ids=[json.loads(line)['uid'] for line in f.read_text().splitlines()]
            if coords is None:coords=ids
            else:assert ids==coords
        assert len(set(coords))==len(coords)==bank[p+'/'+v]['budget']
        dest=destination/'coordinates'/p;dest.mkdir(parents=True,exist_ok=True)
        atomic_json(dest/(v+'.json'),coords)


def one(p,arm,folder,*,gaze_factory=None,reference=None,coordinates=OUT):
    from flex_uda.active.dual_transduct_runtime import FastVideoFeatureAccessor
    from flex_uda.active.fullscope_visual_runtime import Context, FreshBroker, TeacherDispatcher
    from flex_uda.active.unified_rsi_runtime import broker_rows_to_events
    from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealDispatcher
    guard=generation_guard()
    configure_worker()
    c=next(c for c in cases() if c['pair']==p and c['evaluated_video']==CORE[c['target']])
    v=c['evaluated_video'];folder.mkdir(parents=True,exist_ok=False)
    cache=folder/'fresh.sqlite';assert not cache.exists()
    before=devices()
    start=time.perf_counter()
    if arm=='VALUE' or gaze_factory is not None:
        teacher=CurrentFrameTeacher(cache)
        def build(*args):
            return gaze_factory(c,*args) if gaze_factory is not None else Gaze(*args,reader=Reader(c),policy='VALUE')
        scores,rows,stats=stream(c,teacher,folder,ranker_class=build,feature_root=FEATURES,external_budget=False)
        hits=sum(r['cache_hit'] for r in rows)
        forward=sum(b['batch_forward_sec'] for b in teacher.batches)
        max_batch=max(len(b['keys']) for b in teacher.batches)
        fit=stats['adapt_and_emit_sec'];load=teacher.client.backend.load_seconds
        client=teacher.client;steps=0
    else:
        plan=read(V6/'registration.json')['hyperparams']
        shutil.copyfile(V6/'units'/p/v/'unlabeled_normalizer.npz',folder/'unlabeled_normalizer.npz')
        dispatcher=TeacherDispatcher(ROOT,cache) if arm=='SINGLE' else PeripheralFovealDispatcher(ROOT,cache,pf_mode='FACE_V6')
        context=Context(c,folder,dispatcher,0);accessor=FastVideoFeatureAccessor(context)
        ids=read(coordinates/'coordinates'/p/(v+'.json'))
        broker=FreshBroker(context,'uniform')
        rows=broker.request(ids,'train',0)
        receipt=broker.receipt(complete=True)
        assert receipt['logical_budget']==len(ids)==len(rows)
        hits=receipt['exact_input_teacher_cache_hits']
        forward=sum(r['teacher_batch_forward_seconds']/r['teacher_batch_size'] for r in rows)
        max_batch=max(r['teacher_batch_size'] for r in rows)
        events=_subsample_uniform(context,broker_rows_to_events(context,rows),len(rows),seed=0)
        soft,_,details=_fit_ordinary_from_subset(context,accessor,events,plan,'cuda:0',min_steps=4800)
        scores=probability_scores(soft);steps=details['fit']['steps']
        assert len(context.mean)==9352 and steps==4800
        fit=details['wall_seconds'];client=dispatcher.client;load=client.backend.load_seconds
    torch.cuda.synchronize();wall=time.perf_counter()-start
    after=devices()
    peak=torch.cuda.max_memory_allocated()
    assert hits==0 and max_batch<=4 and client.backend.weight_sha==EXPECTED_WEIGHT_SHA
    client.close()
    # Post-timing replay comparisons against prior sealed results use no evaluation labels.
    if gaze_factory is not None:
        ref=reference/p/v/'MEMORY'
        frozen_rows=read(ref.parent/'actions.json')
        def contents(answer):
            return {k:value for k,value in answer.items() if k!='cache_hit'}
        assert [contents(x) for x in rows]==[contents(x) for x in frozen_rows]
    elif arm=='VALUE':
        src=MAIN/'VALUE'/p/v;original=read(src/'actions.json')
        assert original==rows
        ref=src/'RSI'
    else:
        ref=Path(task(KD100/'units'/p/v,'FIXED4800_SOFT_KD_'+arm+'_FULL')['folder'])
    md=subset_metadata(c['target'],v)
    bits=(scores>0).ravel()
    sealed=mask_from_seal(ref,md).ravel()
    changes=int(np.count_nonzero(bits!=sealed))
    if arm=='VALUE' or gaze_factory is not None:assert changes==0
    np.save(folder/'prediction.npy',np.packbits(bits))
    assert not guard
    atomic_json(folder/'timing.json',dict(pair=p,video=v,arm=arm,calls=len(rows),hits=hits,steps=steps,fit_s=fit,
        forward_s=forward,teacher_load_s=load,wall_s=wall,wall_less_load_s=wall-load,peak_bytes=peak,
        reference=str(ref),changed_predictions=changes,observations=len(bits),GT_open_attempts=len(guard),
        max_batch=max_batch,weight=EXPECTED_WEIGHT_SHA,prediction=file_sha(folder/'prediction.npy'),
        before=before,after=after,gpu=os.environ['CUDA_VISIBLE_DEVICES']))
    print(p,v,arm,wall,changes,flush=True)


def launch():
    prepare();gpu=os.environ['CUDA_VISIBLE_DEVICES']
    for j,p in enumerate(('C1','C2','C3')):
        for arm in ARMS[j:]+ARMS[:j]:
            parent=OUT/p/arm;parent.mkdir(parents=True,exist_ok=True)
            if list(parent.glob('*/timing.json')):continue
            d=devices()
            line=next(row.split(', ') for row in d['cards'] if row.split(',')[0]==gpu)
            assert int(line[2])>25000
            folder=parent/str(time.time_ns())
            with (parent/(folder.name+'.log')).open('w') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_membership_cold','one','--pair',p,'--arm',arm,'--folder',str(folder)],stdout=f,stderr=subprocess.STDOUT,check=True)
            print('sealed',p,arm,flush=True)
    from scripts.a800_face_conditional_transfer import PUBLIC
    full={};display=[]
    for p in ('C1','C2','C3'):
        rows={k:read(next((OUT/p/k).glob('*/timing.json'))) for k in ARMS}
        full[p]=rows
        v=rows['VALUE']
        for arm,r in rows.items():
            display.append([p,arm,r['calls'],r['hits'],r['max_batch'],r['teacher_load_s'],r['fit_s'],r['wall_s'],
                    r['wall_s']/v['wall_s'],r['wall_less_load_s']/v['wall_less_load_s'],r['changed_predictions']])
    atomic_json(PUBLIC/'face_membership_cold_20261201.json',full)
    (PUBLIC/'face_membership_cold_20261201.md').write_text('# 25% 新策略与两条满费强基线的同卡冷启动实测\n\n'+table(
        ['方向','方案','实问','命中','最大实批','教师加载秒','适配/拟合秒','含加载墙钟秒','含加载倍率','扣加载倍率','与全量封存预测不同的行数'],display)+
        '\n\n每臂在同一 A800 上单独启动，问答缓存为空。总墙钟从封存学生特征输入计至输出，包含教师加载与初始校验、图像解码和教师推理。公用特征已预计算，未清空系统文件页缓存。扣加载倍率也保留实际图像与问答耗时。各臂均记录起止时刻同卡进程。普通 KD 从独立封存的均匀坐标重新提问，实际运行 9,352 维、4,800 步。新增策略仅注册了 25% 配额。\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('cmd',choices=['launch','one'])
    parser.add_argument('--pair');parser.add_argument('--arm');parser.add_argument('--folder',type=Path)
    a=parser.parse_args()
    if a.cmd=='launch':launch()
    else:one(a.pair,a.arm,a.folder)

