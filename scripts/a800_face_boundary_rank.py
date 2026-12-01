"""Reciprocal count-matched ranking on strictly replayed real boundary observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
from scripts.a800_face_boundary_witness import (OUT as PARENT, Boundary,pre_visual,ARMS,study,sample,INPUT,
    Reader,stream,verify,read,file_sha,atomic_json,PAIRS,subset_metadata,mask_from_seal,seal_mask,
    verify_predictions,generation_guard)
from scripts.a800_face_shared_scene_report import KD,CONTROLS,metrics,task,PUBLIC
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_measurement_tables import table

OUT=PARENT.parent/'face_boundary_rank_20261201'
OPPONENTS=('ORIGINAL',*CONTROLS)


class Ranked(Boundary):
    def emit(self,margin,pred):
        _,order=pre_visual(self,margin,pred)
        mask=super().emit(margin,pred)
        self.readouts['ORDER']=order
        return mask


def one(c):
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video'];d=OUT/p/v
    if (d/'sealed.json').exists():
        unit=read(d/'sealed.json')
        for t in unit['tasks']:verify_predictions(Path(t['folder']))
        return
    md=subset_metadata(c['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    ranks={};bits={};start=time.perf_counter()
    for a in ARMS:
        src=PARENT/a/p/v;seal=verify(src)
        journal=read(src/'actions.json')
        assert file_sha(src/'actions.json')==seal['files']['actions.json']
        dest=d/'replay'/a
        for folder in ('quotes','forecasts'):(dest/folder).mkdir(exist_ok=True,parents=True)
        def make(*args):
            return Ranked(*args,reader=Reader(c),dest=dest,active=a=='BOUNDARY')
        reads={}
        _,_,stats=stream(c,None,dest,journal=journal,ranker_class=make,extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
        bits[a]=reads['VALIDATED']>0;ranks[a]=reads['ORDER']
        np.testing.assert_array_equal(bits[a],mask_from_seal(src/'VALIDATED',md))
        np.testing.assert_array_equal(bits[a],project_framewise(ranks[a],bits[a],obs))
        assert stats['actual_calls']==len(journal)
    for tag,kind in CONTROLS.items():
        t=task(KD/'units'/p/v,'FIXED4800_'+kind+'_MATCH25')
        folder=Path(t['folder'])
        bits[tag]=mask_from_seal(folder,md)
        ranks[tag]=np.load(folder/'scores.npy',mmap_mode='r').reshape(bits[tag].shape)
        np.testing.assert_array_equal(ranks[tag]>0,bits[tag])
    tasks=[]
    for a in OPPONENTS:
        for name,order,mask in [('NEW_AT_'+a,ranks['BOUNDARY'],bits[a]),(a+'_AT_NEW',ranks[a],bits['BOUNDARY'])]:
            selected=project_framewise(order,mask,obs)
            folder=d/name;folder.mkdir(exist_ok=True)
            seal_mask(folder,md,selected.ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
            verify_predictions(folder)
            tasks.append(dict(pair=p,video=v,folder=str(folder),method=name))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,GT_open_attempts=len(guard),replayed=ARMS,seconds=time.perf_counter()-start))


def generate():
    idx=read(PARENT/'before_eval.json')
    assert len(idx['units'])==32 and all(file_sha(Path(p)/'sealed.json')==h for p,h in idx['units'].items())
    with ProcessPoolExecutor(8) as pool:list(pool.map(one,study()))
    master={};tasks=[]
    for c in study():
        d=OUT/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
        master[str(d)]=file_sha(d/'sealed.json');tasks+=s['tasks']
    assert len(tasks)==128
    atomic_json(OUT/'before_eval.json',dict(units=master,tasks=tasks,parent=file_sha(PARENT/'before_eval.json')))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    master=read(OUT/'before_eval.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    for t in master['tasks']:verify_predictions(Path(t['folder']))
    jobs=evaluate_many(master['tasks'],max_workers=10);atomic_json(OUT/'eval.json',jobs)
    results={};rows=[]
    for scope,cases,pairs in [('先导',sample(),PAIRS),('KITTI全部',study(),('C2','C5'))]:
        for p in pairs:
            videos=sorted(c['evaluated_video'] for c in cases if c['pair']==p)
            h=metrics([task(PARENT/'BOUNDARY'/p/v,'VALIDATED') for v in videos])['HOTA']
            results[scope+'/'+p]={}
            for tag in OPPONENTS:
                if tag=='ORIGINAL':opps=[task(PARENT/tag/p/v,'VALIDATED') for v in videos]
                else:opps=[task(KD/'units'/p/v,'FIXED4800_'+CONTROLS[tag]+'_MATCH25') for v in videos]
                b=metrics(opps)['HOTA']
                x=metrics([task(OUT/p/v,'NEW_AT_'+tag) for v in videos])['HOTA']
                y=metrics([task(OUT/p/v,tag+'_AT_NEW') for v in videos])['HOTA']
                rank=.5*((x-b)+(h-y));count=.5*((y-b)+(h-x))
                assert abs(h-b-rank-count)<1e-10
                results[scope+'/'+p][tag]=dict(new=h,opp=b,new_at_opp=x,opp_at_new=y,rank=rank,count=count)
                rows.append([scope,p,tag,h-b,x-b,h-y,rank,count])
    name='face_boundary_rank_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=results,seal=file_sha(OUT/'before_eval.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 把定向注视的排序和人数交换后分别还剩多少',
        table(['范围','方向','对照','总差','对照人数下排序差','定向人数下排序差','均摊排序','均摊数量'],rows),
        '在两种固定人数下均提高 HOTA 才支持相对该对照的双向纯排序优势。两种交换顺序的平均贡献之和精确还原总差。每个方向各两视频先导，C2/C5 另列四视频。',
        '[事先固定的口径](face_boundary_rank_protocol_20261201.md) · [完整指标](face_boundary_rank_20261201.json)'])+'\n')
    print(results['KITTI全部/C5']['ORIGINAL'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['generate','evaluate'])
    if parser.parse_args().step=='generate':generate()
    else:evaluate()
