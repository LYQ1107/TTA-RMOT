"""Use sealed questions to reconstruct the score order and exchange per-frame counts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from scripts.a800_face_opportunity import OUT as LIVE, GazeWithCost, INPUT, Reader, sample, stream
from scripts.a800_face_displaced_gaze import PAIRS, generation_guard, subset_metadata, mask_from_seal, verify_unit, seal_mask, verify_predictions
from scripts.a800_face_set_online import OrderedPair, project_framewise, atomic_json, read, file_sha
from scripts.a800_face_shared_scene_report import PUBLIC, KD, KD100, CONTROLS, metrics, task
from scripts.a800_face_measurement_tables import table

OUT=LIVE.parent/'face_opportunity_counts_20261201'


class Ordered(GazeWithCost):
    def emit(self,margin,pred):
        visual=OrderedPair.emit(self,margin,pred)>0
        inherited=self.readouts['ORDER']
        _,confirm=self.review.emit(visual)
        self.readouts={'ORDER':inherited-3*len(self.tids)*(~confirm)}
        return np.where(confirm,1.,-1.)


def controls():
    return [(tag,KD,'FIXED4800_'+kind+'_MATCH25') for tag,kind in CONTROLS.items()]+[
        ('FULL_SINGLE',KD100,'FIXED4800_SOFT_KD_SINGLE_FULL')]


def one(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    d=OUT/p/v
    if (d/'sealed.json').exists():return
    src=LIVE/'RECURSIVE'/p/v
    live=verify_unit(src)
    paid=read(src/'actions.json')
    assert file_sha(src/'actions.json')==live['files']['actions.json']
    md=subset_metadata(c['target'],v)
    obs=np.asarray(md['videos'][v]['observations'])
    extra={}
    pred,_,stats=stream(c,None,d,ranker_class=lambda *args:Ordered(*args,reader=Reader(c),adaptive=True),
        journal=paid,extra_readouts=extra,feature_root=INPUT/'student'/p,external_budget=False)
    own=pred>0
    assert len(paid)==stats['actual_calls']
    np.testing.assert_array_equal(own,mask_from_seal(src/'CONFIRMED',md))
    order=extra['ORDER']
    np.testing.assert_array_equal(project_framewise(order,own,obs),own)
    tasks=[]
    for tag,root,method in controls():
        reference=Path(task(root/'units'/p/v,method)['folder'])
        scores=np.load(reference/'scores.npy',mmap_mode='r').reshape(own.shape)
        other=mask_from_seal(reference,md)
        np.testing.assert_array_equal(scores>0,other)
        for name,bits in [('P_AT_'+tag,project_framewise(order,other,obs)),(tag+'_AT_P',project_framewise(scores,own,obs))]:
            dest=d/name;dest.mkdir(exist_ok=True,parents=True)
            seal_mask(dest,md,bits.ravel(),target=c['target'],model=PAIRS[p][0],method=name,GT_open_attempts=len(guard))
            verify_predictions(dest)
            tasks.append(dict(pair=p,video=v,method=name,folder=str(dest)))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,input=file_sha(src/'sealed.json'),logical=len(paid),new_calls=0,GT_open_attempts=0))


def evaluate():
    master=read(OUT/'before_eval.json')
    assert len(master['units'])==12 and all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(OUT/'official_eval.json',evaluate_many(master['tasks'],max_workers=10))
    rows=[];raw={};all_three=0
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in sample() if c['pair']==p]
        pair={}
        for tag,root,method in controls():
            h=lambda tasks:metrics(tasks)['HOTA']
            own=h([task(LIVE/'RECURSIVE'/p/v,'CONFIRMED') for v in vids])
            other=h([task(root/'units'/p/v,method) for v in vids])
            at_o=h([task(OUT/p/v,'P_AT_'+tag) for v in vids])
            at_p=h([task(OUT/p/v,tag+'_AT_P') for v in vids])
            pair[tag]=dict(own=own,other=other,at_other=at_o,at_own=at_p,
                           rank_at_other=at_o-other,rank_at_own=own-at_p)
            rows.append([p,tag,own,other,at_o,at_p,at_o-other,own-at_p])
        raw[p]=pair
        all_three+=all(x['rank_at_other']>0 and x['rank_at_own']>0 for k,x in pair.items() if k!='FULL_SINGLE')
    name='face_opportunity_counts_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=raw,both_directions_all_three=all_three,
        root=str(OUT),seal=file_sha(OUT/'before_eval.json')))
    (PUBLIC/(name+'.md')).write_text('# 同费及满费普通蒸馏的双向等人数检验\n\n'+
        '同费 P 为新递归注视，O 为各指定普通基线。P@O 在每帧每句使用 O 的输出数及 P 的排序，O@P 反向交换。以下为同一批 12 单元。旧策略的有序成员表示沿用此前的确定性顺序，重放新策略的所有原始输出逐行一致。\n\n'+
        table(['方向','O','P','O','P@O','O@P','P@O−O','P−O@P'],rows)+
        f'\n\n与三种同费基线逐一比较，两个数量口径都严格领先的方向数为 {all_three}/6。满费单框另列。完整六域 148 单元的排序目标仍以全量正式实验验收。\n\n[新注视原始指标](face_opportunity_20261201.md) · [排序指标机器文件](face_opportunity_counts_20261201.json)\n')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='evaluate':
        evaluate()
    else:
        with ProcessPoolExecutor(8) as pool:list(pool.map(one,sample()))
        units={};tasks=[]
        for c in sample():
            d=OUT/c['pair']/c['evaluated_video']
            s=read(d/'sealed.json')
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            assert s['GT_open_attempts']==s['new_calls']==0
            units[str(d)]=file_sha(d/'sealed.json');tasks.extend(s['tasks'])
        assert (len(units),len(tasks))==(12,96)
        atomic_json(OUT/'before_eval.json',dict(units=units,tasks=tasks))
        subprocess.run([sys.executable,'-m','scripts.a800_face_opportunity_counts','evaluate'],check=True)
