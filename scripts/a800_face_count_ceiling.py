"""Certify attainable HOTA improvements for arbitrary counts at the current visual ranking."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from scripts.a800_face_pair_visual_full import OUT as VIS,OrderedPair
from scripts.a800_face_count_gaze import HISTORY,Reader,FEATURES,stream,subset_metadata,generation_guard,read,file_sha,atomic_json,PAIRS
from scripts.a800_face_membership_value import cases,mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_shared_scene_report import task,KD,CONTROLS,PUBLIC
from scripts.a800_face_measurement_tables import table

OUT=HISTORY.parent/'face_count_ceiling_20261201'


class SaveOrder(OrderedPair):
    def emit(self,margin,prediction):
        mask=super().emit(margin,prediction)
        self.readouts={'ORDER':self.readouts['ORDER']}
        return mask


def replay(c):
    torch.set_num_threads(1)
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=OUT/'rank'/p/v
    d.mkdir(parents=True,exist_ok=True)
    seal=d/'sealed.json'
    if seal.exists():
        s=read(seal)
        assert file_sha(d/'order.npy')==s['sha']
        return str(seal),file_sha(seal)
    g=generation_guard()
    source=HISTORY/'online'/'B0'/p/v
    old=read(source/'sealed.json')
    actions=source/'actions.json'
    assert file_sha(actions)==old['files']['actions.json']
    start=time.perf_counter()
    extra={}
    make=lambda *args:SaveOrder(*args,reader=Reader(c),paired=False,batches=None)
    scores,paid,_=stream(c,None,d,ranker_class=make,journal=read(actions),feature_root=FEATURES,
                         external_budget=False,extra_readouts=extra)
    order=extra['ORDER'].astype(np.int16)
    np.testing.assert_array_equal(order,extra['ORDER'])
    md=subset_metadata(t,v)
    expected=mask_from_seal(VIS/p/v/'VISUAL',md)
    np.testing.assert_array_equal(expected,scores>0)
    obs=np.asarray(md['videos'][v]['observations'])
    np.testing.assert_array_equal(expected,project_framewise(order,expected,obs))
    for tag,kind in CONTROLS.items():
        other=task(KD/'units'/p/v,'FIXED4800_'+kind+'_MATCH25')
        donor=mask_from_seal(Path(other['folder']),md)
        dest=mask_from_seal(VIS/p/v/('P_AT_'+tag),md)
        np.testing.assert_array_equal(dest,project_framewise(order,donor,obs))
    assert not paid and not g
    np.save(d/'order.npy',order)
    atomic_json(seal,dict(sha=file_sha(d/'order.npy'),source=file_sha(actions),replay_wall=time.perf_counter()-start,
                          new_teacher_calls=0,GT_open_attempts=0))
    return str(seal),file_sha(seal)


def bound(c):
    from scripts.a800_face_mot_hota_bound import one
    p,v=c['pair'],c['evaluated_video']
    d=OUT/'rank'/p/v
    return one(c,(d/'order.npy',read(d/'sealed.json')['sha'],VIS/p/v/'VISUAL'/'official_completion.json'))


def main(mode):
    sample=cases()
    sealed=OUT/'before_GT.json'
    if mode=='seal':
        with ProcessPoolExecutor(12) as pool:
            units=dict(pool.map(replay,sample,chunksize=1))
        assert len(units)==148
        atomic_json(sealed,dict(units=units,GT_open_attempts=0,new_teacher_calls=0))
        return
    from scripts.a800_face_mot_hota_bound import contract,certificate,GRID
    contract()
    units=read(sealed)['units']
    assert len(units)==148 and all(file_sha(Path(p))==h for p,h in units.items())
    prior=PUBLIC/'face_fixed_mot_upper_bound_20261201.json'
    reference=PUBLIC/'face_pair_visual_full_20261201.json'
    src=read(prior)['results']
    base=read(reference)['results']
    total={p:0 for p in PAIRS};sums={p:np.zeros((19,len(GRID))) for p in PAIRS}
    with ProcessPoolExecutor(12) as pool:
        for p,_,g,curves in pool.map(bound,sample,chunksize=1):
            total[p]+=g;sums[p]+=curves
    details={};rows=[];deltas=[]
    for p in PAIRS:
        cert=certificate(sums[p],total[p])
        all_order=cert['any_selection_HOTA_upper']
        current=cert['prefix_HOTA_upper']
        assert abs(all_order-src[p]['any_selection_HOTA_upper'])<1e-7
        metrics=base[p]['metrics']
        actual=metrics['VISUAL']['HOTA']
        assert current+1e-7>=actual
        limits={}
        for name in ('25','100'):
            baseline={tag:metrics[name+'/'+tag]['HOTA'] for tag in CONTROLS}
            for t,b in [('SINGLE',baseline['SINGLE']),('BEST',max(baseline.values()))]:
                limits[name+'/'+t]=dict(baseline=b,upper_any=all_order-b,upper_at_rank=current-b)
        single=limits['100/SINGLE'];best=limits['100/BEST']
        rows.append([p,actual,src[p]['prefix_HOTA_upper'],current,all_order,single['baseline'],single['upper_at_rank'],single['upper_any']])
        deltas.append([p,*[limits[k][kind] for k in ('25/SINGLE','25/BEST','100/SINGLE','100/BEST') for kind in ('upper_at_rank','upper_any')]])
        details[p]=dict(certificate=cert,limits=limits)
    means=np.mean([r[1:] for r in rows],axis=0)
    rows.append(['六方向等权',*means.tolist()])
    deltas.append(['六方向等权',*np.mean([r[1:] for r in deltas],axis=0).tolist()])
    stem=PUBLIC/'face_count_ceiling_20261201'
    atomic_json(stem.with_suffix('.json'),dict(directions=details,seal=file_sha(sealed),previous_bound=file_sha(prior),
        reference_sha=file_sha(reference),mean=means.tolist(),new_teacher_calls=0,offline_oracle=True))
    gates=[]
    for p,*z in rows:
        def permitted(x):
            return '、'.join(str(goal) for goal in (15,20,35) if x>=goal) or '无'
        gates.append([p,permitted(z[-2]),permitted(z[-1])])
    stem.with_suffix('.md').write_text('\n\n'.join(['# 只改人数最多还可能提高多少 HOTA',
        f'【ORACLE，仅诊断】全部 148 个方向–视频。相对满预算单框 KD，六方向均值的增益上界在现有视觉排序下为 {means[-2]:.3f}，任意选择固定候选时为 {means[-1]:.3f}。',
        table(['方向','当前视觉实测','旧 DIRECT 排序上界','当前排序上界','任意选择上界','满费单框','当前排序最大增益上界','任意选择最大增益上界'],rows),
        '前缀证书允许每句话、每帧都由理想观察者选择人数。自由选择证书还允许在固定 MOT 里任意换人；框和 ID 保持原样，关联匹配的乐观松弛对每个 IoU 阈值分别计算。任一现实系统可以进一步受关联错误、视觉信息量和因果预算限制。',
        table(['方向',*[f'{p}/{v}' for p in ('25%单框','25%最强','100%单框','100%最强') for v in ('当前排序','任意选择')]],deltas),
        '## 哪些冲刺幅度未被上界排除',
        table(['方向','相对满费单框，仅改人数','相对满费单框，任意选择'],gates),
        '表中列出的幅度仍需实测。每个排序文件均在 GT 隔离下还原，原名单和三个同预算 KD 人数供体下的逐行预测全部核对。旧证书的任意选择结果逐方向复现。全程新增教师调用零。',
        '[定义与代码入口](face_count_ceiling_protocol_20261201.md) · [原始视觉评测](face_pair_visual_full_report_20261201.md)'])+'\n')
    print(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=['seal','bound'])
    main(ap.parse_args().mode)

