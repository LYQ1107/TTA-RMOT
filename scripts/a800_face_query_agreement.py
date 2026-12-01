"""Audit actual fresh visual evidence when two causal students previously agreed."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
from pathlib import Path
import numpy as np
from scripts.a800_face_query_allocation import (EDGE,INPUT,PAIRS,read,cases,verify,file_sha,atomic_json,
    subset_metadata,generation_guard)
from scripts.a800_face_shared_scene_report import PUBLIC,task
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_measurement_tables import table

ROOT = INPUT.parent/'face_query_agreement_20261201'
GROUPS = ('SAME_YES','SAME_NO','DIFFERENT','NO_PREVIOUS')


def prepare(c):
    guard = generation_guard()
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    d = EDGE/'RSI'/p/v
    verified = verify(d)
    md = subset_metadata(t,v)
    masks = [mask_from_seal(Path(entry['folder']),md) for entry in (task(EDGE/'PARENT'/p/v,'BASE'),task(d,'LEARNED'))]
    keys = {tuple(obs):i for i,obs in enumerate(md['videos'][v]['observations'])}
    ids = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
    seen, rows = set(),[]
    for a in read(d/'actions.json'):
        f,tr,q = a['frame_id'],a['track_id'],ids[a['query_id']]
        i = keys.get((f-1,tr))
        x,y = (None,None) if i is None else (bool(mask[q,i]) for mask in masks)
        group = 'NO_PREVIOUS' if i is None else 'DIFFERENT' if x!=y else 'SAME_YES' if y else 'SAME_NO'
        rows.append([f,q,tr,y,group,a['probability'],(q,tr) not in seen])
        seen.add((q,tr))
    path = ROOT/p/(v+'.json')
    path.parent.mkdir(exist_ok=True,parents=True)
    assert len(rows)==verified['calls'] and not guard
    atomic_json(path,dict(rows=rows,source=file_sha(d/'sealed.json'),GT_open_attempts=0))
    return p+'/'+v,file_sha(path)


def evaluate(c):
    from scripts.a800_face_delayed_diagnose import Truth
    p,v,t = c['pair'],c['evaluated_video'],c['target']
    path = ROOT/p/(v+'.json')
    assert file_sha(path)==read(ROOT/'sealed.json')[p+'/'+v]
    truth = Truth(t,v)
    out = {}
    for f,q,tr,old,group,answer,first in read(path)['rows']:
        gt = tr in truth.matches(q,f)
        pred = answer>.5
        for slice_name in (('all','first') if first else ('all','repeat')):
            z = out.setdefault((group,slice_name),Counter())
            z.update(n=1,gt=int(gt),new_correct=int(pred==gt))
            if old is None:
                continue
            z.update(old_correct=int(old==gt),fixed=int(old!=gt and pred==gt),broke=int(old==gt and pred!=gt),
                     recovered=int(gt and pred and not old),lost=int(gt and not pred and old),
                     new_fp=int(not gt and pred and not old),removed_fp=int(not gt and not pred and old))
    return p+'/'+v,{'/'.join(k):dict(z) for k,z in out.items()}


def report():
    with ProcessPoolExecutor(8) as pool:
        data = dict(pool.map(evaluate,cases()))
    rows, result = [],{}
    for p in PAIRS:
        units = {k.split('/')[1]:r for k,r in data.items() if k.startswith(p+'/')}
        for group in GROUPS:
            for slice_name in ('all','first','repeat'):
                key = group+'/'+slice_name
                by_video = {}
                for v,r in units.items():
                    by_video.setdefault(v.rsplit('_c',1)[0],Counter()).update(r.get(key,{}))
                z = sum(by_video.values(),Counter())
                ci = None
                if p not in ('C2','C5') and group!='NO_PREVIOUS' and z['n']:
                    arr = np.array([[b['fixed']-b['broke'],b['n']] for _,b in sorted(by_video.items())])
                    ix = np.random.RandomState(0).randint(len(arr),size=(2000,len(arr)))
                    a,n = arr[ix].sum(1).T
                    ci = np.percentile(100*a[n>0]/n[n>0],[2.5,97.5]).tolist()
                result[p+'/'+key] = dict(z,interval=ci)
                rows.append([p,group,slice_name,z['n'],z['gt'],z['old_correct'] if group!='NO_PREVIOUS' else '—',
                             z['new_correct'],*[z[k] if group!='NO_PREVIOUS' else '—' for k in
                             ('fixed','broke','recovered','lost','new_fp','removed_fp')],
                             (100*(z['fixed']-z['broke'])/z['n']) if group!='NO_PREVIOUS' and z['n'] else '—',
                             ('%.2f, %.2f'%tuple(ci)) if ci else '—'])
    assert sum(r['n'] for k,r in result.items() if k.endswith('/all'))==14038
    name = 'face_query_agreement_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(result=result,units=data,seal=file_sha(ROOT/'sealed.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 两个学生此前意见相同时，实看当前目标的价值',
        '完整 148 个方向–视频、14,038 个已付费样本，按上帧的原学生与主动学生判断分组。每问先锁定已有判断和冻结教师回答，再单独用 GT 评价。',
        table(['方向','上帧组','次数','问数','GT正','旧正确','实看正确','纠正','改错','恢复正','丢正','新增FP','去除FP','正确率Δ百分点','95%区间'],rows),
        'first/repeat 以同视频同表达同物理身份是否曾经被问为准。一致组仍是原获取策略买过的点，Delta 还包含从上一帧推进到当前画面所带来的信息。开发域诊断，仅有四个视频的 KITTI 只列点估计。',
        '[预登记](face_query_agreement_protocol_20261201.md) · [计数与散列]('+name+'.json)'])+'\n')


if __name__=='__main__':
    if sys.argv[1]=='prepare':
        with ProcessPoolExecutor(8) as pool:
            stamps = dict(pool.map(prepare,cases()))
        assert len(stamps)==148
        atomic_json(ROOT/'sealed.json',stamps)
    else:
        report()
