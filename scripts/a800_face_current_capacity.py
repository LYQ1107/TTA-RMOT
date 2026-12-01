"""Account for the current method's misses without another teacher call."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv

import numpy as np

from scripts.a800_face_generic_reassign import EDGE, OUT as SPORT_FLOW, PAIRS
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_team_six_direction import OUT as COMPOSITION
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

NAME = 'face_current_capacity_20261202'


def counts(t, labels, mask, paid, observations):
    order = np.argsort(observations[:,0], kind='stable')
    ends = np.flatnonzero(np.diff(observations[order,0]))+1
    bounds = np.r_[0,ends]
    f = ~paid
    objects = np.add.reduceat((labels & f)[:,order],bounds,axis=1)
    occupied = np.add.reduceat((mask & f)[:,order],bounds,axis=1)
    true_positive = np.add.reduceat((labels & mask & f)[:,order],bounds,axis=1)
    selected = np.add.reduceat(mask[:,order],bounds,axis=1)
    possible = np.minimum(objects,occupied)
    count_gap = objects-possible
    sort_gap = possible-true_positive
    surplus = occupied-possible
    ta = int((paid & ~mask & labels).sum())
    fa = int((paid & mask & ~labels).sum())
    target_rows = int(t.sum())
    available = int(labels.sum())
    assert np.all(t>=labels.sum(1))
    detected = int((labels & mask).sum())
    fp = int((~labels & mask).sum())
    assert target_rows-detected == target_rows-available+ta+int(count_gap.sum()+sort_gap.sum())
    assert fp == fa+int(surplus.sum()+sort_gap.sum())
    return dict(queries=len(mask),gt_rows=target_rows,available=available,matched=detected,
                unavailable=target_rows-available,paid_no=ta,free_count=int(count_gap.sum()),
                free_sort=int(sort_gap.sum()),insufficient_frame=int(count_gap[selected==0].sum()),
                insufficient_sequence=int(count_gap[~mask.any(1)].sum()),
                false_positive=fp,paid_yes=fa,free_excess=int(surplus.sum()),
                empty_queries=int(np.count_nonzero(t==0)),empty_pred_rows=int(mask[t==0].sum()))


def unit(task):
    d,v=task['pair'],task['video']
    _,target=PAIRS[d]
    dest=Path(task['folder'])
    official=read(dest/'official_completion.json')
    assert official['status']=='PASS' and official['prediction_seal_sha256']==file_sha(dest/'predictions_seal.json')
    src=SPORT_FLOW/'FEEDBACK'/d/v if target=='SportsMOT' else EDGE/'RSI'/d/v
    s=read(src/'sealed.json')
    assert not s.get('gt',s.get('GT_open_attempts'))
    f=src/'actions.json'
    assert file_sha(f)==s['files']['actions.json']
    quotes=read(f)
    md=subset_metadata(target,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    ids=[e['expression_id'] for e in md['episodes']]
    query={x:i for i,x in enumerate(ids)}
    first=defaultdict(dict)
    for a in quotes:
        assert a['frame_id']>=max(a['causal_frames'])
        q,tr=query[a['query_id']],a['track_id']
        first[q].setdefault(tr,a['frame_id'])
    cover=np.zeros((len(ids),len(obs)),bool)
    tracks={}
    for tr in np.unique(obs[:,1]):
        tracks[tr]=np.flatnonzero(obs[:,1]==tr)
    for q,x in first.items():
        for tr,f in x.items():
            cols=tracks[tr]
            cover[q,cols]=obs[cols,0]>=f
    off=dest/'results/pedestrian_detailed.csv'
    assert file_sha(off)==official['detailed_sha256']
    with off.open() as handle:
        total={row['seq'].split('+',1)[1]:round(float(row['HOTA_TP___50'])+float(row['HOTA_FN___50']))
               for row in csv.DictReader(handle) if row['seq']!='COMBINED'}
    assert set(ids)==set(total)
    labels=truth(md,target,v)
    mask=mask_from_seal(dest,md)
    return d,v,counts(np.array([total[x] for x in ids]),labels,mask,cover,obs)


def main():
    g=PUBLIC/'face_team_six_direction_20261202.json'
    parent=read(g)
    assert parent['gt']==0 and parent['video_queries']==3506
    assert parent['source']==file_sha(COMPOSITION/'before_GT.json')
    selection=[t for rows in parent['six_direction_sources'].values() for t in rows]
    assert len(selection)==148
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(unit,selection))
    summed=defaultdict(Counter)
    for d,_,v in units:
        summed[d].update(v)
    names=('gt_rows','available','matched','unavailable','paid_no','free_count','free_sort',
           'insufficient_frame','insufficient_sequence','false_positive','paid_yes','free_excess',
           'empty_queries','empty_pred_rows')
    rows=[[d,*[x[k] for k in names]] for d,x in sorted(summed.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(source=file_sha(g),fields=names,summary=summed,units=units))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 现有六方向输出还能通过改变人数修复多少',
        '【ORACLE，仅诊断】六方向全部 148 个方向–视频及 3,506 条表达，使用近期正式 DEV 组合的原始封存数据。'
        '每帧和表达单独固定全部已付费候选的选择，再把可匹配但未选的行拆成同人数可换回、未付费数量不足及已付款仍漏选。'
        '用官方有效标注数量减固定候选一对一 IoU 0.5 能匹配的数量，统计候选库未覆盖的目标。',
        table(['方向','真值行','有 MOT 匹配','当前匹配','候选缺失','付费位置漏选','未付费身份数量不足','未付费身份排序可挽回',
               '不足中整帧空输出','不足中整句空输出','当前未匹配预测','付费未匹配','未付费身份多选',
               '官方空表达','官方空表达预测行'],rows),
        '数量不足可以来自整句从未输出，或者一句话在特定帧／多个目标上少选。表中两列整帧、整句都是数量不足的子集，不相加。'
        '未匹配行的其余部分等于同人数可换回量。这里是固定候选标签集合的行数，不能替代 HOTA 或 TrackEval 重新匹配后的 FP。'
        '统计使用已完成的离线评测，不参与生成，无新增教师或 GPU 调用。',
        '[封存六方向组合](face_team_six_direction_20261202.md)',
    ))+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
