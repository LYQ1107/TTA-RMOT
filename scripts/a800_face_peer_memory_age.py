"""Disjoint, same-action replays of changes made at measurement or carried later."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_peer_memory import OUT,EVIDENCE,EDGE,PAIRS,panel,read,file_sha,atomic_json,subset_metadata,seal_mask,verify_predictions,generation_guard,mask_from_seal,task,metrics,official_part,PUBLIC,table
from scripts.a800_face_stay_switch_analysis import labels

DEST = OUT.parent/'face_peer_age_20261201'


def generate(c):
    guard = generation_guard()
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    md = subset_metadata(tgt,v)
    d = DEST/p/v
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        s = read(d/'sealed.json')
        assert not s['GT_open_attempts'] and s['source']==file_sha(OUT/p/v/'sealed.json')
        for t in s['tasks']:
            verify_predictions(Path(t['folder']))
        return str(d),file_sha(d/'sealed.json')
    base = mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    both = mask_from_seal(OUT/p/v/'LEARN',md)
    ev = EVIDENCE/p/v
    assert read(ev/'sealed.json')['sha']==file_sha(ev/'predictions.npz')
    with np.load(ev/'predictions.npz') as f:
        flags = f['flags']
        q,_,ix,_ = f['keys'][(flags[:,0]==0)&(flags[:,2]>=2)].T
    current = base.copy()
    current[q,ix] = both[q,ix]
    late = both.copy()
    late[q,ix] = base[q,ix]
    assert np.array_equal(current^late,base^both)
    assert not np.any((current!=base)&(late!=base))
    count = read(OUT/p/v/'sealed.json')['counts'].get('same_changed',0)
    assert count==int((current!=base).sum())
    tasks = []
    for m,bits in [('NOW',current),('LATER',late)]:
        dest = d/m
        dest.mkdir(exist_ok=True)
        seal_mask(dest,md,bits.ravel(),target=tgt,model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(dest)))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,source=file_sha(OUT/p/v/'sealed.json'),GT_open_attempts=0))
    return str(d),file_sha(d/'sealed.json')


def audit(c):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    md = subset_metadata(tgt,v)
    base = mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    _,gt = labels(md,tgt,v)
    groups = []
    for m in ('NOW','LATER'):
        bits = mask_from_seal(DEST/p/v/m,md)
        plus = bits&~base
        minus = base&~bits
        groups.append([int((plus & gt).sum()),int((minus & gt).sum()),int((plus&~gt).sum()),int((minus&~gt).sum())])
    return (p,v),groups


def main():
    data = panel()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(generate,data))
    assert len(units)==40
    tasks = [t for d in units for t in read(Path(d)/'sealed.json')['tasks']]
    source = DEST/'before_GT.json'
    atomic_json(source,dict(units=units,tasks=tasks))
    official_part(source,DEST/'official.json')
    with ProcessPoolExecutor(8) as pool:
        errors = dict(pool.map(audit,data))
    rows,edits = [],[]
    for p in PAIRS:
        vs = sorted(c['evaluated_video'] for c in data if c['pair']==p)
        base = metrics([task(EDGE/'RSI'/p/v,'LEARNED') for v in vs])['HOTA']
        both = metrics([task(OUT/p/v,'LEARN') for v in vs])['HOTA']
        now,later = [metrics([task(DEST/p/v,m) for v in vs])['HOTA'] for m in ('NOW','LATER')]
        first = .5*((now-base)+(both-later))
        held = .5*((later-base)+(both-now))
        assert abs(first+held-(both-base))<1e-10
        rows.append([p,len(vs),base,now,later,both,first,held])
        effects = np.sum([errors[p,v] for v in vs],axis=0)
        for name,values in zip(('当前','沿用'),effects.tolist()):
            a,b,c,d = values
            edits.append([p,name,*values,a-b-c+d])
    name = 'face_peer_memory_age_20261201'
    means = np.mean([r[2:] for r in rows],axis=0).tolist()
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,means=means,errors=edits,seal=file_sha(source),archive=str(DEST)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 互换同一批真实观察的即时改动与后续沿用',
        '看到 40 单元结果后设计的 DEV 归因。保留相同已有学生、问答、融合权重与原解码，只控制哪些行写入候选名单。NOW 和 LATER 的改行不相交，逐行并集精确重建原 LEARN。两个次序的 HOTA 边际等权，逐方向严格加回总差。',
        table(['方向','视频','原成员','只当帧','只沿用','两者','当帧平均边际','沿用平均边际'],rows+[['宏平均',40,*means]]),
        table(['方向','时间','恢复正例','丢失正例','新增误报','删掉误报','净改对行'],edits),
        '当帧只含本次确实用新画面登记过意见的未问成员；沿用期间没有这些成员的新外观测量。这是同源反事实，全部单位均保留。官方轨迹指标与固定候选行正确数分别计算。',
        '[基础方法](face_peer_memory_panel_20261201.md) · [机器表](face_peer_memory_age_20261201.json)'])+'\n')
    print(means,flush=True)


if __name__=='__main__':
    main()
