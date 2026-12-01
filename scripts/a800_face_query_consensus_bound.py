"""Offline limit when visual review is restricted to already disputed candidates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_identity_edge_bound import episode,bounds,gt_root,contract
from scripts.a800_face_query_allocation import EDGE,PAIRS,cases,read,atomic_json,file_sha,subset_metadata
from scripts.a800_face_shared_scene_report import PUBLIC,KD,CONTROLS,task
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_measurement_tables import table


def one(c):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    md = subset_metadata(tgt,v)
    refs = [task(EDGE/'PARENT'/p/v,'BASE'),task(EDGE/'RSI'/p/v,'LEARNED')]
    refs.extend(task(KD/'units'/p/v,'FIXED4800_'+kind+'_MATCH25') for kind in CONTROLS.values())
    paths = list(map(Path,[t['folder'] for t in refs]))
    seals = {}
    for d in paths:
        f = d/'predictions_seal.json'
        seals[str(d)] = file_sha(f)
        done = read(d/'official_completion.json')
        assert done['prediction_seal_sha256']==seals[str(d)] and done['status']=='PASS'
    masks = np.stack([mask_from_seal(d,md) for d in paths])
    obs,y = labels(md,tgt,v)
    raw = np.array([list(map(float,line.split(',')[:6])) for line in md['videos'][v]['lines']])
    frames = raw[:,0].astype(int)
    _,ids = np.unique(raw[:,1],return_inverse=True)
    boxes = np.vstack((raw[:,2:6],np.zeros(4)))
    nf = max(max(e['frame_count'] for e in md['episodes']),int(frames.max()))+1
    pad = np.full((nf,np.bincount(frames).max()),len(frames),int)
    for f in np.unique(frames):
        ix = np.flatnonzero(frames==f)
        pad[f,:len(ix)] = ix
    expr = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    indices = {tuple(r):i for i,r in enumerate(obs)}
    asks = [(expr[a['query_id']],indices[(a['frame_id'],a['track_id'])]) for a in read(EDGE/'RSI'/p/v/'actions.json')]
    res = {}
    for name,k in [('gaze',2),('with_kd',len(refs))]:
        votes = masks[:k].sum(0)
        free = (votes!=0)&(votes!=k)
        same_pos,same_neg = votes==k,votes==0
        mistakes = masks[1]!=y
        ct = Counter(candidates=y.size,positive=int(y.sum()),disputed=int(free.sum()),
                     missed_unanimous=int((same_neg&y).sum()),false_unanimous=int((same_pos&~y).sum()),
                     active_errors=int(mistakes.sum()),disputed_errors=int((mistakes&free).sum()),asks=len(asks),
                     disputed_asks=sum(int(free[q,j]) for q,j in asks))
        assert ct['missed_unanimous']+ct['false_unanimous']+ct['disputed_errors']==ct['active_errors']
        total = np.zeros((3,2,19))
        gt = 0
        for q,e in enumerate(md['episodes']):
            f = gt_root(tgt)/'gt_template'/v/e['expression_id']/'gt.txt'
            records = np.array([list(map(float,l.split(',')[:8])) for l in f.read_text().splitlines() if l.strip()]).reshape(-1,8)
            st,n = episode(records,frames,ids,boxes,pad,masks[1,q],free[q])
            total+=st
            gt+=n
        assert gt==read(paths[0]/'official_completion.json')['metrics']['GT_Dets']
        assert all(bounds(total)[1]+1e-7>=read(path/'official_completion.json')['HOTA_unrounded'] for path in paths[:k])
        res[name] = dict(stats=total.tolist(),counts=dict(ct))
    return p+'/'+v,dict(menus=res,seals=seals)


def main():
    contract()
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(one,cases()))
    actual = read(PUBLIC/'face_identity_edge_full_20261201.json')['results']
    rows = []
    for p in PAIRS:
        def pct(a,b):return 100*a/max(1,b)
        for m in ('gaze','with_kd'):
            data = [r['menus'][m] for key,r in units.items() if key.startswith(p+'/')]
            z = sum((Counter(r['counts']) for r in data),Counter())
            bound = bounds(np.sum([r['stats'] for r in data],axis=0))[1]
            ref = actual[p]['official']['100_SINGLE']['HOTA']
            rows.append([p,m,pct(z['disputed'],z['candidates']),pct(z['disputed_asks'],z['asks']),z['active_errors'],
                         z['missed_unanimous'],z['false_unanimous'],pct(z['disputed_errors'],z['active_errors']),
                         pct(z['missed_unanimous'],z['positive']),bound,bound-ref])
    name = 'face_query_consensus_bound_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=units,rows=rows))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 只看各方法意见不同的人，能覆盖多少原错误',
        '全量 148 个已评测单元。gaze 为原学生和上轮主动身份比较，with_kd 再含三种同费 KD。此诊断可以独立修正每帧每句每个争议候选；固定一致行，放宽剩余行的官方 HOTA 得到必要上界。表中主动错误、投票与提问重合采用已封存候选上的 IoU≥0.5 一对一标签。',
        table(['方向','可比较输出','争议行%','实问落在争议行%','主动错误行','一致漏掉','一致误报','争议覆盖主动错误%','候选正例一致漏掉%','仅可改争议行 HOTA 上界','上界较满单框'],rows),
        '一致漏掉 + 一致误报 + 争议中原方法的错误，逐单元等于原方法错误总行数。候选正例比例忽略 tracker 完全漏掉的 GT。上界对检测与关联作了有利松弛；超过目标只说明尚有理论空间。多套在线和整视频 KD 的一致性是事后属性，不能用来宣称部署时可免费读出。',
        '[逐单元分子分母、计数、封存散列](face_query_consensus_bound_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    main()
