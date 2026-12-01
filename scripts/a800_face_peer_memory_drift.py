"""Identify why a carried appearance opinion becomes a wrong tracker row."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import numpy as np

from scripts.a800_face_peer_memory_age import DEST
from scripts.a800_face_peer_memory import OUT,EDGE,EVIDENCE,panel,PAIRS,PUBLIC,read,file_sha,atomic_json,table,subset_metadata,mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels


def one(c):
    p,v,tgt = c['pair'],c['evaluated_video'],c['target']
    md = subset_metadata(tgt,v)
    src = DEST/p/v/'LATER'
    assert read(src/'official_completion.json')['prediction_seal_sha256']==file_sha(src/'predictions_seal.json')
    base = mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    both = mask_from_seal(OUT/p/v/'LEARN',md)
    late = mask_from_seal(src,md)
    obs,gt = labels(md,tgt,v)
    with np.load(EVIDENCE/p/v/'predictions.npz') as f:
        keys,flags = f['keys'],f['flags']
    anchors = {t:list(rows) for t,rows in groupby(range(len(keys)),key=lambda i:keys[i,1])}
    last = None
    counts = Counter()
    lookup = {}
    for t,ix in groupby(range(len(obs)),key=lambda i:obs[i,0]):
        ix = np.array(list(ix))
        ids = obs[ix,1]
        present = set(ids)
        lookup = {k:j for k,j in lookup.items() if k[1] in present and t==last+1}
        for i in anchors.get(t,()):
            q,_,j,tr = keys[i]
            asked,_,n,_ = flags[i]
            if not asked and n>=2:
                lookup[q,tr] = j
            else:
                lookup.pop((q,tr),None)
        for q,col in zip(*np.nonzero(base[:,ix]!=late[:,ix])):
            j = ix[col]
            before = lookup[q,ids[col]]
            assert obs[before,0]<t and obs[before,1]==ids[col]
            kind = 'introduced' if late[q,j]!=gt[q,j] else 'fixed'
            if gt[q,before]!=gt[q,j]:
                change = 'target_changed'
            elif both[q,before]!=both[q,j]:
                change = 'decision_changed'
            else:
                change = 'same_target_and_decision'
            counts[kind+'/'+change]+=1
        last = t
    assert sum(counts.values())==int(np.count_nonzero(base!=late))
    return p+'/'+v,dict(counts)


def report():
    with ProcessPoolExecutor(8) as pool:
        data = dict(pool.map(one,panel()))
    rows = []
    for p in PAIRS:
        z = sum((Counter(r) for name,r in data.items() if name.startswith(p+'/')),Counter())
        for kind in ('introduced','fixed'):
            vals = [z[kind+'/'+s] for s in ('target_changed','decision_changed','same_target_and_decision')]
            rows.append([p,kind,*vals,sum(vals),100*vals[-1]/sum(vals) if sum(vals) else '—'])
    name = 'face_peer_memory_drift_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=data,source=file_sha(DEST/'before_GT.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 沿用外观意见后引入的错误，在注视当时已经存在吗',
        '独立 GT 诊断逐行追踪 40 个封存单元。只计因沿用意见而改变原学生决定的后续行。与上次该句该身份被登记外观意见的实际帧比较，先按候选 GT 成员是否改变分组；GT 相同时再按新读出的输出是否改变区分。',
        table(['方向','新增错误/改对','GT 成员改变','GT 相同但输出改变','GT 与新读出均与当时相同','改行总数','均相同%'],rows),
        'GT 与新读出都相同且本次引入错误，说明这个输出在首次登记时就已与 GT 不符。本次相对原学生引入错误还取决于该学生在当前帧的决定。不能仅凭这些行将原因归给身份离场或语义漂移。',
        '[即时和沿用 HOTA 的同流归因](face_peer_memory_age_20261201.md)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':
    report()
