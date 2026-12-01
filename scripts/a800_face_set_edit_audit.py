"""Attribute corrections and damage to current gaze, same-query transfer, and memory."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_set_online import OUT, PAIRS, ARMS, cases, read, file_sha, atomic_json
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_membership_value import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC
from scripts.a800_face_measurement_tables import table


def video(c):
    p,v,target=c['pair'],c['evaluated_video'],c['target']
    truth=Truth(target,v);obs=truth.obs;md=truth.md
    truth_cache={}
    def match(q,f):
        if (q,f) not in truth_cache:truth_cache[q,f]=truth.matches(q,f)
        return truth_cache[q,f]
    stats=defaultdict(Counter)
    for arm in ARMS:
        d=OUT/arm/p/v
        paid={(b['frame'],q['q'],q['track']) for b in read(d/'forecasts.json') for q in b['forecasts']}
        touched={(f,q) for f,q,_ in paid}
        parent=mask_from_seal(d/'VISUAL',md)
        memo=mask_from_seal(d/'MEMORY',md)
        frame=mask_from_seal(d/'FRAME',md)
        for q,j in zip(*np.nonzero(parent!=memo)):
            f,tr=map(int,obs[j])
            if parent[q,j]!=frame[q,j]:
                assert (f,q) in touched
                origin='paid_id' if (f,q,tr) in paid else 'other_id'
            else:origin='memory'
            desired=tr in match(int(q),f)
            add=bool(memo[q,j])
            key=('recovered' if add else 'removed_FP') if desired==add else ('new_FP' if add else 'lost')
            stats[arm+'/'+origin][key]+=1
        assert sum(sum(stats[arm+'/'+o].values()) for o in ('paid_id','other_id','memory'))==int((parent!=memo).sum())
    return p,v,{k:dict(x) for k,x in stats.items()}


def main():
    seal=read(OUT/'before_GT.json')
    assert len(seal['units'])==444 and len(seal['tasks'])==2220
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in seal['units'].items())
    agg=defaultdict(Counter);units={}
    with ProcessPoolExecutor(8) as workers:
        for p,v,data in workers.map(video,cases()):
            units[p+'/'+v]=data
            for k,x in data.items():agg[p+'/'+k].update(x)
    keys=('recovered','lost','removed_FP','new_FP')
    rows=[]
    for p in PAIRS:
        for o in ('paid_id','other_id','memory'):
            c=agg[p+'/RECURSIVE/'+o]
            n=sum(c.values());gain=c['recovered']-c['lost']+c['removed_FP']-c['new_FP']
            rows.append([p,o,n,*[c[k] for k in keys],gain])
    atomic_json(PUBLIC/'face_set_edit_audit_20261201.json',dict(seal=file_sha(OUT/'before_GT.json'),
        by_unit=units,by_direction={k:dict(v) for k,v in agg.items()}))
    (PUBLIC/'face_set_edit_audit_20261201.md').write_text('# 集合纠错的收益落在哪个物理身份\n\n'+
        table(['方向','纠错位置','改变成员行','恢复正例','损失正例','删除错选','新增错选','正确成员判断净增'],rows)+
        '\n\n相对同一条真实注视流的 VISUAL。paid_id 为当前帧付费过的该句–身份，other_id 是当前帧该句未付费的其他身份，memory 为此前纠错延续到当前帧。这里按固定候选上的逐帧 IoU≥0.5 一对一的事后标签计数；主表另用官方 TrackEval 独立计算。每条改动只归入一类。\n')


if __name__=='__main__':main()
