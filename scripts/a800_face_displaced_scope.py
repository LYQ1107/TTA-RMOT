"""Post-seal location of the prediction errors induced by a first fixation."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_displaced_cross import OUT,PAIRED,PAIRS,sample,read,file_sha,atomic_json,PUBLIC,table,mask_from_seal
from scripts.a800_face_delayed_diagnose import Truth


def one(c):
    p,v=c['pair'],c['evaluated_video']
    truths=Truth(c['target'],v)
    roots={a:OUT/a/p/v for a in ('PP','RP','PR','RR')}
    result={}
    f=read(roots['PP']/'sealed.json')['fork']
    if f is None:return p,v,result
    x=read(PAIRED/'AUDIT'/p/v/'pairs.json')[0]
    assert x['frame']==f
    xy=[(a['q'],a['track']) for a in x['options'].values()]
    q0={q for q,_ in xy};track0={tr for _,tr in xy}
    cache={}
    base=mask_from_seal(roots['PP']/'CONFIRMED',truths.md)
    for arm in ('RP','PR','RR'):
        after=mask_from_seal(roots[arm]/'CONFIRMED',truths.md)
        sums=defaultdict(Counter)
        for q,j in zip(*np.nonzero(base!=after)):
            t,tr=map(int,truths.obs[j])
            assert t>=f
            q=int(q)
            if (q,t) not in cache:cache[q,t]=truths.matches(q,t)
            y=tr in cache[q,t];positive=bool(after[q,j])
            scope=('same_query' if q in q0 else 'other_query')+'/'+('same_track' if tr in track0 else 'other_track')
            period='first' if t==f else 'later'
            direction='recover' if positive and y else 'new_FP' if positive else 'lost' if y else 'remove_FP'
            sums[period+'/'+scope][direction]+=1
        result[arm]={k:dict(vv) for k,vv in sums.items()}
    return p,v,result


def main():
    index=read(OUT/'before_eval.json')
    assert len(index['units'])==48 and all(file_sha(Path(d)/'sealed.json')==sha for d,sha in index['units'].items())
    with ProcessPoolExecutor(6) as pool:
        units={p+'/'+v:res for p,v,res in pool.map(one,sample())}
    all_stats=defaultdict(Counter)
    for key,res in units.items():
        for arm,counts in res.items():
            for k,values in counts.items():all_stats[key.split('/')[0]+'/'+arm+'/'+k].update(values)
    rows=[]
    for p in PAIRS:
        for arm in ('RP','PR','RR'):
            net=[];tot=0
            for q in ('same_query','other_query'):
                for tr in ('same_track','other_track'):
                    s=all_stats[p+'/'+arm+'/later/'+q+'/'+tr]
                    tot+=sum(s.values())
                    net.append(s['recover']+s['remove_FP']-s['lost']-s['new_FP'])
            rows.append([p,arm,tot,*net,sum(net)])
    prior=read(PUBLIC/'face_displaced_results_20261201.json')['results']
    for p,a,*r in rows:
        if a=='RR':
            assert r[-1]==prior[p]['delta'].get('after_net',0)
    name='face_displaced_scope_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=units,seal=file_sha(OUT/'before_eval.json'),groups=all_stats))
    (PUBLIC/(name+'.md')).write_text('# 首次选题的影响落在哪些身份和表达\n\n'+
        '封存后逐行比较交叉回放三臂与 P/P 的完整 CONFIRMED 名单。下表只看首次分歧之后的帧；“同”指属于原问题或备选回访两者的查询编号或物理身份。各列是净纠错行数（恢复真目标与去掉误检，减去丢失真目标和新增误检）。机器表保留首次帧及之后各组的四类正反向原始数。\n\n'+
        table(['方向','首问/后续','改变行数','同句同人','同句他人','他句同人','他句他人','净纠错'],rows)+
        '\n\n这是对已知结果的事后定位；长轨迹贡献更多观测，净纠错不能替代官方 HOTA。R/R 的后续总数逐方向与独立的单次干预审计相同。\n\n[同一批视频的官方指标](face_displaced_cross_20261201.md) · [分组原始计数](face_displaced_scope_20261201.json)\n')


if __name__=='__main__':main()
