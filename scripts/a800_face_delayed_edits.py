"""Independent, post-seal error attribution by age of the last query-level observation."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_delayed_aligned import OUT,PREVIOUS,METHODS,read,file_sha,atomic_json,subset_metadata,cases,FPS,mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table


def audit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    md=subset_metadata(t,v);obs,y=labels(md,t,v)
    src=PREVIOUS/'online'/'B0'/p/v;base=mask_from_seal(src/'VISUAL',md)
    signed={k:mask_from_seal(OUT/p/v/k,md) for k in METHODS}
    by=defaultdict(list)
    for act in read(src/'actions.json'):by[act['query_id']].append(act['frame_id'])
    f=obs[:,0];ages=np.full(y.shape,-1,dtype=np.int32)
    for q,e in enumerate(md['episodes']):
        history=np.unique(by[e['expression_id']])
        if not len(history):continue
        prev=np.searchsorted(history,f,'left')-1;ok=prev>=0
        ages[q,ok]=f[ok]-history[prev[ok]]
    out={}
    for k,mask in signed.items():
        groups={'all':np.ones_like(base)}
        if k.startswith('PEER'):
            assert not np.any((mask!=base)&(ages<0))
            groups.update(recent=(ages>=0)&(ages<=2*FPS[t]),older=ages>2*FPS[t])
        out[k]={}
        for name,z in groups.items():
            add=z&mask&~base;drop=z&~mask&base
            out[k][name]=dict(recovered=int((add&y).sum()),introduced=int((add&~y).sum()),
                               lost=int((drop&y).sum()),removed=int((drop&~y).sum()))
        assert sum(out[k]['all'].values())==read(OUT/p/v/'sealed.json')['cost'][k+'_changed']
    return p,v,out


if __name__=='__main__':
    master=read(OUT/'before_GT.json');assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    with ProcessPoolExecutor(8) as pool:rows=list(pool.map(audit,cases()))
    summary={};lines=[]
    for p in sorted({p for p,_,_ in rows}):
        sums=defaultdict(lambda:defaultdict(Counter))
        for pair,v,out in rows:
            if p!=pair:continue
            for k,g in out.items():
                for group,c in g.items():sums[k][group].update(c)
        for k in ('R_ALIGNED','PEER_FLAT','PEER_FIXED','PEER_LEARNED'):
            for scope,c in sums[k].items():
                if k!='PEER_LEARNED' and scope!='all':continue
                lines.append([p,k,scope,c['recovered'],c['lost'],c['introduced'],c['removed'],c['recovered']+c['removed']-c['lost']-c['introduced']])
        summary[p]=sums
    atomic_json(OUT/'offline_edits.json',rows)
    atomic_json(PUBLIC/'face_delayed_edits_20261201.json',dict(summary=summary,raw_sha=file_sha(OUT/'offline_edits.json'),raw=str(OUT/'offline_edits.json')))
    (PUBLIC/'face_delayed_edits_20261201.md').write_text('# 封存后逐行核对名单的变化\n\n'+
        table(['方向','读出','最近同句提问时距','恢复正确','失去正确','新增误选','删除误选','净纠正成员错误'],lines)+
        '\n\n按固定 MOT 候选逐帧 IoU≥0.5 与 GT 一对一匹配。recent 为过去两秒，older 为更早。各视频先核对改变的行数等于生成收据，HOTA 的官方全阈值匹配与关联另行计算。[机器表](face_delayed_edits_20261201.json)\n')
