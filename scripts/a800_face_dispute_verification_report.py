"""Measure teacher discrimination and net true identity changes after sealing."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.a800_face_dispute_verification import ROOT,PUBLIC,PAIRS,POLICIES,BASES,SCOPES,read,file_sha,atomic_json
from scripts.a800_face_stay_switch_analysis import labels,subset_metadata
from scripts.a800_face_measurement_tables import table


def unit(job):
    k,h=job
    p,v=k.split('/')
    path=ROOT/'decisions'/(k+'.json')
    assert file_sha(path)==h
    md=subset_metadata(PAIRS[p][1],v)
    obs,y=labels(md,PAIRS[p][1],v)
    ix={tuple(point):i for i,point in enumerate(obs)}
    qs={ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
    results={}
    for mode,rec in read(path).items():
        gain=np.array([int(y[qs[r['q']],ix[r['t'],r['new_id']]])-int(y[qs[r['q']],ix[r['t'],r['old_id']]])
                       for r in rec['listings']],int)
        for method,x in rec['policies'].items():
            take=np.asarray(x['swap'],bool)
            cost=x['cost']
            results[mode+'/'+method]=dict(n=len(gain),should_swap=int((gain>0).sum()),should_keep=int((gain<0).sum()),
                both_same=int((gain==0).sum()),swaps=int(take.sum()),recovered=int((take&(gain>0)).sum()),
                lost=int((take&(gain<0)).sum()),net=int(gain[take].sum()),correct_mixed=int(((take&(gain>0))|(~take&(gain<0))).sum()),
                **{key:z for key,z in cost.items() if key!='end_loss'})
    return k,results


def report():
    sealed=read(ROOT/'forecast_seal.json')
    assert sealed['gt']==0 and sealed['plan']==file_sha(ROOT/'plans.json')
    with ProcessPoolExecutor(10) as pool:
        units=dict(pool.map(unit,sealed['units'].items()))
    rows=[]
    intervals=[]
    points={}
    costs=[]
    gate={}
    for p in PAIRS:
        groups=defaultdict(list)
        for k,r in units.items():
            pair,v=k.split('/')
            if pair==p:
                groups[v.rsplit('_c',1)[0]].append(r)
        draws=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
        for base in BASES:
            for scope in SCOPES:
                def group(m):
                    return [sum((Counter(v[base+'/'+scope+'/'+m]) for v in vs),Counter()) for vs in groups.values()]
                # Counter addition discards nonpositive values, so signed net is always derived from rec/lost.
                by={}
                for m in POLICIES:
                    vs=group(m)
                    a=sum(vs,Counter())
                    a['net']=a['recovered']-a['lost']
                    by[m]=a
                    n=a['n']
                    mixed=a['should_swap']+a['should_keep']
                    rows.append([p,base,scope,m,n,a['should_swap'],a['should_keep'],a['both_same'],a['swaps'],a['recovered'],a['lost'],a['net'],
                                 a['correct_mixed']/mixed if mixed else None])
                    costs.append([p,base,scope,m,a['logical'],a['unique'],a['visual_tokens'],a['forward_shares'],
                                  a['audit_pairs'],a['independent_audits'],a['clip_chosen']])
                    if m=='ALWAYS' and p=='C2' and base=='MEAN' and scope=='ALL':
                        assert n==645 and a['net']==12
                    for ref in (('KEEP','AUDIT_CYCLE','AUDIT_FRAME','AUDIT_CLIP') if m=='AUDIT_RSI' else ('KEEP',)):
                        rr=group(ref)
                        ds=np.array([(s['recovered']-s['lost'])-(r['recovered']-r['lost']) for s,r in zip(vs,rr)])
                        den=np.array([s['n'] for s in vs])
                        lo=hi=None
                        if den.sum() and p not in ('C2','C5') and np.count_nonzero(den)>1:
                            d=den[draws].sum(1)
                            lo,hi=np.percentile(ds[draws].sum(1)[d>0]/d[d>0],[2.5,97.5]).tolist()
                        intervals.append([p,base,scope,m,ref,int(ds.sum()),ds.sum()/n if n else None,lo,hi])
                if base=='PARENT' and scope=='ONE':
                    points[p]=[(by[m]['net']/by[m]['n'] if by[m]['n'] else None) for m in ('AUDIT_RSI','AUDIT_CYCLE')]
                    gate[p]=by['AUDIT_RSI']['net']>0
                    assert len({by[m]['logical'] for m in ('AUDIT_RSI','AUDIT_CLIP','AUDIT_CYCLE','AUDIT_FRAME')})==1
    improvement=np.mean([a-b for a,b in points.values()]) if all(None not in a for a in points.values()) else None
    expand=bool(sum(gate.values())>=4 and (gate['C3'] or gate['C4']) and improvement is not None and improvement>0)
    name='face_dispute_verification_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,cost=costs,intervals=intervals,units=units,gate=gate,
                improvement=improvement,expand=expand,seal=file_sha(ROOT/'forecast_seal.json')))
    safe=lambda rr:[[x if x is not None else '—' for x in row] for row in rr]
    header=['方向','起点','范围','决策','分歧对','该换','应留','任一相同','实际换','纠正','误换','净恢复','真假混合对准确率']
    filtered=[r for r in rows if r[1:4]==['PARENT','ONE','AUDIT_RSI']]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 在两个真实候选之间，教师复核能解决多少分歧',
       '真实强学生上每个有分歧的帧只提一对。递归臂相对先前名单净恢复为正的方向数为 '+str(sum(gate.values()))+'/6，较同计费轮换每对恢复量的宏均值差为 '+str(improvement)+'，正式时钟先导门槛为 '+str(expand)+'。',
       table(header,safe(filtered)),
       '## 全部分歧与视野对照',table(header,safe(rows)),
       '## 复核成本',table(['方向','起点','范围','决策','逻辑问数','独立原始键','视觉 token','按原批次分摊秒','审计对','独立审计对','选 CLIP 对数'],costs),
       '计费单位是一句对一个人的一次核查。两人的三视野审计计六问，缺历史的 CLIP 若复用 CROP，独立原始键去重。这里为重放已封存回答；新 GPU 前向为零。ALL 是全集诊断，ONE 的分母是有模板分歧的探针帧，两种范围都不代表全程 25% 时钟。所得值为同人数的匹配增减。区间按原视频聚类，KITTI 四视频只报点估计。全部数据用于开发。',
       '[完整预登记](face_dispute_verification_protocol_20261201.md) · [逐视频数据与区间](face_dispute_verification_20261201.json)'])+'\n')
    print(filtered,improvement,expand,flush=True)


if __name__=='__main__':
    report()
