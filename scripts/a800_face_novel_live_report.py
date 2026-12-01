"""Score held novel acquisitions and their unchanged-clock official outputs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_local_review_report import FIELDS, compare
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_novel_live import LOCAL, MODES, NAME, OUT
from scripts.a800_face_reserve_tracking import SLOT_OUT
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

EFFECTS=(('TARGETED_LOCAL','UNIFORM_LOCAL'),('TARGETED_LOCAL','DONOR_LOCAL'),
         ('TARGETED_LOCAL','REVIEW_LOCAL'),('TARGETED_BLEND','TARGETED_LOCAL'))


def rows(item):
    from scripts.a800_face_proxy_risk import truth

    name,pin=item
    path=Path(name)
    file=path/'sealed.json'
    assert file_sha(file)==pin
    receipt=read(file)
    assert not receipt['GT_open_attempts']
    c=receipt['changes']
    d,v=path.parts[-2:]
    data=OUT/'answers'/d/v/'observations.json'
    assert file_sha(data)==read(data.with_name('sealed.json'))['sha']
    raw=read(data)
    if not c:
        return d,v,{},receipt['teacher']
    tasks={a['method']:a for a in receipt['tasks']}
    t=read(Path(tasks['KEEP']['folder'])/'predictions_seal.json')['target']
    md=subset_metadata(t,v)
    ids={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    coords={tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    gt=truth(md,t,v)
    p0=next(x for x in read(SLOT_OUT/'tracking_before_GT.json')['tasks']
            if x['pair']==d and x['video']==v and x['method']=='DROP')
    base=mask_from_seal(Path(p0['folder']),md)
    keywords={k:{x['slot']:x['direction'] for x in vals} for k,vals in raw.items()}
    counts=defaultdict(Counter)
    for arm,z in c.items():
        y=mask_from_seal(Path(tasks[arm]['folder']),md)
        more,less=y&~base,base&~y
        assert int(more.sum())==z['add'] and int(less.sum())==z['remove']
        counts[arm,'all'].update(footprint=z['footprint'],new_tp=int((more&gt).sum()),
             new_fp=int((more&~gt).sum()),lost_tp=int((less&gt).sum()),lost_fp=int((less&~gt).sum()))
        for a in z['actions']:
            idx=(ids[a['query']],coords[a['frame'],a['track']])
            present=bool(gt[idx])
            yes=a['p']>.5
            bucket='donor_or_review'
            if arm in ('TARGETED_LOCAL','TARGETED_BLEND','UNIFORM_LOCAL'):
                m=keywords['UNIFORM' if arm=='UNIFORM_LOCAL' else 'TARGETED'].get(a['slot'],0)
                bucket={1:'source_yes',-1:'source_no',0:'fallback'}[m]
            for kind in ('all',bucket):
                counts[arm,kind].update(calls=1,positive=int(present),tp=int(present and yes),fp=int(not present and yes))
    return d,v,counts,receipt['teacher']


def main():
    f=OUT/'before_GT.json'
    latest=read(f)
    evaluation=OUT/'official_inputs.json'
    got=read(OUT/'official.json')
    assert got['seal']==file_sha(evaluation) and read(evaluation)['all_manifest']==file_sha(f)
    assert not latest['gt'] and latest['episodes']==3506 and len(latest['units'])==148
    summary,errors,effects=compare(latest['tasks'],MODES,EFFECTS)
    with ProcessPoolExecutor(8) as pool:
        q=list(pool.map(rows,latest['units'].items()))
    metrics=defaultdict(Counter)
    cost=defaultdict(Counter)
    for d,v,e,t in q:
        for (m,group),z in e.items():
            metrics[d,m,group].update(z)
        for mode,x in t.items():
            cost[d,mode].update(x)
    assert sum(x['calls'] for x in cost.values())==2335
    assert all(e['tokens']==394*e['calls'] for e in cost.values())
    fields=('calls','positive','tp','fp','footprint','new_tp','new_fp','lost_tp','lost_fp')
    detail=[[d,m,g,*[v[k] for k in fields]] for (d,m,g),v in sorted(metrics.items())]
    mean={m:{k:float(np.mean([a[m][k] for a in summary.values()])) for k in FIELDS} for m in MODES}
    a='TARGETED_LOCAL'
    comparisons={}
    at_once=sum(all(g[a]['HOTA']>g[b]['HOTA'] for b in ('DONOR_LOCAL','UNIFORM_LOCAL')) for g in summary.values())
    for b in ('DONOR_LOCAL','UNIFORM_LOCAL'):
        comparisons[b]=dict(delta=mean[a]['HOTA']-mean[b]['HOTA'],det_re=mean[a]['DetRe']-mean[b]['DetRe'])
    passed=at_once>=5 and all(x['delta']>=.5 and x['det_re']>=0 for x in comparisons.values())
    main=[[d,k,*[v[k][m] for m in FIELDS]] for d,v in (*summary.items(),('均值',mean)) for k in MODES]
    buys=[[d,k,*[v[f] for f in ('calls','tokens','forward')]] for (d,k),v in sorted(cost.items())]
    ns=read(OUT/'answers_before_GT.json')
    assert latest['answers']==file_sha(OUT/'answers_before_GT.json') and not ns['GT_open_attempts']
    gpu=OUT/'gpu.json'
    worker_seals=[OUT/f'worker_{i}'/'sealed.json' for i in range(len(read(gpu)['devices']))]
    teacher_wall=max(path.stat().st_mtime for path in worker_seals)-gpu.stat().st_mtime
    assert teacher_wall>=0
    atomic_json(PUBLIC/(NAME+'.json'),dict(scope=3506,scope_video=148,metrics=summary,mean=mean,effects=effects,
       vendor_errors=errors,actual_buys=buys,desc=detail,passed=passed,paired_positive=at_once,delta=comparisons,
       teacher_wall=teacher_wall,teacher_wall_basis='GPU layout seal to final worker seal',readout_wall=latest['wall'],manifest=str(f),seal=file_sha(f),GT_open_attempts=0))
    delta=[]
    for d,stat in effects.items():
        for name,value in stat.items():
            ci=value['ci']
            delta.append([d,name,value['hota'],value['det_re'],value['improved'],value['video_groups'],
                          '—' if ci is None else f'[{ci[0]:+.3f}, {ci[1]:+.3f}]'])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 等费用的新矛盾地址与跟踪收益',
        '定向和均匀的新地址在独立官评之前已因果封存。每个方向全数进入，148 个方向–视频、3,506 个表达。'
        '每臂 1,171 个槽使用同预算真实答复，其余槽共用。真实新买 2,335 个答复，无新候选的 7 个对照槽用等费原答。'
        '同址 0.6 秒是所有新臂的固定表现范围。KEEP 与 GLOBAL（表中 FIXED）提供不同共享状态的历史对照。',
        f'定向版同时超过两个等费用对照 {at_once}/6 向，晋级{"通过" if passed else "未通过"}。'
        f'官方 TP 加权复算最大误差 {max(errors.values()):.3g}。',
        table(['方向','方法',*FIELDS],main),
        table(['方向','效果','Δ HOTA','Δ DetRe','正向原录像','原录像','95% 区间'],delta),
        '## 候选答复及实际观察改动',
        table(['方向','方法','采集类型',*fields],detail),
        '## 开销',
        table(['方向','策略','真实新增问','视觉 token','累计 forward 秒'],buys),
        f'A800 从 GPU 分配封存到最后工作进程封存历时 {teacher_wall:.2f} 秒，读出墙钟 {latest["wall"]:.2f} 秒。'
        '固定时钟回放不能作为端到端 fresh 加速证据。所有数据是 DEV。',
        '[预登记](face_novel_live_protocol_20261202.md) · [机器表](face_novel_live_20261202.json)',
    ])+'\n')
    print(comparisons,at_once,passed,flush=True)


if __name__=='__main__':
    main()
