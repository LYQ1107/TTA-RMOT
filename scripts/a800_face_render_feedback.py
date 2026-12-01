"""Check how much learning signal exists in the equal-render randomized audit slots."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from flex_uda.active.survival_gaze import Contradiction
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_render_budget import OUT as SOURCE, atomic_json, file_sha, generation_guard, read
from scripts.a800_face_track_allocation import subset_metadata

NAME = 'face_render_feedback_20261202'
OUT = SOURCE.parent / NAME
MODE = 'BUDGET_RECURSIVE'
FORECASTS = ('fixed','local','shared')


def generate():
    guard = generation_guard()
    source=SOURCE/'before_GT.json'
    manifest=read(source)
    assert not manifest['gt'] and manifest['exact_render_budget']
    covered=defaultdict(list)
    for p,h in sorted(manifest['units'].items()):
        root=Path(p)
        m,d,v=root.parts[-3:]
        if m==MODE:
            assert h==file_sha(root/'sealed.json')
            covered[d].append((v,root))
    packed={}
    for d,roots in sorted(covered.items()):
        shared=Contradiction()
        for v,p in roots:
            local=Contradiction()
            receipt=read(p/'sealed.json')
            path=p/'routes.json'
            assert receipt['files']['routes.json']==file_sha(path)
            entries=defaultdict(list)
            for x in read(path):
                entries[x['frame']].append(x)
            trace=[]
            for f,shots in sorted(entries.items()):
                for x in shots:
                    base,risk=x['base'],x['risk']
                    local_risk=float(local.chance(base,risk))
                    assert local_risk==x['forecast']
                    trace.append(dict(x,fixed=risk,local=local_risk,shared=float(shared.chance(base,risk)),
                                      previous_shared_audits=int(shared.count.sum()),previous_local_audits=int(local.count.sum())))
                for x in shots:
                    if x['audit']:
                        for state in (local,shared):
                            state.observe(x['base'],x['risk'],x['answer'])
            dst=OUT/d/(v+'.json')
            atomic_json(dst,dict(gt=len(guard),trace=trace,origin=file_sha(path)))
            packed[str(dst)]=file_sha(dst)
    assert len(packed)==26 and not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,source=file_sha(source),forecasts=packed))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    source=OUT/'before_GT.json'
    prior=read(source)
    assert not prior['gt']
    groups=defaultdict(dict)
    divergence=defaultdict(Counter)
    for fname,digest in sorted(prior['forecasts'].items()):
        p=Path(fname)
        assert file_sha(p)==digest
        z=read(p)
        assert not z['gt']
        d,v=p.parent.name,p.stem
        md=subset_metadata('SportsMOT',v)
        y=truth(md,'SportsMOT',v)
        coords={tuple(a):i for i,a in enumerate(md['videos'][v]['observations'])}
        data=np.zeros((2,7))
        for x in z['trace']:
            f,t,q=x['frame'],x['track'],x['q']
            signal=x['answer'] if not x['base'] else 1-x['answer']
            error=x['base']!=bool(y[q,coords[f,t]])
            probs=np.array([x[k] for k in FORECASTS])
            losses=np.r_[1,(probs-signal)**2,(probs-error)**2]
            data[0]+=losses
            if x['audit']:
                data[1]+=losses
        groups[d][v]=data
        fix=SOURCE/'BUDGET_FIXED'/d/v/'actions.json'
        rec=SOURCE/MODE/d/v/'actions.json'
        address=lambda a:(a['frame_id'],a['query_id'],a['track_id'])
        main,compare=({address(a) for a in read(s)} for s in (fix,rec))
        divergence[d].update(questions=len(main),new_addresses=len(compare-main))
    rows,checks,stats=[],[],{}
    for d,j in groups.items():
        video=np.stack(list(j.values()))
        rnd=np.random.RandomState(0).randint(len(video),size=(2000,len(video)))
        draws=video[rnd].sum(1)
        sums=video.sum(0)
        vals=sums[:,1:]/sums[:,0,None]
        detail={}
        for i,which in enumerate(('全部被改问槽','指定随机审计')):
            for outcome in (('teacher',1),('gt',4)):
                name,start=outcome
                effect=(draws[:,i,start+1]-draws[:,i,start+2])/draws[:,i,0]
                ci95=np.quantile(effect,[.025,.975]).tolist()
                a=vals[i,start-1:start+2]
                delta=float(a[1]-a[2])
                detail[which,name]=dict(delta=delta,ci95=ci95)
                rows.append([d,which,name,int(sums[i,0]),*a.tolist(),delta,ci(ci95)])
        proxy=detail['指定随机审计','teacher']
        target=detail['指定随机审计','gt']
        checks.append([d,proxy['ci95'][0]>0,target['delta']>=0])
        stats[d]=[r for r in rows if r[0]==d]
    success=all(r[1] and r[2] for r in checks)
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(source),passed=success,tests=checks,rows=stats,divergence=divergence))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 等真实渲染费下递归校准的有效信息',
        '固定已封存问题和全部原教师回答。按录像 ID 重放，实际选择地址固定，新增模型前向零次。'
        '每一批在更新前用本地和跨视频历史各给出风险。只有预先指定的审计答案加到各自计数器。'
        'Brier 越低越好，最后两列对本地减共享给出点值与原录像聚类区间。',
        table(['方向','样本','参照','数量','固定 Brier','原递归 Brier','共享 Brier','原递归减共享','95%区间'],rows),
        table(['方向','已购地址','递归相对固定新增地址','审计教师区间下界>0','审计GT点值不降'],
              [[d,divergence[d]['questions'],divergence[d]['new_addresses'],a,b] for d,a,b in checks]),
        '此结果只测同一真实教师流下的校准。扩大到新的主动调度还需要重新测量选址和官方跟踪收益。'
        '生成打开目标 GT 为 0，离线评价使用冻结的一对一真值。全部为开发数据。',
        '[事后机制登记](face_render_and_type_protocol_20261202.md)',
    ))+'\n')
    print(checks,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('generate','evaluate'))
    globals()[p.parse_args().mode]()
