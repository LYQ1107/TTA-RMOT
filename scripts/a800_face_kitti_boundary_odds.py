"""Replay previously paid answer residuals at the fixed KITTI selection boundary."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_entry_budget as archive
from scripts.a800_face_kitti_chroma_replay import seal_selection
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_kitti_boundary_odds_20261203'
OUT = archive.OUT.with_name(NAME)
gaze, read, sha, write = archive.gaze, archive.read, archive.sha, archive.write
ARMS = ('BASE','HELD','TRANSPORT','ADAPT')
DIRECTIONS = ('C2','C5')
TTL = 10


def readouts(probability, prior, previous_odds, decay):
    held = prior + decay*(probability-prior)
    residual = np.clip(logit(probability)-previous_odds,-4,4)
    transported = prior + decay*(expit(logit(prior)+residual)-prior)
    return held,transported


def project(prob,rank,k):
    barrier = np.where(rank < k-2,0,np.where(rank >= k+2,2,1))
    proposal = np.lexsort((rank,-prob,barrier),axis=1)
    mask = np.zeros_like(rank,dtype=bool)
    np.put_along_axis(mask,proposal,np.arange(rank.shape[1])[None,:]<k,axis=1)
    return mask


def replay(obs, base, margin, paid, audit=None):
    """Compute evidence only from the current contiguous track and earlier answers."""
    dimensions = len(base),len(np.unique(obs[:,1]))
    _, track_col = np.unique(obs[:,1],return_inverse=True)
    last = np.full(dimensions[1], -2, dtype=int)
    answered = np.full(dimensions,-10**8,dtype=int)
    values = np.full(dimensions,.5)
    old_odds = np.zeros(dimensions)
    seen = defaultdict(list)
    for frame,q,tr,_,p in paid:
        seen[frame].append((q,tr,float(np.clip(p,.01,.99))))
    output = {a:base.copy() for a in ARMS}
    statistics = np.zeros((dimensions[1],2))
    total=np.array([1.,.5])
    loss=np.zeros(3)
    checked,informative,frames_supported = 0,0,0
    for frame,ix in gaze.by_frame(obs).items():
        ids = np.asarray(obs[ix,1])
        tracks = track_col[ix]
        n = len(ix)
        own = base[:,ix]
        shape = own.shape
        degrees = np.argsort(np.lexsort((np.broadcast_to(ids,shape),-margin[:,ix],~own),axis=1),axis=1)
        ranks = (n-degrees-.5)/n
        k = own.sum(1,keepdims=True)
        assert np.array_equal(degrees<k,own)
        broken = tracks[last[tracks]!=frame-1]
        answered[:,broken] = -10**8
        elapsed = frame - answered[:,tracks]
        active = elapsed<=TTL
        decay = np.exp2(-np.minimum(elapsed,TTL)/TTL) * active
        held,transport = readouts(values[:,tracks],ranks,old_odds[:,tracks],decay)
        folds = total-statistics[tracks]
        weight = np.clip(folds[:,1]/folds[:,0],0.,1.)
        mixed = held+weight*(transport-held)
        observed = seen.get(frame,())
        if observed:
            place = {int(tr):i for i,tr in enumerate(ids)}
            q = np.asarray([o[0] for o in observed],int)
            col = np.asarray([place[o[1]] for o in observed],int)
            labels = np.asarray([o[2] for o in observed],float)
            assert len(set(zip(q,col)))==len(observed)
            use = active[q,col]
            a,b,c = (s[q,col][use] for s in (held,transport,mixed))
            y=labels[use]
            diff=b-a
            updates=np.column_stack((diff**2,diff*(y-a)))
            train_tracks=tracks[col[use]]
            if audit is not None:
                audit.extend((int(i),int(j),float(y0),float(a0),float(b0),float(c0)) for i,j,y0,a0,b0,c0 in
                             zip(q[use],ix[col[use]],y,a,b,c,strict=True))
            checked+=int(use.sum())
            informative+=int((diff!=0).sum())
            loss+=np.square(np.stack((a,b,c))-y).sum(1)
            answered[q,tracks[col]]=frame
            values[q,tracks[col]]=labels
            old_odds[q,tracks[col]]=logit(ranks[q,col])
            active[q,col]=True
            for s in (held,transport,mixed):
                s[q,col]=labels
        boundary = (degrees>=k-2)&(degrees<k+2)
        touched = np.any(active&boundary,axis=1)&(k[:,0]>0)&(k[:,0]<n)
        if touched.any():
            frames_supported+=int(touched.sum())
            for arm,p in zip(ARMS[1:],(held,transport,mixed),strict=True):
                selected = own.copy()
                selected[touched] = project(p[touched],degrees[touched],k[touched])
                np.testing.assert_array_equal(selected.sum(1),k[:,0])
                np.testing.assert_array_equal(selected[~boundary],own[~boundary])
                output[arm][:,ix]=selected
        if observed:
            np.add.at(statistics,train_tracks,updates)
            total+=updates.sum(0)
        last[tracks]=frame
    return output,dict(repeated=checked,informative=informative,losses=loss.tolist(),lists=frames_supported,
                       final_unconditional_weight=float(np.clip(total[1]/total[0],0.,1.)))


def contract():
    obs = np.array([[f,tr] for f in (1,2,3,5,6) for tr in (2,5,7)])
    base = np.tile([True,False,False],(1,5))
    raw = np.tile([.75,.1,-.5],(1,5))
    paid = [(1,0,5,'F',.99),(2,0,5,'F',.97),(3,0,7,'F',.96)]
    no_evidence,_=replay(obs,base,raw,[])
    assert all(np.array_equal(m,base) for m in no_evidence.values())
    full,info = replay(obs,base,raw,paid)
    part,_ = replay(obs[:6],base[:,:6],raw[:,:6],paid[:2])
    assert info['repeated']==1
    for a,m in full.items():
        np.testing.assert_array_equal(m[:,:6],part[a])
        np.testing.assert_array_equal(m[:,9:],base[:,9:])
        assert (m.reshape(-1,3).sum(1)==1).all()
    assert full['ADAPT'][0,1] and not full['ADAPT'][0,0]
    current = np.array([.5,.6]); p=np.array([.2,.3])
    held,new = readouts(p,current,logit(np.array([.4,.4])),.5)
    np.testing.assert_allclose(held,[.35,.45])
    np.testing.assert_allclose(logit((new-current)/.5+current)-logit(current), logit(p)-logit(.4))
    valid = project(np.array([[0.,0.,1.,1.,1.,1.]]),np.array([[0,1,2,3,4,5]]),np.array([[3]]))
    assert valid[0,0] and not valid[0,5] and valid.sum()==3
    print('PASS odds transport, fixed boundary, equal counts, isolated repeat and contiguous prefix',flush=True)


def unit(item):
    guard=gaze.generation_guard()
    source,h=item
    pin=Path(source)
    assert sha(pin)==h
    z=read(pin)
    assert not z['GT_open_attempts']
    d,v,_,_,md,obs,base,margin = archive.bank(z['unit'])
    folder=OUT/d/v
    receipt=folder/'sealed.json'
    if receipt.exists():
        p=read(receipt)
        assert p['source']=={source:h} and not p['GT_open_attempts']
        return str(receipt),sha(receipt)
    scores, info = replay(obs,base,margin,z['paid'])
    cutoff=z['cut']
    keep=obs[:,0]<=cutoff
    partial,_ = replay(obs[keep],base[:,keep],margin[:,keep],[r for r in z['paid'] if r[0]<=cutoff])
    root=dict(z['unit']['task'],method='BASE')
    tasks={}
    new={}
    edits={}
    for a,result in scores.items():
        np.testing.assert_array_equal(partial[a],result[:,keep])
        equivalent = next((b for b in tasks if np.array_equal(scores[b],result)),None)
        task = root if a=='BASE' else dict(tasks[equivalent],method=a) if equivalent else seal_selection(
            folder/a,md,root,result,base,d,a)
        if a != 'BASE' and not equivalent:
            new[a]=task
        tasks[a]=task
        edits[a]=int((result & ~base).sum())
    assert not guard
    write(receipt,dict(source={source:h},tasks=tasks,new=new,
        pins={a:sha(Path(t['folder'])/'predictions_seal.json') for a,t in tasks.items()},
        edits=edits,statistics=info,expressions=len(base),calls=z['unit']['calls'],tokens=z['unit']['tokens'],
        GT_open_attempts=len(guard)))
    return str(receipt),sha(receipt)


def generate():
    contract()
    guard=gaze.generation_guard()
    source=archive.OUT/'before_GT.json'
    previous=read(source)
    assert not previous['GT_open_attempts'] and len(previous['plans'])==148
    refs=[(p,h) for p,h in previous['plans'].items() if Path(p).parent.name in DIRECTIONS]
    assert len(refs)==8
    start=perf_counter()
    with ProcessPoolExecutor(6) as pool:
        units=dict(pool.map(unit,sorted(refs)))
    assert not guard
    write(OUT/'before_GT.json',dict(source={str(source):sha(source)},units=units,GT_open_attempts=0,
                                  seconds=perf_counter()-start))
    print('SEALED all eight KITTI direction-video units',flush=True)


def truth_edits(receipt):
    from scripts.a800_face_proxy_risk import truth

    task=receipt['tasks']['BASE']
    v=task['video']
    bound,h=next(iter(receipt['source'].items()))
    path=Path(bound)
    assert sha(path)==h
    plan=read(path)
    _,_,_,_,meta,obs,base,margin=archive.bank(plan['unit'])
    y=truth(meta,'KITTI-V2',v)
    repeats=[]
    recon, diagnostics=replay(obs,base,margin,plan['paid'],audit=repeats)
    assert diagnostics==receipt['statistics']
    stats={}
    for arm in ARMS:
        current=gaze.mask_from_seal(Path(receipt['tasks'][arm]['folder']),meta)
        np.testing.assert_array_equal(current,recon[arm])
        add=current & ~base
        drop=base & ~current
        assert add.sum()==drop.sum()==receipt['edits'][arm]
        stats[arm]=[int(x.sum()) for x in (add & y,add & ~y,drop & y,drop & ~y)]
    losses=np.zeros(3)
    raw_loss=0.
    matches=0
    for i,j,observed,*predictions in repeats:
        target=y[i,j]
        matches+=int(target)
        losses+=np.square(np.asarray(predictions)-target)
        raw_loss+=(observed-target)**2
    return stats,dict(repeat_gt_losses=losses.tolist(),final_answer_loss=raw_loss,gt_matches=matches)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    seal=OUT/'before_GT.json'
    master=read(seal)
    assert not master['GT_open_attempts'] and len(master['units'])==8
    assert all(sha(Path(p))==h for p,h in (master['source']|master['units']).items())
    units=[]
    for name in sorted(master['units']):
        z=read(Path(name))
        assert not z['GT_open_attempts'] and all(sha(Path(p))==h for p,h in z['source'].items())
        for a,t in z['tasks'].items():
            path=Path(t['folder'])
            assert sha(path/'predictions_seal.json')==z['pins'][a]
            gaze.verify_predictions(path)
        units.append(z)
    jobs=[t for z in units for t in z['new'].values()]
    start=perf_counter()
    if jobs:
        evaluate_many(jobs,max_workers=10,use_cache=False)
    original=read(PUBLIC/'face_latest_count_identity_20261203.json')
    official={}
    for t in jobs:
        folder=Path(t['folder'])
        path=folder/'official_completion.json'
        z=read(path)
        assert z['status']=='PASS' and z['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert z['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        official[str(path)]=sha(path)
    write(OUT/'official_receipts.json',dict(source=sha(seal),receipts=official))
    with ProcessPoolExecutor(4) as pool:
        checks=list(pool.map(truth_edits,units))
    units_by_dir=defaultdict(list)
    for z,(gt,audit) in zip(units,checks,strict=True):
        units_by_dir[z['tasks']['BASE']['pair']].append(dict(z,truth_edits=gt,gt_repeat=audit))
    stats,gates,evidence,cost={}, {}, {}, {}
    for d, group in sorted(units_by_dir.items()):
        assert len(group)==4 and sum(u['expressions'] for u in group)==862 and sum(u['calls'] for u in group)==5228
        cost[d]=dict(calls=5228,tokens=sum(u['tokens'] for u in group))
        n=sum(r['statistics']['repeated'] for r in group)
        losses=np.sum([r['statistics']['losses'] for r in group],axis=0)
        evidence[d]=dict(repeated=n,informative=sum(r['statistics']['informative'] for r in group),
                         lists=sum(r['statistics']['lists'] for r in group),
                         brier=dict(zip(ARMS[1:],(losses/n).tolist() if n else [None]*3,strict=True)))
        gt_same=np.sum([u['gt_repeat']['repeat_gt_losses'] for u in group],axis=0)
        evidence[d]['posthoc_GT'] = dict(matches=sum(u['gt_repeat']['gt_matches'] for u in group),
            answer_brier=sum(u['gt_repeat']['final_answer_loss'] for u in group)/n if n else None,
            forecasts=dict(zip(ARMS[1:],(gt_same/n).tolist() if n else [None]*3,strict=True)))
        stats[d]={}
        for a in ARMS:
            selected=[u['tasks'][a] for u in group]
            summary, videos, err=result(selected)
            assert len(videos)==4 and err==0
            clips={t['video']:read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded'] for t in selected}
            stats[d][a]=dict(summary,video_HOTA=clips,
                         truth_edits=np.sum([u['truth_edits'][a] for u in group],axis=0).tolist())
        b,m,h=(stats[d][a] for a in ('BASE','ADAPT','HELD'))
        assert abs(b['HOTA']-original['metrics'][d]['BASE']['HOTA'])<1e-8
        br=evidence[d]['brier']
        gates[d]=dict(hota=m['HOTA']-b['HOTA']>=.20,beats_held=m['HOTA']>h['HOTA'],
                      association=m['AssA']>=b['AssA'],brier=bool(n and br['ADAPT']<br['HELD']))
    promoted=all(all(x.values()) for x in gates.values())
    report=dict(stats=stats,gates=gates,evidence=evidence,cost=cost,promoted=promoted,seal=str(seal),
                seal_sha=sha(seal),new_predictions=len(jobs),generation_seconds=master['seconds'],
                official_and_diagnostic_seconds=perf_counter()-start,GT_open_attempts=0,new_teacher_calls=0)
    write(PUBLIC/f'{NAME}.json',report)
    lines=[]
    for d,x in stats.items():
        for a,s in x.items():
            lines.append([d,a,*[f'{s[k]:.3f}' for k in ('HOTA','DetA','AssA','DetRe','IDF1')],
                         f"{s['HOTA']-x['BASE']['HOTA']:+.6f}",s['rows'],*s['truth_edits']])
    (PUBLIC/f'{NAME}.md').write_text('\n\n'.join((
        '# KITTI 固定人数下传递最新答复的相对证据',
        f"C2/C5 各 4 个完整 DEV 视频、862 个表达，继续使用各 5,228 个真实冻结教师答复。"
        f"三种读出用同一帧、同一名额、同一原答复，联合复核门槛{'通过' if promoted else '未通过'}。",
        table(['方向','读出','HOTA','DetA','AssA','DetRe','IDF1','HOTA 差','行数','添真','添假','删真','删假'],lines),
        table(['方向','边界有历史的列表','重复观测','有差异的重复观测','HELD Brier','TRANSPORT Brier','ADAPT Brier'],
              [[d,x['lists'],x['repeated'],x['informative'],*x['brier'].values()] for d,x in evidence.items()]),
        '对同一批重复地址，预测发布之后另外用固定候选匹配核验前向 Brier。最后一列报告当前真实教师答复本身相对 GT 的误差。',
        table(['方向','真匹配','HELD 对 GT','TRANSPORT 对 GT','ADAPT 对 GT','实际后问对 GT'],
              [[d,x['posthoc_GT']['matches'],*x['posthoc_GT']['forecasts'].values(),x['posthoc_GT']['answer_brier']]
               for d,x in evidence.items()]),
        f"{len(jobs)} 套有改动的名单先封存再独立官方 TrackEval，复算误差为 0。"
        f"生成、半片检查和封存 {master['seconds']:.2f} 秒，评测和事后归因 {report['official_and_diagnostic_seconds']:.2f} 秒。"
        '新增教师、GPU 和生成 GT 打开次数均为 0。上述 CPU 数据费用不用于端到端速度验收。'
        '真匹配按固定候选一对一匹配，TrackEval 指标使用官方分配。机器文件另有逐视频 HOTA 与视觉 token。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n')
    print(dict(gates=gates,new=len(jobs)),flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
