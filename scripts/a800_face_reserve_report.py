"""Compare measured rechecks with discarded questions in the official outputs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_first_identity_tracking import result
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_reserve_live import MEASUREMENTS, OUT as BUY_OUT
from scripts.a800_face_reserve_tracking import SLOT_ARMS as ARMS, SLOT_OUT as OUT
from scripts.a800_face_stream25_report import hota, official
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata

NAME='face_reserve_slot_causal_20261202'
EFFECTS=(('FIXED','KEEP'),('DROP','KEEP'),('FIXED','DROP'))
MAIN=('HOTA','DetA','AssA','IDF1','DetRe','IDSW','rows')


def semantic(item):
    from scripts.a800_face_proxy_risk import truth

    path,h=item
    path=Path(path)
    assert file_sha(path/'sealed.json')==h
    seal=read(path/'sealed.json')
    assert not seal['GT_open_attempts']
    d,v=path.parts[-2:]
    plan_path=BUY_OUT/'plan'/d/(v+'.json')
    book_path=path/'answers.json'
    assert file_sha(plan_path)==seal['plan'] and file_sha(book_path)==seal['sha']
    spec=read(plan_path)
    old=Path(spec['source'])
    assert file_sha(old)==spec['source_sha']
    acts=read(old)
    values=defaultdict(Counter)
    if not seal['n']:
        return d,v,values,seal['cost'],seal['seconds']
    target=spec['target']
    md=subset_metadata(target,v)
    gt=truth(md,target,v)
    qi={x['expression_id']:j for j,x in enumerate(md['episodes'])}
    columns={tuple(r):i for i,r in enumerate(md['videos'][v]['observations'])}

    def label(a):
        return bool(gt[qi[a['query_id']],columns[a['frame_id'],a['track_id']]])

    for i,(plan,answers) in enumerate(zip(spec['appointments'],read(book_path),strict=True)):
        donor=acts[plan['donor']]
        sample={'DONOR':donor,'VERIFY':plan['review']}
        for mode,req in sample.items():
            x=label(req)
            y=answers[mode]['yes_probability']>.5
            for k in ((plan['family'],mode),('all',mode)):
                values[k].update(total=1,positive=int(x),yes=int(y),tp=int(x and y),fp=int(not x and y))
    return d,v,values,seal['cost'],seal['seconds']


def comparisons(by_direction):
    exact={}
    vendors={}
    confidence={}
    for d,group in sorted(by_direction.items()):
        physical=defaultdict(dict)
        for m,tasks in group.items():
            exact[d,m]=result(tasks)
            vendors[d,m]=abs(aggregates(tasks)-exact[d,m]['HOTA'])
            assert vendors[d,m]<1e-9
            for task in tasks:
                v=task['video'].rsplit('_c',1)[0]
                one=physical[v].setdefault(m,np.zeros((2,19)))
                one+=official([task])
        s={m:np.array([k[m] for k in physical.values()]) for m in ARMS}
        n=len(physical)
        assert all(abs(float(hota(z.sum(0)))-exact[d,m]['HOTA'])<1e-9 for m,z in s.items())
        confidence[d]={}
        draws=(np.random.RandomState(0).randint(n,size=(2000,n)) if d not in ('C2','C5') else None)
        for a,b in EFFECTS:
            span=None
            if draws is not None:
                stat=hota(s[a][draws].sum(1))-hota(s[b][draws].sum(1))
                span=np.quantile(stat,[.025,.975]).tolist()
            confidence[d][a+'-'+b]=dict(ci=span,video_clusters=n,positive=int((hota(s[a])>hota(s[b])).sum()))
    return exact,vendors,confidence


def main():
    src=OUT/'tracking_before_GT.json'
    m=read(src)
    worker=read(OUT/'trackeval.json')
    e=OUT/'trackeval_inputs.json'
    assert worker['seal']==file_sha(e) and read(e)['original_manifest']==file_sha(src) and not m['gt']
    assert m.get('schedule_scope')=='slot_only' and m['episodes']==3506*3 and len(m['tasks'])==148*3
    assert all(file_sha(Path(folder)/'sealed.json')==h for folder,h in m['units'].items())
    by_direction=defaultdict(lambda:defaultdict(list))
    for t in m['tasks']:
        by_direction[t['pair']][t['method']].append(t)
    for d,arms in by_direction.items():
        assert set(arms)==set(ARMS) and all([t['video'] for t in x]==[t['video'] for t in arms['KEEP']] for x in arms.values())
    exact,vendors,ci=comparisons(by_direction)
    source=BUY_OUT/'answers_before_GT.json'
    z=read(source)
    assert not z['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        notes=list(pool.map(semantic,z['units'].items()))
    counts=defaultdict(Counter)
    costs=defaultdict(Counter)
    seconds=Counter()
    for d,v,rows,cost,s in notes:
        seconds[d]+=s
        for (family,a),item in rows.items():
            counts[d,family,a].update(item)
        for a,k in cost.items():
            l=costs[d,a]
            l.update({k:v for k,v in k.items() if k!='peak'})
            l['peak']=max(l['peak'],k.get('peak',0))
    dirs=sorted(by_direction)
    baseline_p=PUBLIC/'face_dance_early_presence_20261202.json'
    baseline={x[0]:dict(adopted=x[2],kd=x[4]) for x in read(baseline_p)['full'] if x[0] in dirs}
    main=[]
    means={a:{k:float(np.mean([exact[d,a][k] for d in dirs])) for k in MAIN} for a in ARMS}
    for d in dirs:
        for a in ARMS:
            mtrx=exact[d,a]
            main.append([d,a,*[mtrx[k] for k in MAIN],baseline[d]['adopted'],baseline[d]['kd'],
                         mtrx['HOTA']-baseline[d]['adopted'],mtrx['HOTA']-baseline[d]['kd']])
    main.extend([['均值',a,*[means[a][k] for k in MAIN],
          float(np.mean([baseline[d]['adopted'] for d in dirs])),float(np.mean([baseline[d]['kd'] for d in dirs])),
          means[a]['HOTA']-float(np.mean([baseline[d]['adopted'] for d in dirs])),
          means[a]['HOTA']-float(np.mean([baseline[d]['kd'] for d in dirs]))] for a in ARMS])
    deltas=[]
    for d in dirs:
        for a,b in EFFECTS:
            g=ci[d][a+'-'+b]
            span=g['ci']
            deltas.append([d,a+'-'+b,*[exact[d,a][k]-exact[d,b][k] for k in ('HOTA','DetRe')],
                           g['positive'],g['video_clusters'],'—' if span is None else f'[{span[0]:+.3f}, {span[1]:+.3f}]'])
    answers=[]
    for (d,group,a),x in sorted(counts.items()):
        answers.append([d,group,a,*[x[k] for k in ('total','positive','yes','tp','fp')]])
    cost=[]
    for d in dirs:
        assert len({costs[d,a]['tokens'] for a in MEASUREMENTS})==1
        for a in MEASUREMENTS:
            x=costs[d,a]
            cost.append([d,a,x['calls'],x['tokens'],x['seconds'],x['peak']/2**30])
    assert sum(x[2] for x in cost)==4684
    fix=int(sum(exact[d,'FIXED']['HOTA']>exact[d,'KEEP']['HOTA'] for d in dirs))
    effect=means['FIXED']['HOTA']-means['KEEP']['HOTA']
    delta_re=means['FIXED']['DetRe']-means['KEEP']['DetRe']
    gate=dict(fixed_pass=fix>=5 and effect>=.5 and delta_re>=0,
              fixed_positive=fix,fixed_gain=effect,fixed_recall=delta_re,feedback_evaluated=False)
    atomic_json(PUBLIC/(NAME+'.json'),dict(
        baseline_sha=file_sha(baseline_p),baseline=baseline,
        tracking={d:{a:exact[d,a] for a in ARMS} for d in dirs},mean=means,ci=ci,gate=gate,
        purchase=cost,unit_wall=dict(seconds),answer_wall=z['wall'],decoding_wall=m['wall'],detector_slices=answers,
        physical_masks=len(m['units']),cohort=m['episodes'],official=worker,
        master=str(src),seal=file_sha(src),vendor_errors={d+'/'+a:x for (d,a),x in vendors.items()},GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 实测等视觉费用的同槽独立复核与追踪归因',
        '三臂覆盖六方向、148 个方向–视频及 3,506 表达。官方匹配前封存全部实际预测及其完全相同的别名。'
        f'复核相对同费 KEEP 的 HOTA 宏平均 {effect:+.4f}，{fix}/6 方向严格提升，DetRe {delta_re:+.4f}。'
        f'复核晋级结果为 {"通过" if gate["fixed_pass"] else "未通过"}。'
        '保留所有原初问。三臂只有预约实际到达的时刻才使用该槽已购买的答案。',
        '原时钟与未更换教师答案固定。当前六方向正式参照与同调用强蒸馏作为单列保存。条件追踪管线组合不同。'
        f'官方 TP 加权独立复算绝对误差最大 {max(vendors.values()):.3g}。'
        'Dance 和 Sports 原录像成组重采样 2000 次；KITTI 的四视频给点估计。',
        table(['方向','模式',*MAIN,'旧正式 HOTA','旧最强同调用 KD','减旧正式','减旧 KD'],main),
        table(['方向','反事实','Δ HOTA','Δ DetRe','改善原录像','原录像','95% 区间'],deltas),
        '## 实际答复和被借槽',
        table(['方向','语义家族','实问','次数','匹配正类','回答 Yes','TP','FP'],answers),
        '## 费用',
        table(['方向','答复类型','真正教师样本','视觉 token','前向秒','分配峰值 GiB'],cost),
        f'所有对照合计购答墙钟 {z["wall"]:.2f} 秒，解码墙钟 {m["wall"]:.2f} 秒。'
        '每臂使用 1,171 份实际等视觉 token 新答，其余 12,867 原槽读已封存结果。'
        '研究总成本包含因果修订后保留但未用的初问双路购买。'
        '旧初问替换会根据未来预约结果筛选地址，已禁止进入 GT 评测。反馈独立能力继续待验。',
        '[因果修订](face_reserve_causality_amendment_20261202.md) · [机器表](face_reserve_slot_causal_20261202.json)',
    ])+'\n')
    print(gate,flush=True)


if __name__=='__main__':
    main()
