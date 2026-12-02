"""Isolate provisional versus committed output timing on the same real audit pairs."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_recovered_credit_audit as parent
from scripts.a800_face_measurement_tables import table

NAME = 'face_recovered_credit_readout_20261203'
OUT = parent.OUT.with_name(NAME)
PUBLIC = parent.PUBLIC
gaze, read, sha, write = parent.gaze, parent.read, parent.sha, parent.write


def onset(obs, held, active, packets, ordinary):
    rides = defaultdict(set)
    for answer in ordinary:
        rides[answer['view'], parent.ROUTE(answer)].add(answer['frame_id'])
    counts = Counter()
    for packet in packets:
        q, tr = (packet['arms']['FOCUS'][k] for k in ('query','track'))
        ix = np.flatnonzero(obs[:,1] == tr)
        f = packet['frame']
        i = start = np.flatnonzero(obs[ix,0] == f).item()
        a,b = bool(held[q,ix[i]]),bool(active[q,ix[i]])
        assert a != b
        while start:
            current, previous = ix[start],ix[start-1]
            if obs[current,0]-obs[previous,0] != 1 or (held[q,previous],active[q,previous]) != (a,b):
                break
            start -= 1
        began = obs[ix[start],0]
        earlier = rides[packet['view'],packet['route']]
        counts.update(n=1,on_onset=int(began==f),earlier_same_route=int(any(began<=t<f for t in earlier)),
                      frames_since_onset=int(f-began))
    return counts


def generate_one(job):
    guard = gaze.generation_guard()
    entry = job['case']
    pair, video, target = (entry[k] for k in ('pair','evaluated_video','target'))
    root = OUT/'videos'/pair/video
    dst = root/'sealed.json'
    previous = parent.OUT/'videos'/pair/video/'sealed.json'
    assert sha(previous) == job['previous']
    baseline = read(previous)
    assert not baseline['GT_open_attempts'] and baseline['plan']==sha(parent.OUT/'plan.json')
    assert all(sha(previous.parent/k) == h for k,h in baseline['files'].items())
    _,md,obs,queries,hold,retime,paid,_ = parent.inputs(job)
    packets = read(previous.parent/'audits.json')
    delayed = parent.emit(obs,hold,retime,queries,paid,packets)
    now = parent.emit(obs,hold,retime,queries,paid,packets,allow_current=True)
    cut = obs[:,0] <= ((int(obs[0,0])+int(obs[-1,0]))//2)
    prefix = parent.emit(obs[cut],hold[:,cut],retime[:,cut],queries,paid,
                         [r for r in packets if r['frame'] <= obs[cut,0].max()], allow_current=True)
    tasks, seals = {}, {}
    for arm in parent.ARMS:
        old = gaze.mask_from_seal(Path(baseline['tasks'][arm]['folder']),md)
        np.testing.assert_array_equal(old,delayed[arm])
        np.testing.assert_array_equal(now[arm][:,cut],prefix[arm])
        if packets:
            review = np.zeros_like(now[arm])
            for e in packets:
                a=e['arms'][arm]
                ix=np.flatnonzero((obs[:,0]==e['frame']) & (obs[:,1]==a['track'])).item()
                review[a['query'],ix] = True
            assert not ((delayed[arm]!=now[arm]) & ~review).any()
        else:
            np.testing.assert_array_equal(now[arm],old)
        method=arm+'_NOW'
        path=root/method
        gaze.seal_mask(path,md,now[arm].ravel(),target=target,model=gaze.PAIRS[pair][0],
                       method=method,GT_open_attempts=len(guard))
        gaze.verify_predictions(path)
        tasks[method]=dict(pair=pair,video=video,method=method,folder=str(path))
        seals[method]=sha(path/'predictions_seal.json')
    assert not guard
    write(dst,dict(tasks=tasks,episode_count=job['episodes'],seals=seals,source=str(previous),
                   source_sha=job['previous'],onset=onset(obs,hold,retime,packets,paid),GT_open_attempts=0))
    return str(dst),sha(dst)


def generate():
    guard=gaze.generation_guard()
    m=parent.OUT/'before_GT.json'
    ref=read(m)
    plan=parent.OUT/'plan.json'
    assert ref['plan']==sha(plan) and not ref['GT_open_attempts']
    assert len(ref['units'])==148
    jobs=[]
    for x in read(plan)['rows']:
        c=x['case']
        mark=parent.OUT/'videos'/c['pair']/c['evaluated_video']/'sealed.json'
        jobs.append(dict(x,previous=ref['units'][str(mark)]))
    started=perf_counter()
    with ProcessPoolExecutor(12) as pool:
        records=dict(pool.map(generate_one,jobs))
    assert len(records)==148 and not guard
    write(OUT/'before_GT.json',dict(units=records,previous=sha(m),wall=perf_counter()-started,GT_open_attempts=0))
    print('SEALED 296 synchronous readouts',flush=True)


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_local_evidence_report import intervals
    from scripts.a800_face_paired_live import recording
    from scripts.a800_face_proxy_risk import truth

    m=OUT/'before_GT.json'
    pack=read(m)
    assert not pack['GT_open_attempts'] and pack['previous']==sha(parent.OUT/'before_GT.json')
    tasks,units,clocks=defaultdict(lambda: defaultdict(list)),defaultdict(list),defaultdict(Counter)
    current=[]
    episodes=0
    for f,h in pack['units'].items():
        p=Path(f)
        u=read(p)
        assert sha(p)==h and not u['GT_open_attempts'] and sha(Path(u['source']))==u['source_sha']
        previous=read(Path(u['source']))
        d,v=previous['reference']['pair'],previous['reference']['video']
        units[d].append(u)
        clocks[d].update(u['onset'])
        episodes+=u['episode_count']
        for arm,t in u['tasks'].items():
            path=Path(t['folder'])
            assert sha(path/'predictions_seal.json')==u['seals'][arm]
            tasks[d][arm].append(t)
            current.append(t)
        for arm,t in previous['tasks'].items():
            tasks[d][arm].append(t)
        tasks[d]['RETIME'].append(previous['reference'])
    assert len(current)==296 and episodes==3506
    official=OUT/'official.json'
    if not official.exists():
        a=evaluate_many(current,max_workers=22,use_cache=False)
        assert a['evaluated_tasks']==296 and a['cache_hits']==0
        write(official,dict(source=sha(m),official=a))
    a=read(official)
    assert a['source']==sha(m)
    scores, stats, attributable = {}, {}, defaultdict(lambda: defaultdict(Counter))
    for d,(_,target) in gaze.PAIRS.items():
        scores[d]={}
        clusters=defaultdict(dict)
        for r,b in tasks[d].items():
            scores[d][r],components,error=result(b)
            assert error==0
            for v,val in components.items():
                group=recording(v) if target=='SportsMOT' else v
                clusters[group][r]=clusters[group].get(r,0)+val
        stats[d]={r:intervals(clusters,'FOCUS_NOW',r,target=='KITTI-V2')
                  for r in ('UNIFORM_NOW','FOCUS','RETIME')}
        for u in units[d]:
            source=Path(u['source'])
            if not u['onset'].get('n',0):
                continue
            previous=read(source)
            md=gaze.subset_metadata(target,previous['reference']['video'])
            y=truth(md,target,previous['reference']['video'])
            for arm in parent.ARMS:
                old=gaze.mask_from_seal(Path(previous['tasks'][arm]['folder']),md)
                new=gaze.mask_from_seal(Path(u['tasks'][arm+'_NOW']['folder']),md)
                add,remove=new & ~old,old & ~new
                attributable[d][arm].update(true_add=int((add & y).sum()),false_add=int((add & ~y).sum()),
                    true_remove=int((remove & y).sum()),false_remove=int((remove & ~y).sum()))
    macro={method:float(np.mean([v[method]['HOTA'] for v in scores.values()])) for method in scores['C1']}
    gate=bool(all(macro['FOCUS_NOW']-macro[k]>=.10 for k in ('UNIFORM_NOW','FOCUS'))
              and all(stats[d]['FOCUS']['delta']>0 for d in ('C3','C4')))
    report=PUBLIC/NAME
    write(report.with_suffix('.json'),dict(seal=sha(m),scores=scores,macro=macro,bootstrap=stats,onset=clocks,
                                         attribution=attributable,passed=gate,official=a['official'],
                                         GT_open_attempts=0,wall=pack['wall']))
    report.with_suffix('.md').write_text(
        '# 在同一已付视觉答复后立即发出当前帧结果\n\n'
        f'148 单元、3,506 条表达。两臂各复用原 65 个实际审计答复。296 套名单封存后独立官评，'
        f'生成 GT 打开 0 次，官方复算差 0.0。晋级 {gate}。\n\n'
        +table(['方案','六点宏 HOTA'],list(macro.items()))+'\n\n'
        +table(['方向','设定','HOTA','DetA','AssA','IDF1','TP50','FP50'],
            [[d,r,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50')]]
             for d,m in scores.items() for r,z in m.items()])+'\n\n'
        +table(['方向','即时 FOCUS 比较项','HOTA 差','95% 区间'],
            [[d,k,z['delta'],z['ci95']] for d,r in stats.items() for k,z in r.items()])+'\n\n'
        +table(['方向','原提问','同一分歧首帧提问','更早同路由原槽'],
            [[d,z['n'],z['on_onset'],z['earlier_same_route']] for d,z in clocks.items()])+'\n\n'
        +table(['方向','方案','恢复真行','增加误选','误删真行','去掉误选'],
            [[d,k,*[z[x] for x in ('true_add','false_add','true_remove','false_remove')]]
             for d,w in attributable.items() for k,z in w.items()])+'\n\n'
        f'重放 {pack["wall"]:.2f} 秒。即时写入增加当帧等待原有新增审计请求的延迟，'
        '回放墙钟未计入原图摄取和冻结教师前向。先前逐问的实际耗时在原报告内。\n\n'
        f'[预登记]({NAME}_PROTOCOL.md) · [真实答复与原结果]({parent.NAME}.md)\n',encoding='utf-8')
    print(macro,gate,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
