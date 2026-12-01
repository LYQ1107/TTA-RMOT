"""Audit real call suppression and GT value of replacement requests after sealing."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_dance_early_presence import NAME as FORMAL
from scripts.a800_face_dance_reinvest import (
    ARMS, DIRECTIONS, DROPPED, LOCAL, NAME, OUT, REINVEST, SKIP, UNIFORM, source,
)
from scripts.a800_face_dance_scene_switch_report import label_presence
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import hota, official
from scripts.a800_face_team_six_direction import NAME as SIX
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, read, verify_predictions


def audit(folder,mode,episodes,indices,y,paid):
    asks = read(folder/'actions.json')
    by_location = {(a['query_id'],a['frame_id'],a['track_id']):a for a in asks}
    assert len(by_location)==len(asks)
    created = Counter()
    rows = []
    for r in read(folder/'route.json'):
        q,t = r['scene_query'],r['frame']
        prior = r['donor']
        j,k = prior['q'],prior['track']
        a = by_location[episodes[q],t,r.get('track_acquired',k)]
        b = by_location[episodes[j],prior['previous_frame'],k]
        assert b['key']!=DROPPED and b['probability']==prior['prior']
        assert r['benefit']>r['cost'] and abs(prior['prior']-.5)>=.35-1e-12
        assert (episodes[j],t,k) not in by_location
        assert (mode==SKIP)==(a['key']==DROPPED)
        created.update(routes=1,donors_match=int(y[j,indices[t,k]]))
        if mode==SKIP:
            continue
        new = r['track_acquired']
        assert r['answer']==a['probability']
        truth = bool(y[q,indices[t,new]])
        yes = a['probability']>.5
        created.update(asked_match=int(truth),yes=int(yes),
                       true_yes=int(truth and yes),false_yes=int(not truth and yes))
        rows.append(dict(frame=t,track=new,query=episodes[q],truth=truth,yes=yes,
                         answer=a['probability'],utility=r['utility'],donor_truth=bool(y[j,indices[t,k]])))
    assert created['routes']==(paid['omitted'] if mode==SKIP else len(rows))
    return asks,created,rows


def paired_batch(a,b):
    whole = defaultdict(list)
    for r in a:
        whole[r['frame_id']].append(r)
    sparse = defaultdict(list)
    for r in b:
        sparse[r['frame_id']].append(r)
    assert set(whole)==set(sparse)
    counts = Counter()
    for f,original in whole.items():
        short = sparse[f]
        available = [r for r in short if r['key']!=DROPPED]
        if len(available)==len(short):
            continue
        assert len(short)==len(original)==len(available)+1
        slot = next(j for j,t in enumerate(short) if t['key']==DROPPED)
        reduced = [r for j,r in enumerate(original) if j!=slot]
        if [r['key'] for r in reduced]!=[r['key'] for r in available]:
            continue
        counts.update(same_neighbors=1,comparable_peers=len(available),
                      changed_soft=sum(x['probability']!=y['probability'] for x,y in zip(reduced,available,strict=True)),
                      changed_sign=sum((x['probability']>.5)!=(y['probability']>.5) for x,y in zip(reduced,available,strict=True)))
    return counts


def report():
    seal = OUT/'before_GT.json'
    master = read(seal)
    assert len(master['units'])==200 and not master['gt']
    official_record = read(OUT/'official.json')
    assert official_record['seal']==file_sha(seal) and official_record['official']['evaluated_tasks']==200
    assert all(s and s['frozen_parameters_unchanged'] and s['optimizer_updates']==0 for s in master['proofs'])
    cases = {(c['pair'],c['evaluated_video']):c for c in cohort('full') if c['pair'] in DIRECTIONS}
    geometry = {}
    tasks = defaultdict(dict)
    bills, actions = defaultdict(Counter),{}
    acquisition = defaultdict(Counter)
    per_clip_routes = {}
    intervention = defaultdict(list)
    for loc,h in master['units'].items():
        p = Path(loc)
        assert file_sha(p/'sealed.json')==h
        z = read(p/'sealed.json')
        assert not z['gt'] and all(file_sha(p/n)==s for n,s in z['files'].items())
        a,d,v = p.parts[-3:]
        t = z['task']
        assert file_sha(Path(t['folder'])/'predictions_seal.json')==t['sha']
        verify_predictions(Path(t['folder']))
        tasks[d,v][a] = t
        if v not in geometry:
            md,obs = source(cases[d,v])
            q,_,y = label_presence(md,v)
            geometry[v] = md,q,y,{tuple(o):i for i,o in enumerate(obs)}
        md,q,y,ix = geometry[v]
        paid = z['receipt']
        row,counts,details = audit(p,a,[x['expression_id'] for x in md['episodes']],ix,y,paid)
        actions[d,v,a] = row
        acquisition[d,a].update(counts)
        per_clip_routes[d,v,a] = counts['routes']
        intervention[d,a].extend([dict(r,video=v) for r in details])
        b = bills[d,a]
        b.update({k:value for k,value in paid['cost'].items() if k!='peak'})
        b.update(omitted=paid['omitted'],logical=paid['clock'],wall=paid['wall'],
                 zero_batch=sum(not x['forward_batch'] for x in read(p/'cost_clock.json')))
        b['peak'] = max(b['peak'],paid['cost']['peak'])
    paired_updates = defaultdict(Counter)
    tracks = defaultdict(dict)
    errors = defaultdict(Counter)
    for (d,v),four in tasks.items():
        assert set(four)==set(ARMS)
        md,known,y,_ = geometry[v]
        tracks[d][v] = four
        local = mask_from_seal(Path(four[LOCAL]['folder']),md)
        paired_updates[d].update(paired_batch(actions[d,v,LOCAL],actions[d,v,SKIP]))
        for mode,x in four.items():
            m = mask_from_seal(Path(x['folder']),md)
            errors[d,mode].update(positive=int(known.sum()),true_active=int((m.any(1)&known).sum()),
               empty_active=int((m.any(1)&~known).sum()),empty_rows=int(m[~known].sum()),
               matched=int((m&y).sum()),gained=int((m&~local&y).sum()),lost=int((local&~m&y).sum()))
    score_rows,error_rows,contrasts,setup,declared = [],[],[],{},{}
    sensitivity,leave_out = [],[]
    for d,clips in sorted(tracks.items()):
        assert len(clips)==25 and all(bills[d,m]['logical']==883 for m in ARMS)
        assert all(bills[d,m]['calls']==883 and bills[d,m]['visual']==88300 for m in ARMS if m!=SKIP)
        assert bills[d,SKIP]['calls']==883-bills[d,SKIP]['omitted']
        stat = {v:{m:official([a]) for m,a in u.items()} for v,u in clips.items()}
        declared[d],setup[d] = {},{}
        for method,baseline in ((SKIP,LOCAL),(REINVEST,LOCAL),(REINVEST,SKIP)):
            names = sorted(stat)
            left,right = (np.stack([stat[v][key] for v in names]) for key in (method,baseline))
            start = float(hota(left.sum(0))-hota(right.sum(0)))
            x = left.sum(0)-left
            y = right.sum(0)-right
            estimates = hota(x)-hota(y)
            smallest = int(np.argmin(estimates))
            sensitivity.append([d,method,baseline,start,float(estimates.min()),float(estimates.max()),
                                names[smallest],per_clip_routes[d,names[smallest],method]])
            leave_out.extend([d,method,baseline,v,float(e),per_clip_routes[d,v,method]]
                             for v,e in zip(names,estimates,strict=True))
        for a in ARMS:
            s = metrics([q[a] for q in clips.values()])
            g = errors[d,a]
            assert g['positive']==40
            score_rows.append([d,a,*[s[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            error_rows.append([d,a,*[g[k] for k in ('true_active','empty_active','empty_rows','matched','gained','lost')]])
            compare = [] if a==LOCAL else [LOCAL]
            if a==REINVEST:
                compare.extend((UNIFORM,SKIP))
            z = {m:intervals(stat,a,m,False) for m in compare}
            for m,r in z.items():
                contrasts.append([d,a,m,r['delta'],ci(r['ci95'])])
            setup[d][a] = dict(scores=s,contrasts=z,counts=g)
            if a==SKIP:
                declared[d][a] = dict(noninferior=z[LOCAL]['ci95'][0]>=-.25,
                       budget=(88300-bills[d,a]['visual'])/88300>=.005)
            if a==REINVEST:
                declared[d][a] = dict(gain=z[LOCAL]['delta']>=.25,positive=z[LOCAL]['ci95'][0]>0.,
                      ranks=z[UNIFORM]['delta']>0.,recall=g['true_active']>=errors[d,LOCAL]['true_active']-2)
    summary = []
    if all(all(x[REINVEST].values()) for x in declared.values()):
        base = {a[0]:a for a in read(PUBLIC/(FORMAL+'.json'))['full']}
        totals = Counter()
        for d,t in sorted(read(PUBLIC/(SIX+'.json'))['six_direction_sources'].items()):
            if d in DIRECTIONS:
                t = [x[REINVEST] for x in tracks[d].values()]
            totals.update(videos=len(t),queries=sum(read(Path(x['folder'])/'predictions_seal.json')['episode_count'] for x in t))
            h = metrics(t)['HOTA']
            r = base[d]
            summary.append([d,h,h-r[2],h-r[4],h-r[6],h-r[8]])
        assert totals=={'videos':148,'queries':3506}
        summary.append(['六方向等权',*np.asarray([x[1:] for x in summary]).mean(0).tolist()])
    skip_composition = []
    if all(all(x[SKIP].values()) for x in declared.values()):
        base = {r[0]:r for r in read(PUBLIC/(FORMAL+'.json'))['full']}
        verify = Counter()
        for d,t in sorted(read(PUBLIC/(SIX+'.json'))['six_direction_sources'].items()):
            if d in DIRECTIONS:
                t = [x[SKIP] for x in tracks[d].values()]
            verify.update(videos=len(t),queries=sum(read(Path(x['folder'])/'predictions_seal.json')['episode_count'] for x in t))
            h = metrics(t)['HOTA']
            old = base[d][2]
            skip_composition.append([d,h,old,h-old,bills[d,SKIP]['omitted']])
        assert verify=={'videos':148,'queries':3506}
        skip_composition.append(['六方向等权',*[float(np.mean([a[i] for a in skip_composition])) for i in (1,2,3)],
                                 sum(r[4] for r in skip_composition)])
    cost_rows = [[d,a,*[v[k] for k in ('logical','calls','visual','language','omitted','zero_batch','batches','forward','wall')],v['peak']/2**30]
                 for (d,a),v in sorted(bills.items())]
    acquisitions = [[d,a,*[acquisition[d,a][n] for n in ('routes','donors_match','asked_match','yes','true_yes','false_yes')]]
                    for d in sorted(tracks) for a in (SKIP,UNIFORM,REINVEST)]
    same_frames = [[d,*[a[k] for k in ('same_neighbors','comparable_peers','changed_soft','changed_sign')]]
                   for d,a in sorted(paired_updates.items())]
    gate_rows = [[d,a,ok] for d,rs in sorted(declared.items()) for a,ok in rs.items()]
    md = [
        '# 物理省略与重分配的实跑证据',
        'C1、C6 各 25 视频和 425 查询。四臂同一逻辑时钟、固定 MOT，原教师冻结 SHA 前后核验。'
        '全量因果前缀独立重放。全图调用、生成期 GT 打开、未来帧及答案缓存命中均为零。'
        '所有预测先封存，再做 200 项官方 TrackEval。数据为 DEV。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],score_rows),
        table(['方向','方法','真句非空/40','空句有输出','空句输出行','固定候选匹配','较 LOCAL 新增匹配','较 LOCAL 丢失匹配'],error_rows),
        table(['方向','方法','参照','HOTA 差','95% 原视频区间'],contrasts),
        table(['方向','方法','尝试介入','原地址真身份','重分配问中新身份','新答 Yes','新真 Yes','新假 Yes'],acquisitions),
        table(['方向','方法','逻辑槽','实际视觉调用','视觉 token','文字 token','物理省略','空前向批','真实批','真实前向秒','各单元在线秒','峰值 GiB'],cost_rows),
        '对 SKIP 和 LOCAL 只比较有省略、且去掉该位置后其余渲染键逐项相同的批，避免把问法变化当作批形状变化。',
        table(['方向','其余同址的批','对应的其余样本','软分变化','Yes/No 翻转'],same_frames),
        f"GPU 分片串起的墙钟为 {master['wall_this_launch']:.2f} 秒，含冻模型加载与 CPU 前缀复算。"
        f"工作进程墙钟合计 {sum(master['worker_wall'])/3600:.4f} GPU 小时。"
        '复用了封存的 FlexHook 输入，真实前向秒用于解释计算量，冷启动端到端速度尚未测。',
        '附加的逐一去视频诊断在看到主表后登记。其余视频依然按官方充分统计汇总。',
        table(['方向','方法','参照','完整差值','去一视频最小差','去一视频最大差','使差值最小的被排除视频','该被排除视频干预数'],sensitivity),
        table(['方向','方法','预登记判据'],gate_rows),
        'REINVEST 通过全部判据并做六方向聚合。' if summary else 'REINVEST 未通过双向判据，沿用上轮六方向正式组合。',
    ]
    if summary:
        md.append(table(['方向','HOTA','较当前正式','较最强同费','较满预算单框','较满预算最强'],summary))
    if skip_composition:
        md.append('只将两个 Dance 方向换成 SKIP 的 148 单元附加汇总。其它四方向保持原成绩及其调用。'
                  '最后一行的省略量为两方向总和。此表保留为完整覆盖的预算诊断。')
        md.append(table(['方向','预算诊断 HOTA','正式 HOTA','差','实测省略的名额'],skip_composition))
    md.append('[固定协议](face_dance_reinvest_protocol_20261202.md) · [先前固定局部答审计](face_dance_protected_skip_audit_20261202.md)')
    atomic_json(PUBLIC/(NAME+'.json'),dict(stats=setup,costs=cost_rows,criteria=declared,counterfactual_neighbors=same_frames,
        reinvest=acquisitions,chosen=summary,skip_composition=skip_composition,leave_one_video=sensitivity,leave_one_video_detail=leave_out,seal=file_sha(seal),gt=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(md)+'\n')
    print(score_rows,declared,summary,flush=True)


if __name__=='__main__':
    report()
