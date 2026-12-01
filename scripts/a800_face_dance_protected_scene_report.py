"""Evaluate the protected scene intervention only after all real causal streams seal."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_dance_early_presence import NAME as GATED_NAME
from scripts.a800_face_dance_protected_scene import (
    ARMS, DIRECTIONS, FIXED, LOCAL, NAME, OUT, RSI, source,
)
from scripts.a800_face_dance_scene_switch_report import label_presence
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as SIX
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, read, verify_predictions

TARGETS = ('FIXED_LOCAL_ONLY','FIXED_ALL_ODDS','FIXED_GUARD_ODDS',
           'RSI_LOCAL_ONLY','RSI_ALL_ODDS','RSI_GUARD_ODDS')
PRIMARY = 'RSI_GUARD_ODDS'


def key(q,track,frame):
    return q,int(track),int(frame)


def audit(path,mode,md,present,by_frame,y,obs):
    actions = read(path/'actions.json')
    by_address = {key(a['query_id'],a['track_id'],a['frame_id']):a['probability'] for a in actions}
    assert len(by_address)==len(actions)
    scenes = read(path/'choices.json')
    episodes = [e['expression_id'] for e in md['episodes']]
    reports = []
    for a in scenes:
        don = a['donor']
        q,track,t = don['q'],don['track'],a['frame']
        v = by_address[key(episodes[a['scene_query']],track,t)]
        assert a['answer']==v and key(episodes[q],track,t) not in by_address
        assert don['previous_frame']<t
        assert don['prior']==by_address[key(episodes[q],track,don['previous_frame'])]
        assert don['prior']>=.85 or don['prior']<=.15
        assert a['benefit']>a['cost']
        r = a['scene_query']
        reports.append(dict(frame=t, target_q=r, ps=v, video_target=bool(present[r]),
                            frame_target=bool(by_frame[r].get(t)), donor_q=q, track=track,
                            donor_prior=don['prior'], donor_candidate_matches=bool(y[q,obs[t,track]]),
                            w=don['weight']))
    repeats = read(path/'repeat_predictions.json')
    for r in repeats:
        q,t = r['q'],r['track']
        assert r['previous_frame']<r['frame']
        assert by_address[key(episodes[q],t,r['previous_frame'])]==r['prior']
        assert by_address[key(episodes[q],t,r['frame'])]==r['answer']
    if mode==LOCAL:
        assert not reports
    else:
        assert len(reports)==len({a['target_q'] for a in reports})
    return by_address,reports,repeats


def report():
    path = OUT/'before_GT.json'
    batch = read(path)
    assert batch['calls']==5298 and not batch['gt'] and len(batch['units'])==150
    evaluation = read(OUT/'official.json')
    assert evaluation['seal']==file_sha(path)
    assert evaluation['official']['evaluated_tasks']==350
    assert all(z and z['frozen_parameters_unchanged'] and z['optimizer_updates']==0 for z in batch['proofs'])
    cases = {(v['pair'],v['evaluated_video']):v for v in cohort('full') if v['pair'] in DIRECTIONS}
    assert len(cases)==50
    shared,book,truth = defaultdict(dict),defaultdict(dict),{}
    stats,usage = defaultdict(Counter),defaultdict(Counter)
    local_address,question_log = {},defaultdict(list)
    repeat_log = defaultdict(list)
    for folder,sha in batch['units'].items():
        f = Path(folder)
        mode,d,v = f.parts[-3:]
        receipt = read(f/'sealed.json')
        assert file_sha(f/'sealed.json')==sha and not receipt['gt']
        assert all(file_sha(f/n)==h for n,h in receipt['files'].items())
        if v not in truth:
            md,obs = source(cases[d,v])
            present,frame_gt,y = label_presence(md,v)
            truth[v] = md,obs,present,frame_gt,y,{tuple(pair):j for j,pair in enumerate(obs)}
        md,obs,present,frame_gt,y,idx = truth[v]
        lookup,qrows,repeat = audit(f,mode,md,present,frame_gt,y,idx)
        if mode==LOCAL:
            local_address[d,v] = lookup
        question_log[d,mode].extend([dict(x,video=v) for x in qrows])
        repeat_log[d,mode].extend(repeat)
        for t in receipt['tasks']:
            guest = dict(t,method=t['method'] if mode==LOCAL else mode+'_'+t['method'])
            ps = Path(t['folder'])
            assert t['sha']==file_sha(ps/'predictions_seal.json')
            verify_predictions(ps)
            shared[d,v][guest['method']] = guest
        bill = usage[d,mode]
        bill.update({k:z for k,z in receipt['cost'].items() if k!='peak'})
        bill.update(receipt['options'])
        bill.update(stream_wall=receipt['wall'])
        bill['peak'] = max(bill['peak'],receipt['cost']['peak'])
    for (d,v),tasks in shared.items():
        md,_,present,_,y,_ = truth[v]
        assert set(tasks)=={LOCAL,*TARGETS}
        base = mask_from_seal(Path(tasks[LOCAL]['folder']),md)
        book[d][v] = tasks
        for m,t in tasks.items():
            pred = mask_from_seal(Path(t['folder']),md)
            stats[d,m].update(true_queries=int(present.sum()),empty_queries=int((~present).sum()),
                real_output=int((pred.any(1)&present).sum()),empty_output=int((pred.any(1)&~present).sum()),
                empty_rows=int(pred[~present].sum()),true_rows=int((pred&y).sum()),
                recovered=int((pred&~base&y).sum()),lost=int((base&~pred&y).sum()))
    rows,counts,delta,criteria,record = [],[],[],{},{}
    for d,clips in sorted(book.items()):
        assert len(clips)==25 and all(usage[d,m]['calls']==883 and usage[d,m]['visual']==88300 for m in ARMS)
        per = {v:{m:official([t]) for m,t in seqs.items()} for v,seqs in clips.items()}
        record[d] = {}
        for m in (LOCAL,*TARGETS):
            z = metrics([seqs[m] for seqs in clips.values()])
            sup = stats[d,m]
            assert sup['true_queries']==40 and sup['empty_queries']==385
            rows.append([d,m,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            counts.append([d,m,*[sup[k] for k in ('real_output','empty_output','empty_rows','true_rows','recovered','lost')]])
            refs = [LOCAL] if m!=LOCAL else []
            if m==PRIMARY:
                refs.extend(('FIXED_GUARD_ODDS','RSI_LOCAL_ONLY'))
            effects = {k:intervals(per,m,k,False) for k in refs}
            record[d][m] = dict(scores=z,support=sup,effects=effects)
            for ref,res in effects.items():
                delta.append([d,m,ref,res['delta'],ci(res['ci95'])])
            if m==PRIMARY:
                main = effects[LOCAL]
                criteria[d] = dict(gain=main['delta']>=.25,ci=main['ci95'][0]>0,
                    beats_fixed=effects['FIXED_GUARD_ODDS']['delta']>0,
                    scene_gain=effects['RSI_LOCAL_ONLY']['delta']>0,
                    recall=sup['real_output']>=stats[d,LOCAL]['real_output']-2)
    summary = []
    if all(all(q.values()) for q in criteria.values()):
        base = {a[0]:a for a in read(PUBLIC/(GATED_NAME+'.json'))['full']}
        n = Counter()
        for d,t in sorted(read(PUBLIC/(SIX+'.json'))['six_direction_sources'].items()):
            if d in DIRECTIONS:
                t = [a[PRIMARY] for a in book[d].values()]
            n.update(units=len(t),queries=sum(read(Path(q['folder'])/'predictions_seal.json')['episode_count'] for q in t))
            h = metrics(t)['HOTA']
            z = base[d]
            summary.append([d,h,h-z[2],h-z[4],h-z[6],h-z[8]])
        assert n=={'units':148,'queries':3506}
        summary.append(['六方向等权',*np.asarray([x[1:] for x in summary]).mean(0).tolist()])
    bill_rows, scene_rows, replay_rows = [],[],[]
    for (d,arm),expenses in sorted(usage.items()):
        clips = question_log[d,arm]
        parents = repeat_log[d,arm]
        assert len(clips)==expenses['scene']
        whole = Counter()
        for q in clips:
            v = q['video']
            targets = truth[v][0]['episodes']
            k = key(targets[q['donor_q']]['expression_id'],q['track'],q['frame'])
            other = local_address[d,v].get(k)
            whole.update(true_scene=int(q['frame_target']),scene_yes=int(q['ps']>.5),
                         false_yes=int(q['ps']>.5 and not q['frame_target']),
                         donor_true=int(q['donor_candidate_matches']),
                         scene_strong=int(q['ps']>=.9 or q['ps']<=.1),
                         matching_local_slot=int(other is not None),shift=int(other is not None and (other>.5)!=(q['donor_prior']>.5)))
        scene_rows.append([d,arm,len(clips),*[whole[n] for n in ('true_scene','scene_yes','false_yes',
                    'scene_strong','donor_true','matching_local_slot','shift')]])
        bill_rows.append([d,arm,*[expenses[k] for k in ('calls','visual','language','eligible_donor_slots',
                         'eligible_receiver_queries','insufficient_benefit','forward','stream_wall')],expenses['peak']/2**30])
        if parents:
            raw = np.asarray([[p[k] for k in ('prior','student','weight','answer')] for p in parents])
            a,b,w,t = raw.T
            z = (1-w)*a+w*b
            changed = (a>.5)!=(t>.5)
            probability = np.where(a>.5,1-z,z)
            replay_rows.append([d,arm,len(a),int(changed.sum()),w.min(),w.max(),
                                np.mean((a-t)**2),np.mean((b-t)**2),np.mean((z-t)**2),
                                np.mean((probability-changed)**2)])
    body = [
        '# 只在身份有历史证据时让渡全图槽',
        '两个方向各 25 视频和 425 查询。三条实时流各方向分别实问 883 次、88,300 视觉 token，逐帧和逐批付费相同。'
        '所有前缀截半后独立重放一致，冻结 SHA 核验，预测生成期 GT 打开、未来帧和缓存命中均为零。'
        '新生成的 350 个评测任务都通过官方 TrackEval。数据为 DEV。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','方法','真句有输出/40','空句有输出','空句行','真匹配','新增真匹配','丢失真匹配'],counts),
        table(['方向','方法','参照','HOTA 差','95% 原录像聚类区间'],delta),
        table(['方向','流','场景槽','当帧有目标','场景 Yes','场景错 Yes','强场景证据','原候选匹配','同期 LOCAL 同址数','同期 LOCAL 改变旧答案方向'],scene_rows),
        table(['方向','流','实问','视觉 token','文字 token','可让渡槽','备选场景','收益不足的批','批前向秒','各流累计在线秒','峰值 GiB'],bill_rows),
        '以下重复答是每条流仍向局部教师实际购买的位置，分数在该次答复到来前计算。'
        '选择不同会改变这些位置，Brier 用于说明本流的代理预测质量。真实身份与存在性由独立 GT 诊断。',
        table(['方向','流','重复答','正反翻转','w 最小','w 最大','旧答 Brier','核 Brier','融合 Brier','预测翻转的 Brier'],replay_rows),
        '可让渡指曾付费、保持连续可见且具有高置信旧局部证据，保持所有已提名新身份请求。'
        '表中同址对只统计在另一条实时流也确实为同一原地址付费的槽。'
        f"整次 A800 启动至进程完成为 {batch['elapsed_this_launch']:.2f} 秒，物理卡为 "+', '.join(batch['gpus'])+
        f"。各工作进程占卡墙钟之和为 {sum(batch['worker_seconds'])/3600:.4f} GPU 小时，"
        '包含前缀复算等主机工作。各流复用封存学生特征，在线墙钟含各工作进程首次加载。'
        '冷启动端到端仍需独立测量。',
        table(['方向','同费增益 ≥.25','CI 下界正','优于固定','全图额外增益','真句损失 ≤2'],
              [[d,*r.values()] for d,r in sorted(criteria.items())]),
        '满足全部宣告门槛并已完成六方向复核。' if summary else '未满足双向门槛。正式六方向组合延续上一轮的已验证结果。',
    ]
    if summary:
        body.append(table(['方向','新 HOTA','对当前正式','对最强同费','对满单框','对满费最强'],summary))
    body.append('[预登记](face_dance_protected_scene_protocol_20261202.md) · [上轮无保护首次替换](face_dance_scene_switch_20261202.md)')
    atomic_json(PUBLIC/(NAME+'.json'),dict(by_pair=record,scene_analysis=scene_rows,repeat_analysis=replay_rows,
        costs=bill_rows,criteria=criteria,six=summary,protocol_audit=batch['audit'],seal=file_sha(path),
        gpus=batch['gpus'],GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n')
    print(rows,criteria,summary,flush=True)


if __name__=='__main__':
    report()
