"""Attribute and score the frozen-teacher scene switch, after predictions are sealed."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_dance_early_presence import NAME as GATED_NAME
from scripts.a800_face_dance_scene_switch import (
    DIAGNOSTICS, DIRECTIONS, GATED, LOCAL, NAME, OUT, SWITCH, TARGET, source,
)
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as SIX
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, read, verify_predictions
from scripts.analyze_pf_full_offline import load_eval_gt
from scripts.diag_pf_query_information import binary_summary

ARMS = ('HISTORICAL', LOCAL, *DIAGNOSTICS)
COMPARE = ('HISTORICAL', LOCAL, 'LOCAL_ONLY')


def label_presence(md,video):
    target = gt_root(TARGET)
    per_frame = [load_eval_gt(target,video,e['expression_id']) for e in md['episodes']]
    return np.asarray([bool(g) for g in per_frame]),per_frame,truth(md,TARGET,video)


def evaluate():
    sealed_path = OUT/'before_GT.json'
    seal = read(sealed_path)
    assert not seal['gt'] and seal['logical_calls']==3532 and len(seal['units'])==100
    assert read(OUT/'official.json')['seal']==file_sha(sealed_path)
    proof = [a for a in seal['worker_proofs'] if a]
    assert proof and all(s['frozen_parameters_unchanged'] and s['optimizer_updates']==0 for s in proof)
    plans = OUT/'gpu_plan.json'
    assert file_sha(plans)==seal['plan']
    cards = read(plans)['gpus']
    token_check = read(OUT/'renderer_contract.json')
    cases = {(c['pair'],c['evaluated_video']):c for c in cohort('full') if c['pair'] in DIRECTIONS}
    bank, coverage, cost = defaultdict(dict), defaultdict(Counter), defaultdict(Counter)
    stats, attribution, same_time = {}, [], defaultdict(dict)
    labelled = {}
    for folder,h in seal['units'].items():
        loc = Path(folder)
        stream,d,v = loc.parts[-3:]
        assert file_sha(loc/'sealed.json')==h
        rec = read(loc/'sealed.json')
        assert not rec['gt'] and all(file_sha(loc/k)==a for k,a in rec['files'].items())
        if (d,v) not in stats:
            md,obs = source(cases[d,v])
            stats[d,v] = md,obs
            if v not in labelled:
                labelled[v] = label_presence(md,v)
        md,observation = stats[d,v]
        observed,frame_labels,y = labelled[v]
        observation_index = {tuple(values):i for i,values in enumerate(observation)}
        index = {r['expression_id']:i for i,r in enumerate(md['episodes'])}
        if v not in bank[d]:
            pin = read(GATED/d/v/'sealed.json')
            assert file_sha(GATED/d/v/'sealed.json')==read(GATED/'before_GT.json')['units'][str(GATED/d/v)]
            assert not pin['gt']
            base = next(x for x in pin['tasks'] if x['method']=='AFFIRMATIVE')
            bank[d][v] = {'HISTORICAL':dict(base,method='HISTORICAL')}
        bank[d][v].update({t['method']:t for t in rec['tasks']})
        for task in rec['tasks']:
            path = Path(task['folder'])
            assert file_sha(path/'predictions_seal.json')==task['sha']
            verify_predictions(path)
        actual = []
        actions = read(loc/'actions.json')
        for batch in read(loc/'batches.json'):
            actual.extend(zip(batch['keys'],batch['scene'],batch['probs'],strict=True))
        assert len(actions)==len(actual)
        summary = Counter()
        first = {}
        for a,(key,scene,prob) in zip(actions,actual,strict=True):
            assert key==a['key'] and prob==a['probability']
            q = index[a['query_id']]
            t,k = a['frame_id'],a['track_id']
            candidate_match = bool(y[q,observation_index[t,k]])
            now_present = bool(frame_labels[q].get(t))
            if q not in first:
                first[q] = (t,k,prob,candidate_match,now_present)
                assert (stream==SWITCH)==scene
            if scene:
                here = observed[q]
                summary.update(asked=1,scene_present=int(here),scene_positive=int(prob>.5),
                               scene_true_positive=int(here and prob>.5),
                               scene_false_positive=int(not here and prob>.5),
                               scene_false_negative=int(here and prob<=.5),
                               frame_true_positive=int(now_present and prob>.5),
                               frame_false_positive=int(not now_present and prob>.5),
                               frame_false_negative=int(now_present and prob<=.5))
        same_time[d,v][stream] = first
        attribution.append(dict(pair=d,video=v,stream=stream,**summary))
        bill = cost[d,stream]
        bill.update({k:x for k,x in rec['cost'].items() if k!='peak'})
        bill.update(wall=rec['wall'])
        bill['peak'] = max(bill['peak'],rec['cost']['peak'])
    for d,by in sorted(bank.items()):
        assert len(by)==25 and all(cost[d,arm]['calls']==883 for arm in (LOCAL,SWITCH))
        assert all(cost[d,arm]['visual']==88300 for arm in (LOCAL,SWITCH))
        for v,tasks in by.items():
            assert set(tasks)==set(ARMS)
            md,_ = stats[d,v]
            obs,_,y = labelled[v]
            parent = mask_from_seal(Path(tasks['HISTORICAL']['folder']),md)
            for arm,t in tasks.items():
                a = mask_from_seal(Path(t['folder']),md)
                coverage[d,arm].update(present_total=int(obs.sum()),empty_total=int((~obs).sum()),
                      present=int((a.any(1)&obs).sum()),empty=int((a.any(1)&~obs).sum()),
                      empty_rows=int(a[~obs].sum()),matched=int((a&y).sum()),
                      add_match=int((a&~parent&y).sum()),lose_match=int((parent&~a&y).sum()))
    baseline = {a[0]:a for a in read(PUBLIC/(GATED_NAME+'.json'))['full']}
    rows, counts, changes, declared = [], [], [], {}
    effects = {}
    for d,clips in sorted(bank.items()):
        per = {v:{m:official([t]) for m,t in u.items()} for v,u in clips.items()}
        effects[d] = {}
        for arm in ARMS:
            z = metrics([u[arm] for u in clips.values()])
            if arm=='HISTORICAL':
                assert abs(z['HOTA']-baseline[d][2])<1e-9
            rows.append([d,arm,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            a = coverage[d,arm]
            assert (a['present_total'],a['empty_total'])==(40,385)
            counts.append([d,arm,*[a[k] for k in ('present','empty','empty_rows','matched','add_match','lose_match')]])
            vs = {b:intervals(per,arm,b,False) for b in COMPARE if b!=arm}
            effects[d][arm] = dict(scores=z, contrasts=vs, coverage=a)
            for b,k in vs.items():
                changes.append([d,arm,b,k['delta'],ci(k['ci95'])])
            if arm=='SCENE_ODDS':
                ref = vs['HISTORICAL']
                declared[d] = dict(historical_delta=ref['delta']>=.25,historical_positive=ref['ci95'][0]>0,
                                   local_positive=vs[LOCAL]['ci95'][0]>0,
                                   presence_recall=a['present']>=coverage[d,'HISTORICAL']['present']-2,
                                   scene_gain=vs['LOCAL_ONLY']['delta']>=.25)
    totals = []
    if all(all(row.values()) for row in declared.values()):
        ref = read(PUBLIC/(SIX+'.json'))['six_direction_sources']
        spans = Counter()
        for d,units in sorted(ref.items()):
            if d in DIRECTIONS:
                units = [a['SCENE_ODDS'] for a in bank[d].values()]
            spans.update(units=len(units),queries=sum(read(Path(t['folder'])/'predictions_seal.json')['episode_count'] for t in units))
            h = metrics(units)['HOTA']
            b = baseline[d]
            totals.append([d,h,h-b[2],h-b[4],h-b[6],h-b[8]])
        assert spans=={'units':148,'queries':3506}
        totals.append(['六方向等权',*np.array([a[1:] for a in totals]).mean(0).tolist()])
    whole = defaultdict(Counter)
    for r in attribution:
        if r['stream']==SWITCH:
            whole[r['pair']].update({k:v for k,v in r.items() if k not in ('stream','pair','video')})
    shared = defaultdict(Counter)
    paired_answers = defaultdict(list)
    for (d,v),m in same_time.items():
        before,after = m[LOCAL],m[SWITCH]
        for q in set(before)&set(after):
            t,k,l,c,h = before[q]
            u,j,p,match,two = after[q]
            if t!=u or k!=j:
                continue
            assert (c,h)==(match,two)
            paired_answers[d].append((h,l,p))
            shared[d].update(n=1,truth_scene=int(h),truth_identity=int(c),
                             local_false_positive=int(not h and l>.5),
                             scene_false_positive=int(not h and p>.5),
                             local_true_positive=int(h and l>.5),
                             scene_true_positive=int(h and p>.5),
                             rescued_invisible_candidate=int(h and not c and l<=.5 and p>.5))
    calibration = []
    for d,stats in sorted(paired_answers.items()):
        target,*channels = np.asarray(stats).T
        for name,p in zip((LOCAL,SWITCH),channels,strict=True):
            scores = binary_summary(p,target)
            calibration.append([d,name,scores['n'],scores['positives'],scores['AUROC'],scores['AUPRC'],float(np.mean((p-target)**2))])
    reply = [
        '# 等视觉预算下的全图存在确认',
        'C1/C6 各完成 25 视频、425 个查询，两条流各 883 个真实新答。视觉 token、实际付费帧和逐批名额相等，地址由各自此前收到的真实证据决定。'
        '新增 200 个完整轨迹任务，所有前缀单独重放逐行一致。冻结教师 SHA 前后一致，未来帧、生成期 GT 和缓存命中均为零。结果为 DEV。'
        'LOCAL 与历史同口径门控分别保留，帮助区分重问后的数值变化。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','方法','有目标有输出/40','空句有输出','空句行数','固定候选真匹配','对历史新增','对历史丢失'],counts),
        table(['方向','方法','参照','HOTA 差','95% 原视频聚类区间'],changes),
        table(['方向','场景问数','其中真有目标','答 Yes','真 Yes','错 Yes','错 No'],
              [[d,*[a[k] for k in ('asked','scene_present','scene_positive','scene_true_positive',
                                     'scene_false_positive','scene_false_negative')]] for d,a in sorted(whole.items())]),
        table(['方向','当前帧真 Yes','当前帧错 Yes','当前帧错 No'],
              [[d,*[a[k] for k in ('frame_true_positive','frame_false_positive','frame_false_negative')]]
               for d,a in sorted(whole.items())]),
        '下表仅使用两条实际流的首次提问恰好仍针对同句、同帧、同一原提名轨迹的位置。'
        '按全图存在性分别给两个回答打分。'
        '局部回答为 No 而全图为 Yes，仅在官方当帧有目标且提名轨迹不匹配时计作一次救回。',
        table(['方向','同址对','当帧有目标','原身份匹配','LOCAL 真 Yes','场景真 Yes','LOCAL 错 Yes','场景错 Yes','原身份未中时救回'],
              [[d,*[a[k] for k in ('n','truth_scene','truth_identity','local_true_positive','scene_true_positive',
                                   'local_false_positive','scene_false_positive','rescued_invisible_candidate')]]
               for d,a in sorted(shared.items())]),
        table(['方向','信号','同址对','当帧有目标','AUROC','AP','Brier'],calibration),
        table(['方向','流','真实调用','全图调用','视觉 token','文字 token','批前向秒合计','在线秒合计','峰值 GiB'],
              [[d,a,*[c[k] for k in ('calls','scene','visual','language','forward','wall')],c['peak']/2**30]
                for (d,a),c in sorted(cost.items())]),
        '运行过程复用已封存学生输入。在线秒为单元耗时合计，不含新输入提取和官方评测。'
        f"本次 GPU 启动至全部工作进程结束为 {seal['wall_this_launch']:.1f} 秒，包含两臂及前缀复算。"
        '在线耗时包含各工作进程的首次模型加载。峰值为工作进程截至该单元的累计高水位。'
        '本表的时间不能作为冷启动端到端速度比。',
        '显存准入通过物理 A800 '+', '.join(cards)+'。初次运行 7 个工作进程均在第一批全图输入的 token 断言处中止，'
        '当时没有生成全图预测。CPU 预处理证实 280×280 为 81 token，320×320 为 100 token。'
        '修正后恢复 3 个已封存 LOCAL 单元并补齐其它全部单元，失败批开销与正式两臂费用分开。',
        table(['方向','较历史至少 +.25','历史 CI 下界 >0','实时 LOCAL CI 下界 >0','真句损失 ≤2','场景贡献 ≥.25'],
              [[d,*r.values()] for d,r in sorted(declared.items())]),
        '通过全部门槛并合成六方向。' if totals else '未通过双向门槛，保留原六方向正式结果。',
    ]
    if totals:
        reply.append(table(['方向','新 HOTA','比历史增加','比同预算最强','比满单框','比满预算最强'],totals))
    reply.append('[固定协议](face_dance_scene_switch_protocol_20261202.md)')
    atomic_json(PUBLIC/(NAME+'.json'),dict(effects=effects,scenes=attribution,shared_first_slots=shared,paired_calibration=calibration,criteria=declared,
                cost=[[d,a,b] for (d,a),b in sorted(cost.items())],totals=totals,seal=file_sha(sealed_path),
                GT_open_attempts=0,gpus=cards,renderer_contract=token_check,discarded_first_batches=7,valid_local_units_resumed=3))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(reply)+'\n')
    print(rows,declared,totals,flush=True)


if __name__=='__main__':
    evaluate()
