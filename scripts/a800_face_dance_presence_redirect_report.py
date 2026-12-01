"""Analyze all sealed, equal-render Dance question streams with the official evaluator."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_dance_early_presence import NAME as PARENT, OUT as PARENT_RUN
from scripts.a800_face_dance_presence_redirect import ARMS, AUDIT, DIRECTIONS, NAME, OUT
from scripts.a800_face_dance_presence_redirect import TARGET
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_team_six_direction import NAME as SCOPE
from scripts.a800_face_track_allocation import atomic_json, file_sha, read, subset_metadata
from scripts.analyze_pf_full_offline import load_eval_gt

MODES=('HISTORICAL',*ARMS)


def evaluate_unit(folder, z, labels, md):
    d,v=z['task']['pair'],z['task']['video']
    y,truth_first=labels
    gt_present=np.isfinite(truth_first)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    rowmap={tuple(r):j for j,r in enumerate(obs)}
    qid={x['expression_id']:j for j,x in enumerate(md['episodes'])}
    mask=mask_from_seal(Path(z['task']['folder']),md)
    base=mask_from_seal(Path(z['historical']['folder']),md)
    previously=read(PARENT_RUN/d/v/'sealed.json')['status']
    currently=np.asarray(z['status'])==2
    qstat=dict(present=int(gt_present.sum()),opened_true=int((currently & gt_present).sum()),
               emitted_true=int((mask.any(1)&gt_present).sum()),emitted_empty=int((mask.any(1)&~gt_present).sum()),
               empty_rows=int(mask[~gt_present].sum()),matched_rows=int((mask&y).sum()),
               added_match=int((mask&~base&y).sum()),dropped_match=int((base&~mask&y).sum()),
               gained_true=int((mask.any(1)&~base.any(1)&gt_present).sum()),
               lost_true=int((base.any(1)&~mask.any(1)&gt_present).sum()))
    historical_affirmative=np.asarray(previously)==2
    qstat.update(recovered_open=int((currently & ~historical_affirmative & gt_present).sum()),
                 lost_open=int((~currently & historical_affirmative & gt_present).sum()))
    choices=read(folder/'choices.json')
    reserved={(a['frame'],a['slot']) for a in choices if a['family'] in AUDIT}
    audit=Counter()
    allocation=Counter()
    for a in choices:
        real=int(y[a['q'],rowmap[a['frame'],a['track']]])
        above=int(a['answer']>.5)
        if a['family']=='test':
            audit.update(count=1,weight=a['weight'])
            for key in ('p0','p1','forecast'):
                audit['teacher_'+key]+=(a[key]-a['answer'])**2
                audit['target_'+key]+=(a[key]-real)**2
        if a['family']=='allocation':
            allocation.update(n=1,changed=int(a['old_q']!=a['q'] or a['old_track']!=a['track']),match=real,
                              yes=above,right_yes=above and real,wrong_yes=above and not real)
    all_answers=defaultdict(list)
    births=np.full(len(y),np.inf)
    actual=np.full(len(y),np.inf)
    frame=None
    for a in read(folder/'actions.json'):
        if a['frame_id']!=frame:
            frame=a['frame_id']
            slot=0
        else:
            slot+=1
        if (frame,slot) in reserved:
            continue
        q=qid[a['query_id']]
        all_answers[q].append(a)
        if a['probability']>.5:
            births[q]=min(frame,births[q])
            if y[q,rowmap[frame,a['track_id']]]:
                actual[q]=min(frame,actual[q])
    np.testing.assert_array_equal(np.isfinite(births),currently)
    details=[]
    for q,name in enumerate(qid):
        if gt_present[q]:
            assert qid[name]==q
            selected=obs[:,0][mask[q] & y[q]]
            details.append(dict(video=v,query=name,true_first=int(truth_first[q]),
                first_yes=int(births[q]) if np.isfinite(births[q]) else None,
                first_correct_yes=int(actual[q]) if np.isfinite(actual[q]) else None,
                first_correct_prediction=int(selected.min()) if len(selected) else None,
                queries=len(all_answers[q]),prior_affirmative=bool(historical_affirmative[q])))
    return qstat,audit,allocation,details


def run():
    src=OUT/'before_GT.json'
    config=read(src)
    assert not config['gt'] and config['exact_render'] and config['n']==200 and config['new_teacher_calls']==7064
    final=read(OUT/'official.json')
    assert final['seal']==file_sha(src) and final['official']['evaluated_tasks']==200
    old=read(PUBLIC/(PARENT+'.json'))
    assert old['seal']==file_sha(PARENT_RUN/'before_GT.json') and all(old['gate'].values())
    data={}
    rows,effects,recall,latency,diagnostic,costs,speed=[],[],[],[],[],[],[]
    qstats=defaultdict(Counter)
    test=defaultdict(Counter)
    levels=defaultdict(Counter)
    spend=defaultdict(Counter)
    roster=defaultdict(lambda:defaultdict(dict))
    paths={}
    individual=defaultdict(list)
    for name,h in config['units'].items():
        root=Path(name)
        assert h==file_sha(root/'sealed.json')
        z=read(root/'sealed.json')
        assert not z['gt'] and all(file_sha(root/k)==s for k,s in z['files'].items())
        t=z['task']
        d,v,m=t['pair'],t['video'],t['method']
        assert z['prediction_sha']==file_sha(Path(t['folder'])/'predictions_seal.json')
        if v not in paths:
            metadata=subset_metadata(TARGET,v)
            starts=[min(load_eval_gt(gt_root(TARGET),v,e['expression_id']),default=np.inf)-1 for e in metadata['episodes']]
            paths[v]=((truth(metadata,TARGET,v),np.asarray(starts)),metadata)
        stats,audit,alloc,details=evaluate_unit(root,z,*paths[v])
        qstats[d,m].update(stats)
        test[d,m].update(audit)
        levels[d,m].update(alloc)
        individual[d,m].extend(details)
        spend[d,m].update({k:z['cost'][k] for k in ('calls','tokens','forward')}, stream=z['wall'])
        spend[d,m]['peak']=max(spend[d,m]['peak'],z['cost']['peak'])
        roster[d][v][m]=t
        roster[d][v]['HISTORICAL']=z['historical']
    passes={}
    for d,units in sorted(roster.items()):
        assert len(units)==25 and all(set(unit)==set(MODES) for unit in units.values())
        suite={v:{m:official([t]) for m,t in u.items()} for v,u in units.items()}
        data[d]=dict(scores={},intervals={})
        calibrated={}
        for m in MODES:
            result=metrics([u[m] for u in units.values()])
            data[d]['scores'][m]=result
            rows.append([d,m,*[result[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW')]])
            if m=='HISTORICAL':
                assert abs(result['HOTA']-old['summary'][d]['AFFIRMATIVE']['score']['HOTA'])<1e-9
                continue
            byreference={j:intervals(suite,m,j,False) for j in ('HISTORICAL','CLOCK','UNIFORM','COVER')}
            data[d]['intervals'][m]=byreference
            for ref in byreference:
                if m!=ref:
                    rec=byreference[ref]
                    effects.append([d,m,ref,rec['delta'],ci(rec['ci95'])])
            paid=spend[d,m]
            assert paid['calls']==883 and paid['tokens']==88300
            costs.append([d,m,paid['calls'],paid['tokens'],paid['forward'],paid['stream'],paid['peak']/2**30])
            qa=qstats[d,m]
            keys=('opened_true','emitted_true','emitted_empty','empty_rows','matched_rows','recovered_open',
                  'lost_open','gained_true','lost_true')
            assert qa['present']==40
            recall.append([d,m,*[qa[k] for k in keys]])
            diag=levels[d,m]
            diagnostic.append([d,m,*[diag[k] for k in ('n','changed','match','yes','right_yes','wrong_yes')]])
            i=individual[d,m]
            has=[x for x in i if x['first_correct_prediction'] is not None]
            diff=[(x['first_correct_prediction']-x['true_first'])/20 for x in has]
            latency.append([d,m,len(i),len(has),float(np.median(diff)) if diff else None,
                            sum(x['first_correct_yes'] is not None for x in i)])
            audit=test[d,m]
            n=audit['count']
            speed.append([d,m,n,*[audit[k]/n for k in ('weight','teacher_p0','teacher_p1','teacher_forecast',
                                                       'target_p0','target_p1','target_forecast')]])
            if m=='FEEDBACK':
                calibrated.update(pass_clock=byreference['CLOCK']['ci95'][0]>0,
                                  pass_uniform=byreference['UNIFORM']['delta']>0,
                                  pass_history=byreference['HISTORICAL']['delta']>0)
        passes[d]=calibrated
    promoted=all(all(x.values()) for x in passes.values())
    combined=[]
    if promoted:
        old_refs={r[0]:r for r in old['full']}
        teams=read(PUBLIC/(SCOPE+'.json'))
        for d,units in sorted(teams['six_direction_sources'].items()):
            group=units if d not in DIRECTIONS else [u['FEEDBACK'] for u in roster[d].values()]
            h=metrics(group)['HOTA']
            reference=old_refs[d]
            combined.append([d,h,reference[2],h-reference[2],reference[4],h-reference[4],
                             reference[6],h-reference[6],reference[8],h-reference[8]])
        combined.append(['六方向等权',*np.mean([r[1:] for r in combined],axis=0).tolist()])
    per_query={f'{d}/{m}':v for (d,m),v in individual.items()}
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=data,rows=rows,recall=recall,costs=costs,latency=latency,
                       seal=file_sha(src),qualifies=passes,promoted=promoted,paired=effects,combined=combined,
                       allocation=diagnostic,test=speed,first_events=per_query))
    parts=[
        '# Dance 全量同等预算问答重分配',
        'C1/C6 各 25 视频、425 组表达。四臂各方向均独立真实调用 883 次，视觉 token 各 88,300。'
        '逐视频、逐帧校验地址和物理预算一致。预测核和 AFFIRMATIVE 门控排除两种审计回答。'
        'HISTORICAL 为无审计的既有结果，对比用于检验有无改善现有六向方案。',
        f'既有六向主方案的替换门槛{"满足" if promoted else "未通过"}。',
        table(['方向','策略','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','策略','参照','HOTA 差','95% 原录像聚类区间'],effects),
        table(['方向','策略','正表达获肯定 (40)','正表达有输出','空表达有输出','空表达预测行','固定候选匹配行',
               '旧未肯定正表达新获肯定','旧肯定正表达未获肯定','新输出正表达','丢失输出正表达'],recall),
        table(['方向','策略','实际槽数','改问','问到真匹配','教师 Yes','真匹配 Yes','非匹配 Yes'],diagnostic),
        table(['方向','策略','正表达','有正确预测的表达','首次正确预测中位秒','确实问到且判断为是的表达'],latency),
        table(['方向','策略','调用数','视觉 token','前向累计秒','在线流累计秒','峰值分配 GiB'],costs),
        table(['方向','策略','独立测试槽','平均几何权重','教师原Brier','教师几何Brier','教师融合Brier',
               'GT 原Brier','GT 几何Brier','GT 融合Brier'],speed),
        'GT 标签只在新输出全量封存后离线计量。生成 GT 打开数、未来帧、教师缓存命中均为零。'
        '首次正确预测时延只对有固定候选正确匹配的表达统计，各组支持数在表中。'
        '历史输出回放核查和当前前缀一致性均通过。原地址是预先封存的外部条件，可能受原问答策略影响。'
        '本轮度量的是同地址来源下换问的因果效应，费用不是另行配对的冷启动测速。所有结果是 DEV。',
        '[预登记](face_dance_presence_redirect_protocol_20261202.md)',
    ]
    if promoted:
        parts.append(table(['方向','新HOTA','旧HOTA','增量','同调用最强','同调用增量','满单框','满单框增量',
                            '最强满预算','满预算增量'],combined))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(parts)+'\n')
    print(rows,passes,combined,flush=True)


if __name__=='__main__':
    run()
