"""Evaluate re-entry permanence and a separately paid, never-fed-back teacher panel."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.a800_face_observable_clock_report import official
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import PUBLIC, table, ci
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_reappearance import MODES, OUT, PAIRS, atomic_json, file_sha, read

NAME = 'face_reappearance_20261201'


@lru_cache(maxsize=14)
def truth_for(target,video):
    from scripts.a800_face_track_allocation import subset_metadata
    return truth(subset_metadata(target,video),target,video)


def outcomes(ev,y,stats):
    for m,p in zip(MODES,ev['predictions'],strict=True):
        out = stats[m]
        out['same']+=int(bool(p)==bool(ev['old']))
        out['n']+=1
        out['old_right']+=int(bool(ev['old'])==y)
        out['carry_right']+=int(bool(p)==bool(ev['old'])==y)
        out['carry_wrong']+=int(bool(p)==bool(ev['old'])!=y)
        out['correct']+=int(bool(p)==y)


def unit_probe():
    root = OUT/'probe_plan.json'
    plan = read(root)
    assert plan['gt']==0 and plan['source']==file_sha(OUT/'before_GT.json')
    seal = read(OUT/'probe_seal.json')
    assert seal['gt']==0 and seal['source']==file_sha(root) and seal['hits']==0
    expected = {(r['pair'],r['video'],r['frame'],r['track'],r['q'])
                for items in plan['directions'].values() for r in items}
    got = set()
    by = defaultdict(lambda: defaultdict(Counter))
    time_by = defaultdict(Counter)
    for path,h in sorted(seal['units'].items()):
        p = Path(path)
        assert h==file_sha(p)
        data = read(p)
        pkey, v = p.parent.parent.name,p.parent.name
        assert not data['gt']
        y = truth_for(PAIRS[pkey][1],v)
        cost = data['cost']
        time_by[pkey].update({k:x for k,x in cost.items() if k!='peak'})
        time_by[pkey]['peak'] = max(time_by[pkey]['peak'],cost['peak'])
        for row in data['rows']:
            ev = row['case']
            got.add((pkey,v,ev['frame'],ev['track'],ev['q']))
            assert max(row['clip']['causal_frames'])<=ev['frame']
            is_gt = bool(y[ev['q'],ev['col']])
            t = float(row['probability'])
            outcomes(ev,is_gt,by[pkey])
            for name,pred in zip(MODES,ev['predictions'],strict=True):
                a = by[pkey][name]
                a['teacher_hit']+=int(bool(pred)==(t>.5))
                a['teacher_gt_hit']+=int(is_gt==(t>.5))
                a['teacher_gt_brier']+=(t-is_gt)**2
                a['pred_teacher_brier']+=(pred-t)**2
            m=by[pkey]['MIX']
            m['n']+=1
            m['teacher_brier']+=(ev['weight']-t)**2
            m['gt_brier']+=(ev['weight']-is_gt)**2
    assert got==expected and len(got)==seal['calls']==sum(x['calls'] for x in time_by.values())
    return dict(scores=by,costs=time_by,seconds=seal['seconds'],cards=seal['cards'],sha=file_sha(OUT/'probe_seal.json'))


def intervals(by, pair):
    if PAIRS[pair][1]=='KITTI-V2':
        return {}
    grouped = defaultdict(lambda: defaultdict(list))
    for name, units in by.items():
        for unit in units:
            grouped[name][unit['video'].rsplit('_c',1)[0]].append(unit)
    clusters = sorted(grouped['HOLD'])
    samples = np.random.RandomState(0).randint(len(clusters),size=(2000,len(clusters)))
    scores = {}
    for name in MODES:
        stats = np.stack([official(grouped[name][v]) for v in clusters])
        scores[name] = hota(stats[samples].sum(1))
    return {f'{a}-{b}':np.percentile(scores[a]-scores[b],[2.5,97.5]).tolist()
            for a in MODES[2:] for b in ('HOLD','DROP')}


def oracle_reset(stats):
    manifest_path = OUT/'oracle_reset.json'
    receipt_path = OUT/'oracle_reset_official.json'
    if not receipt_path.is_file():
        return None, []
    manifest, rc = read(manifest_path), read(receipt_path)
    assert manifest['source']==file_sha(OUT/'before_GT.json') and rc['source']==file_sha(manifest_path)
    data, rows = {}, []
    for d in PAIRS:
        tasks = [r for r in manifest['tasks'] if r['pair']==d]
        a = Counter()
        for task in tasks:
            path = Path(task['folder'])
            assert file_sha(path/'sealed.json')==manifest['units'][str(path)]
            assert file_sha(path/'official_completion.json')==rc['units'][str(path)]
            entry = read(path/'sealed.json')
            assert entry['prediction']==file_sha(path/'predictions_seal.json')
            assert entry['reset_file']==file_sha(path/'resets.json')
            a.update({k:entry[k] for k in ('gain','resets','rows')})
        m = full_metrics(tasks)
        assert abs(m['HOTA']-aggregates(tasks))<1e-10
        old, current = stats[d]['HOLD']['HOTA'],m['HOTA']
        rows.append([d,old,current,current-old,a['resets'],a['gain']])
        data[d] = dict(metrics=m,hold=old,delta=current-old,changes=a)
    rows.append(['等权',*np.mean([x[1:4] for x in rows],axis=0).tolist(),
                 sum(x[4] for x in rows),sum(x[5] for x in rows)])
    return dict(directions=data,macro=rows[-1][1:4],sha=file_sha(receipt_path),seconds=rc['seconds']),rows


def main():
    before = OUT/'before_GT.json'
    manifest = read(before)
    evaluated = read(OUT/'official.json')
    assert manifest['gt']==0 and len(manifest['units'])==148 and evaluated['seal']==file_sha(before)
    batches = defaultdict(lambda: defaultdict(list))
    for task in manifest['tasks']:
        batches[task['pair']][task['method']].append(task)
    expected = read(PUBLIC/'face_track_allocation_20261201.json')['directions']
    measurements = read(OUT/'image_measurements.json')
    assert len(measurements['units'])==74 and not measurements['gt']
    costs = defaultdict(Counter)
    for name,h in measurements['units'].items():
        p = Path(name)
        assert file_sha(p/'sealed.json')==h
        one = read(p/'sealed.json')
        assert not one['gt'] and one['edges']==file_sha(p/'edges.json')
        target = p.parent.name
        costs[target].update({k:v for k,v in one['stats'].items()})
        costs[target].update(videos=1,frames=len(one['image_sha']),seconds=one['seconds'],bounds=one['boundaries'])
    replay_cost = defaultdict(Counter)
    edge_by = defaultdict(lambda: defaultdict(Counter))
    repeat_by = defaultdict(Counter)
    compared = 0
    for name,h in manifest['units'].items():
        p = Path(name)
        d,v = p.parent.name,p.name
        assert file_sha(p/'sealed.json')==h
        doc = read(p/'sealed.json')
        assert not doc['gt']
        assert doc['reappearance']==file_sha(p/'pre_gap.json') and doc['repeats']==file_sha(p/'actual_repeats.json')
        replay_cost[d].update({k:doc[k] for k in ('paid','neutral','seconds','queries','prefix_rows')})
        compared += doc['prefix_rows']
        for job in doc['tasks']:
            assert file_sha(Path(job['folder'])/'predictions_seal.json')==doc['prediction'][job['method']]
        y = truth_for(PAIRS[d][1],v)
        for event in read(p/'pre_gap.json'):
            if event['available']:
                val = bool(y[event['q'],event['col']])
                outcomes(event,val,edge_by[d])
        for row in read(p/'actual_repeats.json'):
            b = repeat_by[d]
            b['n']+=1
            b['hold_brier']+=(row['expert'][0]-row['answer'])**2
            b['drop_brier']+=(row['expert'][1]-row['answer'])**2
            b['vis_brier']+=(row['expert'][4]-row['answer'])**2
            b['recursive_brier']+=(row['recursive']-row['answer'])**2
    assert sum(x['paid'] for x in replay_cost.values())==14038
    assert sum(x['queries'] for x in replay_cost.values())==3506
    stats, paired = {}, {}
    tab, tracking = [], []
    for d, methods in batches.items():
        assert set(methods)==set(MODES)
        values = {}
        for m,tasks in methods.items():
            res = full_metrics(tasks)
            err = abs(res['HOTA']-aggregates(tasks))
            assert err<1e-10
            res['vendor_error']=err
            values[m] = res
        assert abs(values['HOLD']['HOTA']-expected[d]['metrics']['LAST']['HOTA'])<1e-10
        stats[d]=values
        paired[d]=intervals(methods,d)
        hold,drop,final = (values[n]['HOTA'] for n in ('HOLD','DROP','RECURSIVE'))
        tab.append([d,*[values[m]['HOTA'] for m in MODES],final-hold,final-drop,final-expected[d]['same'],
                    final-expected[d]['full']])
        for m in MODES:
            tracking.append([d,m,*[values[m][k] for k in ('DetA','AssA','IDF1','IDSW')]])
    macro = np.mean([r[1:] for r in tab],axis=0).tolist()
    pass_gate = bool(min(macro[-4:-2])>=.3 and sum(min(a[-4:-2])>0 for a in tab)>=3)
    probe = unit_probe()
    repeats = [[d,repeat_by[d]['n'],*[repeat_by[d][k]/repeat_by[d]['n'] if repeat_by[d]['n'] else '—'
            for k in ('hold_brier','drop_brier','vis_brier','recursive_brier')]] for d in PAIRS]
    edge_rows = [[d,m,a['n'],a['correct'],a['carry_right'],a['carry_wrong'],a['same']] for d,all_methods in edge_by.items()
                 for m,a in all_methods.items()]
    prob_rows = [[d,m,a['n'],a['correct'],a['teacher_hit'],a['teacher_gt_hit'],a['pred_teacher_brier']/a['n']]
                 for d,g in probe['scores'].items() for m,a in g.items() if m!='MIX']
    pairs_rows = [[d,key,ci(xs)] for d,r in paired.items() for key,xs in r.items()]
    time_rows = [[d,c['calls'],c['batches'],c['visual_tokens'],c['wall'],c['forward'],c['peak']/2**30]
                 for d,c in probe['costs'].items()]
    output = [
        '# 同一真实注视流中的断帧记忆与独立复问',
        f'148 个方向–视频、3,506 条表达，实用读出复用 14,038 个既有回答。'
        f'全保留为 {macro[0]:.3f} HOTA，硬清除 {macro[1]:.3f}，视觉运动 {macro[4]:.3f}，错配 {macro[5]:.3f}，'
        f'递归 {macro[6]:.3f}。递归扩展门槛{"通过" if pass_gate else "未通过"}。',
        table(['方向',*MODES,'递归减全留','递归减清除','递归减最强同费 KD','递归减满费单框'],tab+[['等权',*macro]]),
        '## 官方分项',
        table(['方向','读出','DetA','AssA','IDF1','IDSW'],tracking),
        '## 真实断帧后的选择',
        table(['方向','读出','原答案与父名单相反且无当帧复问','该帧判断正确','保留正确答案','保留错误答案','总保留'],edge_rows),
        table(['方向','原流有效复问','全留 Brier','清除 Brier','视觉 Brier','递归 Brier'],repeats),
        '## 新收集的独立冻结教师核查',
        table(['方向','读出','样本','对 GT 答对','与新教师一致','新教师答对 GT','对教师的 Brier'],prob_rows),
        table(['方向','真实新问数','前向批次','视觉 token','教师路径墙秒','GPU 前向秒','峰值 GiB'],time_rows),
        '独立面板取再出现且父名单和原回答相反的人，先封存全部预测。探针中的老师答复仅用于衡量，不更新跟踪读出。'
        '它既有当前本人的实拍裁剪，也沿用原 FACE_V6 的历史双视野。固定读出的跟踪结果不计这些独立复问。',
        '## 配对区间和实测成本',
        table(['方向','HOTA 差','视频聚类 95% CI'],pairs_rows),
        table(['目标','物理视频','读取图像数','总再出现','最长两秒且提取特征','有候选竞争','测量各视频墙秒之和'],
              [[t,*[c[k] for k in ('videos','frames','bounds','sampled','competing','seconds')]] for t,c in costs.items()]),
        f'两个原读出逐行重现，{compared:,} 个前缀决策在半段重放下逐臂一致。跟踪回放墙钟为 {manifest["seconds"]:.2f} 秒，'
        f'独立教师探针墙钟为 {probe["seconds"]:.2f} 秒。生成期 GT 打开 0，探针缓存命中 0。'
        '所有结果仍为开发域。Sports 按原视频、Dance 按视频聚类，2,000 次、seed 0。KITTI 只报点估计。'
        '测量和回放各有独立账目，旧真实 teacher 预算与新面板不混用。',
        '[预注册](face_reappearance_protocol_20261201.md) · [机器结果](face_reappearance_20261201.json)',
    ]
    oracle, oracle_rows = oracle_reset(stats)
    if oracle_rows:
        output.extend([
            '## 事后诊断，固定旧回答时择优回退',
            table(['方向','全保留','GT 择优回退','HOTA 差','触发回退次数','净减成员错误'],oracle_rows),
            '离线方法对每个原回答到下一次同句同 ID 回答的时期，仅可在真正断帧边界选择一次回退到父名单。'
            '保持实际老师和旧问答时钟，用 GT 选择能最大幅度减少成员错误的回退位置。表中 HOTA 为官方实评；'
            '可访问 GT 的回退仅用于诊断。'
        ])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(output)+'\n')
    atomic_json(PUBLIC/(NAME+'.json'),dict(macro=macro,stats=stats,interval=paired,pass_gate=pass_gate,
          costs=costs,replay=replay_cost,edge=edge_by,repeats=repeat_by,panel=probe,frames_compared=compared,
          seconds=manifest['seconds'],oracle=oracle,before_GT=file_sha(before),official=file_sha(OUT/'official.json')))
    print(macro,pass_gate,flush=True)


if __name__=='__main__':
    main()
