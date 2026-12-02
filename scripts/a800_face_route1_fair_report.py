"""Audit the real FACE budgets and render the final paired comparison when all seals exist."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from scripts import a800_face_causal_pareto as face
from scripts import a800_face_causal_pareto_counts as counts
from scripts import a800_face_causal_pareto_kd as kd
from scripts import a800_face_causal_f25_independent as f25
from scripts import a800_face_raw_canonical as canonical
from scripts.a800_face_f25_ledger_provenance import by_frame, frozen_batch
from scripts.a800_face_measurement_tables import table
import numpy as np

read, sha, write = face.read, face.sha, face.write
NAME = 'face_route1_fair_synthesis_20261202'
OPPONENTS = counts.OPPONENTS
INDEP_COUNTS = f25.OUT.with_name('face_causal_f25_independent_counts_20261202')


def independent_cost(row, book):
    if row['kind'] == 'FRESH':
        return row['cost']
    parent=read(book.parent / 'sealed.json')
    if 'tokens' in parent['cost']:
        return parent['cost']
    # Older paired arms store the actual visual tokens per physical batch.
    # These units passed the provenance gate: every consumed answer was measured.
    assert row['kind']=='IDENTICAL_REUSE' and not parent['cost']['restored']
    total=Counter()
    for frame, actions in by_frame(read(book)).items():
        batch=frozen_batch(book.parent / 'fresh' / 'batches',parent['fresh_files'],frame)
        assert [a['key'] for a in actions] == [x['request_id'] for x in batch['answers']]
        assert len(batch['tokens'])==len(actions)
        total.update(calls=len(actions),tokens=sum(batch['tokens']),forward=batch['seconds'])
    assert total['calls']==parent['cost']['new_physical']
    return total


def costs_and_inputs(by_unit=None):
    """Read only the sealed evidence already available for every primary unit."""
    plan = read(face.OUT / 'plan.json')
    current, independent = (read(p / 'before_GT.json') for p in (face.OUT, f25.OUT))
    assert len(plan['units']) == 148
    assert not current['GT_open_attempts'] and not independent['GT_open_attempts']
    inputs = defaultdict(Counter)
    for unit in plan['units']:
        d, v = (unit['case'][k] for k in ('pair', 'evaluated_video'))
        for tag in face.TAGS:
            root = f25.OUT / 'units' / d / v if tag == 'F25' else face.OUT / 'units' / tag / d / v
            seal = root / 'sealed.json'
            assert sha(seal) == (independent if tag == 'F25' else current)['units'][str(root)]
            row = read(seal)
            assert not row['GT_open_attempts']
            if tag == 'F25':
                book = Path(row['book'])
                assert sha(book) == row['answers_sha']
                assert row['calls'] == row['old_calls']
                cost = independent_cost(row, book)
                kind = row['kind']
            else:
                assert sha(root / 'actions.json') == row['book'] and sha(root / 'batches.json') == row['batches_sha']
                cost, kind = row['cost'], 'BUDGET_FRESH'
            assert row['calls'] == cost['calls']
            if by_unit is not None:
                by_unit[tag,d,v]=dict(calls=cost['calls'],tokens=cost['tokens'])
            inputs[tag, d].update(calls=row['calls'], queries=row['queries'], videos=1,
                                  tokens=cost['tokens'], forward_seconds=cost['forward'], **{kind:1})
    assert all(sum(inputs[tag, d]['queries'] for d in face.gaze.PAIRS) == 3506 for tag in face.TAGS)
    for tag in face.TAGS:
        for d in face.gaze.PAIRS:
            assert inputs[tag,d]['calls'] and inputs[tag,d]['tokens']
    return inputs


def deadlines():
    """Compare existing complete predictions at the same observed completion limits."""
    p = canonical.OUT / 'before_GT.json'
    report = face.PUBLIC / (canonical.NAME + '.json')
    if not report.is_file():
        return [], None
    j = read(report)
    assert sha(p) == j['seal'] and len(read(p)['units']) == 15
    assert j['official']['status'] == 'PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    assert j['official']['total_tasks'] == 15 and j['uniform_request_addresses_equal']
    rows = []
    for d, arms in j['by'].items():
        for mode in canonical.cold.ARMS[:3]:
            method = arms[mode]
            for control in canonical.cold.ARMS[-2:]:
                other = arms[control]
                assert method['wall']['before']['index'] == other['wall']['before']['index']
                assert not method['receipt']['teacher']['cache_hits'] and not other['receipt']['teacher']['cache_hits']
                elapsed, limit = (row['wall']['wall_seconds'] for row in (method, other))
                rows.append(dict(direction=d, arm=mode, control=control, deadline=limit, wall=elapsed,
                                 complete_at_deadline=elapsed<=limit, spare=limit-elapsed,
                                 both_save_for_2x_seconds=max(0., 2*elapsed-limit),
                                 calls=method['receipt']['calls'], control_calls=other['receipt']['calls'],
                                 HOTA=method['metrics']['HOTA'], control_HOTA=other['metrics']['HOTA'],
                                 HOTA_difference=method['metrics']['HOTA']-other['metrics']['HOTA']))
    assert len(rows) == 18
    return rows, sha(p)


def primary_metrics():
    p, q = (face.PUBLIC / (x.NAME + '.json') for x in (face, f25))
    historical, independent = read(p), read(q)
    assert historical['seal'] == sha(face.OUT / 'before_GT.json')
    assert independent['source'] == sha(f25.OUT / 'before_GT.json')
    return {(tag, d): (independent['results'][d]['independent'] if tag == 'F25'
                       else historical['results'][tag][d]['metrics'])
            for tag in face.TAGS for d in face.gaze.PAIRS}


def prepare(primary, inputs):
    time_rows, digest = deadlines()
    rows = []
    for tag in face.TAGS:
        values = [primary[tag, d]['HOTA'] for d in face.gaze.PAIRS]
        cost = sum((inputs[tag,d] for d in face.gaze.PAIRS), Counter())
        rows.append([tag, float(np.mean(values)), cost['calls'], cost['tokens'], cost['forward_seconds']])
    clock = [[r['direction'],r['arm'],r['control'],r['deadline'],r['wall'],r['spare'],
              r['calls'],r['control_calls'],r['HOTA_difference'],r['both_save_for_2x_seconds']] for r in time_rows]
    timing = table(['方向','主档','满额对照','共同截止秒','主实耗秒','余量秒','主问答','对照问答',
                    'HOTA 差','距 2× 共同需省秒'],clock) if digest else '使用正式 PCD 输入的原图计时仍在重新实测。'
    name = NAME + '_INPUTS'
    write(face.PUBLIC / (name + '.json'), dict(primary={f'{tag}_{d}':v for (tag,d),v in primary.items()},
          costs={f'{tag}_{d}':v for (tag,d),v in inputs.items()}, deadlines=time_rows, timing_seal=digest))
    (face.PUBLIC / (name + '.md')).write_text('\n\n'.join((
        '# 独立 F25 合入后的主预算与共同截止时刻',
        '主方法的五档各有 148 个方向–视频及 3,506 条表达。只有 F25 换成独立答复口径，其余档保留现行封存版本。'
        '使用每单元真实计量的逻辑视觉 token。F25 的教师秒含 113 个已核验历史单元和 1 个旧冷测，不能与其他档的物理时长视作同一次计时。',
        table(['档位','六向等权 HOTA','调用','视觉 token','教师累计秒'],rows),
        '## 三个指定计时视频的实际共同截止时刻',
        '对每个视频、每个满预算控制，以该控制实际封存的墙钟为同一截止时刻。'
        '使用已完整封存输出，先按是否按时完成验证资格，然后报告实测 HOTA 及余量。每个原协议预先固定的主档都保留。'
        '这表示两者在相同截止前可以交付的结果，保留各自实耗。没有把先完成的一方空等算成成本，也没有对时间做插值。'
        '最后一列是两方法各缩短相同秒数、其它部分不变时，要达到 2 倍需节省的秒数，仅为条件算式。',
        timing,
        '三个视频属于 DEV，硬件为同型号同一配对板卡，原实验正常共享其他作业。此表不证明硬截停系统的时延稳定性，'
        '六方向的成对一般化、双向固定人数和整矩阵验收待全量新对照封存。',
        ('[正式 PCD 原图计时](face_causal_raw_canonical_20261202.md)' if digest else
         '[复测协议](face_causal_raw_canonical_20261202_PROTOCOL.md)') + ' · [独立 F25](face_causal_f25_independent_20261202.md)'
    ))+'\n', encoding='utf-8')


def completions():
    sources = (kd.OUT, counts.OUT, INDEP_COUNTS)
    expected = (3552, 5920, 1184)
    gates = {}
    for src, tasks in zip(sources, expected, strict=True):
        seal = src / 'before_GT.json'
        official = read(src / 'official.json')
        run = read(seal)
        assert not run['GT_open_attempts'] and len(run['tasks']) == tasks
        assert official['seal'] == sha(seal) and official['official']['total_tasks'] == tasks
        assert official['official']['status'] == 'PASS_FAST_BATCH_OFFICIAL_EVALUATION'
        gates[src.name] = dict(seal=sha(seal), official=official['official'])
    return gates


def control_costs(by_unit):
    agg = defaultdict(Counter)
    visual_match = defaultdict(Counter)
    control_seal = read(kd.OUT / 'before_GT.json')
    assert len(control_seal['units'])==888 and not control_seal['GT_open_attempts']
    for p, h in control_seal['units'].items():
        root = Path(p)
        tag, d, video = root.parts[-3:]
        receipt = root / 'sealed.json'
        assert sha(receipt) == h
        row = read(receipt)
        assert not row['GT_open_attempts']
        for view, detail in row['outputs'].items():
            assert detail['steps'] == 4800 and detail['features'] == 9352
            assert detail['actual_calls'] == row['calls'] == detail['cost']['samples']
            if tag!='FULL':
                main=by_unit[tag,d,video]
                assert main['calls']==row['calls']
                main_tokens,other_tokens=main['tokens'],detail['cost']['visual_tokens']
                visual_match[tag,d,view].update(videos=1, same=int(main_tokens==other_tokens),
                    primary_lower=int(main_tokens<other_tokens), primary_higher=int(main_tokens>other_tokens))
            agg[tag,d,view].update(calls=row['calls'], videos=1, steps=4800,
                                   tokens=detail['cost']['visual_tokens'],
                                   worker_seconds=detail['wall_seconds'],
                                   fit_seconds=detail['cost']['fit_seconds'],
                                   teacher_forward_seconds=detail['cost']['forward_seconds'])
    return agg, visual_match

def full():
    gates = completions()
    primary, by_unit = primary_metrics(), {}
    input_costs = costs_and_inputs(by_unit)
    control = read(face.PUBLIC / (kd.NAME + '.json'))
    assert control['seal'] == gates[kd.OUT.name]['seal'] and not control['GT_open_attempts']
    source, macro_decomposition = {}, {}
    for slot, dirname in (('historical',counts.OUT.name),('independent',INDEP_COUNTS.name)):
        result = read(face.PUBLIC / (dirname + '.json'))
        assert result['seal'] == gates[dirname]['seal']
        source[slot] = result['directions']
        macro_decomposition.update({tag: row for tag,row in result['macro_factorial'].items()
                                    if (slot=='independent') == (tag=='F25')})

    agg, visual_match = control_costs(by_unit)
    bound_path=face.PUBLIC/'face_causal_association_bound_20261202.json'
    bound=read(bound_path)['directions']
    cardinality_path=face.PUBLIC/'face_causal_fixed_cardinality_nonempty_20261202.json'
    cardinality_report=read(cardinality_path)
    cardinality=cardinality_report['directions']
    cardinality_master=kd.OUT.with_name('face_causal_fixed_cardinality_bound_20261202')/'before_GT.json'
    cardinality_inputs=read(cardinality_master)
    assert cardinality_report['seal']==sha(cardinality_master)
    assert cardinality_inputs['primary']==sha(f25.OUT/'before_GT.json')
    assert cardinality_inputs['opponent']==gates[kd.OUT.name]['seal']
    assert cardinality_report['association_capacity_counts_only_nonempty_frames']
    method_rows, ranking_rows, cost_rows, summary, detailed = [], [], [], [], {}
    ceilings = {}
    def cell(effect):
        interval=effect['ci']
        suffix=f" [{interval[0]:+.3f}, {interval[1]:+.3f}]" if interval else ''
        return f"{effect['point']:+.3f}{suffix}"

    factor_columns=('total','rank','count','interaction')
    factors_macro=[[tag,opp,*(cell(macro_decomposition[tag][opp][k]) for k in factor_columns)]
                   for tag in face.TAGS for opp in OPPONENTS]
    factors_f25=[]
    for tag in face.TAGS:
        deltas, full_deltas, result_by_d = [], [], {}
        matrix = source['independent' if tag == 'F25' else 'historical'][tag]
        for d in face.gaze.PAIRS:
            p = primary[tag,d]['HOTA']
            actual = matrix[d]
            assert actual['metrics']['P']['HOTA'] == p
            same_scores, full_scores = {}, {}
            for opponent in OPPONENTS:
                view = opponent.split('_',1)[0]
                assert agg[tag,d,view]['calls'] == input_costs[tag,d]['calls']
                s, f = (control['results'][d][f'{budget}_{opponent}'] for budget in (tag,'FULL'))
                assert s['error']==f['error']==0.
                same_scores[opponent],full_scores[opponent] = s['scores'],f['scores']
                assert actual['metrics'][opponent] == s['scores']
                if tag=='F25':
                    effect=actual['factorial'][opponent]
                    factors_f25.append([d,opponent,cell(effect['rank_at_other']),cell(effect['rank_at_primary']),
                                        *(cell(effect[k]) for k in factor_columns)])
                for left,right in (('P',opponent), ('P_AT_'+opponent,opponent), ('P',opponent+'_AT_P')):
                    effect = actual['effects'][left+'-'+right]
                    ci = effect['ci']
                    ranking_rows.append([tag,d,left,right,effect['point'],
                                         f'[{ci[0]:+.3f}, {ci[1]:+.3f}]' if ci else '点估计'])
            a=max(same_scores,key=lambda k:same_scores[k]['HOTA'])
            b=max(full_scores,key=lambda k:full_scores[k]['HOTA'])
            x,y=p-same_scores[a]['HOTA'],p-full_scores[b]['HOTA']
            if tag=='F25':
                upper=bound[d]['fixed_mot_upper']
                max_same=upper-same_scores[a]['HOTA']
                max_full=upper-full_scores[b]['HOTA']
                constrained=cardinality[d]['fixed_count']['P']
                assert cardinality[d]['HOTA']==p and upper>=constrained>=p
                ceilings[d]=dict(fixed_mot_upper=upper,fixed_primary_count_upper=constrained,
                                 fixed_count_gain_same=constrained-same_scores[a]['HOTA'],
                                 fixed_count_gain_full=constrained-full_scores[b]['HOTA'],
                                 maximum_gain_same=max_same, maximum_gain_full=max_full,
                                 ruled_out_same=[x for x in (15,20,35) if max_same<x],
                                 ruled_out_full=[x for x in (15,20,35) if max_full<x])
            deltas.append(x); full_deltas.append(y)
            method_rows.append([tag,d,p,a,same_scores[a]['HOTA'],x,b,full_scores[b]['HOTA'],y])
            result_by_d[d] = dict(primary=primary[tag,d], same=same_scores, full=full_scores,
                                  delta_best_same=x, delta_best_full=y, paired=actual)
            for view in kd.VIEWS:
                z=agg[tag,d,view]
                compare=visual_match[tag,d,view]
                assert compare['videos']==z['videos']==input_costs[tag,d]['videos']
                cost_rows.append([tag,d,view,input_costs[tag,d]['calls'],input_costs[tag,d]['tokens'],
                                  z['calls'],z['tokens'],compare['same'],compare['primary_lower'],compare['primary_higher'],
                                  z['teacher_forward_seconds'],z['fit_seconds'],z['worker_seconds']])
        macro=float(np.mean([primary[tag,d]['HOTA'] for d in face.gaze.PAIRS]))
        summary.append([tag,macro,np.mean(deltas),sum(x>0 for x in deltas),np.mean(full_deltas),sum(x>0 for x in full_deltas)])
        detailed[tag]=result_by_d
    full_costs=[['FULL',d,view, z['calls'],z['tokens'],z['steps'],z['fit_seconds'],z['worker_seconds']]
                for (tag,d,view),z in agg.items() if tag=='FULL']
    limits=[[d,c['fixed_mot_upper'],c['fixed_primary_count_upper'],c['fixed_count_gain_same'],
             c['fixed_count_gain_full'],c['maximum_gain_same'],c['maximum_gain_full'],
             ', '.join(map(str,c['ruled_out_full'])) or '—'] for d,c in ceilings.items()]
    joint_cost=face.PUBLIC/'face_visual_budget_dominance_counts_20261202.json'
    paid_axes=read(joint_cost)
    paid_seal=kd.OUT.with_name('face_visual_budget_dominance_counts_20261202')/'before_GT.json'
    assert paid_axes['seal']==sha(paid_seal) and paid_axes['official']['total_tasks']==1184
    paid_rows=[[op,*(cell(value[k]) for k in ('total','rank_at_other','rank_at_primary','count'))]
               for op,value in paid_axes['macro'].items()]
    write(face.PUBLIC / (NAME + '.json'), dict(gates=gates, summary=summary, results=detailed,
          joint_cost_report_sha256=sha(joint_cost),
          ceilings=ceilings, bound_sha256=sha(bound_path),
          visual_comparison={f'{t}_{d}_{v}':x for (t,d,v),x in visual_match.items()},
          control_costs={f'{t}_{d}_{v}':x for (t,d,v),x in agg.items()}))
    (face.PUBLIC / (NAME + '.md')).write_text('\n\n'.join((
        '# 六方向五档公平检验和双向固定人数',
        '每档 148 个方向–视频、3,506 条表达。F25 统一引用独立答复。普通对照原 9,352 维、4,800 步，'
        '单框、双视野、两种池化均报告。生成 GT 打开 0，官评在预测封存之后完成。'
        '每方向选较高的对照仅作点估计，不为该选择提供配对显著性。',
        table(['档','主宏 HOTA','减逐方向最强同量','正向数/6','减逐方向最强满量','正向数/6'],summary),
        table(['档','方向','HOTA','同量最高','同量 HOTA','差','满量最高','满量 HOTA','差'],method_rows),
        '## 与四项固定对照的成对差值',
        '固定人数 P@O 表示主排序与普通对照的数量，O@P 表示对照排序与主数量。'
        '方向内配对区间以上游合格的 2,000 次簇抽样为准，KITTI 仅点估计。完整方向指标及两类公平差值见机器表。',
        table(['档','方向','被比较方法','参照','差','95% CI'],ranking_rows),
        '## 对称排序、数量贡献与交互',
        '对称贡献等权平均两种交换顺序，求和精确等于原始 HOTA 差值。交互衡量固定人数来源改变后排序收益的变化。'
        '六方向宏区间固定两个 KITTI 方向的点估计，按 2,000 次同组重采反映 Dance 与 SportsMOT 的不确定性。'
        ' [登记与解释](face_causal_rank_count_factorial_20261202_PROTOCOL.md)',
        table(['档','对照','宏总差','宏排序','宏人数','宏交互'],factors_macro),
        table(['F25 方向','对照','固定 O 人数改排序','固定 P 人数改排序','总差','对称排序','对称人数','交互'],factors_f25),
        '## 问数及视觉 token 同时配对的汇总',
        '这里逐视频选用调用数及视觉 token 均覆盖独立 F25 的最接近对照。'
        '同一组实际费用对照还完整交换两种人数。 [逐方向和费用](face_visual_budget_dominance_counts_20261202.md)',
        table(['对照','原生宏差','固定对照人数改排序','固定 FACE 人数改排序','对称人数'],paid_rows),
        '## 固定框与 ID 对冲刺的上界',
        '已有固定候选关联上界允许任意选择身份，不依赖旧 F25 的排序。这里换成当前公平对照分数计算最大可能差。'
        '本轮不使用与旧 F25 排序绑定的只调人数上界。数值是离线排除证据，仍低于某一冲刺不表示其它候选协议也同样受限。',
        '固定 FACE 人数的上界允许理想换成员，只在原有非空帧计入轨迹匹配容量。'
        ' [实际 F25 人数与上界](face_causal_fixed_cardinality_nonempty_20261202.md)',
        table(['方向','固定 MOT 上限','固定 FACE 人数上限','固定人数同量差上限','固定人数满额差上限',
               '任意人数同量差上限','任意人数满额差上限','任意人数排除的满额增益档'],limits),
        '## 同量与满量成本',
        '此处工作进程时间含图、特征准备及普通拟合阶段的实际工作段。前端资产可能已缓存，工程端到端时延另见原图报告。',
        '每个同量单元已经验证实际教师次数相同。不同地址可能触发不同视觉曝光，'
        '逐视频的视觉 token 相等／主较少／主较多分别给出。主较多的单元不能支持同等或更低视觉费用的主张。',
        table(['档','方向','教师视野','主问答','主视觉 token','对照问答','对照视觉 token',
               '同 token 视频','主较少视频','主较多视频','对照教师秒','拟合秒','worker 秒'],cost_rows),
        table(['档','方向','视野','问答','视觉 token','优化步','拟合秒','worker 秒'],full_costs),
        '[共同截止与主成本](face_route1_fair_synthesis_20261202_INPUTS.md) · [正式 PCD 原图复测协议](face_causal_raw_canonical_20261202_PROTOCOL.md) · [机器表](face_route1_fair_synthesis_20261202.json)',
    ))+'\n', encoding='utf-8')


def direct():
    """Publish the natural outputs once all eight-GPU controls have been evaluated."""
    official=read(kd.OUT/'official.json')
    seal=sha(kd.OUT/'before_GT.json')
    report=read(face.PUBLIC/(kd.NAME+'.json'))
    assert official['seal']==report['seal']==seal and not report['GT_open_attempts']
    assert official['official']['total_tasks']==3552
    assert official['official']['status']=='PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    primary=primary_metrics()
    by_unit={}
    costs=costs_and_inputs(by_unit)
    control, visual=control_costs(by_unit)
    totals, rows, token_rows, results=[], [], [], {}
    for tag in face.TAGS:
        comparisons=[]
        for d in face.gaze.PAIRS:
            p=primary[tag,d]
            scores={}
            for budget in (tag,'FULL'):
                scores[budget]={}
                for arm in OPPONENTS:
                    rec=report['results'][d][f'{budget}_{arm}']
                    assert rec['error']==0.
                    scores[budget][arm]=rec['scores']
            top, full=(max(scores[b],key=lambda key:scores[b][key]['HOTA']) for b in (tag,'FULL'))
            low, high=scores[tag][top]['HOTA'],scores['FULL'][full]['HOTA']
            delta=(p['HOTA']-low,p['HOTA']-high)
            comparisons.append(delta)
            results[f'{tag}/{d}']=dict(primary=p,controls=scores,best_same=top,best_full=full,
                                        same_delta=delta[0],full_delta=delta[1])
            rows.append([tag,d,p['HOTA'],top,low,delta[0],full,high,delta[1]])
            if tag=='F25':
                for view in kd.VIEWS:
                    z=visual[tag,d,view]
                    a,c=costs[tag,d],control[tag,d,view]
                    assert z['videos']==a['videos']==c['videos'] and a['calls']==c['calls']
                    token_rows.append([d,view,a['calls'],a['tokens'],c['tokens'],
                                       z['same'],z['primary_lower'],z['primary_higher']])
        same,full=np.asarray(comparisons).T
        totals.append([tag,np.mean([primary[tag,d]['HOTA'] for d in face.gaze.PAIRS]),
                       same.mean(),int((same>0).sum()),full.mean(),int((full>0).sum())])
    name='face_causal_pareto_direct_20261202'
    write(face.PUBLIC/(name+'.json'),dict(control_seal=seal,official=official['official'],
          totals=totals,directions=results,visual_f25=token_rows,
          exact_official_aggregation_error=0.0,GT_open_attempts_in_generation=0))
    (face.PUBLIC/(name+'.md')).write_text('\n\n'.join((
        '# 八卡公平对照的原生输出',
        '同一固定 MOT 共 148 个方向–视频、3,506 条表达。独立 F25 与其它四档合并。'
        '全部对照使用冻结 Qwen、实际单框或双视野输入、9,352 维和 4,800 步。池化与软蒸馏均列在机器表。'
        '每个方向按原生 HOTA 选择最高对照作点估计。官方 3,552 套预测全部完成，预先封存与复算误差 0.0 已核对。',
        table(['档','主宏 HOTA','减同调用数最强','正向数/6','减满预算最强','正向数/6'],totals),
        table(['档','方向','主 HOTA','同量最高','HOTA','差','满量最高','HOTA','差'],rows),
        '## 独立 F25 的视觉 token',
        '控制了每个视频的实际问答数。选不同候选也可改变视野和视觉 token，同一输入策略下的实际费用逐视频计量。',
        table(['方向','对照视野','两臂调用数','主视觉 token','对照视觉 token','相等视频','主较少视频','主较多视频'],token_rows),
        '双向固定人数、成对区间和数量／排序交互另待全部盖章。这批对照在开发数据上实测。'
        ' [比较协议](face_causal_pareto_kd_20261202_PREREG.md) · [正式原图成本](face_causal_raw_canonical_20261202.md)',
    ))+'\n',encoding='utf-8')



def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare','direct','full'))
    phase=parser.parse_args().phase
    if phase=='prepare':
        prepare(primary_metrics(),costs_and_inputs())
    elif phase=='direct':
        direct()
    else:
        full()


if __name__ == '__main__':
    main()
