"""Consolidate the five preregistered Dance budget levels from sealed official results."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from scripts import a800_face_dance_factored_fair as fair
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_dance_five_budget_fair_20261203'
BUDGETS = ['F10', 'F15', 'F20', 'F25', 'EARLY']
PAIR = ('C1', 'C6')
CONTROLS = ('SOFT_KD_SIDE', 'POOLED_SIDE')
read, sha, write = fair.read, fair.sha, fair.write


def load(budget):
    special = budget in ('F25', 'FULL')
    name = (f'face_dance_factored_fair_20261203_{budget}' if special
            else f'face_dance_{budget.lower()}_same_prompt_20261203')
    file = PUBLIC / f'{name}.json'
    report = read(file)
    root = fair.OUT / budget if special else fair.OUT.with_name(name)
    return report, root, file


def verified(report, root, task_count, special):
    seal = root / 'before_GT.json'
    official = root / 'official_receipts.json'
    before = read(seal)
    pins = read(official)
    self_seal = (report['source'], report['receipt']) if special else (report['seal'], report['official'])
    assert not before['GT_open_attempts'] and self_seal == (sha(seal), sha(official))
    assert pins['source'] == sha(seal) and len(pins['receipts']) == task_count
    assert len(before['units']) == 50
    for path, digest in pins['receipts'].items():
        file = Path(path)
        assert sha(file) == digest and read(file)['status'] == 'PASS'
    return self_seal


def detail(report, budget, direction):
    special = budget in ('F25', 'FULL')
    if special:
        m = report['metrics'][direction]
        paired = {tuple(k.split('-', 1)): v for k, v in report['comparisons'][direction].items()}
        main = 'P'
        c = report['cost'][direction]
        metered = c['SOFT_KD'] if budget == 'FULL' else c['P']
        if budget == 'F25':
            assert all(metered[k] == c['SOFT_KD'][k] for k in ('calls', 'tokens', 'side_calls'))
        cost = dict(vision=metered['calls'],
                    side=metered['side_calls'], base_visual_tokens=metered['tokens'],
                    adapt_wall=c['P']['wall'], control_wall=c['SOFT_KD']['wall'])
    else:
        r = report['records'][direction]
        m = r['metrics']
        paired = {tuple(k.split(' minus ', 1)): v for k, v in r['paired'].items()}
        main = 'RSI_ANY'
        d, calls, side, tokens, wc, wu = r['cost']
        assert direction == d
        cost = dict(vision=calls, side=side, base_visual_tokens=tokens, adapt_wall=wc, control_wall=wu)
    strongest = max(CONTROLS, key=lambda k: m[k]['HOTA'])
    rank = {}
    whole = paired[main, strongest]
    assert abs(m[main]['HOTA'] - m[strongest]['HOTA'] - whole['delta']) < 1e-9
    if budget != 'FULL':
        for key in CONTROLS:
            rank[key] = {'method_at_control': paired['P_AT_' + key, key],
                         'control_at_method': paired[main, key + '_AT_P']}
            assert m[main]['rows'] == m[key + '_AT_P']['rows'] and m[key]['rows'] == m['P_AT_' + key]['rows']
    return dict(metrics=m[main], strongest=strongest, control=m[strongest], arm=main,
                direct=whole, fixed=rank, cost=cost)


def interval(item):
    return f'{item["delta"]:+.3f} [{item["ci95"][0]:+.3f}, {item["ci95"][1]:+.3f}]'


def run(budgets, preview=False):
    budget_results, pins, primary, fixed, costs = {}, {}, [], [], []
    history = read(PUBLIC / 'face_latest_count_identity_20261203.json')['single_box_reference']
    for budget in [*budgets, 'FULL']:
        report, root, file = load(budget)
        seal, official = verified(report, root, 200 if budget == 'FULL' else 400, budget in ('F25', 'FULL'))
        pins[budget] = dict(public=str(file), sha=sha(file), seal=seal, official=official)
        row = {d: detail(report, budget, d) for d in PAIR}
        budget_results[budget] = row
    for budget in budgets:
        for d, v in budget_results[budget].items():
            full = budget_results['FULL'][d]
            actual = v['metrics']['HOTA']
            primary.append([budget, d, actual, v['strongest'], v['control']['HOTA'], interval(v['direct']),
                            actual - full['control']['HOTA'], actual - history[d]['single']])
            for key, x in v['fixed'].items():
                fixed.append([budget, d, key, interval(x['method_at_control']), interval(x['control_at_method'])])
            c = v['cost']
            costs.append([budget, d, c['vision'], c['side'], c['base_visual_tokens'],
                          c['adapt_wall'], c['control_wall'], actual])
    with_f25 = budget_results.get('F25', {})
    if with_f25:
        assert all(with_f25[d]['metrics'] == budget_results['FULL'][d]['metrics'] for d in PAIR)
    checks = [x for b in budgets for v in budget_results[b].values() for x in v['fixed'].values()]
    both = sum(all(z['ci95'][0] > 0 for z in x.values()) for x in checks)
    print(f'{len(budgets)} levels, {len(primary)} direction/level cells, {len(checks)} matched comparisons, '
          f'{both} with both lower bounds above zero', flush=True)
    if preview:
        return
    assert budgets == BUDGETS
    write(PUBLIC / f'{NAME}.json', dict(budgets=budget_results, sources=pins,
                                       n_bidirectional_bootstrap_positive=both, n_comparisons=len(checks),
                                       means={b: mean(v['metrics']['HOTA'] for v in budget_results[b].values())
                                              for b in budgets}, new_predictions=0, new_GPU_calls=0))
    (PUBLIC / f'{NAME}.md').write_text('\n\n'.join((
        '# Dance 两方向五档预算的同提示公平对照',
        '每档两方向各 25 个完整 DEV 视频、425 个表达。等预算强均匀控制使用 9,352 维原特征、'
        '4,800 步，以及与方法逐视频匹配的视觉编码和旁证调用。点估计与配对区间读取封存后的官方 TrackEval。',
        table(['预算', '方向', '方法 HOTA', '最强等预算控制', '控制 HOTA',
               '等预算差及 95% CI', '减满额双视野强控制', '减历史满额单框'], primary),
        f'双方互换人数后，两个差值的区间下界同时大于零的比较为 {both}/{len(checks)}。'
        '右列由方法原生结果减去控制在相同方法人数下的结果。',
        table(['预算', '方向', '控制', '方法排序 @ 控制人数', '方法人数下的排序差'], fixed),
        table(['预算', '方向', '视觉编码', '旁证调用', '主流视觉 token', '方法累计秒',
               '控制累计秒', 'HOTA'], costs),
        '计时累计自已封存特征起算。另有同卡原图冷启动实测。跨满额列为点估计。'
        '两方向曲线不能替代六方向统一新版本的实验。',
        ' · '.join(f'[{budget}]({Path(z["public"]).stem}.md)' for budget, z in pins.items()) +
        ' · [原图冷启动](face_dance_latest_cold_20261203.md)',
    )) + '\n', encoding='utf-8')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--preview', action='store_true')
    args = ap.parse_args()
    run(['F10', 'F15', 'F25'] if args.preview else BUDGETS, args.preview)
