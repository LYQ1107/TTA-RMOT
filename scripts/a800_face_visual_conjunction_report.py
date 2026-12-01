"""Post-seal evaluation of online visual conjunctions against their strict causal parent."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_visual_conjunction import OUT, MODES, MENU, PAIRS, cohort, read, file_sha, atomic_json, subset_metadata
from scripts.a800_face_example_coverage import OUT as COVERAGE, DONOR, donor
from scripts.a800_face_entailment import mask_from_seal
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC, table, ci
from scripts.a800_face_predicate_ceiling import matrices
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_raw_comparisons import full_metrics


def sealed_input(folder, ledger, filename):
    assert read(ledger)['units'][str(folder)] == file_sha(folder/'seal.json')
    receipt = read(folder/'seal.json')
    assert receipt['gt'] == 0 and receipt['sha'] == file_sha(folder/filename)


def changes(before, after, truth, selected):
    add = selected & ~before & after
    remove = selected & before & ~after
    good_add = int((add & truth).sum())
    bad_add = int((add & ~truth).sum())
    good_remove = int((remove & ~truth).sum())
    bad_remove = int((remove & truth).sum())
    return Counter(rows=int(selected.sum()), errors_before=int(((before != truth) & selected).sum()),
                   recovered=good_add, lost=bad_remove, removed_fp=good_remove, new_fp=bad_add,
                   net=good_add+good_remove-bad_add-bad_remove)


def unit(case):
    p,v,t = case['pair'],case['evaluated_video'],case['target']
    md = subset_metadata(t,v)
    rc = read(OUT/p/v/'sealed.json')
    assert rc['gt'] == 0
    src = MENU/'proposals'/p/v
    sealed_input(src,MENU/'sealed.json','masks.npz')
    with np.load(src/'masks.npz') as data:
        before, native = data['a'], data['b']
    reach = COVERAGE/'reach'/p/v
    sealed_input(reach,COVERAGE/'before_GT.json','reach.npz')
    with np.load(reach/'reach.npz') as data:
        hard = (before == native) & ~data['eligible']
    gold = DONOR/'oracle'/t/v
    seal = gold/'predictions_seal.json'
    assert file_sha(seal) == donor()[str(gold)]['pred']
    addr = {line:i for i,line in enumerate(md['videos'][v]['lines'])}
    truth = np.zeros_like(before)
    for i,(e,q) in enumerate(zip(read(seal)['episodes'],md['episodes'],strict=True)):
        assert e['expression'] == q['expression_id']
        f = Path(e['prediction_path'])
        assert file_sha(f) == e['prediction_sha256']
        truth[i,[addr[line] for line in f.read_text().splitlines()]] = True
    tasks = [dict(rc['parent'],method='PARENT'),*rc['tasks']]
    bymode = {}
    for task in tasks:
        directory = Path(task['folder'])
        pred = mask_from_seal(directory,md)
        if task['method'] == 'PARENT':
            np.testing.assert_array_equal(pred,before)
        bymode[task['method']] = dict(task=task, stat=sum(matrices(directory).values()),
                                       hard=changes(before,pred,truth,hard))
    cost = Counter(seconds=rc['seconds'],queries=len(md['episodes']),videos=1)
    for event in rc['events']:
        for k in ('n','base_loss','shared_loss','recursive_loss','with_prior_identity'):
            cost[k] += event[k]
    return p,v,bymode,cost


def main():
    official_part(OUT/'full_seal.json',OUT/'official.json')
    prefix = read(OUT/'prefix_check.json')
    with ProcessPoolExecutor(10) as pool:
        units = list(pool.map(unit,cohort('full')))
    ref = read(PUBLIC/'face_spatial_factor_20261201.json')['directions']
    names = ('PARENT',*MODES)
    comparisons = [('RECURSIVE','PARENT'),('RECURSIVE','SHARED'),('SHARED','INDEPENDENT'),
                   ('SHARED','INTERCEPT'),('SHARED','SHUFFLED')]
    results = {}; main_rows = []; hard_rows = []; ci_rows = []; fit_rows = []
    for p in PAIRS:
        current = [(v,rows,cost) for key,v,rows,cost in units if key==p]
        cost = sum((c for _,_,c in current),Counter())
        metrics = {}; clusters = {}; attribution = {}
        for m in names:
            metrics[m] = full_metrics([rows[m]['task'] for _,rows,_ in current])
            groups = defaultdict(lambda: np.zeros((2,19)))
            counts = Counter()
            for v,rows,_ in current:
                groups[v.rsplit('_c',1)[0]] += rows[m]['stat']
                counts.update(rows[m]['hard'])
            clusters[m] = np.stack([groups[k] for k in sorted(groups)])
            assert abs(hota(clusters[m].sum(0))-metrics[m]['HOTA']) < 1e-7
            attribution[m] = dict(counts)
        h = {m:metrics[m]['HOTA'] for m in names}
        refp = ref[p]['reference']
        strongest = max(refp[x]['HOTA'] for x in ('25_SINGLE','25_FACE','25_POOLED'))
        main_rows.append([p,*[h[m] for m in names],h['RECURSIVE']-h['PARENT'],
                          h['RECURSIVE']-strongest,h['RECURSIVE']-refp['100_SINGLE']['HOTA']])
        counts = attribution['RECURSIVE']
        hard_rows.append([p,*[counts[k] for k in ('rows','errors_before','recovered','lost','removed_fp','new_fp','net')]])
        fit_rows.append([p,cost['n'],*[cost[k]/cost['n'] for k in ('base_loss','shared_loss','recursive_loss')]])
        intervals = {}; n = len(clusters['PARENT'])
        if p not in ('C2','C5'):
            ix = np.random.RandomState(0).randint(0,n,size=(2000,n))
            draw = {m:hota(clusters[m][ix].sum(1)) for m in names}
            for a,b in comparisons:
                intervals[a+'-'+b] = np.quantile(draw[a]-draw[b],[.025,.975]).tolist()
        ci_rows.append([p,n,*[ci(intervals.get(a+'-'+b)) for a,b in comparisons]])
        results[p] = dict(official=metrics,hard=attribution,intervals=intervals,cost=dict(cost))
    assert sum(r['cost']['queries'] for r in results.values()) == 3506
    assert sum(r['cost']['n'] for r in results.values()) == 14038
    main_rows.append(['六向均值',*np.mean([r[1:] for r in main_rows],axis=0).tolist()])
    passed = {}
    for target in sorted({v[1] for v in PAIRS.values()}):
        ds = [p for p,(_,t) in PAIRS.items() if t==target]
        passed[target] = all(results[p]['official']['RECURSIVE']['HOTA']>results[p]['official']['PARENT']['HOTA']
                             and results[p]['hard']['RECURSIVE']['net']>0 for p in ds)
    name = 'face_visual_conjunction_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=results,rows=main_rows,passed=passed,prefix=prefix,
              source=file_sha(OUT/'full_seal.json'),evaluation=file_sha(OUT/'official.json')))
    last = main_rows[-1]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 整句监督下的视觉属性共享与在线反馈',
        f'148 个方向–视频、3,506 个视频–表达，25% 配额。递归视觉读出六向等权 HOTA {last[6]:.3f}，父方法 {last[1]:.3f}，差值 {last[-3]:+.3f}。相对同预算最强对照 {last[-2]:+.3f}，相对满预算单框普通蒸馏 {last[-1]:+.3f}。实测数据均为开发使用过的官方验证集。',
        table(['方向','父方法','每句独立','仅截距','视觉共享','同帧错配','递归','递归排/父人数','父排/递归人数','递归减父','减最强同费','减满费单框'],main_rows),
        '在父方法与原生模型一致、且同句尚无两个独立身份的历史正反例时，统计全部候选。计数保留原先正确而被新规则改错的观测。净纠正为恢复真成员与删去误检之和，扣除损失真成员与新增误检。此表按固定候选一对一匹配归因。',
        table(['方向','困难候选行','父错误行','恢复 GT','损失 GT','删除 FP','新增 FP','净纠正'],hard_rows),
        '按实际付费回答计算下一次回答到达前的 Brier 损失。新增教师调用为零，原始 14,038 次仍计入使用预算。提问时钟在本轮冻结，结果仅度量读出。JSON 中 seconds 是逐视频产生七套预测及其封存的工作时间，端到端冷启动速度尚未测定。',
        table(['方向','教师回答数','父 Brier','共享 Brier','递归 Brier'],fit_rows),
        table(['方向','原视频数',*[a+'−'+b+' 95% CI' for a,b in comparisons]],ci_rows),
        '同目标两个方向的 HOTA 提升且困难行纠正为正的预注册门槛：'+ '，'.join(t+('通过' if ok else '未通过') for t,ok in passed.items())+'。每臂 19 个 IoU 阈值与官方聚合复核。每个生成进程 GT 打开为零，重新截短三个视频后核查历史读出与更新日志。全量可复用收据、各臂归因和原始精度见机器表。[机器表](face_visual_conjunction_20261201.json) · [预注册](face_visual_conjunction_protocol_20261201.md)'])+'\n')


if __name__=='__main__':
    main()
