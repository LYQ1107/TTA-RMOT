"""Complete F25 with independent teacher draws and reuse individually proven outputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_cold as cold
from scripts import a800_face_causal_raw_frontend as raw
from scripts.a800_face_causal_pareto_kd import configure
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_f25_ledger_provenance import NAME as PROVENANCE
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_rank_graph import hota
from scripts.a800_face_paired_live import recording

NAME = 'face_causal_f25_independent_20261202'
primary = cold.primary
OUT = primary.OUT.parent / NAME
gaze, read, sha, write = primary.gaze, primary.read, primary.sha, primary.write


def inputs():
    p = primary.OUT / 'plan.json'
    q = primary.OUT / 'before_GT.json'
    a = primary.PUBLIC / (PROVENANCE + '.json')
    bank = read(a)
    assert bank['plan'] == sha(p) and bank['source'] == sha(q) and not bank['GT_open_attempts']
    proof = {(z['direction'], z['video']): z for z in bank['units']}
    units = read(p)['units']
    rows = []
    reasons = Counter()
    for i, u in enumerate(units):
        c = u['case']
        d, v = c['pair'], c['evaluated_video']
        r = proof[d, v]
        counts = r['counts']
        book = Path(u['book'])
        assert sha(book) == r['book_sha'] == u['book_sha']
        assert not read(book.parent / 'sealed.json')['cost'].get('restored', 0)
        affected = any(counts.get(k, 0) for k in ('borrowed_complete_batch', 'different_measured_prob'))
        if (d, v) == ('C2', '0005'):
            assert affected
            folder = cold.OUT / 'units' / d / 'F25'
            seal = read(cold.OUT / 'before_GT.json')
            assert seal['units'][str(folder)] == sha(folder / 'sealed.json') and not seal['GT_open_attempts']
            receipt = read(folder / 'sealed.json')
            assert not receipt['GT_open_attempts'] and not receipt['teacher']['cache_hits']
            assert receipt['answers_sha'] == sha(folder / 'answers.json')
            link = dict(kind='COLD_REUSE', ref=receipt['task'], calls=receipt['calls'],
                        book=str(folder / 'answers.json'), source=seal['units'][str(folder)])
        elif affected:
            link = dict(kind='FRESH', ref=None)
        else:
            assert counts['has_measured_answer'] == counts['total']
            link = dict(kind='IDENTICAL_REUSE', ref=u['parent'], calls=counts['total'], book=str(book),
                        source=u['parent_sha'])
        rows.append(dict(i=i, pair=d, video=v, old_calls=counts['total'], **link))
        reasons[link['kind']] += 1
    assert reasons == {'IDENTICAL_REUSE': 113, 'COLD_REUSE': 1, 'FRESH': 34}
    return units, rows


def produce(u, record, teacher):
    guard = gaze.generation_guard()
    c = u['case']
    d, v, t = record['pair'], record['video'], c['target']
    folder = OUT / 'units' / d / v
    s = folder / 'sealed.json'
    if s.exists():
        old = read(s)
        assert old['kind'] == record['kind'] and not old['GT_open_attempts']
        assert sha(Path(old['book'])) == old['answers_sha']
        gaze.verify_predictions(Path(old['task']['folder']))
        return
    start = perf_counter()
    folder.mkdir(exist_ok=True, parents=True)
    calls = record.get('calls')
    task = record.get('ref')
    book = Path(record['book']) if 'book' in record else None
    of = Path(u['book'])
    assert sha(of) == u['book_sha']
    md = gaze.subset_metadata(t, v)
    cost = {}
    if record['kind'] == 'FRESH':
        teacher.start()
        mask, actions, state, _ = primary.replay_case(u, 'F25', folder, teacher=teacher)
        assert len(actions) == state['actual_calls'] == teacher.usage['calls']
        assert all(not x['cache_hit'] and max(x['causal_frames']) <= x['frame_id'] for x in actions)
        obs = np.array(md['videos'][v]['observations'])
        middle = (int(obs[:, 0].min()) + int(obs[:, 0].max())) // 2
        prefix, _, _, _ = primary.replay_case(u, 'F25', folder, journal=actions, cutoff=middle)
        np.testing.assert_array_equal(prefix, mask[:, obs[:, 0] <= middle])
        dest = folder / 'predictions'
        gaze.seal_mask(dest, md, mask.ravel(), target=t, model=gaze.PAIRS[d][0],
                       method='F25_INDEPENDENT', GT_open_attempts=len(guard))
        task = dict(pair=d, video=v, folder=str(dest))
        calls = len(actions)
        book = folder / 'answers.json'
        write(book, actions)
        write(folder / 'batches.json', teacher.batches)
        cost = dict(teacher.usage)
    assert book is not None and task is not None and not guard
    gaze.verify_predictions(Path(task['folder']))
    old_data, now = read(of), read(book)
    ids = ('query_id','frame_id','track_id','view')
    slot = lambda seq: [tuple(x[k] for k in ids) for x in seq]
    old_addr, new_addr = slot(old_data), slot(now)
    assert calls == len(now)
    old_mask = gaze.mask_from_seal(Path(u['parent']['folder']), md)
    new_mask = gaze.mask_from_seal(Path(task['folder']), md)
    write(s, dict(kind=record['kind'], task=dict(task, method='F25_INDEPENDENT'), old=u['parent'],
          calls=calls, old_calls=record['old_calls'], queries=len(md['episodes']), book=str(book),
          answers_sha=sha(book), same_addresses=old_addr==new_addr,
          lost_addresses=sum((Counter(old_addr)-Counter(new_addr)).values()),
          gained_addresses=sum((Counter(new_addr)-Counter(old_addr)).values()),
          added=int((new_mask & ~old_mask).sum()), removed=int((old_mask & ~new_mask).sum()),
          GT_open_attempts=0, cost=cost, seconds=perf_counter()-start))
    print('SEALED', record['kind'], d, v, calls, flush=True)


def worker(shard):
    configure()
    plan = read(OUT / 'admission.json')
    units, rows = inputs()
    teacher = gaze.MeteredTeacher(OUT / f'worker{shard}.sqlite')
    started = perf_counter()
    for i in plan['shards'][shard]:
        produce(units[i], rows[i], teacher)
    r = teacher.client.close() if teacher.client else None
    if r:
        from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
        assert r['teacher_weight_sha256'] == EXPECTED_WEIGHT_SHA and r['backend_unmodified']
        assert r['cache_hits'] == 0
    write(OUT / f'worker{shard}_done.json', dict(seconds=perf_counter()-started,
                 gpu=os.environ['CUDA_VISIBLE_DEVICES'], teacher=r))


def launch():
    guard = gaze.generation_guard()
    _, rows = inputs()
    p = OUT / 'admission.json'
    snapshot = cold.snapshot()
    excluded = set(read(raw.OUT / 'admission.json')['cards'].values())
    cards = [k for k, x in snapshot.items() if k not in excluded and cold.admitted(x)]
    assert cards
    if not p.exists():
        ixs = [[] for _ in cards]
        cost = np.zeros(len(ixs), int)
        for r in sorted(rows, key=lambda e: -e['old_calls'] if e['kind']=='FRESH' else 0):
            j = int(cost.argmin())
            ixs[j].append(r['i'])
            cost[j] += r['old_calls'] if r['kind']=='FRESH' else 20
        write(p, dict(shards=ixs, snapshot=snapshot, cards=cards, excluded=sorted(excluded)))
    plan = read(p)
    jobs = [(j, k) for j, k in enumerate(plan['cards']) if not (OUT / f'worker{j}_done.json').exists()]
    assert all(k in cards for j,k in jobs)

    def do(job):
        j, k = job
        with (OUT / f'worker{j}.log').open('a') as fd:
            subprocess.run([sys.executable, '-u', '-m', 'scripts.a800_face_causal_f25_independent', 'worker', str(j)],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=k), check=True, stdout=fd, stderr=subprocess.STDOUT)
    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(do, jobs))
    files = {str(OUT / 'units' / z['pair'] / z['video']): z for z in rows}
    tasks = []
    summary = defaultdict(Counter)
    for path, row in files.items():
        s = read(Path(path) / 'sealed.json')
        task = s['task']
        assert not s['GT_open_attempts'] and row['kind']==s['kind']
        assert sha(Path(s['book']))==s['answers_sha']
        gaze.verify_predictions(Path(task['folder']))
        tasks.append(task)
        summary[task['pair']].update(queries=s['queries'], calls=s['calls'], current_GPU_calls=s['cost'].get('calls', 0),
                                    budget_changes=int(s['calls']!=s['old_calls']), added=s['added'],
                                    removed=s['removed'], affected=int(s['kind']!='IDENTICAL_REUSE'))
    assert not guard and len(tasks)==148 and sum(x['queries'] for x in summary.values())==3506
    write(OUT / 'before_GT.json', dict(units={p: sha(Path(p) / 'sealed.json') for p in files},
          tasks=tasks, summary=summary, GT_open_attempts=0))


def evaluate():
    f = OUT / 'before_GT.json'
    s = read(f)
    official = gaze.official_part(f, OUT / 'official.json')['official']
    records, rows = {}, []
    for d, (_, target) in gaze.PAIRS.items():
        old, fresh = [], []
        for folder in s['units']:
            x = read(Path(folder) / 'sealed.json')
            if x['task']['pair']==d:
                old.append(x['old'])
                fresh.append(x['task'])
        a, av, erra = result(old)
        b, bv, errb = result(fresh)
        assert erra==errb==0.
        clusters = defaultdict(lambda: np.zeros((2, 2, 19)))
        for v in av:
            key = recording(v) if target=='SportsMOT' else v
            clusters[key] += np.stack((av[v],bv[v]))
        n = len(clusters)
        ci = None
        if n>4:
            x = np.stack(list(clusters.values()))
            vals = hota(x[np.random.RandomState(0).randint(n,size=(2000,n))].sum(1))
            ci = np.quantile(vals[:,1]-vals[:,0],[.025,.975]).tolist()
        eff = b['HOTA']-a['HOTA']
        row = s['summary'][d]
        records[d] = dict(original=a, independent=b, delta=eff, ci=ci, count_and_cost=row)
        rows.append([d, f"{a['HOTA']:.6f}", f"{b['HOTA']:.6f}", f'{eff:+.6f}',
                     row['calls'], row['current_GPU_calls'], row['budget_changes'], row['added'], row['removed']])
    average = float(np.mean([a['independent']['HOTA'] for a in records.values()]))
    write(primary.PUBLIC / (NAME+'.json'), dict(results=records, macro=average, source=sha(f),
          GT_open_attempts=0, official=official))
    (primary.PUBLIC / (NAME+'.md')).write_text('\n\n'.join((
        '# F25 独立实答的六方向全量结果',
        f'148 个方向–视频、3,506 个表达。独立实答宏 HOTA **{average:.6f}**。'
        '沿用同一冻结教师与固定候选。113 单元逐项证实与独立实测一致，1 单元复用真实冷启动，'
        '其余 34 单元使用当期真实答复完成。',
        table(['方向','历史 HOTA','独立 HOTA','差值','实际调用','新增前向','配额变化视频数','增加行','减少行'],rows),
        '正式 HOTA 采用 19 阈值 TrackEval，与独立聚合的复算误差为 0.0。'
        '生成打开 GT 次数为 0。两臂同视频调用数不同的单元另外标明，不用于声称与该视频 KD 配额相同。',
        '[协议](face_causal_f25_independent_20261202_PROTOCOL.md) · [逐方向数据](face_causal_f25_independent_20261202.json)',
    ))+'\n')
    print('INDEPENDENT_F25', average, rows, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('launch','worker','evaluate'))
    ap.add_argument('shard', nargs='?', type=int)
    args = ap.parse_args()
    if args.action=='worker':
        worker(args.shard)
    else:
        globals()[args.action]()
