"""Measure which KITTI omissions exact cross-query implications can reach."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import csv
import re
from time import perf_counter

import numpy as np

from flex_uda.active.query_entailment import describe
from scripts import a800_face_kitti_nomination_only as fixed
from scripts.a800_face_causal_fair_kitti_slices import slice_labels
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table
from scripts.analyze_pf_video_uncertainty import HOTA, unpack

NAME = 'face_kitti_entailment_scope_20261202'
OUT = fixed.OUT.with_name(NAME)
REPORT = fixed.primary.PUBLIC / NAME
gaze, read, write, sha = fixed.gaze, fixed.read, fixed.write, fixed.sha
ARMS = ('EQUALITY', 'LOGIC', 'SHAM', 'CALIBRATED')
HORIZON = 10


def predicate(text):
    tags = describe(text)
    if not tags or not tags & {'person', 'vehicle'}:
        return None
    if re.search(r'\b(?:all|behind|ahead|across|than|each|every|not|or)\b|'
                 r'\b(?:left|right) (?:of|and|or)\b', text.lower()):
        return None
    if len(tags & {'person', 'vehicle'}) != 1:
        return None
    if (len(tags & {'position:left', 'position:right'}) > 1
        or len(tags & {'male', 'female'}) > 1
        or len([p for p in tags if p.startswith('body:')]) > 1):
        return None
    return tags


def graph(tags):
    groups = defaultdict(list)
    for q, tag in enumerate(tags):
        if tag:
            groups[tag].append(q)
    eq, pos, neg = ({q: [] for qs in groups.values() for q in qs} for _ in range(3))
    for tag, sources in groups.items():
        broader = [q for other, ids in groups.items() if other < tag for q in ids]
        narrower = [q for other, ids in groups.items() if tag < other for q in ids]
        for q in sources:
            eq[q] = [r for r in sources if q != r]
            pos[q] = broader
            neg[q] = narrower
    return eq, pos, neg


def shuffle(tags, edges, video):
    rnd = np.random.RandomState(int(sha256(f'{video}/0'.encode()).hexdigest()[:8], 16))
    perm = {}
    for kind in ('vehicle', 'person'):
        ids = rnd.permutation([q for q, tag in enumerate(tags) if tag and kind in tag])
        perm.update(zip(ids, np.roll(ids, -1), strict=True))
    return tuple({perm[q]: [perm[r] for r in targets] for q, targets in relation.items()}
                 for relation in edges)


def add(votes, q, tr, p):
    old = votes.get((q, tr))
    # Conflict remains explicit even with further votes.
    if old is None or (old != .5 and (old > .5) == (p > .5) and abs(p-.5) > abs(old-.5)):
        votes[q, tr] = p
    elif old != .5 and (old > .5) != (p > .5):
        votes[q, tr] = .5


def opinions(active, edges, eq_only=False):
    eq, pos, neg = edges
    votes = {}
    for (source, tr), (_, p) in active.items():
        destinations = eq.get(source, ())
        if not eq_only:
            directional = pos if p > .5 else neg
            destinations = (*destinations, *directional.get(source, ()))
        if p != .5:
            for q in destinations:
                add(votes, q, tr, p)
    return votes


def run_roster(obs, parent, tags, events, video):
    relation = graph(tags)
    control = shuffle(tags, relation, video)
    actual = {key: parent.copy() for key in ARMS}
    touches = {key: np.zeros_like(parent) for key in ARMS}
    audit = {key: Counter() for key in ('LOGIC', 'SHAM')}
    active = {}
    protected = set()
    previous = set()
    last_frame = None
    coverage = Counter()
    for frame, ix in gaze.by_frame(obs).items():
        index = dict(zip(obs[ix, 1], ix, strict=True))
        retained = index.keys() & previous if last_frame == frame - 1 else set()
        active = {k: v for k, v in active.items() if k[1] in retained and frame-v[0] <= HORIZON}
        last_frame, previous = frame, set(index)
        using = {}
        for sign in ('yes', 'no'):
            n = audit['LOGIC']['n_'+sign]
            using[sign] = n >= 5 and (audit['LOGIC']['agree_'+sign]+1)/(n+2) > .6
        seen = events.get(frame, ())
        # A whole batch is held out. Direct labels also take priority over any
        # transfer at that frame, as in the deployed F25 decoder.
        for arm, ext in (('LOGIC', relation), ('SHAM', control)):
            past = opinions(active, ext)
            for q, tr, p in seen:
                old = past.get((q, tr))
                if (q, tr) in protected or old is None or old == .5 or p == .5:
                    continue
                sign = 'yes' if old > .5 else 'no'
                audit[arm].update({'n_'+sign: 1, 'agree_'+sign: (old > .5) == (p > .5),
                                   'sqerr_'+sign: (old-p)**2})
        for q, tr, p in seen:
            protected.add((q, tr))
            if tags[q] is not None:
                active[q, tr] = frame, p
        eq = opinions(active, relation, eq_only=True)
        logic = opinions(active, relation)
        proposals = dict(EQUALITY=eq, LOGIC=logic, SHAM=opinions(active, control),
                         CALIBRATED=logic)
        for arm, votes in proposals.items():
            for (q, tr), p in votes.items():
                if (q, tr) in protected or p == .5:
                    continue
                sign = 'yes' if p > .5 else 'no'
                if arm == 'CALIBRATED' and not using[sign]:
                    continue
                j = index[tr]
                touches[arm][q, j] = True
                actual[arm][q, j] = p > .5
                coverage[arm+'_'+sign] += 1
    return actual, touches, audit, coverage


def contract():
    tag = [predicate(x) for x in ('blue moving cars', 'cars in motion that are blue', 'blue cars',
                                  'red cars', 'people to the left', 'cars left of people')]
    assert tag[0] is not None and tag[0] == tag[1] and tag[0] > tag[2] and tag[5] is None
    obs = np.array([(1, 7), (1, 9), (2, 7), (2, 9), (3, 9), (4, 7), (4, 9)])
    base = np.zeros((len(tag), len(obs)), bool)
    out, _, audit, _ = run_roster(obs, base, tag, {1: [(0, 7, .9)], 2: [(1, 7, .15)]}, 'test')
    assert out['EQUALITY'][1, 0] and not out['EQUALITY'][1, 2]
    assert out['LOGIC'][2, 0] and out['LOGIC'][2, 2]
    assert not out['LOGIC'][2, 3] and not out['LOGIC'][2, 5]
    assert audit['LOGIC']['n_yes'] == 1 and audit['LOGIC']['agree_yes'] == 0
    assert not out['CALIBRATED'].any()
    out, _, _, _ = run_roster(obs, base, tag, {1: [(2, 7, .1), (0, 7, .9)]}, 'test')
    assert not out['LOGIC'][1, 0]
    print('PASS logical polarity, conflicts, direct protection, same-ID continuity and pre-answer audit', flush=True)


def unit(job):
    guard = gaze.generation_guard()
    case = job['unit']['case']
    pair, video = case['pair'], case['evaluated_video']
    root = OUT / 'units' / pair / video
    marker = root / 'sealed.json'
    if marker.exists():
        saved = read(marker)
        assert saved['parent_sha'] == job['reference_sha256'] and not saved['GT_open_attempts']
        assert sha(root/'scope.npz') == saved['scope_sha']
        for task in saved['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        assert not guard
        return str(root), sha(marker)
    start = perf_counter()
    parent = Path(job['reference']) / 'sealed.json'
    assert sha(parent) == job['reference_sha256']
    record = read(parent)
    book = Path(record['book'])
    assert sha(book) == record['answers_sha'] and not record['GT_open_attempts']
    queries = Path(case['temporal_queries'])
    assert sha(queries) == case['temporal_queries_sha256']
    md = gaze.subset_metadata('KITTI-V2', video)
    ids = {r['expression_id']: i for i, r in enumerate(md['episodes'])}
    text = read(queries)['queries']
    assert list(ids) == [q['query_id'] for q in text]
    tags = [predicate(r['query_text']) for r in text]
    obs = np.asarray(md['videos'][video]['observations'])
    base = gaze.mask_from_seal(Path(record['task']['folder']), md)
    events = fixed.primary.events(read(book), ids)
    outputs, touches, audit, coverage = run_roster(obs, base, tags, events, video)
    cut = obs[:, 0] <= (int(obs[:, 0].min()) + int(obs[:, 0].max())) // 2
    early, _, _, _ = run_roster(obs[cut], base[:, cut], tags, events, video)
    direct = defaultdict(set)
    for f, ix in gaze.by_frame(obs).items():
        for q, tr, p in events.get(f, ()):
            direct[tr].add(q)
        for j in ix:
            for q in direct[obs[j, 1]]:
                assert all(not touched[q, j] for touched in touches.values())
    tasks = []
    for arm, new in outputs.items():
        np.testing.assert_array_equal(early[arm], new[:, cut])
        path = root / arm
        gaze.seal_mask(path, md, new.ravel(), target='KITTI-V2', model=gaze.PAIRS[pair][0],
                       method=arm, GT_open_attempts=len(guard))
        gaze.verify_predictions(path)
        tasks.append(dict(pair=pair, video=video, method=arm, folder=str(path)))
    scope = root / 'scope.npz'
    np.savez_compressed(scope, **{a: np.packbits(x.ravel()) for a, x in touches.items()})
    assert not guard
    shared = Counter(t for t in tags if t)
    write(marker, dict(parent_sha=job['reference_sha256'], scope_sha=sha(scope), audit=audit,
                       tasks=tasks, calls=len(read(book)), reference=dict(record['task'], method='P'),
                       parsed=sum(shared.values()), grouped=sum(n for n in shared.values() if n>1),
                       coverage=coverage, GT_open_attempts=0, seconds=perf_counter()-start))
    print(pair, video, dict(coverage), flush=True)
    return str(root), sha(marker)


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    work = fixed.registration()
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit, work))
    tasks = [t for p in units for t in read(Path(p)/'sealed.json')['tasks']]
    assert not guard and len(units)==8 and len(tasks)==32
    write(OUT/'before_GT.json', dict(units=units, tasks=tasks, GT_open_attempts=0,
                                    seconds=perf_counter()-start))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    start = perf_counter()
    source = OUT/'before_GT.json'
    manifest = read(source)
    assert not manifest['GT_open_attempts']
    official = gaze.official_part(source, OUT/'official.json')['official']
    h = HOTA({'PRINT_CONFIG': False})
    summarize = defaultdict(lambda: defaultdict(list))
    scope_totals = defaultdict(lambda: defaultdict(Counter))
    audits = defaultdict(lambda: defaultdict(Counter))
    parse = defaultdict(Counter)
    worker_seconds = 0.
    for filename, pin in manifest['units'].items():
        p = Path(filename)/'sealed.json'
        assert sha(p)==pin
        s = read(p)
        d, v = p.parts[-3:-1]
        assert not s['GT_open_attempts']
        worker_seconds += s['seconds']
        parse[d].update(parsed=s['parsed'], grouped=s['grouped'], calls=s['calls'])
        for key, a in s['audit'].items():
            audits[d][key].update(a)
        md = gaze.subset_metadata('KITTI-V2', v)
        parent = gaze.mask_from_seal(Path(s['reference']['folder']), md)
        y = truth(md, 'KITTI-V2', v)
        scope = p.with_name('scope.npz')
        assert sha(scope) == s['scope_sha']
        summarize[d]['P'].append(s['reference'])
        with np.load(scope) as z:
            for item in s['tasks']:
                m = item['method']
                summarize[d][m].append(item)
                obs = np.unpackbits(z[m], count=parent.size).reshape(parent.shape).astype(bool)
                summary = scope_totals[d][m]
                mask = gaze.mask_from_seal(Path(item['folder']), md)
                add_mask, removed = mask & ~parent, parent & ~mask
                summary.update(added_gt=int((add_mask & y).sum()), added_unmatched=int((add_mask & ~y).sum()),
                               removed_gt=int((removed & y).sum()), removed_unmatched=int((removed & ~y).sum()),
                               reachable_missed=int((obs & ~parent & y).sum()),
                               reachable_fp=int((obs & parent & ~y).sum()),
                               all_missed=int((~parent & y).sum()), all_fp=int((parent & ~y).sum()))
    statistics = {}
    gate = {}
    plan = read(fixed.primary.OUT/'plan.json')['units']
    for d, arms in summarize.items():
        labels = slice_labels(plan, d)
        statistics[d] = {}
        for m, units in arms.items():
            stats, _, err = result(units)
            assert len(units)==4 and err<1e-9
            sub = defaultdict(dict)
            for t in units:
                folder = Path(t['folder'])
                rows = folder/'results'/'pedestrian_detailed.csv'
                assert sha(rows) == read(folder/'official_completion.json')['detailed_sha256']
                with rows.open() as f:
                    for r in csv.DictReader(f):
                        for label in labels.get(r['seq'], ()):
                            if label!='ALL':
                                sub[label][r['seq']] = unpack(r, h)
            stats.update({label:float(h.combine_sequences(sub[label])['HOTA'].mean()*100)
                          for label in ('moving', 'still', 'side')})
            statistics[d][m] = stats
        by = statistics[d]
        gate[d] = [m for m in ('EQUALITY', 'LOGIC', 'CALIBRATED')
                   if by[m]['HOTA'] > max(by['P']['HOTA'], by['SHAM']['HOTA'])
                   and all(by[m][a] >= by['P'][a] for a in ('moving', 'still', 'side'))]
    report = dict(seal=sha(source), official=official, statistics=statistics, scope=scope_totals,
                  audits=audits, gate=gate, queries=parse, joint_pass=sorted(set.intersection(*map(set,gate.values()))),
                  GT_open_attempts=0, new_teacher_calls=0, new_GPU_calls=0,
                  seal_pass_seconds=manifest['seconds'], generation_worker_seconds=worker_seconds,
                  evaluation_seconds=perf_counter()-start)
    write(REPORT.with_suffix('.json'), report)
    cols = ('added_gt','added_unmatched','removed_gt','removed_unmatched','reachable_missed','reachable_fp')
    doc = '# KITTI 已观测身份的跨表达证据\n\n'
    doc += table(['方向','方法','HOTA','运动','静止','方位','新增匹配','新增未匹配',
                  '删除匹配','删除未匹配','可触及漏选','可触及误选'],
                 [[d,m,*(f'{by[m][k]:.6f}' for k in ('HOTA','moving','still','side')),
                   *[scope_totals[d].get(m, {}).get(k,'—') for k in cols]]
                  for d, by in sorted(statistics.items()) for m in ('P',*ARMS)])
    doc += '\n\n' + table(['方向','可解析表达','同义组表达','沿用调用','LOGIC Yes 留出正确/总数',
                            'LOGIC No 留出正确/总数','SHAM Yes 留出正确/总数','SHAM No 留出正确/总数'],
                           [[d,a['parsed'],a['grouped'],a['calls'],
                             *[f"{audits[d][m]['agree_'+sign]}/{audits[d][m]['n_'+sign]}"
                               for m in ('LOGIC','SHAM') for sign in ('yes','no')]]
                            for d,a in sorted(parse.items())])
    doc += f"\n\n共同晋级项为 {', '.join(report['joint_pass']) or '空'}。"
    for d in sorted(statistics):
        local = scope_totals[d]['LOGIC']
        rate = local['reachable_missed']/local['all_missed']
        doc += (f"{d} 的蕴含证据可触及 {local['reachable_missed']:,}/{local['all_missed']:,}"
                f" 个可匹配但未选行（{rate:.2%}）。")
    doc += ('留出核对使用实际教师答复。可触及行按完整候选的一对一匹配标签事后统计。'
            '初次进入官评时清单记录的是收据文件，既有接口需要封存目录。更正索引后复用全部原预测。')
    doc += ('预测封存后单独官评，两个方向各四段，报告点估计。生成进程打开 GT 次数为零。'
            f"首次生成进程合计 {worker_seconds:.1f}s，最终评测与归因 {report['evaluation_seconds']:.1f}s。"
            '新增教师及 GPU 为零。\n\n')
    doc += f'[预登记]({NAME}_PROTOCOL.md) · [完整诊断]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print({d:{m:round(x['HOTA'],6) for m,x in arms.items()} for d,arms in statistics.items()}, gate, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('contract', 'generate', 'evaluate'))
    globals()[parser.parse_args().phase]()
