"""Causal held-identity verification of bounded graph residual transfer."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.special import expit

from flex_uda.a100.runtime import ROOT, relocate
from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from flex_uda.active.team_evidence import ProperMixture
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import frame_index, read_features
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_cross_identity_graph_20261202'
OUT = CLOCK.parent / NAME
GRAPH = ('FIXED', 'GLOBAL', 'ADAPT', 'SHAM')
MODES = ('BASE', *GRAPH, 'ADAPT_AT_BASE', 'BASE_AT_ADAPT')
NAMES = ('SOURCE', 'FIXED', 'GLOBAL', 'ADAPT', 'SHAM')
TINY = 1e-12


def track_geometry(obs, boxes, width, height, fps):
    center = (boxes[:, :2] + .5 * boxes[:, 2:]) / [width, height]
    size = np.log(np.maximum(boxes[:, 2:] / [width, height], 1e-4))
    geom = np.column_stack((center, size, np.zeros_like(center)))
    previous = {}
    for i, (frame, track) in enumerate(obs):
        if track in previous:
            j = previous[track]
            gap = frame - obs[j, 0]
            if 0 < gap <= fps:
                geom[i, -2:] = (center[i]-center[j]) * fps / gap
        previous[track] = i
    return geom / [.20, .20, .50, .50, .15, .15]


def affinity(geom, color, cols, old):
    """Return current-to-prior geometric and available appearance affinities."""
    dist = cdist(geom[cols], geom[old], 'sqeuclidean')
    visible_a = np.isfinite(color[cols, :, 0])
    visible_b = np.isfinite(color[old, :, 0])
    dist_color = np.zeros_like(dist)
    both = np.zeros_like(dist)
    for k in range(color.shape[1]):
        valid = visible_a[:, k, None] & visible_b[None, :, k]
        x = cdist(np.nan_to_num(color[cols, k]), np.nan_to_num(color[old, k]), 'sqeuclidean')
        dist_color += np.where(valid, x, 0.)
        both += valid
    # Mean squared Hellinger distance, zero appearance penalty if none was visible.
    local = np.exp(-.5 * dist - 2 * dist_color / np.maximum(both, 1))
    return np.where(local >= .05, local, 0.)


def group_support(query, weights, groups):
    """Count distinct supporting physical IDs, including exact repetitions."""
    q = (query > 0).astype(float)
    z = (weights > 0).astype(float)
    n = q @ z.T
    for group in groups:
        if len(group) > 1:
            common = q[:, group] @ z[:, group].T
            n -= np.maximum(common - 1, 0)
    return n >= 2


def harmonic(q_kernel, weights, groups, targets):
    mass = q_kernel @ weights.T
    score = (q_kernel * targets) @ weights.T
    valid = group_support(q_kernel, weights, groups)
    return np.where(valid, score / (1 + mass), 0.), np.where(valid, mass, 0.)


def star(qmix, geom, color, obs, types, cols, old, residual, fps):
    if not len(old):
        zero = np.zeros((len(qmix), len(cols)))
        return (zero,) * 3 + (np.zeros((len(cols), 0), dtype=bool),)
    current_id, old_id = obs[cols, 1], obs[old, 1]
    legal = (current_id[:, None] != old_id[None, :]) & (types[cols, None] == types[None, old])
    _, ix, counts = np.unique(old_id, return_inverse=True, return_counts=True)
    groups = [np.flatnonzero(ix == i) for i in np.flatnonzero(counts > 1)]
    age = obs[cols[0], 0] - obs[old, 0]
    decay = np.exp(-age / (6*fps)) / counts[ix]
    local = affinity(geom, color, cols, old)
    weights = local * legal * decay
    fixed, mass = harmonic(qmix, weights, groups, residual)
    # Uniform geometry, same per-output total mass as the local arm.
    common = legal * decay
    uniform_mass = qmix @ common.T
    uniform_residual = (qmix * residual) @ common.T
    global_score = np.where(group_support(qmix, common, groups),
                            uniform_residual / np.maximum(uniform_mass, TINY) * mass / (1+mass), 0.)
    permutation = np.arange(len(cols))
    for kind in np.unique(types[cols]):
        c = np.flatnonzero(types[cols] == kind)
        by_id = c[np.argsort(current_id[c])]
        permutation[by_id] = np.roll(by_id, 1)
    # Candidate identities and direct evidence remain at the original locations.
    sham, _ = harmonic(qmix, local[permutation] * legal * decay, groups, residual)
    return fixed, global_score, sham, weights > 0


def held_weights(feedback, contributions, tracks):
    global_state = np.array([f.state() for f in feedback])
    zero = np.zeros((2, 2))
    state = global_state - np.stack([contributions.get(int(t), zero) for t in tracks])
    return np.clip(state[..., 0] / state[..., 1], 0, 1)


def replay(obs, p, base, times, q_kernel, geom, color, types, fps):
    frames = frame_index(obs)
    out = {a: np.empty_like(p, dtype='float32') for a in ('BASE', *GRAPH)}
    history = {}
    seen = set()
    feedback = [ProperMixture(), ProperMixture()]
    contributions = {}
    forecasts = []
    for frame, cols in frames.items():
        tracks = obs[cols, 1]
        index = {int(t): int(j) for j, t in enumerate(tracks)}
        current = times.get(frame, ())
        anchors = [(q, i, z) for (q, _), (when, i, z) in history.items() if frame-when <= 12*fps][-96:]
        if anchors:
            q, old, residual = np.array(anchors).T
            ai = old.astype(int)
            aq = q.astype(int)
        else:
            residual = np.zeros(0)
            ai = aq = np.zeros(0, int)
        fixed, global_score, sham, connected = star(q_kernel[:, aq], geom, color, obs, types, cols, ai, residual, fps)
        weights = held_weights(feedback, contributions, tracks)
        scale = np.where(fixed > 0, weights[:, 1], weights[:, 0])
        active = scale * fixed
        raw = {'FIXED': .5*fixed, 'GLOBAL': .5*global_score, 'ADAPT': active, 'SHAM': .5*sham}
        source = p[:, cols]
        baseline = .5 + np.where(base[:, cols], 1, -1) * (.05 + .2 * np.abs(2*source-1))
        out['BASE'][:, cols] = baseline
        fresh = set()
        protected = np.zeros_like(baseline, dtype=bool)
        for (q, tr), (when, _, _) in history.items():
            if tr in index and frame-when < 2.4*fps:
                protected[q, index[tr]] = True
        updates = []
        for q, track, answer in current:
            j = index[track]
            i = int(cols[j])
            protected[q, j] = True
            s = float(source[q, j])
            guess = [s, *[float(np.clip(s+raw[k][q, j], 0, 1)) for k in NAMES[1:]]]
            unique = track not in seen and track not in fresh
            available = connected[j] & (q_kernel[q, aq] > 0)
            exact = bool(np.any(available & (aq == q)))
            cross = bool(np.any(available & (aq != q)))
            informative = bool(abs(fixed[q, j]) > TINY)
            forecasts.append([frame, q, track, i, answer, unique, exact, cross, informative, *guess])
            fresh.add(track)
            if unique and informative:
                updates.append((track, int(fixed[q, j] > 0), s, float(np.clip(s+fixed[q,j], 0, 1)), answer))
        for a, offset in raw.items():
            out[a][:, cols] = np.clip(baseline + np.where(protected, 0, offset), 0, 1)
        for track, side, initial, candidate, answer in updates:
            before = np.array(feedback[side].state())
            feedback[side].observe(initial, candidate, answer)
            own = np.zeros((2, 2))
            own[side] = feedback[side].state() - before
            contributions[track] = own
        for q, track, answer in current:
            i = int(cols[index[track]])
            history.pop((q, track), None)
            history[q, track] = frame, i, float(answer-p[q, i])
        seen.update(fresh)
        history = {k: a for k, a in history.items() if frame-a[0] < 12*fps}
    return out, forecasts, [g.state() for g in feedback]


def masks_from_prob(prob, base, obs):
    masks = {a: np.where(prob[a] == .5, base, prob[a] > .5) for a in GRAPH}
    scores = {a: np.where(prob[a] == .5, np.where(base, .50001, .49999), prob[a])
              for a in ('ADAPT', 'BASE')}
    np.testing.assert_array_equal(project_framewise(scores['ADAPT'], masks['ADAPT'], obs), masks['ADAPT'])
    np.testing.assert_array_equal(project_framewise(scores['BASE'], base, obs), base)
    masks['ADAPT_AT_BASE'] = project_framewise(scores['ADAPT'], base, obs)
    masks['BASE_AT_ADAPT'] = project_framewise(scores['BASE'], masks['ADAPT'], obs)
    return masks


def contract():
    q = np.array([[1., .5, 1.]])
    weights = np.array([[.3, .4, .2], [.3, .4, 0.]])
    r = np.array([1.,1.,-.8])
    score, mass = harmonic(q, weights, [np.array([0, 1])], r)
    np.testing.assert_allclose(mass, [[.7, 0.]])
    np.testing.assert_allclose(score, [[.34/1.7, 0.]])
    assert np.max(np.abs(score)) < 1
    original = [ProperMixture(), ProperMixture()]
    original[1].observe(.4,.7,.9)
    own = np.array([[0.,0.],[.15,.09]])
    held = held_weights(original, {7:own}, [7, 8])
    np.testing.assert_allclose(held[0], [.5,.5])
    assert held[1,1] > .5
    qk, _, _, _ = build_v4_signed_query_kernel(['man in a blue shirt', 'person in black pants'], np.zeros(0))
    assert qk.shape == (2,2)
    obs = np.array([(f, t) for f in range(4) for t in (1, 2, 3)])
    p = np.full((1, len(obs)), .4)
    base = p > .5
    answers = {0: [(0,1,1.),(0,2,1.)], 1: [(0,3,.9)]}
    g = np.zeros((len(obs), 6))
    c = np.ones((len(obs), 3, 9)) / 3
    types = np.zeros(len(obs))
    readout, notes, _ = replay(obs,p,base,answers,np.eye(1),g,c,types,10)
    assert notes[0][-5:] == [.4]*5 and notes[2][-4] > .4
    assert readout['FIXED'][0, 5] == np.float32(.41)  # directly asked at frame 1
    assert readout['FIXED'][0, 8] == np.float32(.41)  # protected historical evidence
    before, records, _ = replay(obs[:6],p[:,:6],base[:,:6],answers,np.eye(1),g[:6],c[:6],types[:6],10)
    assert json.loads(json.dumps(notes)) == records
    for arm in readout:
        np.testing.assert_array_equal(before[arm], readout[arm][:,:6])
    print('bounded star solve, unique support, batch isolation, protected answers and prefix contracts pass', flush=True)


def generate_unit(job):
    case, source, checksum = job
    guard = generation_guard()
    begin = perf_counter()
    path = Path(source)
    assert file_sha(path) == checksum
    old = read(path)
    d, v = old['direction'], old['video']
    model, target, md, ids, obs, base, _, _ = load_unit(d, v, old['parent'])
    assert old['GT_open_attempts'] == 0
    assert file_sha(Path(old['parent']['folder'])/'predictions_seal.json') == old['parent_sha']
    journal = Path(old['journal'])
    assert file_sha(journal) == old['journal_sha']
    events = defaultdict(list)
    for a in read(journal):
        assert max(a['causal_frames']) <= a['frame_id']
        events[a['frame_id']].append((ids[a['query_id']], a['track_id'], float(a['probability'])))
    texts = Path(case['temporal_queries'])
    assert file_sha(texts) == case['temporal_queries_sha256']
    text = read(texts)['queries']
    assert [r['query_id'] for r in text] == list(ids)
    kq, conflict, _, _ = build_v4_signed_query_kernel([r['query_text'] for r in text], np.zeros(0))
    kq[(kq < .25) | conflict] = 0
    mid = int((obs[:, 0].min()+obs[:, 0].max())//2)
    short = obs[:, 0] <= mid
    data, _, photo = read_features(target,v,obs,mid)
    col = np.sqrt(data[-1])
    bank = md['videos'][v]
    if target == 'KITTI-V2':
        kinds, _ = typed_candidates(bank)
    else:
        kinds = np.zeros(len(obs), int)
    if bank.get('width') and bank.get('height'):
        width, height = bank['width'], bank['height']
    else:
        folder = Path(bank['image_root'])
        first = int(obs[:,0].min())
        fmt = '.jpg' if target=='SportsMOT' else '.png'
        with Image.open(folder/f'{first:06d}{fmt}') as image:
            width, height = image.size
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']], float)
    p = expit(native_scores(d,v,md).astype(float))
    geom = track_geometry(obs, boxes, width, height, FPS[target])
    np.testing.assert_array_equal(geom[short], track_geometry(obs[short], boxes[short], width, height, FPS[target]))
    prem, timeline, state = replay(obs,p,base,events,kq,geom,col,kinds,FPS[target])
    trunc, trace, _ = replay(obs[short],p[:,short],base[:,short],
        {f: a for f,a in events.items() if f<=mid}, kq, geom[short],col[short],kinds[short],FPS[target])
    assert len(timeline)==old['calls']
    assert [x for x in timeline if x[0]<=mid] == trace
    for arm in prem:
        np.testing.assert_array_equal(trunc[arm],prem[arm][:,short])
    masks = masks_from_prob(prem,base,obs)
    for a, m in masks_from_prob(trunc,base[:,short],obs[short]).items():
        np.testing.assert_array_equal(m,masks[a][:,short])
    dest = OUT/'units'/d/v
    tasks = [dict(old['parent'], method='BASE')]
    for a, mask in masks.items():
        if np.array_equal(mask,base):
            tasks.append(dict(old['parent'], method=a))
            continue
        folder = dest/a
        seal_mask(folder,md,mask.ravel(),target=target,model=model,method=a,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=a,folder=str(folder)))
    archive = dest/'teacher_forecast.json'
    atomic_json(archive,timeline)
    assert not guard
    receipt = dest/'sealed.json'
    atomic_json(receipt,dict(gt=0,prefix=True,source=checksum,parent=old['parent_sha'],photo=photo,
                 forecast=file_sha(archive),tasks=tasks,wall=perf_counter()-begin,calls=old['calls'],queries=len(ids),state=state))
    return str(dest),file_sha(receipt),tasks,old['calls'],len(ids)


def generate():
    guard = generation_guard()
    start = perf_counter()
    master = CLOCK/'before_GT.json'
    pinned = read(master)
    assert not pinned['GT_open_attempts']
    upstream = read(ROOT/'results/multidomain_generality/margin_paths.json')['files']
    margins = {}
    for d, (model, target) in PAIRS.items():
        r = next(r for r in upstream if (r['target'],r['model'],r['coverage']) == (target,model,'complete'))
        f = relocate(r['path'])
        assert file_sha(f) == r['sha256']
        margins[d] = dict(path=str(f), sha=r['sha256'])
    cases = {(c['pair'],c['evaluated_video']): c for c in cohort('full')}
    jobs = []
    for f,digest in pinned['units'].items():
        old=read(Path(f))
        jobs.append((cases[old['direction'],old['video']],f,digest))
    with ProcessPoolExecutor(14) as pool:
        units = list(pool.map(generate_unit,jobs))
    assert len(units)==148 and sum(r[3] for r in units)==14038 and sum(r[4] for r in units)==3506 and not guard
    atomic_json(OUT/'before_GT.json',dict(units={p:h for p,h,*_ in units},tasks=[t for _,_,ts,*_ in units for t in ts],
                    gt=0,clock=file_sha(master),margins=margins,wall=perf_counter()-start))
    print('sealed all 148 prefixes, 1036 official units and 14038 prequential forecasts',flush=True)


def evaluate_unit(item):
    from scripts.a800_face_proxy_risk import truth

    folder, sha = item
    p = Path(folder)
    assert file_sha(p/'sealed.json')==sha
    a=read(p/'sealed.json')
    assert not a['gt'] and a['prefix']
    d,v=p.parts[-2:]
    target=PAIRS[d][1]
    md=subset_metadata(target,v)
    gold=truth(md,target,v)
    base=mask_from_seal(Path(a['tasks'][0]['folder']),md)
    before=np.array([np.count_nonzero(gold&~base),np.count_nonzero(~gold&base)])
    c={}
    for t in a['tasks'][1:]:
        m=mask_from_seal(Path(t['folder']),md)
        add,drop=m&~base,base&~m
        c[t['method']]=[int((add&gold).sum()),int((drop&gold).sum()),int((add&~gold).sum()),int((drop&~gold).sum())]
    f=p/'teacher_forecast.json'
    assert file_sha(f)==a['forecast']
    records=np.asarray(read(f),float).reshape(-1,14)
    err=[]
    for subset in (np.ones(len(records),dtype=bool), records[:,5]>0,
                   (records[:,5]>0)&(records[:,8]>0),
                   (records[:,5]>0)&(records[:,6]==0)&(records[:,7]>0)&(records[:,8]>0)):
        z=records[subset]
        pred=z[:,9:]
        y=gold[z[:,1].astype(int),z[:,3].astype(int)]
        err.append([len(z),*((pred-z[:,4,None])**2).sum(0).tolist(),*((pred-y[:,None])**2).sum(0).tolist()])
    return dict(pair=d,video=v,counts=a['calls'],before=before.tolist(),member=c,errors=err,state=a['state'])


def report():
    path=OUT/'before_GT.json'
    p=read(path)
    assert not p['gt'] and len(p['tasks'])==148*len(MODES)
    o=official_part(path,OUT/'official.json')
    t0=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(evaluate_unit,p['units'].items()))
    scores, ablation, zero, by_family, reference = {}, {}, [], {}, []
    same=read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    dense=read(PUBLIC/'face_full_budget_fixed4800_20261201.json')['results']
    for d,(_,target) in PAIRS.items():
        records=[r for r in units if r['pair']==d]
        groups=defaultdict(dict)
        scores[d]={}
        for a in MODES:
            tasks=[t for t in p['tasks'] if t['pair']==d and t['method']==a]
            assert len(tasks)==len(records)
            stats, partition, err=result(tasks)
            zero.append(err)
            scores[d][a]=stats
            for video,z in partition.items():
                name=video.rsplit('_c',1)[0] if target=='SportsMOT' else video
                groups[name][a]=groups[name].get(a,np.zeros_like(z))+z
        assert scores[d]['BASE']['rows']==scores[d]['ADAPT_AT_BASE']['rows']
        assert scores[d]['ADAPT']['rows']==scores[d]['BASE_AT_ADAPT']['rows']
        ablation[d]=dict(
              calls=sum(x['counts'] for x in records),
              before=np.sum([r['before'] for r in records],axis=0).tolist(),
              member={a:np.sum([r['member'][a] for r in records],axis=0).tolist() for a in MODES[1:]},
              intervals={a:intervals(groups,'ADAPT',a,target=='KITTI-V2') for a in ('BASE','FIXED','GLOBAL','SHAM')},
              count_at_base=intervals(groups,'ADAPT_AT_BASE','BASE',target=='KITTI-V2'))
        by_family[d]=np.sum([r['errors'] for r in records],axis=0).tolist()
        sm=same[d]['metrics'][same[d]['strongest']]['HOTA']
        df=dense[d]['metrics']
        full=max(df[k]['HOTA'] for k in ('FIXED4800_SOFT_KD_FACE_FULL','FIXED4800_POOLED_FACE_FULL','FIXED4800_SOFT_KD_SINGLE_FULL'))
        v=scores[d]['ADAPT']['HOTA']
        reference.append([d,sm,v-sm,full,v-full])
    macro={a:float(np.mean([r[a]['HOTA'] for r in scores.values()])) for a in MODES}
    gate=dict(delta={a:macro['ADAPT']-macro[a] for a in ('BASE','FIXED','GLOBAL')},
              positive=sum(r['ADAPT']['HOTA']>r['BASE']['HOTA'] for r in scores.values()),
              count_at_base=macro['ADAPT_AT_BASE']-macro['BASE'])
    passed=min(gate['delta'].values())>=.3 and gate['positive']>=4 and gate['count_at_base']>0
    wall=perf_counter()-t0
    output=dict(scores=scores,macro=macro,gate=gate,passed=passed,details=ablation,paid_forecast=by_family,rows=units,
                wall=dict(generation=p['wall'],official=o['official']['total_wall_seconds'],offline=wall),GT_open_attempts=0,source=file_sha(path),
                official=file_sha(OUT/'official.json'),reproduction=max(zero),new_Gpu=0,new_calls=0,comparisons=reference)
    atomic_json(PUBLIC/(NAME+'.json'),output)
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
    families=('全部','新物理 ID','新 ID 与有效传播','仅有跨句相邻且有效的新 ID')
    breakouts=[]
    for d in PAIRS:
        for family,e in zip(families,by_family[d],strict=True):
            n,*vals=e
            breakouts.append([d,family,int(n),*[x/n if n else None for x in vals]])
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 跨身份图传播的全量正式结果',
        '使用原 14,038 笔真实冻结教师答复，覆盖 148 单元、3,506 表达。全部预测与先验预报先封存。'
        f'逐视频独立前缀复现，生成 GT 打开次数 0。新增 GPU 与教师调用为 0。晋级 {passed}。',
        table(['方法','六向宏平均 HOTA'],list(macro.items())),
        table(['方向','方法',*metrics],
            [[d,a,*[z[k] for k in metrics]] for d,r in scores.items() for a,z in r.items()]),
        table(['方向','ADAPT 减去','HOTA 差','95% 视频聚类区间'],
            [[d,a,z['delta'],z['ci95']] for d,r in ablation.items()
                for a,z in list(r['intervals'].items())+[('BASE（同人数）',r['count_at_base'])]]),
        table(['方向','方法','恢复真','丢失真','新增误选','消除误选'],
            [[d,a,*z] for d,r in ablation.items() for a,z in r['member'].items()]),
        table(['方向','范围','问答数',*[f'{a} 教师 Brier' for a in NAMES],*[f'{a} GT Brier' for a in NAMES]],breakouts),
        table(['方向','同预算最强','ADAPT 减同预算','满预算最强','ADAPT 减满预算'],reference),
        f'生成、官评及独立归因墙钟分别为 {p["wall"]:.2f} / {o["official"]["total_wall_seconds"]:.2f} / {wall:.2f} 秒。'
        f'官方 HOTA 独立复算最大误差 {max(zero):.12g}。该 CPU 回放不提供端到端冷启动时间。',
        '[事前约定](face_cross_identity_graph_protocol_20261202.md) · [机器表](face_cross_identity_graph_20261202.json)',
    ])+'\n')
    print(macro, gate, passed, flush=True)


if __name__=='__main__':
    cmd=ArgumentParser()
    cmd.add_argument('phase',choices=('contract','generate','report'))
    globals()[cmd.parse_args().phase]()
