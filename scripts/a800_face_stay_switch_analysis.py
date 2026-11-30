"""Evaluate randomized last-slot experiments only after sealing every arm."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_conditional_transfer import KD, PUBLIC, atomic_json, file_sha, read, subset_metadata
from scripts.a800_face_identity_witness import source
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stay_switch_trial import ARMS, ROOT, sample
from scripts.a800_face_stream25_counts import CONTROLS
from scripts.a800_face_stream25_report import hota, official


def labels(md, target, video):
    bank = md['videos'][video]
    obs = np.asarray(bank['observations'])
    boxes = np.array([row.split(',')[2:6] for row in bank['lines']], float)
    boxes[:, 2:] += boxes[:, :2]
    indices = defaultdict(list)
    for i, line in enumerate(bank['lines']):
        indices[int(float(line.split(',')[0]))].append(i)
    truth = np.zeros((len(md['episodes']), len(obs)), bool)
    for q, ep in enumerate(md['episodes']):
        gt = load_eval_gt(gt_root(target), video, ep['expression_id'])
        for frame, targets in gt.items():
            ix = indices.get(frame)
            if ix and targets:
                match = matched_pairs(overlaps(boxes[ix], [box for _, box in targets]), list(range(len(ix))))
                truth[q, [ix[i] for i in match]] = True
    return obs, truth


def unit(case):
    video, pair = case['evaluated_video'], case['pair']
    md = subset_metadata(case['target'], video)
    obs, truth = labels(md, case['target'], video)
    addr = {tuple(x):i for i,x in enumerate(obs)}
    frames = obs[:,0]
    reference = read(source(case)/'sealed.json')
    controls = read(KD/'units'/pair/video/'sealed.json')['tasks']
    tasks = {'PRIOR':next(t for t in reference['tasks'] if t['method']=='VERIFIED')}
    for tag, kind in CONTROLS.items():
        tasks[tag] = next(t for t in controls if t['method']==f'FIXED4800_{kind}_MATCH25')
    counts = {}
    logs = {}
    for arm in ARMS:
        folder = ROOT/arm/pair/video
        receipt = read(folder/'sealed.json')
        events = read(folder/'decisions.json')
        journal = [json.loads(line) for line in (folder/'answers.jsonl').read_text().splitlines()]
        assert receipt['sha']['decisions.json']==file_sha(folder/'decisions.json')
        assert receipt['sha']['answers.jsonl']==file_sha(folder/'answers.jsonl')
        assert len(journal)==receipt['calls']==reference['calls']
        batches = defaultdict(list)
        for a in journal:
            batches[a['frame_id']].append(a)
        for t in receipt['tasks']:
            tasks[arm if t['method']=='MAIN' else arm+'_OMIT'] = t
        full = mask_from_seal(folder/'MAIN',md)
        minus = mask_from_seal(folder/'OMIT_LAST',md)
        changed = full!=minus
        flips = changed.sum(0)
        gain = (changed&(full==truth)).sum(0)*2-flips
        times = np.array([e['frame'] for e in events],int)
        assert np.array_equal(times,sorted(batches))
        latest = np.searchsorted(times,frames,side='right')-1
        after = latest>=0
        now = after.copy()
        if len(times):
            now[after] = times[latest[after]]==frames[after]
        assert flips[~after].sum()==0
        def bins(mask, weights):
            return np.bincount(latest[mask],weights=weights[mask],minlength=len(times)).astype(int)
        now_gain,win_gain = bins(now,gain),bins(after,gain)
        now_flips,win_flips = bins(now,flips),bins(after,flips)
        details = []
        for i,e in enumerate(events):
            q, track = e['selected']
            frame = e['frame']
            a = batches[frame][-1]
            assert (track,md['episodes'][q]['expression_id'])==(a['track_id'],a['query_id'])
            assert abs(e['teacher']-a['probability'])<1e-6
            yes = e['teacher']>=.5
            match = bool(truth[q,addr[frame,track]])
            future = Counter()
            for nq,tr,bit,other,y in e['next_check']:
                label = truth[nq,addr[e['next_check_frame'],tr]]
                future.update(checks=1, flips=int(bit!=other),
                    teacher_soft_gain=(bit-other)*(2*y-1), gt_gain=(bit-other)*(2*int(label)-1),
                    teacher_gt_flip_agree=int(bit!=other and (y>=.5)==label))
            details.append(dict(frame=frame, action=e['group'],p=e['p_switch'],selected=e['selected'],
                switch_preferred=e['randomized'] and e['switch'][2]>e['stay'][2],changed=e['changed'],
                weights=e['weights'],match=int(match),false_yes=int(yes and not match),soft=e['teacher'],
                yes=int(yes),now=int(now_gain[i]),window=int(win_gain[i]),
                now_flips=int(now_flips[i]),window_flips=int(win_flips[i]),future=dict(future)))
        logs[arm] = details
        counts[arm] = dict(candidate_false_positive=int((full&~truth).sum()),candidate_false_negative=int((~full&truth).sum()),
            candidate_offdiagonal_rescuable_vs_omit=int((changed&(full!=truth)).sum()),
            candidate_offdiagonal_helped_vs_omit=int((changed&(full==truth)).sum()),
            candidate_wrong_under_both=int(((~changed)&(full!=truth)).sum()),calls=len(journal),batches=len(events),wall=receipt['wall'],forward=receipt['forward'],
            fit_emit=receipt['stats']['adapt_and_emit_sec'],cache_hits=receipt['cache_hits'],gt=receipt['GT_open_attempts'])
    return dict(pair=pair,video=video,tasks=tasks,logs=logs,counts=counts)


def contrast(events):
    eligible = [e for e in events if e['action']>=0]
    result = dict(batches=len(events),eligible=len(eligible),n_switch=sum(e['action']==0 for e in eligible),
        n_stay_yes=sum(e['action']==1 for e in eligible),n_stay_other=sum(e['action']==2 for e in eligible))
    future = Counter()
    for e in eligible:
        future.update(e['future'])
    result['future'] = dict(future)
    for key in ('soft','yes','match','false_yes','now','window','now_flips','window_flips'):
        total = np.zeros(2)
        norm = np.zeros(2)
        for e in eligible:
            j = int(e['action']!=0)
            w = 1/(e['p'] if j==0 else 1-e['p'])
            total[j] += w*e[key]
            norm[j] += w
        result[key] = dict(ht_delta=float((total[0]-total[1])/len(eligible)) if eligible else None,
            hajek_delta=float((total/norm)@[1.,-1.]) if (norm>0).all() else None,
            raw_sum=float(sum(e[key] for e in eligible)))
    return result


def analyze():
    master = ROOT/'all_sealed_before_GT.json'
    ledger = read(master)
    assert len(ledger['tasks'])==120 and ledger['GT_open_attempts']==0
    assert all(file_sha(Path(path)/'sealed.json')==sha for path,sha in ledger['files'].items())
    with ProcessPoolExecutor(6) as pool:
        units = list(pool.map(unit,sample()))
    summary = {}
    for pair in sorted({u['pair'] for u in units}):
        us = [u for u in units if u['pair']==pair]
        result = dict(videos=[u['video'] for u in us],metrics={},cost={},effects={})
        parent = [u['video'].rsplit('_c',1)[0] if pair in ('C3','C4') else u['video'] for u in us]
        ids, group = np.unique(parent,return_inverse=True)
        result['parent_count'] = len(ids)
        rng = np.random.RandomState(0)
        multiplicity = np.eye(len(ids))[rng.randint(len(ids),size=(2000,len(ids)))].sum(axis=1)[:,group]
        boot = {}
        for k in us[0]['tasks']:
            ts = [u['tasks'][k] for u in us]
            single = [official([t]) for t in ts]
            h = float(hota(np.stack(single).sum(0)))
            if pair in ('C3','C4'):
                boot[k] = hota(np.einsum('nu,uij->nij',multiplicity,np.stack(single)))
            m = full_metrics(ts)
            assert abs(m['HOTA']-h)<1e-10
            vendor = aggregates(ts)
            assert abs(vendor-h)<1e-10
            result['metrics'][k]=dict(**m,repeat_error=abs(float(hota(np.stack(single).sum(0)))-h),
                vendor_error=abs(vendor-h),by_video=[float(hota(x)) for x in single])
        for arm in ARMS:
            events = [e for u in us for e in u['logs'][arm]]
            result['effects'][arm]=contrast(events)
            cost = Counter()
            for u in us:
                cost.update(u['counts'][arm])
            result['cost'][arm]=dict(cost)
        result['paired_CI'] = {f'{a}-{b}':np.percentile(boot[a]-boot[b],[2.5,97.5]).tolist()
            for a in ARMS for b in ('PRIOR','VALUE','SINGLE','FACE','POOLED') if a!=b and a in boot}
        result['feedback_vs_value']=dict(
            changed_slots=sum(a['selected']!=b['selected'] for u in us for a,b in zip(u['logs']['VALUE'],u['logs']['FEEDBACK'])),
            changed_probability=sum(a['p']!=b['p'] for u in us for a,b in zip(u['logs']['VALUE'],u['logs']['FEEDBACK'])))
        summary[pair]=result
    atomic_json(ROOT/'proximal_observations.json',units)
    dest=PUBLIC/'face_stay_switch_results_20261201.json'
    atomic_json(dest,dict(input_master=str(master),master_sha=file_sha(master),summary=summary,
        observation_path=str(ROOT/'proximal_observations.json'),observation_sha=file_sha(ROOT/'proximal_observations.json'),
        gt='offline only',policy='fixed 25% causal',unit_count=len(units)))
    print(dest,flush=True)


if __name__=='__main__':
    analyze()

