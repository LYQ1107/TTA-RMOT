"""Measure counterfactual two-fixation exchanges on causally unqueried probe frames."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.a800_face_conditional_transfer import OUT, PUBLIC, PAIRS, RAW, atomic_json, cases, file_sha, generation_guard, metadata, read
from scripts.a800_face_transfer_dense_probe import ROOT, runtime


def generate():
    guard = generation_guard()
    schedule = ROOT/'schedule.jsonl'
    assert file_sha(schedule) == read(ROOT/'schedule_sha.json')['sha']
    probes = defaultdict(list)
    for line in schedule.read_text().splitlines():
        row = json.loads(line)
        probes[row['target'],row['video']].append(row)
    selected = []
    coverage = defaultdict(Counter)
    for case in cases():
        pair, video, target = case['pair'],case['evaluated_video'],case['target']
        if (target,video) not in probes:
            continue
        path = RAW/pair/video
        seal = read(path/'sealed.json')
        assert file_sha(path/'scores.npy') == seal['scores_sha'] and file_sha(path/'answers.jsonl') == seal['answers_sha']
        paid = {json.loads(line)['frame_id'] for line in (path/'answers.jsonl').read_text().splitlines()}
        meta = metadata(target)
        episodes = [q['expression_id'] for q in meta['episodes'] if q['video_id']==video]
        obs = np.asarray(meta['videos'][video]['observations'])
        official = np.array([int(float(s.split(',')[0])) for s in meta['videos'][video]['lines']])
        bank = np.load(path/'scores.npy',mmap_mode='r')
        for p in probes[target,video]:
            counts = coverage[pair]
            counts['all_lists'] += 1
            idx = np.flatnonzero(official==p['frame'])
            times = np.unique(obs[idx,0])
            assert len(times)==1 and set(obs[idx,1])==set(p['track_ids'])
            if times[0] in paid:
                counts['paid_frame_excluded'] += 1
                continue
            scores = bank[episodes.index(p['query']),idx]
            k = int((scores>0).sum())
            if k in (0,len(idx)):
                counts['empty_selection' if k==0 else 'full_selection'] += 1
                continue
            order = np.argsort(-scores,kind='stable')
            a,b = (p['track_ids'].index(int(obs[idx[i],1])) for i in order[k-1:k+1])
            selected.append(dict(pair=pair,video=video,list_id=p['list_id'],a=a,b=b,k=k,n=len(idx)))
            counts['boundary'] += 1
    assert not guard and sum(s['all_lists'] for s in coverage.values())==7412
    atomic_json(OUT/'boundary_evidence_seal.json',dict(coverage=coverage,questions=selected,GT_open_attempts=0))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    seal = OUT/'boundary_evidence_seal.json'
    inputs = read(seal)
    refs = {r['list_id']:r for r in runtime()}
    counts = defaultdict(Counter)
    truths = {}
    for q in inputs['questions']:
        pair,v = q['pair'],q['video']
        row = refs[q['list_id']]
        target = PAIRS[pair][1]
        key = target,v,row['query']
        if key not in truths:
            truths[key] = load_eval_gt(gt_root(target),v,row['query'])
        boxes = np.asarray(row['boxes'],float)
        boxes[:,2:] += boxes[:,:2]
        gt = truths[key].get(row['frame'],[])
        matched = set(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes)))))
        a,b = q['a'],q['b']
        sign = int(b in matched)-int(a in matched)
        votes = {m:bool(p[b]>p[a]) for m,p in row['probabilities'].items()}
        votes['CROP_AND_FRAMEBOX'] = votes['TEACHER_CROP'] and votes['TEACHER_FRAMEBOX']
        for m,swap in votes.items():
            c = counts[pair,m,v]
            c['lists']+=1
            c['oracle_correctable']+=int(sign==1)
            c['original_correct_pair']+=int(sign==-1)
            if swap:
                c['swapped']+=1
                c[{1:'repaired',-1:'damaged',0:'same_GT'}[sign]]+=1
    result = {}
    for pair,coverage in inputs['coverage'].items():
        vids = sorted({r['video'] for r in refs.values() if r['target']==PAIRS[pair][1]})
        result[pair] = {}
        for m in ('TEACHER_CROP','TEACHER_CLIP','TEACHER_FRAMEBOX','CROP_AND_FRAMEBOX'):
            total = Counter()
            per_video = []
            for v in vids:
                c = counts[pair,m,v]
                total.update(c)
                per_video.append([c['repaired']-c['damaged'],c['lists']])
            assert total['lists']==coverage.get('boundary',0)
            n = len(vids)
            ci = None
            if n>4 and total['lists']:
                stat = np.array(per_video)[np.random.RandomState(0).randint(0,n,(2000,n))].sum(1)
                valid = stat[:,1]>0
                ci = np.percentile(stat[valid,0]/stat[valid,1],[2.5,97.5]).tolist()
            result[pair][m] = dict(counts=total,net_true_positives=total['repaired']-total['damaged'],
                net_per_list_95=ci,logical_cost_per_boundary=4 if m=='CROP_AND_FRAMEBOX' else 2,
                counts_per_video={v:counts[pair,m,v] for v in vids})
    atomic_json(PUBLIC/'face_boundary_evidence_20261201.json',dict(coverage=inputs['coverage'],results=result,
        GT_free_seal_sha=file_sha(seal),seal_path=str(seal),new_teacher_calls=0,offline_uses_GT=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['generate','evaluate'])
    globals()[parser.parse_args().phase]()
