"""Post-seal contribution of paid choices, counts and prospective expert predictions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
from scripts.a800_face_balanced_gaze import OUT, PUBLIC, read, file_sha, atomic_json, subset_metadata, master_path


def official_counts(folder):
    detail = folder / 'results/pedestrian_detailed.csv'
    assert file_sha(detail) == read(folder/'official_completion.json')['detailed_sha256']
    result = Counter()
    with detail.open() as fin:
        for row in csv.DictReader(fin):
            if row['seq'] == 'COMBINED':
                continue
            gt = int(float(row['GT_Dets']))
            tp,fp,fn = (int(float(row[k+'___50'])) for k in ('HOTA_TP','HOTA_FP','HOTA_FN'))
            assert tp+fn == gt
            result.update(tp=tp,fp=fp,fn=fn,gt=gt,empty_fp=fp if not gt else 0)
    return result


def unit(item):
    path, sha = item
    path = Path(path)
    assert file_sha(path/'sealed.json') == sha
    receipt = read(path/'sealed.json')
    assert file_sha(path/'choices.jsonl') == receipt['sha256']['choices']
    selected = [json.loads(line) for line in (path/'choices.jsonl').read_text().splitlines()]
    video = path.name
    target = read(path/'MIXED'/'predictions_seal.json')['target']
    meta = subset_metadata(target, video)
    bank = meta['videos'][video]
    expr = [e['expression_id'] for e in meta['episodes']]
    obs = np.asarray(bank['observations'])
    official_frames = np.array([int(float(line.split(',')[0])) for line in bank['lines']])
    boxes = np.array([line.split(',')[2:6] for line in bank['lines']],float)
    boxes[:,2:] += boxes[:,:2]
    at_frame = {t:np.flatnonzero(obs[:,0]==t) for t in np.unique(obs[:,0])}
    labels = {}
    matched = {}
    losses = np.zeros(4)
    brier = defaultdict(Counter)
    by_frame = defaultdict(list)
    for row in selected:
        by_frame[row["frame"]].append(row)
    # All questions in a physical frame were issued together, before any of its answers.
    for frame in sorted(by_frame):
        mix = softmax(-losses)
        for row in by_frame[frame]:
            if not (row['fresh'] and row['full_support']):
                continue
            q = row['q']
            if q not in labels:
                labels[q] = load_eval_gt(gt_root(target),video,expr[q])
            idx = at_frame[frame]
            if (q,frame) not in matched:
                assert np.all(official_frames[idx] == official_frames[idx[0]])
                gt = labels[q].get(official_frames[idx[0]],[])
                pairs = matched_pairs(overlaps(boxes[idx],[b for _,b in gt]),list(range(len(idx))))
                matched[q,frame] = set(obs[idx[list(pairs)],1])
            truth = int(row['track'] in matched[q,frame])
            forecasts = np.array(row['forecast'])
            weight = row['weight']
            losses += weight * (forecasts-row['teacher'])**2
            for name,value in zip(('DIRECT','QUERY','BAND','POPULATION','MIXED','TEACHER','SOURCE'),
                                  [*forecasts, mix@forecasts, row['teacher'], row['source']],strict=True):
                brier[name].update(n=1, weight=weight, gt=(value-truth)**2,
                                   teacher=(value-row['teacher'])**2, gt_weighted=weight*(value-truth)**2)
    assert np.allclose(softmax(-losses),receipt['mix'],rtol=1e-10,atol=1e-12)
    counts = {t['method']:official_counts(Path(t['folder'])) for t in receipt['tasks']}
    return path.parent.name, receipt['policy'], (counts,dict(brier))


def main(scope):
    master = master_path(scope)
    counts = defaultdict(lambda:defaultdict(Counter))
    brier = defaultdict(lambda:defaultdict(Counter))
    with ProcessPoolExecutor(6) as pool:
        for p,policy,(c,b) in pool.map(unit,read(master)['units'].items()):
            for k,row in c.items(): counts[p+'/'+policy][k].update(row)
            for k,row in b.items(): brier[p+'/'+policy][k].update(row)
    for methods in brier.values():
        for values in methods.values():
            values['GT_Brier'] = values['gt']/values['n']
            values['teacher_Brier'] = values['teacher']/values['n']
            values['within_band_weighted_GT_Brier'] = values['gt_weighted']/values['weight']
    report='face_balanced_attribution_20261201.json' if scope=='pilot' else 'face_balanced_full_attribution_20261201.json'
    atomic_json(PUBLIC/report,dict(
        official_counts=counts, prospective_first_pair=brier, offline_GT=True, master_sha=file_sha(master)))


if __name__ == '__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('scope',choices=['pilot','full'],default='pilot',nargs='?')
    main(args.parse_args().scope)

