"""Offline audit of verified pairs, joined to the same GT and MOT rows as TrackEval."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a100_mechanism_offline import gt_root
from scripts.a800_face_contrast_pilot import CASES, OUT, PUBLIC
from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps


def read(path):
    return json.loads(path.read_text())


def run(out=OUT, cases=CASES):
    seal = read(out/'sealed.json')
    assert seal['GT_open_attempts'] == 0
    for entry in seal['tasks']:
        path = Path(entry['folder'])
        done = read(path/'official_completion.json')
        assert done['status'] == 'PASS'
        assert done['prediction_seal_sha256'] == file_sha(path/'predictions_seal.json')

    report = {}
    for direction, video in cases:
        target = PAIRS[direction][1]
        truth_root = gt_root(target)
        folder = out/direction/video
        md = subset_metadata(target, video)
        bank = md['videos'][video]
        obs = np.asarray(bank['observations'])
        mot = np.asarray([line.split(',')[:6] for line in bank['lines']], dtype=float)
        assert np.array_equal(mot[:,1], obs[:,1])
        boxes = mot[:,2:6].copy()
        boxes[:,2:] += boxes[:,:2]
        receipt = read(folder/'receipt.json')
        assert receipt['answers_sha256'] == file_sha(folder/'answers.jsonl')
        assert receipt['prequential_sha256'] == file_sha(folder/'prequential_pairs.json')
        answers = [json.loads(s) for s in (folder/'answers.jsonl').read_text().splitlines()]
        groups = {}
        truths = {}
        by_request = {(a['frame_id'],a['query_id'],a['track_id']):a for a in answers}
        assert len(by_request) == len(answers)
        counts = Counter()
        wins = Counter()
        for row in read(folder/'prequential_pairs.json')['pairs']:
            q = md['episodes'][row['query']]['expression_id']
            frame = row['frame']
            key = (q, frame)
            if key not in groups:
                if q not in truths:
                    truths[q] = load_eval_gt(truth_root,video,q)
                ids = np.flatnonzero(obs[:,0] == frame)
                eval_frames = np.unique(mot[ids,0]).astype(int)
                assert len(eval_frames) == 1
                gt_boxes = [box for _, box in truths[q].get(eval_frames[0], [])]
                matched = matched_pairs(overlaps(boxes[ids],gt_boxes),list(range(len(ids))))
                groups[key] = {int(obs[ids[i],1]) for i in matched}
            a, b = row['tracks']
            pa, pb = row['p_a'], row['p_b']
            assert by_request[frame,q,a]['probability']==pa and by_request[frame,q,b]['probability']==pb
            first, second = a in groups[key], b in groups[key]
            counts['both' if first and second else 'neither' if not (first or second) else 'one'] += 1
            if first != second:
                for name, gap in zip(('teacher','native','updated'),(pa-pb,*[v-.5 for v in row['predicted_a_above_b']])):
                    wins[name + ('_tie' if gap==0 else '_correct' if (gap>0)==first else '_incorrect')] += 1
        method = folder/'EVIDENCE_RANK'
        with (method/'results/pedestrian_detailed.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if r['seq']!='COMBINED']
        empty = {r['seq'].split('+',1)[1] for r in rows if float(r['HOTA_TP___50'])+float(r['HOTA_FN___50'])==0}
        predictions = read(method/'predictions_seal.json')
        report[direction] = dict(video=video,pair_ground_truth=dict(counts),order_on_discordant_ground_truth=dict(wins),
            unique_queries_asked=len({a['query_id'] for a in answers}),query_count=len(md['episodes']),
            asked_on_empty=sum(a['query_id'] in empty for a in answers),yes_answers=sum(a['probability']>=.5 for a in answers),
            calls=len(answers),empty_rows=sum(e['selected_rows'] for e in predictions['episodes'] if e['expression'] in empty),
            output_rows=predictions['prediction_rows'],TP50=sum(int(float(r['HOTA_TP___50'])) for r in rows),
            FP50=sum(int(float(r['HOTA_FP___50'])) for r in rows), **{k:receipt[k] for k in
            ('stream_wall_sec','adapt_and_emit_sec','cache_hits','GT_open_attempts','prefix_scores_reproduced')})
    return report


if __name__ == '__main__':
    data = run()
    atomic_json(PUBLIC/'face_contrast_pairs_truth_20261130.json', data)
    print(json.dumps(data))
