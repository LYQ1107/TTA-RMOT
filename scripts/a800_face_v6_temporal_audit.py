"""Count actual future-dated inputs in the sealed FACE-v6 full-video protocol, without GT."""
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import generation_guard
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a100_dino_appearance_collect import ANCHORS
from scripts.a100_dino_fullsix_collect import OUT as FEATURES
from scripts.a800_foveated_route1_v6_primary import OUT, PUBLIC, STEM


def main():
    attempts = generation_guard()
    totals = defaultdict(Counter)
    per_video = []
    for case in json.loads((OUT / 'registration.json').read_text())['cases']:
        pair, video, target = case['pair'], case['evaluated_video'], case['target']
        root = OUT / 'units' / pair / video
        counts = Counter()
        bank = FEATURES / target / video
        obs = np.load(bank / 'observations.npy')
        valid = np.load(bank / 'valid.npy')
        assert np.array_equal(np.load(bank / 'selected_rows.npy'), np.arange(len(obs)))
        # FullAppearanceBank.rows broadcasts each track's three stored anchors to each of its observations.
        future = np.zeros(len(obs), dtype=bool)
        with np.load(ANCHORS / target / video / 'anchor_histograms.npz') as anchors:
            for track, slots, present in zip(anchors['tracks'], anchors['observations'], anchors['present']):
                indices = slots[present.astype(bool)].astype(int)
                indices = indices[valid[indices]]
                if indices.size:
                    assert np.all(obs[indices, 1] == track)
                    belongs = obs[:, 1] == track
                    future[belongs] = obs[belongs, 0] < obs[indices, 0].max()
        frame = obs[:, 0]
        counts['observations'] = len(obs)
        counts['observations_with_future_valid_visual_anchor'] = int(future.sum())
        early = np.load(root / 'predictions/V6_FACE_EARLY_STOP/mask.npy', mmap_mode='r')
        counts['early_stop_output_rows'] = int(early.sum())
        counts['early_stop_output_rows_with_future_anchor'] = int(early[:, future].sum())
        for log in sorted(root.glob('*_answers.jsonl')):
            last_by_query = {}
            with log.open() as stream:
                for line in stream:
                    answer = json.loads(line)
                    assert answer['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA
                    query, row = divmod(int(answer['uid']), len(obs))
                    assert query == answer['query']
                    last_by_query[query] = max(last_by_query.get(query, -1), int(frame[row]))
                    counts['answer_rows_checked'] += 1
            if log.name == 'foveated_early_stop_answers.jsonl':
                for query, last in last_by_query.items():
                    counts['early_stop_output_rows_before_same_query_last_answer'] += int(early[query, frame < last].sum())
        totals[pair].update(counts)
        per_video.append(dict(pair=pair, video=video, **counts))
    assert len(per_video) == 148 and not attempts
    report = dict(status='FULL_VIDEO_STUDENT_USES_FUTURE_VISUAL_INPUT', GT_open_attempts=len(attempts),
                  frozen_parameter_sha_in_answer_logs=EXPECTED_WEIGHT_SHA, by_pair=totals, videos=per_video,
                  interpretation='Later valid crop features enter the actual identity descriptor. Timing counts measure input exposure, not the size of a counterfactual HOTA change.')
    atomic_json(PUBLIC / f'{STEM}_temporal_input_audit.json', report)
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
