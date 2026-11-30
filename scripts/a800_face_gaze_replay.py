"""Post-hoc readout-only replay. Seal primary predictions from journals before opening GT."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import PAIRS, generation_guard
from flex_uda.active.contrast_fixation import ContrastFixation
from flex_uda.active.costed_fixation import CostedFixation
from flex_uda.active.prefix_rkhs import PrefixRanker
from flex_uda.presence.predictions import seal_mask
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_prefix_pilot import CASES, OUT as FIRST, V6, stream
from scripts.a800_face_costed_pilot import OUT as THIRD
from scripts.a800_face_contrast_pilot import OUT as SECOND, PUBLIC

OUT = THIRD.parent/'face_gaze_absolute_replay_20261130'


def journal(folder):
    return [json.loads(r) for r in (folder/'answers.jsonl').read_text().splitlines()]


def calls(rows):
    return Counter((a['frame_id'],a['query_id'],a['track_id']) for a in rows)


class ContrastWithAbsolute(ContrastFixation):
    def emit(self, margin, prediction):
        main = super().emit(margin, prediction)
        self.readouts['ABSOLUTE'] = PrefixRanker.emit(self,margin,prediction)
        return main


class CostedWithAbsolute(CostedFixation):
    def emit(self, margin, prediction):
        main = super().emit(margin, prediction)
        self.readouts['ABSOLUTE'] = PrefixRanker.emit(self,margin,prediction)
        return main


def generate():
    guard = generation_guard()
    plan = json.loads((V6/'registration.json').read_text())
    specs = {(c['pair'],c['evaluated_video']):c for c in plan['cases']}
    tasks = []
    checks = {}
    for pair,video in CASES:
        first = journal(FIRST/pair/video)
        for root,ranker,name in [(SECOND,ContrastWithAbsolute,'PAIR'),(THIRD,CostedWithAbsolute,'COSTED')]:
            source = root/pair/video
            rows = journal(source)
            receipt = json.loads((source/'receipt.json').read_text())
            assert file_sha(source/'answers.jsonl')==receipt['answers_sha256']
            extra = {}
            mat,_,stats = stream(specs[pair,video],None,source,journal=rows,ranker_class=ranker,extra_readouts=extra)
            assert stats['actual_calls']==len(rows) and np.array_equal(mat,np.load(source/'EVIDENCE_RANK/scores.npy'))
            md = subset_metadata(PAIRS[pair][1],video)
            absolute = extra['ABSOLUTE']
            dest = OUT/name/pair/video
            dest.mkdir(exist_ok=True,parents=True)
            np.save(dest/'scores.npy',absolute)
            seal_mask(dest,md,absolute.ravel()>0,target=PAIRS[pair][1],model=PAIRS[pair][0],method=name+'_ABSOLUTE',GT_open_attempts=len(guard))
            checks[pair,name] = {'overlap':sum((calls(first)&calls(rows)).values()),'calls':len(rows),
                    'reproduced_primary_scores':int(mat.size),'GT_open_attempts':len(guard),'calls_to_teacher':0}
            tasks.append(dict(pair=pair,video=video,method=name+'_ABSOLUTE',folder=str(dest)))
    assert not guard
    atomic_json(OUT/'sealed.json',dict(tasks=tasks,checks={'/'.join(k):v for k,v in checks.items()}))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    sealed=json.loads((OUT/'sealed.json').read_text())
    evaluate_many(sealed['tasks'],max_workers=4)
    for task in sealed['tasks']:
        check=sealed['checks'][task['pair']+'/'+task['method'].removesuffix('_ABSOLUTE')]
        done=json.loads((Path(task['folder'])/'official_completion.json').read_text())
        assert done['status']=='PASS'
        check['absolute_hota']=done['HOTA_unrounded']
    atomic_json(PUBLIC/'face_gaze_absolute_replay_20261130.json',sealed['checks'])
    print(json.dumps(sealed['checks']))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    generate() if p.parse_args().phase=='generate' else evaluate()
