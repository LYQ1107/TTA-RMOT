"""Independently reconstruct the fixed-gaze color arm before consuming each sealed reply."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from flex_uda.active.conditional_query_transfer import VerifiedGaze
from scripts.a800_face_chromatic import (OUT,ChromaticGaze,Reader,cases,generation_guard,source,read,
    stream,FEATURES,subset_metadata,mask_from_seal,file_sha,atomic_json,EXPECTED_WEIGHT_SHA)


class PhysicalReaderWithOriginalActions(ChromaticGaze):
    choose=VerifiedGaze.choose


def certify(case):
    torch.set_num_threads(1)
    guard=generation_guard()
    pair,video=case['pair'],case['evaluated_video']
    old=source(case)
    folder=OUT/'replay'/pair/video
    sealed=read(folder/'sealed.json')
    assert file_sha(old/'answers.jsonl')==sealed['input_answers_sha'] and sealed['weight']==EXPECTED_WEIGHT_SHA
    rows=[json.loads(line) for line in (old/'answers.jsonl').read_text().splitlines()]
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in rows)
    reader=Reader(case)
    def build(*args):
        return PhysicalReaderWithOriginalActions(*args,reader=reader,batches=None)
    outputs={}
    z,answers,stats=stream(case,None,folder,journal=rows,ranker_class=build,external_budget=False,
                            feature_root=FEATURES,extra_readouts=outputs)
    assert not answers and not guard and stats['actual_calls']==len(rows)
    outputs.pop('diagnostic');outputs['COLOR']=z
    md=subset_metadata(case['target'],video)
    for t in sealed['tasks']:
        np.testing.assert_array_equal(mask_from_seal(Path(t['folder']),md),outputs[t['method']]>0)
    return dict(pair=pair,video=video,calls=len(rows),masks=len(outputs),gt_opens=len(guard),receipt=file_sha(folder/'sealed.json'))


if __name__=='__main__':
    with ProcessPoolExecutor(8) as pool:
        units=list(pool.map(certify,cases()))
    assert len(units)==148 and sum(u['calls'] for u in units)==14038 and sum(u['masks'] for u in units)==888
    atomic_json(OUT/'original_actions_certified.json',dict(units=units))
    print('PASS 148 streams, 14038 actions, 888 masks')

