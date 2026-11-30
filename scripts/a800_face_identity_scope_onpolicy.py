"""Reconstruct original causal actions without access to the recorded future schedule."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from scripts.a800_face_identity_scope import (OUT,ScopedGaze,source,cases,generation_guard,read,stream,
    subset_metadata,FEATURES,mask_from_seal,file_sha,atomic_json,EXPECTED_WEIGHT_SHA)
from flex_uda.active.conditional_query_transfer import VerifiedGaze


class OriginalActions(ScopedGaze):
    # Every action is selected from the model state before seeing the reply.
    choose=VerifiedGaze.choose


def certify(c):
    torch.set_num_threads(1)
    guard=generation_guard()
    p,v=c['pair'],c['evaluated_video']
    orig=source(c);folder=OUT/'ORIGINAL'/p/v
    s=read(folder/'sealed.json')
    rows=[json.loads(r) for r in (orig/'answers.jsonl').read_text().splitlines()]
    assert file_sha(orig/'answers.jsonl')==s['original_answers'] and s['weight_sha']==EXPECTED_WEIGHT_SHA
    assert all(not a['cache_hit'] and max(a['causal_frames'])<=a['frame_id'] for a in rows)
    held=[]
    def make(*args):
        h=OriginalActions(*args,batches=None);held.append(h);return h
    extras={}
    z,answers,st=stream(c,None,folder,journal=rows,ranker_class=make,external_budget=False,feature_root=FEATURES,extra_readouts=extras)
    assert not answers and not guard and st['actual_calls']==len(rows)
    extras.pop('diagnostic');extras['SCOPE']=z
    md=subset_metadata(c['target'],v)
    for t in s['tasks']:
        np.testing.assert_array_equal(mask_from_seal(Path(t['folder']),md),extras[t['method']]>0)
    return dict(pair=p,video=v,n=len(rows),frames=st['frames'],weight=s['weight_sha'],receipt=file_sha(folder/'sealed.json'),
        replay_seconds=st['adapt_and_emit_sec'],GT_open_attempts=len(guard),methods=len(extras))


if __name__=='__main__':
    with ProcessPoolExecutor(8) as w:records=list(w.map(certify,cases()))
    assert sum(r['n'] for r in records)==14038 and len(records)==148 and all(r['methods']==5 for r in records)
    atomic_json(OUT/'original_actions_certified.json',dict(videos=records,checks='All question fields compared before reading the response. No saved action selector. All five outgoing masks equal sealed predictions.'))
    print('PASS 148 causal streams, 14038 actions, 740 output masks')

