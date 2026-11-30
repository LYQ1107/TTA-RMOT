"""Post-hoc count transfer on the registered pilot. The donor consumed separate teacher calls."""
import argparse
from pathlib import Path

import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import generation_guard
from flex_uda.presence.predictions import seal_mask,verify_predictions
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_audited_counts import OUT,RAW,PUBLIC,PAIRS,VIDEO,read
from scripts.a800_face_stream25_counts import project_framewise


def generate():
    guard=generation_guard()
    master=read(OUT/'all_sealed_before_GT.json')
    tasks=[]
    for pair,(model,target) in PAIRS.items():
        video=VIDEO[target]
        root=OUT/pair/video
        assert master['units'][pair]==file_sha(root/'sealed.json')
        src=RAW/pair/video
        assert file_sha(src/'scores.npy')==read(src/'sealed.json')['scores_sha']
        scores=np.load(src/'scores.npy',mmap_mode='r')
        md=subset_metadata(target,video)
        bank=md['videos'][video]
        obs=np.asarray(bank['observations'])
        # The saved MOT rows carry the evaluator's frame convention.
        def key(line):
            f,t=line.split(',',2)[:2]
            return int(float(f)),int(float(t))
        lookup={key(line):i for i,line in enumerate(bank['lines'])}
        assert len(lookup)==scores.shape[1]
        for donor in ['AUDIT_RSI','SAME_DIRECT','COUNT_ONLY']:
            source=verify_predictions(root/donor)
            mask=np.zeros(scores.shape,bool)
            for qi,(row,ep) in enumerate(zip(source['episodes'],md['episodes'],strict=True)):
                assert ep['expression_id']==row['expression']
                for line in Path(row['prediction_path']).read_text().splitlines():
                    mask[qi,lookup[key(line)]]=True
            assert mask.sum()==source['prediction_rows']
            projected=project_framewise(scores,mask,obs)
            method='OLD_RANK_AT_'+donor
            path=root/method
            path.mkdir(exist_ok=True)
            seal_mask(path,md,projected.ravel(),target=target,model=model,method=method,GT_open_attempts=len(guard))
            tasks.append(dict(folder=str(path),method=method,pair=pair,video=video))
    assert not guard and len(tasks)==18
    atomic_json(OUT/'count_transfer_seal.json',dict(tasks=tasks,GT_open_attempts=len(guard)))


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_v6_verify_trackeval import pool
    path=OUT/'count_transfer_seal.json'
    tasks=read(path)['tasks']
    for t in tasks:
        verify_predictions(Path(t['folder']))
    evaluate_many(tasks,max_workers=8)
    atomic_json(PUBLIC/'face_audited_counts_transfers_20261201.json',dict(seal_sha=file_sha(path),
        metrics={name:row['HOTA'] for name,row in pool(tasks).items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    globals()[p.parse_args().phase]()
