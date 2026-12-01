"""Rebuild causal prefixes from sealed paid responses under truncated visual access."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from scripts.a800_face_peer_fixation import ConfirmGaze, DEST, MODES, CORE
from scripts.a800_face_query_allocation import (QueryGaze, Reader, OUT, EDGE, INPUT, generation_guard,
    verify, teacher_files, read, atomic_json, file_sha, subset_metadata, cases, stream)
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC


def check(item):
    c, policy = item
    torch.set_num_threads(1)
    guard = generation_guard()
    p,v = c['pair'],c['evaluated_video']
    d = (DEST if policy=='confirm' else OUT/'LEARN')/p/v
    sealed = verify(d)
    full = subset_metadata(c['target'],v)
    bank = full['videos'][v]
    obs = np.array(bank['observations'])
    frames = np.unique(obs[:,0])
    cutoff = int(frames[len(frames)//2])
    keep = obs[:,0]<=cutoff
    short = dict(bank,observations=obs[keep].tolist(),lines=[x for x,k in zip(bank['lines'],keep,strict=True) if k])
    restricted = dict(full,videos={v:short})
    actions = [a for a in read(d/'actions.json') if a['frame_id']<=cutoff]
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    if policy=='allocate':
        parent = EDGE/'PARENT'/p/v
        ref = verify(parent)
        src = Path(ref.get('reference',parent))
        baseline,hashes = teacher_files(src) if src!=parent else (parent/'fresh/batches',ref['fresh_files'])
    meter = SimpleNamespace(batch_tokens=None)
    class Replay(QueryGaze):
        def local_evidence(self,frame,tracks,q,k,y):
            fname = str(frame)+'.json'
            if fname in sealed['fresh_files']:
                path,digest = d/'fresh/batches'/fname,sealed['fresh_files'][fname]
            else:
                path,digest = baseline/fname,hashes[fname]
            assert file_sha(path)==digest
            batch = read(path)
            assert len(batch['tokens'])==len(q) and [req['track_id'] for req in batch['reqs']]==list(tracks[k])
            meter.batch_tokens = sum(batch['tokens'])
            return super().local_evidence(frame,tracks,q,k,y)
    modes = MODES if policy=='confirm' else ('VISUAL',)
    with TemporaryDirectory(dir=INPUT.parent) as tmp:
        scratch = Path(tmp)
        for name in ('forecasts','nominations'):
            (scratch/name).mkdir()
        def build(*args):
            if policy=='confirm':
                return ConfirmGaze(*args,c=c,d=scratch,md=restricted)
            return Replay(*args,reader=Reader(c),arm='LEARN',unit=p+'/'+v,meter=meter,folder=scratch)
        reads = {}
        stream(c,None,scratch,cutoff=cutoff,journal=actions,ranker_class=build,
               extra_readouts=reads,external_budget=False,feature_root=INPUT/'student'/p)
        for m in modes:
            actual = reads[m][:,keep]>0
            np.testing.assert_array_equal(actual,mask_from_seal(d/m,full)[:,keep])
        records = 0
        for name in ('forecasts','nominations'):
            replayed = sorted((scratch/name).glob('*.json'))
            expected = sorted(f for f in (d/name).glob('*.json') if int(f.stem)<=cutoff)
            assert [x.name for x in replayed]==[x.name for x in expected]
            for x,y in zip(replayed,expected,strict=True):
                assert read(x)==read(y)
            records += len(replayed)
    assert not guard
    return dict(direction=p,video=v,policy=policy,last_frame=cutoff,paid=len(actions),preanswer_files=records,
                readouts=list(modes),membership_checks=int(actual.size*len(modes)),GT_open_attempts=0)


if __name__=='__main__':
    selected = [(c,policy) for c in cases() if c['pair'] in ('C1','C2','C3') and
                c['evaluated_video']==CORE[c['target']] for policy in ('confirm','allocate')]
    with ProcessPoolExecutor(6) as pool:
        results = list(pool.map(check,selected))
    atomic_json(PUBLIC/'face_query_visual_prefix_20261201.json',results)
    print(results)
