"""GT-free prefix invariance and exact terminal reconstruction on the three timing videos."""
from collections import defaultdict
import hashlib
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.a100.mechanism import generation_guard
from flex_uda.active.causal_appearance import PrefixAppearance
from flex_uda.active.full_appearance_learning_inputs import FullAppearanceBank
from scripts.a100_dino_fullsix_collect import OUT as SOURCE
from scripts.a800_foveated_route1_v6_primary import PUBLIC, STEM

CASES = [('Dance','dancetrack0004'),('KITTI-V2','0005'),('SportsMOT','v_00HRwkvvjtQ_c001')]


def check(target, video):
    root = SOURCE / target / video
    obs = np.load(root / 'observations.npy')
    features = np.load(root / 'features.npy', mmap_mode='r')
    valid = np.load(root / 'valid.npy')
    groups = defaultdict(list)
    for i, (frame, _) in enumerate(obs):
        groups[int(frame)].append(i)
    frames = sorted(groups)
    cutoff = frames[len(frames)//2]
    original = FullAppearanceBank(target, video)
    last = {int(t): int(obs[obs[:,1]==t,0].max()) for t in np.unique(obs[:,1])}
    terminal_tracks = set()
    prefix_sha = []
    difference = 0.0
    for stop in [cutoff, frames[-1]]:
        stream = PrefixAppearance()
        prefix = hashlib.sha256()
        for frame in frames:
            if frame > stop:
                break
            ids = np.array(groups[frame])
            tracks = obs[ids,1]
            result = stream.update(frame, tracks, features[ids], valid[ids])
            if frame <= cutoff:
                prefix.update(result.tobytes())
            if stop == frames[-1]:
                terminal = np.array([last[int(t)]==frame for t in tracks])
                if terminal.any():
                    ref = original.rows(obs[ids[terminal],0], tracks[terminal])
                    difference = max(difference, float(np.abs(result[terminal]-ref).max()))
                    terminal_tracks.update(map(int, tracks[terminal]))
        prefix_sha.append(prefix.hexdigest())
    assert prefix_sha[0] == prefix_sha[1]
    assert len(terminal_tracks) == len(last) and difference == 0.0, (target, difference)
    return dict(video=video, cutoff=cutoff, observed_frames=len(frames), observations=len(obs), tracks=len(last),
                independently_replayed_prefix_sha256=prefix_sha[0], final_observation_max_abs_error=difference)


if __name__=='__main__':
    attempts=generation_guard()
    result={target:check(target, video) for target,video in CASES}
    assert not attempts
    atomic_json(PUBLIC / f'{STEM}_prefix_appearance.json',dict(by_target=result,GT_open_attempts=len(attempts),
                scope='Only the appearance block; endpoint agreement and prefix invariance do not certify the full decoder.'))
    print(result)
