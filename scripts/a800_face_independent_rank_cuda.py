"""Check the independently ranked masked predictions on the heaviest KITTI cases."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import a800_face_independent_rank as trial


def parity(direction, physical_gpu):
    torch.set_num_threads(1)
    assert torch.cuda.device_count() == 1
    assert torch.cuda.get_device_properties(0).total_memory >= 75 * (1 << 30)
    assert torch.cuda.mem_get_info()[0] > 8 * (1 << 30)
    guard = trial.gaze.generation_guard()
    tasks, _ = trial.jobs()
    target = max(
        (item for item in tasks if item[0]['case']['pair'] == direction),
        key=lambda item: trial.verify(item[1])['calls'],
    )
    u, stamp, control, _ = target
    case = u['case']
    video = case['evaluated_video']
    source = trial.verify(stamp)
    opponents = trial.verify(control)
    actions = trial.verify((source['book'], source['answers_sha']))
    assert all(max(row['causal_frames']) <= row['frame_id'] for row in actions)
    md = trial.gaze.subset_metadata(case['target'], video)
    obs = np.asarray(md['videos'][video]['observations'])
    where = trial.OUT/'cuda'/direction/video
    trial.BeforeCount.schur_device = 'cuda'
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    order, roster = trial.replay(case, md, actions, where/'replay')
    torch.cuda.synchronize()
    elapsed = perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/(1<<30)
    gap = len(obs)//2
    cutoff = int(obs[gap,0])
    earlier, earlier_roster = trial.replay(case, md, actions, where/'prefix', cutoff=cutoff)
    keep = obs[:,0] <= cutoff
    np.testing.assert_array_equal(order[:,keep], earlier[:,keep])
    np.testing.assert_array_equal(roster[:,keep], earlier_roster)
    cells = {'P_NATIVE':roster, 'P_AT_P':trial.project_framewise(order, roster, obs)}
    for t in opponents['tasks']:
        name = t['method'].removeprefix('F25_')
        if name in trial.OPPONENTS:
            arr = np.load(Path(t['folder'])/'causal_scores.npy',mmap_mode='r')
            cells['P_AT_'+name] = trial.project_framewise(order, arr > 0, obs)
            cells[name+'_AT_P'] = trial.project_framewise(arr, roster, obs)
    assert not guard
    dst = where/'mask.npz'
    np.savez_compressed(dst, shape=np.asarray(roster.shape),
                        **{name:np.packbits(x.ravel()) for name,x in cells.items()})
    trial.write(where/'seal.json', dict(direction=direction, video=video, device=physical_gpu,
                answers=len(actions), comparisons=sorted(cells), cells_per_comparison=int(roster.size),
                wall_seconds=elapsed, peak_cuda_gib=peak, source=stamp, control=control,
                mask=trial.pin(dst), prefix_equal=True, GT_open_attempts=0, teacher_new_calls=0))
    print('CUDA SEALED',direction,video,len(actions),roster.size,elapsed,flush=True)


def compare(direction, _):
    inputs = list((trial.OUT/'cuda'/direction).glob('*/seal.json'))
    assert len(inputs)==1
    f = inputs[0]
    receipt = trial.verify(trial.pin(f))
    assert not receipt['GT_open_attempts']
    video = receipt['video']
    _,target = trial.gaze.PAIRS[direction]
    md = trial.gaze.subset_metadata(target,video)
    cpu_seal = trial.pin(trial.OUT/'tracking'/'masks'/direction/video/'sealed.json')
    packed = trial.verify(cpu_seal)
    assert packed['audit']['source'] == receipt['source'] and packed['audit']['control'] == receipt['control']
    maskfile, checksum = receipt['mask']
    assert trial.sha(Path(maskfile))==checksum
    with np.load(maskfile) as masks:
        shape=tuple(masks['shape'])
        for name in receipt['comparisons']:
            value = np.unpackbits(masks[name],count=int(np.prod(shape))).reshape(shape).astype(bool)
            cpu = trial.official.fair.source_mask(packed['tasks'][name], packed['pins'][name], md)
            np.testing.assert_array_equal(value,cpu)
    trial.write(f.with_name('parity.json'),dict(receipt,cpu_seal=cpu_seal,all_equal=True))
    print('CUDA PARITY',direction,video,len(receipt['comparisons']),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('direction',choices=('C2','C5'))
    cli.add_argument('physical_gpu',type=int)
    cli.add_argument('--compare',action='store_true')
    args=cli.parse_args()
    (compare if args.compare else parity)(args.direction,args.physical_gpu)
