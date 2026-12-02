"""Fresh FlexHook export using the original inference Python and vendor code."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard, metadata, PAIRS

FLEXHOOK = Path('/data2/user/FlexHook-TTA/vendor/FlexHook')


def extract(direction, video, dest):
    from flex_uda.a100.runtime import load_student
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    from scripts import multidomain_kitti_scores, multidomain_sports_smoke
    from scripts.presence_export_target import export_video
    import torch

    begin = perf_counter()
    guard = generation_guard()
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.cuda.set_per_process_memory_fraction(.22)
    device = torch.device('cuda:0')
    sys.dont_write_bytecode = True
    assert (FLEXHOOK / 'config.py').is_file()
    multidomain_kitti_scores.VENDOR = FLEXHOOK
    multidomain_sports_smoke.VENDOR = FLEXHOOK
    vendor_config = file_sha(FLEXHOOK / 'config.py')
    model_name, target = PAIRS[direction]
    bank = metadata(target)
    frames = sorted({int(f) for f, _ in bank['videos'][video]['observations']})
    dest.mkdir(exist_ok=False, parents=True)
    load_at = perf_counter()
    model, tokenizer, transform, loaded = load_student(dest / 'load', device, model_name=model_name, target=target)
    versions = tuple(p._version for p in model.parameters())
    load_seconds = perf_counter() - load_at
    assert not any(p.requires_grad for p in model.parameters())
    exported = export_video(model, tokenizer, transform, device, bank, video,
                            target, model_name, dest, None, False, frame_ids=frames)
    torch.cuda.synchronize(device)
    timed = perf_counter() - begin
    assert tuple(p._version for p in model.parameters()) == versions and not guard
    atomic_json(dest / 'sealed.json', dict(seconds=timed, load_seconds=load_seconds,
                export_seconds=exported['wall_seconds'], frames=len(frames),
                elements=exported['candidate_query_rows'], checkpoint=loaded,
                vendor=str(FLEXHOOK), vendor_config_sha256=vendor_config, torch_version=torch.__version__,
                asset=exported['path'], hashes=exported['files_sha256'], phase='SOURCE',
                direction=direction, video=video, GT_open_attempts=0, teacher_calls=0,
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device)))
    print(direction, 'SOURCE', round(timed, 3), flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('direction', choices=tuple(PAIRS))
    p.add_argument('video')
    p.add_argument('out', type=Path)
    opts = p.parse_args()
    extract(opts.direction, opts.video, opts.out)
