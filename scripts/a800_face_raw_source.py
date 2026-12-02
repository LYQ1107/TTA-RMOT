"""Fresh FlexHook export using the original inference Python and vendor code."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
import os
from pathlib import Path
import sys
from time import perf_counter

from flex_tta.runtime.pf_receipts import atomic_json, file_sha
from flex_uda.a100.mechanism import generation_guard, metadata, PAIRS

FLEXHOOK = Path('/data2/user/FlexHook-TTA/vendor/FlexHook')


class SourceProfile:
    def __init__(self):
        self.seconds = Counter()
        self.calls = Counter()

    @contextmanager
    def phase(self, name):
        start = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += perf_counter() - start
            self.calls[name] += 1

    def wrap(self, owner, name, phase):
        original = getattr(owner, name)

        @wraps(original)
        def timed(*args, **kwargs):
            with self.phase(phase):
                return original(*args, **kwargs)

        setattr(owner, name, timed)


def extract(direction, video, dest, *, packed_transfer=False, profile=False, reuse_language=False,
            graph_decode=False, student4=False, graph_visual=False, graph_query_shape=False, host_margin_check=False,
            shared_graph_pool=False, source_tf32=False):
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
    all_observations = bank['videos'][video]['observations']
    frames = sorted({int(f) for f, _ in all_observations})
    if student4:
        import numpy as np
        from scripts.a800_face_student_refresh import schedule

        observations = np.asarray(all_observations)
        # Reuse the registered online schedule and confirm prefix invariance.
        frames = schedule(observations)
        cutoff = int(observations[len(observations)//2, 0])
        assert [f for f in frames if f <= cutoff] == schedule(observations[observations[:, 0] <= cutoff])
        atomic_json(dest.parent / 'refresh_plan.json', dict(frames=frames, video=video,
                    policy='STUDENT4', GT_open_attempts=len(guard)))
    dest.mkdir(exist_ok=False, parents=True)
    load_at = perf_counter()
    model, tokenizer, transform, loaded = load_student(dest / 'load', device, model_name=model_name, target=target)
    if source_tf32:
        # load_student deliberately resets both flags for all existing callers.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    assert torch.backends.cuda.matmul.allow_tf32 == source_tf32
    assert torch.backends.cudnn.allow_tf32 == source_tf32
    versions = tuple(p._version for p in model.parameters())
    load_seconds = perf_counter() - load_at
    assert not any(p.requires_grad for p in model.parameters())
    timings = SourceProfile() if profile else None
    if shared_graph_pool:
        assert graph_decode and not graph_query_shape
    if graph_query_shape:
        from flex_uda.presence.graph_query_shape import QueryShapeDecode
        assert graph_decode and reuse_language
        context = QueryShapeDecode(model)
    elif graph_decode:
        from flex_uda.presence.graph_language_decode import GraphLanguageDecode
        assert reuse_language
        context = GraphLanguageDecode(model, shared_graph_pool=shared_graph_pool)
    elif reuse_language:
        from flex_uda.presence.frozen_language_decode import FrozenLanguageDecode
        context = FrozenLanguageDecode(model)
    else:
        context = nullcontext()
    if graph_visual:
        from flex_uda.presence.graph_visual_backbone import GraphVisualBackbone
        vision = GraphVisualBackbone(model.backbone)
    else:
        vision = nullcontext()
    with context as decoder, vision as visual:
        exported = export_video(model, tokenizer, transform, device, bank, video,
                                target, model_name, dest, None, False, frame_ids=frames,
                                packed_transfer=packed_transfer, profile=timings, decode=decoder,
                                host_margin_check=host_margin_check)
        graphs = (dict(captures=len(decoder.captures), replays=decoder.replays,
                       eager=decoder.eager) if graph_decode else None)
        if graph_query_shape:
            graphs['cross_query_replays'] = decoder.reused_across_queries
    torch.cuda.synchronize(device)
    inference_math = dict(matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
    assert all(x==source_tf32 for x in inference_math.values())
    timed = perf_counter() - begin
    assert tuple(p._version for p in model.parameters()) == versions and not guard
    atomic_json(dest / 'sealed.json', dict(seconds=timed, load_seconds=load_seconds,
                export_seconds=exported['wall_seconds'], frames=len(frames),
                elements=exported['candidate_query_rows'], checkpoint=loaded,
                vendor=str(FLEXHOOK), vendor_config_sha256=vendor_config, torch_version=torch.__version__,
                asset=exported['path'], hashes=exported['files_sha256'], phase='SOURCE',
                direction=direction, video=video, GT_open_attempts=0, teacher_calls=0,
                packed_transfer=packed_transfer, student4=student4, host_margin_check=host_margin_check,
                shared_graph_pool=shared_graph_pool,
                source_tf32=source_tf32, inference_math=inference_math,
                refresh_plan_sha256=file_sha(dest.parent / 'refresh_plan.json') if student4 else None,
                physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                language_cache=(dict(hits=decoder.hits, misses=decoder.misses, peak_bytes=decoder.peak_bytes)
                                if reuse_language else None),
                profile_seconds=dict(timings.seconds) if timings else None,
                profile_calls=dict(timings.calls) if timings else None,
                graph_decode=graphs, graph_visual=visual.stats() if visual is not None else None,
                reserved_gpu_bytes=torch.cuda.max_memory_reserved(device),
                peak_gpu_bytes=torch.cuda.max_memory_allocated(device)))
    print(direction, 'SOURCE', round(timed, 3), flush=True)


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('direction', choices=tuple(PAIRS))
    p.add_argument('video')
    p.add_argument('out', type=Path)
    p.add_argument('--packed-transfer', action='store_true')
    p.add_argument('--profile', action='store_true')
    p.add_argument('--reuse-language', action='store_true')
    p.add_argument('--graph-decode', action='store_true')
    p.add_argument('--graph-visual', action='store_true')
    p.add_argument('--graph-query-shape', action='store_true')
    p.add_argument('--host-margin-check', action='store_true')
    p.add_argument('--shared-graph-pool', action='store_true')
    p.add_argument('--source-tf32', action='store_true')
    p.add_argument('--student4', action='store_true')
    opts = p.parse_args()
    extract(opts.direction, opts.video, opts.out, packed_transfer=opts.packed_transfer, profile=opts.profile,
            reuse_language=opts.reuse_language, graph_decode=opts.graph_decode, student4=opts.student4,
            graph_visual=opts.graph_visual, graph_query_shape=opts.graph_query_shape,
            host_margin_check=opts.host_margin_check, shared_graph_pool=opts.shared_graph_pool,
            source_tf32=opts.source_tf32)
