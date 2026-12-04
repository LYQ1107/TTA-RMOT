"""Exercise the same-frame grouped source exporter with the sealed frontend."""
from argparse import ArgumentParser
from contextlib import nullcontext
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from unittest.mock import patch

OUT = Path('/dev/shm/face_slab_export_20261204')
GRAPH = Path('/dev/shm/face_checkpoint_text_graph_20261204')
sys.path.insert(0, str(GRAPH))
import a800_face_checkpoint_direct as direct
import a800_face_checkpoint_text_graph as graph


def slab_implementation():
    from scripts import presence_export_target as ordinary
    snapshot = OUT/'runtime_export.py'
    if snapshot.exists():
        spec = spec_from_file_location('face_slab_runtime_export', snapshot)
        implementation = module_from_spec(spec)
        spec.loader.exec_module(implementation)
    else:
        implementation = ordinary
    return implementation


def staged_export():
    from scripts import presence_export_target as ordinary
    return patch.object(ordinary, 'export_video', partial(slab_implementation().export_video, slab_transfer=True))


def extract(mode, direction, video, dest):
    assert mode in ('CONTROL','SLAB')
    with staged_export() if mode == 'SLAB' else nullcontext():
        graph.extract('DIRECT_GRAPH', direction, video, dest)


def prefix(dest, reference):
    def slab_prefix(mode, direction, video, folder):
        graph.extract('DIRECT_GRAPH', direction, video, folder)
    with staged_export(), patch.object(direct, 'extract', slab_prefix):
        direct.prefix(dest, reference)


def contract(device):
    import numpy as np
    import torch
    implementation = slab_implementation()

    Q = 197
    scores = np.full((2,Q),.021,np.float32)
    threshold = np.float32(.001)
    scores[0,[0,64,128]] = [threshold, -threshold, 0.]
    scores[1,[63,127,192]] = [np.nextafter(threshold,np.float32(1.)), -threshold,
                              np.nextafter(-threshold,np.float32(0.))]
    gen = np.random.default_rng(0)
    pcd = gen.standard_normal((2,Q,768), dtype=np.float32)
    # Actual FP16 half-way points, one subnormal tie, and signed zero.
    pcd[:,:,:5] = [1 + 2**-11, 1 + 3*2**-11, 2**-25, -2**-25, -0.]
    m = torch.as_tensor(scores,device=device)
    h = torch.as_tensor(pcd,device=device)
    phase = lambda _: nullcontext()

    def test_run(batch_fn, contaminate=False):
        isolates = []
        def decode(_model, _prepared, qs):
            if len(qs) == 1:
                isolates.extend(qs)
                return m[:,qs].clone()+.005, h[:,qs,:].clone()+.5
            f = h[:,qs,:].clone()
            if contaminate and qs[0] == 0:
                f[1,2,99] = float('nan')
            return m[:,qs].clone(), f
        chunks = list(batch_fn(None, {}, list(range(Q)), decode, phase))
        return chunks, isolates

    old, before = test_run(partial(implementation._source_batches, host_margin_check=False))
    new, after = test_run(implementation._slab_batches)
    assert before == after == [0,64,127,128,192]
    for previous, current in zip(old,new,strict=True):
        assert previous[:2] == current[:2]
        np.testing.assert_array_equal(previous[3],current[3])
        expected = previous[4].cpu().numpy().astype(np.float16)
        np.testing.assert_array_equal(expected.view(np.uint16),current[4].view(np.uint16))
    try:
        test_run(implementation._slab_batches,contaminate=True)
    except FloatingPointError:
        pass
    else:
        raise AssertionError('The FP32 finiteness audit was skipped')
    print('PASS',device,'threshold, query isolation order, FP16 bits and finite audit',flush=True)


def component():
    direct.component(output=OUT, script=Path(__file__).resolve(), variant='SLAB', threshold=2.)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('extract','prefix','contract','component'))
    p.add_argument('options',nargs='*')
    args=p.parse_args()
    if args.stage=='extract':
        mode,direction,video,dest=args.options
        extract(mode,direction,video,Path(dest))
    elif args.stage=='prefix':
        prefix(*map(Path,args.options))
    elif args.stage=='contract':
        contract(args.options[0])
    else:
        component()
