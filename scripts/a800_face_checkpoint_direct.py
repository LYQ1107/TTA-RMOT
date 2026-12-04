"""Build the frozen source directly from the complete official checkpoint."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from importlib import import_module
import os
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

OUT = Path('/dev/shm/face_checkpoint_direct_20261204')
PREVIOUS = Path('/dev/shm/face_exact_region_reuse_20261204')


def assign_strict(model, state, load_state):
    layout = lambda x: (tuple(x.shape), x.dtype, x.stride())
    template = model.state_dict()
    for name in template.keys() & state.keys():
        if layout(template[name]) != layout(state[name]):
            raise ValueError(f'Official tensor layout differs at {name}')
    return load_state(model, state, strict=True, assign=True)


@contextmanager
def direct_initialization(counters):
    import torch
    from transformers import RobertaConfig, RobertaModel
    from transformers.initialization import no_init_weights
    from scripts import multidomain_kitti_scores as kitti, multidomain_sports_smoke as sports

    load = torch.load
    load_state = torch.nn.Module.load_state_dict
    make_roberta = RobertaModel.from_pretrained
    checkpoint = None
    root_model = None

    def mmap_checkpoint(path, *args, **kwargs):
        if isinstance(path, (Path, str)) and Path(path).resolve() == checkpoint:
            assert kwargs.get('map_location') == 'cpu' and kwargs.get('weights_only') is False
            counters['checkpoint_mmap'] += 1
            with profile('mmap_seconds'):
                return load(path, *args, **kwargs, mmap=True)
        return load(path, *args, **kwargs)

    def load_model_state(model, state, strict=True, assign=False):
        if model is root_model:
            assert strict and not assign
            counters['official_strict_assign'] += 1
            with profile('strict_assign_seconds'):
                return assign_strict(model, state, load_state)
        return load_state(model, state, strict=strict, assign=assign)

    @contextmanager
    def profile(name):
        start = perf_counter()
        yield
        counters[name] = perf_counter() - start

    def configure(fn):
        def checked(path, *args, **kwargs):
            cfg = fn(path, *args, **kwargs)
            assert cfg.VISUAL == 'rope-swin-tiny' and cfg.TEXT == 'roberta'
            nonlocal checkpoint
            checkpoint = Path(path).resolve()
            owner = import_module('models')
            vendor = import_module('models.build')
            construct = owner.build_model
            make_swin = vendor.swin_rope_mixed_tiny_patch4_window7_224

            def swin(pretrained=False, img_size=224):
                assert pretrained
                counters['swin_config_only'] += 1
                return make_swin(pretrained=False, img_size=img_size)

            def roberta(path, *args, **kwargs):
                if Path(path).resolve() != Path(model_config.ROBERTA_PATH).resolve():
                    return make_roberta(path, *args, **kwargs)
                assert not args and not kwargs
                counters['roberta_config_only'] += 1
                config = RobertaConfig.from_pretrained(path, local_files_only=True)
                return RobertaModel._from_config(config)

            def from_config(model_config_in, *args, **kwargs):
                nonlocal root_model, model_config
                model_config = model_config_in
                with (profile('construct_seconds'), no_init_weights(),
                      patch.object(vendor, 'swin_rope_mixed_tiny_patch4_window7_224', swin),
                      patch.object(RobertaModel, 'from_pretrained', roberta)):
                    root_model = construct(model_config_in, *args, **kwargs)
                return root_model

            model_config = None
            stack.enter_context(patch.object(owner, 'build_model', from_config))
            return cfg
        return checked

    def nonblocking(model, *args, **kwargs):
        if model is root_model:
            counters['weight_transfer'] += 1
            return original_to(model,*args,**kwargs,non_blocking=True)
        return original_to(model,*args,**kwargs)

    original_to = torch.nn.Module.to
    with ExitStack() as stack:
        stack.enter_context(patch.object(torch, 'load', mmap_checkpoint))
        stack.enter_context(patch.object(torch.nn.Module, 'load_state_dict', load_model_state))
        stack.enter_context(patch.object(torch.nn.Module, 'to', nonblocking))
        stack.enter_context(patch.object(kitti,'config_for',configure(kitti.config_for)))
        stack.enter_context(patch.object(sports,'config',configure(sports.config)))
        yield


def extract(mode, direction, video, dest):
    import a800_face_region_reuse as previous
    actions = dict.fromkeys(('checkpoint_mmap','official_strict_assign','swin_config_only',
                            'roberta_config_only','weight_transfer'), 0)
    with direct_initialization(actions) if mode=='DIRECT' else nullcontext():
        previous.extract(direction, video, dest)
    if mode == 'DIRECT':
        assert all(actions[k] == 1 for k in ('checkpoint_mmap','official_strict_assign','swin_config_only',
                                             'roberta_config_only','weight_transfer'))
    previous.write(dest/'initialization.json',dict(policy=mode,actions=actions))
    print('CONSTRUCTION',mode,actions,flush=True)


def contract():
    import torch

    first = torch.nn.Linear(4,3)
    second = torch.nn.Linear(4,3)
    state = first.state_dict()
    strict = assign_strict(second,state,torch.nn.Module.load_state_dict)
    assert not strict.missing_keys and not strict.unexpected_keys
    x = torch.arange(8.).reshape(2,4)
    torch.testing.assert_close(first(x),second(x),atol=0,rtol=0)
    assert first.weight.data_ptr() == second.weight.data_ptr()
    try:
        assign_strict(second,dict(weight=state['weight']),torch.nn.Module.load_state_dict)
    except RuntimeError:
        pass
    else:
        raise AssertionError('Strict state must reject missing tensors')
    print('PASS strict direct storage assignment and the output contract',flush=True)


def prefix(dest, reference):
    import numpy as np
    import a800_face_region_reuse as previous
    from flex_uda.a100.mechanism import generation_guard, metadata
    from scripts import presence_export_target as exporter

    guard = generation_guard()
    bank = metadata('KITTI-V2')['videos']['0005']
    subset = sorted({int(f) for f,_ in bank['observations']})[:32]
    image_root = Path(bank['image_root']).resolve()
    denied, opened = [], set()

    def image_audit(event, args):
        if event!='open' or not isinstance(args[0],(str,bytes,Path)):
            return
        p = Path(os.fsdecode(args[0]))
        if p.suffix!='.png' or not p.stem.isdecimal() or p.parent.resolve()!=image_root:
            return
        frame = int(p.stem)
        if frame>subset[-1]:
            denied.append(frame)
            raise PermissionError('A later frame entered the prefix process')
        opened.add(frame)

    def limit(*args, **kwargs):
        kwargs['frame_ids'] = subset
        return original(*args, **kwargs)

    sys.addaudithook(image_audit)
    original = exporter.export_video
    with patch.object(exporter,'export_video',limit):
        extract('DIRECT','C2','0005',dest/'data')
    assert not denied and not guard and opened == set(subset)
    current = previous.read(dest/'data'/'sealed.json')
    full = previous.read(reference)
    p,q = Path(current['asset']),Path(full['asset'])
    early, later = (np.load(folder/'observations.npy') for folder in (p,q))
    k,n = len(early),len(later)
    np.testing.assert_array_equal(early, later[:k])
    assert later[k,0]>subset[-1]
    nq = current['elements']//k
    for file,tail in (('margin.npy',()),('pcd.npy',(768,)),('index.npy',(3,))):
        a = np.load(p/file,mmap_mode='r').reshape((nq,k,*tail))
        b = np.load(q/file,mmap_mode='r').reshape((nq,n,*tail))
        np.testing.assert_array_equal(a,b[:,:k])
    np.testing.assert_array_equal(np.load(p/'boxes.npy'),np.load(q/'boxes.npy')[:k])
    np.testing.assert_array_equal(np.load(p/'sentence.npy'),np.load(q/'sentence.npy'))
    previous.write(dest/'prefix.json',dict(exact=True,n=k,queries=nq,rows=k*nq,
               later_images=len(denied),GT_open_attempts=0,source=[str(reference),previous.sha(reference)]))
    print('PREFIX EXACT',k*nq,flush=True)


def component(output=OUT, script=Path(__file__).resolve(), variant='DIRECT', threshold=2.0):
    import a800_face_exact_mask_cold as stock
    import a800_face_region_reuse as previous

    jobs = [('C1','R1',('CONTROL',variant),'0'),('C2','R1',('CONTROL',variant),'2'),
            ('C2','R2',(variant,'CONTROL'),'3'),('C3','R1',(variant,'CONTROL'),'4')]
    before = stock.cold.snapshot()
    assert all(not before[gpu]['jobs'] and int(before[gpu]['memory.free']) >= 45*1024
               for _,_,_,gpu in jobs)
    admission = output/'component_admission.json'
    stock.write(admission,dict(jobs=jobs,snapshot=before,protocol=stock.pin(output/'PROTOCOL.md')))

    def worker(spec):
        direction,rep,arms,gpu = spec
        env = stock.environment(gpu)
        env['PYTHONPATH'] = os.pathsep.join((str(output),str(OUT),str(PREVIOUS),env['PYTHONPATH']))
        data = {}
        for mode in arms:
            folder = output/'source'/direction/rep/mode
            folder.mkdir(parents=True,exist_ok=True)
            receipt = folder/'wall.json'
            if receipt.exists():
                data[mode] = stock.read(receipt)
                stock.verified(data[mode]['source'])
                continue
            build = folder/'data'
            cmd = [previous.SOURCE_PYTHON,'-u',str(script),'extract',mode,direction,previous.WATCH[direction],str(build)]
            start = perf_counter()
            with (folder/'run.log').open('x') as log:
                subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            seconds = perf_counter()-start
            seal = stock.read(build/'sealed.json')
            history = PREVIOUS/'source_pairs'/direction/'REUSE'/'data'/'sealed.json'
            old = stock.read(history)
            assert not seal['teacher_calls'] and not seal['GT_open_attempts']
            assert seal['checkpoint']['checkpoint_sha256'] == old['checkpoint']['checkpoint_sha256']
            data[mode] = dict(wall=seconds,load=seal['load_seconds'],source=stock.pin(build/'sealed.json'),
              init=stock.read(build/'initialization.json'),sha_parity=seal['hashes']==old['hashes'],
              history=stock.pin(history),memory=seal['peak_gpu_bytes'],rows=seal['elements'],hashes=seal['hashes'])
            stock.write(receipt,data[mode])
            print('SOURCE',direction,rep,gpu,mode,round(seconds,3),data[mode]['sha_parity'],flush=True)
        same = data['CONTROL']['hashes']==data[variant]['hashes']
        return dict(direction=direction,rep=rep,gpu=gpu,order=arms,arms=data,
                    parity=same and all(x['sha_parity'] for x in data.values()),
                    wall_saved=data['CONTROL']['wall']-data[variant]['wall'],
                    load_saved=data['CONTROL']['load']-data[variant]['load'])

    with ThreadPoolExecutor(len(jobs)) as pool:
        rows = list(pool.map(worker,jobs))
    all_exact = all(x['parity'] for x in rows)
    gap = statistics.mean(x['wall_saved'] for x in rows if x['direction']=='C2')
    result = dict(units=rows,exact=all_exact,c2_average_saved=gap,admission=stock.pin(admission),
                  prefix=None,promote=False,GT_open_attempts=0,teacher_calls=0)
    stock.write(output/'COMPONENT.json',result)
    assert all_exact, 'Check mismatch against original source tensors before further timing'
    env = stock.environment('2')
    env['PYTHONPATH'] = os.pathsep.join((str(output),str(OUT),str(PREVIOUS),env['PYTHONPATH']))
    ref = output/'source'/'C2'/'R1'/variant/'data'/'sealed.json'
    with (output/'prefix.log').open('x') as log:
        subprocess.run([previous.SOURCE_PYTHON,'-u',str(script),'prefix',str(output/'prefix'),str(ref)],
            env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    pre = output/'prefix'/'prefix.json'
    result.update(prefix=stock.pin(pre),promote=(gap>=threshold and stock.read(pre)['exact']))
    stock.write(output/'COMPONENT.json',result)
    print('COMPONENT SEALED',round(gap,3),result['promote'],flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','extract','prefix','component'))
    parser.add_argument('options',nargs='*')
    args = parser.parse_args()
    if args.stage=='extract':
        mode,direction,video,dest = args.options
        extract(mode,direction,video,Path(dest))
    elif args.stage=='prefix':
        prefix(*map(Path,args.options))
    else:
        globals()[args.stage]()
