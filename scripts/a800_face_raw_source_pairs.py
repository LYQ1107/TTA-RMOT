"""Paired timings and byte-for-byte comparison of the FP32 frozen export."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import time


BASE = Path('a100_runs/visual_classical_20261121/six_direction_20261122')
REF = BASE / 'face_causal_raw_frontend_20261202/units'
OUT = BASE / 'face_causal_raw_source_pairs_20261202'
PYTHON = '/home/szgx/anaconda3/envs/dfot/bin/python'
UNITS = (
    ('C1', 'dancetrack0004', '2', ('legacy', 'packed')),
    ('C2', '0005', '7', ('legacy', 'packed', 'packed', 'legacy')),
    ('C3', 'v_00HRwkvvjtQ_c001', '4', ('packed', 'legacy')),
)


def read(path):
    return json.loads(path.read_text())


def card_status(gpu):
    query = subprocess.check_output(
        ['nvidia-smi', '-i', gpu, '--query-gpu=name,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'], text=True)
    name, free, utilization = query.strip().split(', ')
    jobs = subprocess.check_output(
        ['nvidia-smi', '-i', gpu, '--query-compute-apps=pid,used_memory',
         '--format=csv,noheader,nounits'], text=True).splitlines()
    return dict(name=name, free_mib=int(free), utilization=int(utilization), jobs=jobs)


def run(out, unit):
    direction, video, gpu, modes = unit
    reference = read(REF / direction / 'SOURCE/sealed.json')
    directory = out / direction
    directory.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=f'{Path.cwd() / "compat"}:/data2/user/TTA-RMOT-assets/flexhook/pydeps')
    trials = []
    for i, mode in enumerate(modes):
        dest = directory / f'{i}_{mode}'
        before = card_status(gpu)
        if before['free_mib'] < 30 * 1024 or 'A800' not in before['name']:
            raise RuntimeError(f'Unavailable timing card {gpu}: {before}')
        cmd = [PYTHON, '-u', '-m', 'scripts.a800_face_raw_source', direction, video,
               str(dest.absolute()), '--profile']
        if mode != 'legacy':
            cmd.append('--packed-transfer')
        if mode in ('reuse_language', 'graph'):
            cmd.append('--reuse-language')
        if mode == 'graph':
            cmd.append('--graph-decode')
        start = time.perf_counter()
        with dest.with_suffix('.log').open('x') as log:
            subprocess.run(cmd, env=env, check=True, stderr=subprocess.STDOUT, stdout=log)
        elapsed = time.perf_counter() - start
        result = read(dest / 'sealed.json')
        if (result['GT_open_attempts'] or result['teacher_calls']
                or result['hashes'] != reference['hashes']):
            raise RuntimeError(f'{direction}/{mode}: frozen export does not match the sealed reference')
        trials.append(dict(result, before=before, after=card_status(gpu), subprocess_seconds=elapsed,
                           job_mode=mode, byte_exact_to_reference=True))
        dest.with_suffix('.receipt.json').write_text(json.dumps(trials[-1], indent=2) + '\n')
        print(direction, mode, round(elapsed, 3), 'byte_exact', flush=True)
    return direction, trials


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--language-pilot', action='store_true')
    parser.add_argument('--graph-pilot', action='store_true')
    opts = parser.parse_args()
    out = OUT
    units = UNITS
    if opts.language_pilot:
        out = OUT.with_name('face_causal_raw_language_pilot_20261202')
        units = (('C2', '0005', '6', ('packed', 'reuse_language')),)
    if opts.graph_pilot:
        out = OUT.with_name('face_causal_graph_source_20261202')
        units = (('C1', 'dancetrack0004', '3', ('reuse_language', 'graph')),
                 ('C2', '0005', '0', ('graph', 'reuse_language')),
                 ('C3', 'v_00HRwkvvjtQ_c001', '5', ('reuse_language', 'graph')))
    out.mkdir(exist_ok=False)
    print('GPU assignments', [(u[0], u[2]) for u in units], flush=True)
    with ThreadPoolExecutor(len(units)) as pool:
        results = dict(pool.map(lambda unit: run(out, unit), units))
    (out / 'paired_results.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
