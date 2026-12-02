"""Paired timings and byte-for-byte comparison of the FP32 frozen export."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import time

from flex_tta.runtime.pf_receipts import atomic_json, file_sha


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


def verify_export(mode, result, reference):
    current, previous = result['hashes'], reference['hashes']
    assert current.keys()==previous.keys()
    differing = {k for k,h in current.items() if h!=previous[k]}
    allowed = {'margin.npy','pcd.npy','sentence.npy'} if mode=='source_tf32' else set()
    if differing-allowed:
        raise RuntimeError(f'{mode}: frozen export changed immutable files {sorted(differing-allowed)}')
    return not differing


def run(out, unit):
    direction, video, gpu, modes = unit
    reference = read(REF / direction / 'SOURCE/sealed.json')
    directory = out / direction
    directory.mkdir(exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=f'{Path.cwd() / "compat"}:/data2/user/TTA-RMOT-assets/flexhook/pydeps')
    trials = []
    for i, mode in enumerate(modes):
        dest = directory / f'{i}_{mode}'
        proof = dest.with_suffix('.receipt.json')
        if proof.is_file():
            old = read(proof)
            sealed = read(dest/'sealed.json')
            assert old['job_mode']==mode and old['hashes']==sealed['hashes']
            assert old['byte_exact_to_reference']==verify_export(mode,sealed,reference)
            assert old['before']['name']==old['after']['name'] and old['physical_gpu']==gpu
            if 'receipt_sha256' in old:
                assert old['receipt_sha256']==file_sha(dest/'sealed.json')
            trials.append(old)
            continue
        if dest.exists():
            dest.rename(dest.with_name(f'{dest.name}_incomplete_{time.time_ns()}'))
        before = card_status(gpu)
        if before['free_mib'] < 30 * 1024 or 'A800' not in before['name']:
            raise RuntimeError(f'Unavailable timing card {gpu}: {before}')
        cmd = [PYTHON, '-u', '-m', 'scripts.a800_face_raw_source', direction, video,
               str(dest.absolute()), '--profile']
        if mode != 'legacy':
            cmd.append('--packed-transfer')
        if mode in ('reuse_language', 'graph', 'graph_visual', 'graph_query_shape', 'host_margin_check',
                    'shared_graph_pool','source_tf32'):
            cmd.append('--reuse-language')
        if mode in ('graph', 'graph_visual', 'graph_query_shape', 'host_margin_check','shared_graph_pool','source_tf32'):
            cmd.append('--graph-decode')
        if mode in ('graph_visual', 'graph_query_shape', 'host_margin_check','shared_graph_pool','source_tf32'):
            cmd.append('--graph-visual')
        if mode=='graph_query_shape':
            cmd.append('--graph-query-shape')
        if mode=='host_margin_check':
            cmd.append('--host-margin-check')
        if mode=='shared_graph_pool':
            cmd.append('--shared-graph-pool')
        if mode=='source_tf32':
            cmd.append('--source-tf32')
        start = time.perf_counter()
        with dest.with_suffix('.log').open('a') as log:
            subprocess.run(cmd, env=env, check=True, stderr=subprocess.STDOUT, stdout=log)
        elapsed = time.perf_counter() - start
        result = read(dest / 'sealed.json')
        assert not result['GT_open_attempts'] and not result['teacher_calls']
        exact = verify_export(mode,result,reference)
        trials.append(dict(result, before=before, after=card_status(gpu), subprocess_seconds=elapsed,
                           job_mode=mode, byte_exact_to_reference=exact, receipt_sha256=file_sha(dest/'sealed.json')))
        atomic_json(proof,trials[-1])
        print(direction, mode, round(elapsed, 3), 'byte_exact' if exact else 'score_drift', flush=True)
    return direction, trials


def report_visual(out,results):
    from scripts.a800_face_measurement_tables import PUBLIC, table

    rows, per_direction = [], {}
    for direction, trials in results.items():
        names = {r['job_mode']:r for r in trials}
        a,b = names['graph'],names['graph_visual']
        assert a['physical_gpu']==b['physical_gpu'] and a['video']==b['video']
        assert a['hashes']==b['hashes'] and a['elements']==b['elements']
        assert a['graph_visual'] is None and b['graph_visual']['replays']==b['frames']
        x,y = a['subprocess_seconds'],b['subprocess_seconds']
        assert not a['GT_open_attempts'] and not b['GT_open_attempts']
        saving = (x-y)/x
        per_direction[direction] = dict(baseline=a,captured=b,time_saved=saving)
        rows.append([direction,b['video'],b['physical_gpu'],b['frames'],b['elements'],x,y,saving*100,
                     b['graph_visual']['replays'],b['graph_visual']['capture_seconds'],
                     a['reserved_gpu_bytes']/2**30,b['reserved_gpu_bytes']/2**30])
    gains = [r['time_saved'] for r in per_direction.values()]
    passed = len(gains)==3 and sum(x>=.1 for x in gains)>=2 and min(gains)>=-.05
    path = PUBLIC/out.name
    atomic_json(path.with_suffix('.json'),dict(passed=passed,results=per_direction,GT_open_attempts=0,teacher_calls=0,
                input_runs=str(out/'paired_results.json'),input_sha256=file_sha(out/'paired_results.json')))
    text = '# 冻结源视觉骨干 CUDA Graph 实测\n\n'
    text += f"三段完整原图的源输出逐字节相同。速度晋级{'通过' if passed else '未通过'}。\n\n"
    text += table(['方向','视频','A800','原帧','候选–表达','原秒','骨干图秒','节省 %','图重放','捕获秒',
                   '原保留显存 GiB','图保留显存 GiB'],rows)
    text += ('\n\n保留原 PIL、FP32、源 checkpoint、文本缓存与解码图。只替换固定形状的冻结视觉骨干调用。'
             '每次图重放独立复制输出，使历史 LRU 保留已到达帧的原始特征。两臂没有教师问答，生成 GT 打开为零。'
             '秒数含源子进程启动和模型加载，是源前端组件测量。'
             ' [事前口径](face_visual_backbone_graph_20261202_PROTOCOL.md)\n')
    path.with_suffix('.md').write_text(text,encoding='utf-8')
    print('visual graph gate',passed,flush=True)


def report_host_margin(out, results):
    from scripts.a800_face_measurement_tables import PUBLIC, table

    records = {}
    rows = []
    for direction, trials in sorted(results.items()):
        by_mode = {trial['job_mode']: trial for trial in trials}
        a, b = by_mode['graph_visual'], by_mode['host_margin_check']
        delta = a['subprocess_seconds'] - b['subprocess_seconds']
        assert a['physical_gpu'] == b['physical_gpu'] and a['hashes'] == b['hashes']
        assert not a['host_margin_check'] and b['host_margin_check']
        records[direction] = dict(original=a, host=b, saved_sec=delta)
        rows.append([direction,a['physical_gpu'],a['subprocess_seconds'],b['subprocess_seconds'],delta,
                     a['profile_seconds']['isolate_and_read_margin'],b['profile_seconds']['isolate_and_read_margin'],
                     a['peak_gpu_bytes']/2**30,b['peak_gpu_bytes']/2**30])
    path = PUBLIC / out.name
    atomic_json(path.with_suffix('.json'),dict(results=records, benchmark_sha256=file_sha(out/'paired_results.json'),
                                              GT_open_attempts=0, teacher_calls=0))
    path.with_suffix('.md').write_text('\n\n'.join((
        '# 冻结源前端的单次分数读回实测',
        '三个固定 DEV 视频各两臂，同视频用同一物理卡。两套输出的分数、特征和固定索引全部逐字节一致。',
        table(['方向','A800','原秒','主机筛近零秒','节省秒','原近零阶段秒','新近零阶段秒','原峰值 GiB','新峰值 GiB'],rows),
        f"KITTI 组件节省 {records['C2']['saved_sec']:.3f} 秒，目标为至少 13.2 秒。"
        '不据此更改正式冷启动入口。近零阶段含 CUDA 同步，不能当成单一算子的加速。',
        '新增教师调用与生成 GT 打开为零。 [事前登记](face_host_margin_check_20261202_PROTOCOL.md)'
    ))+'\n', encoding='utf-8')


def report_graph_pool(out, results):
    from scripts.a800_face_measurement_tables import PUBLIC, table

    rows = []
    for direction,trials in sorted(results.items()):
        options = {t['job_mode']:t for t in trials}
        a,b = options['graph_visual'],options['shared_graph_pool']
        assert a['physical_gpu']==b['physical_gpu'] and a['hashes']==b['hashes']
        assert a['byte_exact_to_reference'] and b['byte_exact_to_reference']
        assert not a['shared_graph_pool'] and b['shared_graph_pool']
        x,y = a['subprocess_seconds'],b['subprocess_seconds']
        old,new = a['graph_decode'],b['graph_decode']
        rows.append([direction,a['physical_gpu'],x,y,x-y,old['captures'],new['captures'],old['replays'],new['replays'],
                     a['reserved_gpu_bytes']/2**30,b['reserved_gpu_bytes']/2**30])
    names = ['方向','A800','原前端秒','共享池秒','节省秒','原图数','新图数','原重放','新重放','原保留显存 GiB','新保留显存 GiB']
    dst = PUBLIC/out.name
    passed = next(r[4] for r in rows if r[0]=='C2')>=13.2
    atomic_json(dst.with_suffix('.json'),dict(rows=rows,columns=names,results=results,passed=passed,
                GT_open_attempts=0,teacher_calls=0,paired_sha256=file_sha(out/'paired_results.json')))
    dst.with_suffix('.md').write_text('\n\n'.join((
        '# 同卡原图冻结解码的共享图内存池',
        '三段固定 DEV 视频。两个条件的所有导出逐字节一致。沿用原 FP32 模型、原候选和原近零复判。',
        table(names,rows),
        f'KITTI 前端达到 13.2 秒改善目标为 {passed}。这些是组件壁钟，完整师生、外观和评测另计。',
        '每卡两个配置串行，跨卡并行。生成期 GT 与教师调用为零。'
        ' 图重放串行且输出先复制再被其他图使用。 [事前登记](face_shared_graph_pool_20261202_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--language-pilot', action='store_true')
    parser.add_argument('--graph-pilot', action='store_true')
    parser.add_argument('--visual-graph-pilot', action='store_true')
    parser.add_argument('--query-shape-pilot', action='store_true')
    parser.add_argument('--host-margin-pilot', action='store_true')
    parser.add_argument('--shared-graph-pool-pilot', action='store_true')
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
    if opts.visual_graph_pilot:
        out = OUT.with_name('face_visual_backbone_graph_20261202')
        units = (('C1', 'dancetrack0004', '3', ('graph', 'graph_visual')),
                 ('C2', '0005', '0', ('graph_visual', 'graph')),
                 ('C3', 'v_00HRwkvvjtQ_c001', '5', ('graph', 'graph_visual')))
    if opts.query_shape_pilot:
        out = OUT.with_name('face_query_shape_graph_20261202')
        units = (('C2', '0005', '2', ('graph_visual', 'graph_query_shape')),)
    if opts.host_margin_pilot:
        out = OUT.with_name('face_host_margin_check_20261202')
        units = (('C1', 'dancetrack0004', '3', ('graph_visual', 'host_margin_check')),
                 ('C2', '0005', '0', ('host_margin_check', 'graph_visual')),
                 ('C3', 'v_00HRwkvvjtQ_c001', '7', ('graph_visual', 'host_margin_check')))
    if opts.shared_graph_pool_pilot:
        out = OUT.with_name('face_shared_graph_pool_20261202')
        units = (('C1', 'dancetrack0004', '3', ('graph_visual', 'shared_graph_pool')),
                 ('C2', '0005', '0', ('shared_graph_pool', 'graph_visual')),
                 ('C3', 'v_00HRwkvvjtQ_c001', '7', ('graph_visual', 'shared_graph_pool')))
    out.mkdir(exist_ok=opts.visual_graph_pilot or opts.query_shape_pilot or opts.host_margin_pilot or opts.shared_graph_pool_pilot)
    print('GPU assignments', [(u[0], u[2]) for u in units], flush=True)
    with ThreadPoolExecutor(len(units)) as pool:
        results = dict(pool.map(lambda unit: run(out, unit), units))
    atomic_json(out/'paired_results.json',results)
    if opts.visual_graph_pilot:
        report_visual(out,results)
    if opts.host_margin_pilot:
        report_host_margin(out,results)
    if opts.shared_graph_pool_pilot:
        report_graph_pool(out,results)


if __name__ == '__main__':
    main()
