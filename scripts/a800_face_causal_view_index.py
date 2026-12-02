"""Compare original per-batch view rebuilds and an append-only causal index."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import yaml

from flex_uda.a100.runtime import relocate
from flex_uda.teacher.causal_foveal_index import CausalFovealIndex
from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealViews, images_sha
from flex_uda.teacher.yestrack_backend import upstream_functions
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_causal_cold as cold
from scripts.a800_face_measurement_tables import table

NAME = 'face_causal_view_index_20261202'
OUT = independent.OUT.with_name(NAME)
REPORT = independent.primary.PUBLIC / NAME
gaze, read, write, sha = independent.gaze, independent.read, independent.write, independent.sha


def trial(d, v, reverse=False, *, pilot=None):
    guard = gaze.generation_guard()
    import cv2
    threads = cv2.getNumThreads()
    p = independent.OUT / 'units' / d / v
    parent = p/'sealed.json'
    s = read(parent)
    root = independent.OUT/'before_GT.json'
    assert sha(parent)==read(root)['units'][str(p)] and not s['GT_open_attempts']
    path = Path(s['book'])
    assert sha(path)==s['answers_sha']
    requests = defaultdict(list)
    for a in read(path):
        requests[a['frame_id']].append(a)
    target = gaze.PAIRS[d][1]
    bank = gaze.subset_metadata(target,v)['videos'][v]
    frames = defaultdict(list)
    for (f,i),box in zip(bank['observations'],bank['lines'],strict=True):
        frames[f].append(dict(frame_id=f,track_id=i,bbox_xywh=list(map(float,box.split(',')[2:6]))))
    upstream = upstream_functions(relocate(yaml.safe_load(Path('configs/teacher/base_qwen2b.yaml').read_text())['yestrack_source']))
    prompt = yaml.safe_load(Path('configs/teacher/prompts_v1.yaml').read_text())['official_single']
    runs = {}
    variants = {'threads':('DEFAULT_THREADS','ONE_THREAD'),'lk':('DEFAULT_THREADS','PREPARED_LK')}
    versions = variants.get(pilot,('REBUILD','INCREMENT'))
    for version in (versions[::-1] if reverse else versions):
        cv2.setNumThreads(threads if version in ('DEFAULT_THREADS','PREPARED_LK') else 1)
        history=[]
        spec=dict(target=target,video_id=v,image_root=bank['image_root'],observations=history,
                  image_offset=0,extension='.jpg' if target=='SportsMOT' else '.png',
                  delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[target])
        keys=[]
        seconds=0.
        setup=0.
        views=None
        rebuilds=0
        for f,rows in sorted(frames.items()):
            history.extend(rows)
            if f not in requests:
                continue
            start=perf_counter()
            if version=='REBUILD':
                views=PeripheralFovealViews([spec],upstream)
                rebuilds+=len(history)
            else:
                rebuilds+=len(history)-(views.cursor if views is not None else 0)
                if views is None:
                    Index = CausalFovealIndex
                    if version=='PREPARED_LK':
                        from flex_uda.teacher.prepared_causal_lk import PreparedCausalLK
                        Index = PreparedCausalLK
                    views=Index(spec,upstream)
                else:
                    views.extend(spec)
            setup+=perf_counter()-start
            for a in requests[f]:
                images,text,info=views.build_pf_inputs((target,v),f,a['track_id'],a['query_text'],orig_view=a['view'],
                                official_single_prompt=prompt,pf_mode='FACE_V6')
                assert max(info['causal_frames'])<=f
                keys.append([images_sha(images),text,info])
            seconds+=perf_counter()-start
        runs[version]=dict(seconds=seconds,index_seconds=setup,parsed_rows=rebuilds,keys=keys,
                           cv_threads=cv2.getNumThreads())
        if version=='PREPARED_LK':
            runs[version]['reuse']=dict(views.lk_counts)
    cv2.setNumThreads(threads)
    assert not guard
    # Exact equality of pixels, original prompt and complete visual routing
    # metadata is required before repeating live teacher or tracking inference.
    a,b=(r['keys'] for r in runs.values())
    same=sum(x==y for x,y in zip(a,b,strict=True))
    for r in runs.values():
        del r['keys']
    print(d,v,same,s['calls'],runs,flush=True)
    return f'{d}/{v}',dict(runs=runs,expected=s['calls'],matching=same,GT_open_attempts=len(guard),
                          book_sha=sha(path),reference=sha(parent))


def main():
    guard=gaze.generation_guard()
    receipt=OUT/'cpu_comparison.json'
    if receipt.exists():
        old=read(receipt)
        values=old['values']
        assert not old['GT_open_attempts']
    else:
        values={}
    cases=[*cold.WATCH,('C2','0019')]
    jobs=[(d,v,d=='C2') for d,v in cases if f'{d}/{v}' not in values]
    if jobs:
        with ProcessPoolExecutor(len(jobs)) as pool:
            values.update(dict(pool.map(wrap,jobs)))
    assert len(values)==len(cases) and not guard
    passed=all(x['matching']==x['expected'] for x in values.values())
    rows=[]
    for key,x in values.items():
        a,b=(x['runs'][arm] for arm in ('REBUILD','INCREMENT'))
        rows.append([key,x['expected'],x['matching'],a['parsed_rows'],b['parsed_rows'],
                     a['seconds'],b['seconds'],a['seconds']/b['seconds']])
    OUT.mkdir(parents=True,exist_ok=True)
    write(receipt,dict(values=values,parity=passed,GT_open_attempts=0))
    write(REPORT.with_suffix('.json'),dict(values=values,parity=passed,GT_open_attempts=0,
                                          proof=sha(OUT/'cpu_comparison.json')))
    doc='# 三域付费视野的增量索引与像素等价\n\n'
    doc+='比较同一批真实已付费地址的原视野构造。原方法每次重建已看到的框和轨迹，优化方案只追加到当前时刻的观测。保留原裁剪、几何、文本、视野和时序。计时包含 RGB 转换、视野构造和像素 SHA。\n\n'
    doc+=table(['方向与视频','已付费问','像素/提示/元数据一致','原解析行','增量解析行','原构造秒','增量构造秒','子路径提速'],rows)
    doc+=f'\n\n逐条等价{"通过" if passed else "未通过"}。包括三段冻结测速视频及 KITTI 的长视频 0019。KITTI 次序反转。新增 GPU 和教师调用为零，生成读取 GT 为零。这里测量视野构造阶段，从原图到封存的完整速度需要同卡实测。\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')


def paired_pilot(kind):
    cases=(('C2','0005'),('C2','0011'),('C2','0013'),('C2','0019'))
    # Serialize on this host so variants do not compete for OpenCV CPU threads.
    with ProcessPoolExecutor(1) as pool:
        values=dict(pool.map(pilot_trial,[(d,v,kind) for d,v in cases]))
    stem='face_causal_view_threads_20261202' if kind=='threads' else 'face_causal_prepared_lk_20261202'
    output=OUT.with_name(stem)
    output.mkdir(parents=True,exist_ok=True)
    passed=all(v['expected']==v['matching'] for v in values.values())
    checks=[]
    rows=[]
    for label,v in values.items():
        second = 'ONE_THREAD' if kind=='threads' else 'PREPARED_LK'
        a,b=(v['runs'][x] for x in ('DEFAULT_THREADS',second))
        checks.append(b['seconds']<.95*a['seconds'])
        rows.append([label,v['expected'],v['matching'],a['cv_threads'],b['cv_threads'],a['seconds'],b['seconds'],
                     a['seconds']/b['seconds']])
        if kind=='lk':
            c=b['reuse']
            rows[-1].extend([c.get(k,0) for k in ('half_hits','half_new','corner_hits','corner_new')])
    passed=passed and sum(checks)>=3
    data=dict(values=values,passed=passed,GT_open_attempts=0,new_teacher_calls=0,new_GPU=0)
    write(output/'summary.json',data)
    report=REPORT.with_name(stem)
    write(report.with_suffix('.json'),dict(data,proof_sha256=sha(output/'summary.json')))
    title = '因果原图的 OpenCV 线程配对' if kind=='threads' else '因果 LK 的帧级计算复用'
    columns=['方向/视频','真实付费输入','逐项相同','原线程','试验线程','原秒','试验秒','组件提速']
    if kind=='lk':
        columns+=['半尺寸命中','新灰度帧','角点命中','新角点帧']
    report.with_suffix('.md').write_text(
        f'# {title}\n\n'+table(columns,rows)+
        f"\n\n像素、提示与因果元数据按题验证。完整轨迹、原框和顺序保持，速度验收{'通过' if passed else '未通过'}。"
        '本表是 CPU 视野路径，新增教师、GPU 及 GT 访问为零。KITTI 为 DEV。 '
        f'[事前口径]({stem}_PROTOCOL.md)\n',encoding='utf-8')


def pilot_trial(case):
    d,v,kind=case
    return trial(d,v,reverse=v in ('0011','0019'),pilot=kind)


def wrap(args):
    return trial(*args)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    choices=parser.add_mutually_exclusive_group()
    choices.add_argument('--thread-pilot',action='store_true')
    choices.add_argument('--prepared-lk-pilot',action='store_true')
    args=parser.parse_args()
    if args.thread_pilot or args.prepared_lk_pilot:
        paired_pilot('threads' if args.thread_pilot else 'lk')
    else:
        main()
