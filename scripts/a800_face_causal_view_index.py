"""Compare original per-batch view rebuilds and an append-only causal index."""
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


def trial(d, v, reverse=False):
    guard = gaze.generation_guard()
    import cv2
    cv2.setNumThreads(1)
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
    for version in ('INCREMENT','REBUILD') if reverse else ('REBUILD','INCREMENT'):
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
                    views=CausalFovealIndex(spec,upstream)
                else:
                    views.extend(spec)
            setup+=perf_counter()-start
            for a in requests[f]:
                images,text,info=views.build_pf_inputs((target,v),f,a['track_id'],a['query_text'],orig_view=a['view'],
                                official_single_prompt=prompt,pf_mode='FACE_V6')
                assert max(info['causal_frames'])<=f
                keys.append([images_sha(images),text,info])
            seconds+=perf_counter()-start
        runs[version]=dict(seconds=seconds,index_seconds=setup,parsed_rows=rebuilds,keys=keys)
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


def wrap(args):
    return trial(*args)


if __name__=='__main__':
    main()
