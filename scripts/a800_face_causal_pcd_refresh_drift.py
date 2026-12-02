"""Read the sealed C2 pair and locate the causal hold errors without reading GT."""
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pcd_refresh as run
from scripts.a800_face_measurement_tables import table

NAME = run.NAME+'_DRIFT'


def overlap(x,y):
    bottom = np.maximum(x[:,:2],y[:,:2])
    top = np.minimum(x[:,:2]+x[:,2:],y[:,:2]+y[:,2:])
    i = np.maximum(top-bottom,0).prod(axis=1)
    return i / np.maximum(x[:,2:].prod(axis=1)+y[:,2:].prod(axis=1)-i,1e-9)


def main():
    guard = run.gaze.generation_guard()
    verified = run.PUBLIC/(run.NAME+'.json')
    evidence = run.read(verified)
    sealed = run.OUT/'before_GT.json'
    assert run.sha(sealed)==evidence['before_GT'] and not run.read(sealed)['GT_open_attempts']
    base, held = (run.OUT/m/'units'/run.DIR/'F25' for m in run.VARIANTS)
    pins = {}
    def get(root,name,expected):
        p = root/name
        found = run.sha(p)
        assert found==expected
        pins[str(p)]=found
        return np.load(p)
    original,refreshed = (evidence['values'][v]['source'] for v in run.VARIANTS)
    arrays = (original,refreshed)
    a,b = (Path(x['asset']) for x in arrays)
    obs, anchors = (get(d,'observations.npy',r['hashes']['observations.npy']) for d,r in zip((a,b),arrays))
    parents = run.fill_indices(obs,anchors)
    age = obs[:,0]-anchors[parents,0]
    assert min(age)==0 and max(age)<=3
    first = get(a,'margin.npy',original['hashes']['margin.npy']).reshape(-1,len(obs))
    a_appearance, b_appearance = (run.read(p/'appearance.json') for p in (base,held))
    second = get(held,'held_margin.npy',b_appearance['held_margin']).reshape(first.shape)
    fa,fb = (get(Path(s['asset']),'features.npy',s['hashes']['features.npy']).astype(np.float64)
             for s in (a_appearance,b_appearance))
    qa = np.linalg.norm(fa,axis=1)*np.linalg.norm(fb,axis=1)
    cosine = np.where(qa>0,(fa*fb).sum(axis=1)/np.maximum(qa,1e-15),1.)
    bank = run.gaze.subset_metadata('KITTI-V2','0005')['videos']['0005']
    np.testing.assert_array_equal(obs,bank['observations'])
    rows = np.asarray([line.split(',')[2:6] for line in bank['lines']],dtype=float)
    position = {(int(f),int(t)):i for i,(f,t) in enumerate(obs)}
    prev = np.array([position[int(f),int(t)] for f,t in anchors[parents]])
    iou = overlap(rows,rows[prev])
    changes = ((first>0)!=(second>0)).sum(axis=0)
    drift = np.abs(first-second).mean(axis=0)
    groups = defaultdict(list)
    for i,(delay,fit) in enumerate(zip(age,iou,strict=True)):
        groups[int(delay),'IOU>=.7' if fit>=.7 else 'IOU<.7'].append(i)
    rows = []
    for (age_bin,loc),group in sorted(groups.items()):
        rows.append([age_bin,loc,len(group),int(changes[group].sum()),len(group)*len(first),
                     float(drift[group].mean()),float(np.quantile(cosine[group],.01))])
    disagree = int(np.count_nonzero(first[:,age==0]!=second[:,age==0]))
    assert not guard
    report = run.PUBLIC/NAME
    run.write(report.with_suffix('.json'),dict(source_sha256=run.sha(verified),inputs=pins,slices=rows,
          refreshed_margin_value_differences=disagree,GT_open_attempts=0))
    report.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 因果 PCD 刷新的输入漂移',
        '只读取两臂封存的实际模型输出。按当前观测距最后刷新帧的间隔，以及固定目标框与刷新框的 IoU 分组。'
        '没有新增模型、教师调用或 GT。',
        table(['滞后帧','当前与锚框','候选观测','分数变号','分数总数','分数绝对差均值','PCD 余弦 p01'],rows),
        f'实刷新位置的分数中有 {disagree} 个原始值不同。捕捉到的漂移用于区分真正刷新与持续继承。'
        '评分差不直接归因为 HOTA，因为在线选择的答复地址也可能不同。',
        ' [原图至官评](face_causal_pcd_refresh_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    main()
