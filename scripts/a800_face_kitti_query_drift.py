"""Audit what the current-frame spatial correction actually measures."""
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit, logit
from scipy.stats import spearmanr

from flex_uda.active import observation_learning_inputs as pcd_inputs
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.active.joint_observation_inputs import use_verified_local_features
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_kitti_query_refresh import shuffled_delta,side_queries
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_student_refresh import schedule

NAME = 'face_kitti_query_drift_20261203'


def one(u):
    d,v,t,root = full.location(u)
    bank = full.gaze.subset_metadata(t,v)
    video = bank['videos'][v]
    texts = [e['query_text'] for e in bank['episodes']]
    scope = side_queries(texts)
    directions = np.array([a['side'] for a in parse_v4_query_semantics(texts)])[scope]
    e = full.read(root/'inputs.json')
    reference = full.read(root/'sealed.json')
    assert full.sha(root/'inputs.json')==reference['inputs_sha256'] and not reference['GT_open_attempts']
    folder = Path(e['folder'])
    assert full.sha(folder/'margin.npy')==e['files']['margin.npy']
    use_verified_local_features()
    src = pcd_inputs.HISTORY/'features'/t/full.gaze.PAIRS[d][0]/'videos'/v
    assert full.sha(src/'seal.json')==e['live_margin_archive_sha256']
    assert full.sha(src/'margin.npy')==full.read(src/'seal.json')['files_sha256']['margin.npy']
    obs = np.asarray(video['observations'])
    boxes = np.asarray([l.split(',')[2:6] for l in video['lines']],dtype=float)
    with Image.open(Path(video['image_root'])/f'{obs[0,0]:06d}.png') as im:
        width = im.width
    x = ((boxes[:,0]+boxes[:,2]*.5)/width).clip(.05,.95)
    selected = np.isin(obs[:,0],schedule(obs))
    anchors = np.flatnonzero(selected)[full.run.fill_indices(obs,obs[selected])]
    held = np.load(folder/'margin.npy',mmap_mode='r').reshape(len(texts),len(obs))[scope].astype(float)
    dense = np.load(src/'margin.npy',mmap_mode='r').reshape(len(texts),len(obs))[scope].astype(float)
    delta = dense-held
    geo = directions[:,None]*(logit(x[anchors])-logit(x))
    stale = ~selected
    middle = (x>=.5)!=(x[anchors]>=.5)
    flips = (dense>0)!=(held>0)
    wrong = np.empty_like(geo)
    for ix in full.gaze.by_frame(obs).values():
        wrong[:,ix] = shuffled_delta(geo[:,ix],obs[ix,1])
    queries = {e['expression_id']:j for j,e in enumerate(e for e,b in zip(bank['episodes'],scope) if b)}
    rows = {(int(f),int(track)):i for i,(f,track) in enumerate(obs)}
    assert full.sha(root/'answers.json')==reference['answers_sha256']
    y,p = [],[]
    for r in full.read(root/'answers.json'):
        q = queries.get(r['query_id'])
        if q is None:
            continue
        j = rows[r['frame_id'],r['track_id']]
        if selected[j]:
            continue
        assert max(r['causal_frames'])<=r['frame_id']
        y.append(r['probability'])
        p.append(expit([held[q,j],dense[q,j],held[q,j]+geo[q,j],held[q,j]+wrong[q,j]]))
    n = int(stale.sum())
    gains = np.asarray(p)-np.asarray(y)[:,None]
    errors = (gains**2).sum(0).tolist() if len(y) else [0.]*4
    return dict(pair=d,video=v,queries=int(scope.sum()),stale_observations=n,
                crossing=int((stale&middle).sum()),classification_flips=int(flips[:,stale].sum()),
                flips_at_crossing=int(flips[:,stale&middle].sum()),
                corr=float(spearmanr(delta[:,stale].ravel(),geo[:,stale].ravel()).statistic),
                squared_error=errors,paid=len(y),margin_sha256=full.sha(src/'margin.npy'),
                ledger_sha256=reference['answers_sha256'])


def main():
    guard = full.gaze.generation_guard()
    z = full.read(full.OUT/'plan.json')
    results = [one(u) for u in z['cases']]
    assert len(results)==8 and not guard
    p = full.run.PUBLIC/NAME
    full.write(p.with_suffix('.json'),dict(units=results,GT_open_attempts=0,GPU_calls=0,teacher_calls=0))
    p.with_suffix('.md').write_text('\n\n'.join((
        '# 方位刷新修正量和可观测坐标变化',
        '已有两个源的当前和旧锚原始分数、固定 MOT 框及原付费答复。屏幕坐标差按左右符号给当前与旧锚位置换算 logit。'
        '无 GT、新 GPU 或教师。对照将同样的当前坐标差错配给相邻轨迹 ID。'
        '软响应的 Brier 依据已买的教师答复，衡量预测该教师的能力。',
        table(['方向','视频','方位查询','非刷新候选观测','跨中线','原始分数变号','跨中线时变号','分数与位移的秩相关'],
              [[w[k] for k in ('pair','video','queries','stale_observations','crossing','classification_flips','flips_at_crossing','corr')]
               for w in results]),
        table(['方向','视频','使用答复','旧锚 Brier','当前分 Brier','同 ID 坐标差 Brier','错配 Brier'],
              [[w['pair'],w['video'],w['paid'],*[v/w['paid'] if w['paid'] else '—' for v in w['squared_error']]] for w in results]),
        '中线是图像坐标检验点。新研究把参考系与目标位置区分开测量，为后续消费坐标证据提供了可检验的设定。'
        '此处不以图像中线为标签。 [空间参考系研究](https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_Geometrically-Constrained_Agent_for_Spatial_Reasoning_CVPR_2026_paper.pdf)'
    ))+'\n',encoding='utf-8')
    print([(w['pair'],w['video'],w['crossing'],w['corr'],w['paid']) for w in results],flush=True)


if __name__=='__main__':
    main()
