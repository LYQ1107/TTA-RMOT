"""Measure C2 source arithmetic drift on the original images and same A800."""
from pathlib import Path

import numpy as np

from scripts import a800_face_raw_source_pairs as pairs
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_observable_clock import by_frame
from flex_tta.runtime.pf_receipts import atomic_json, file_sha

NAME = 'face_source_tf32_20261202'


def compare(a,b):
    assert not a['source_tf32'] and b['source_tf32'] and a['physical_gpu']==b['physical_gpu']
    assert not any(a['inference_math'].values()) and all(b['inference_math'].values())
    original,updated = Path(a['asset']),Path(b['asset'])
    for root,trial in ((original,a),(updated,b)):
        assert all(file_sha(root/k)==h for k,h in trial['hashes'].items())
    observations = np.load(original/'observations.npy')
    np.testing.assert_array_equal(observations,np.load(updated/'observations.npy'))
    n = len(observations)
    first,last = (np.load(p/'margin.npy').reshape(-1,n) for p in (original,updated))
    assert first.shape==last.shape and np.isfinite(last).all()
    changes = int(np.count_nonzero((first>0)!=(last>0)))
    drift = np.abs(first-last)
    wrong, ranklists = 0,0
    for idx in by_frame(observations).values():
        if len(idx)>1:
            wrong += int(np.count_nonzero(np.argmax(first[:,idx],axis=1)!=np.argmax(last[:,idx],axis=1)))
            ranklists += len(first)
    pcd = [np.load(path/'pcd.npy',mmap_mode='r').reshape(len(first),n,768) for path in (original,updated)]
    similarities = []
    for start in range(0,n,32):
        x,y = (arr[:,start:start+32].mean(axis=0,dtype=np.float64) for arr in pcd)
        nx,ny = np.linalg.norm(x,axis=1),np.linalg.norm(y,axis=1)
        cosine = (x*y).sum(axis=1)/np.maximum(nx*ny,1e-15)
        similarities.extend(np.where((nx==0)&(ny==0),1.,cosine))
    return dict(rows=first.size,sign_changes=changes,sign_change_fraction=changes/first.size,
                changes_top1=wrong,ranklists=ranklists,top1_agreement=1-wrong/ranklists,
                margin_abs_max=float(drift.max()),margin_abs_p99=float(np.quantile(drift,.99)),
                pcd_mean_cosine_p01=float(np.quantile(similarities,.01)))


def main():
    first_attempt = pairs.OUT.with_name(NAME)/'C2'/'1_source_tf32'/'sealed.json'
    out = pairs.OUT.with_name(NAME+'_confirmed')
    out.mkdir(exist_ok=True)
    card = pairs.card_status('0')
    assert not card['jobs'] and card['free_mib']>=45*1024
    _, trials = pairs.run(out,('C2','0005','0',('graph_visual','source_tf32')))
    a,b = trials
    accuracy = compare(a,b)
    seconds = a['subprocess_seconds']-b['subprocess_seconds']
    passed = bool(seconds>=13.2 and accuracy['sign_change_fraction']<=.001 and accuracy['top1_agreement']>=.995
                  and accuracy['pcd_mean_cosine_p01']>=.999)
    p = PUBLIC/NAME
    invalid = dict(path=str(first_attempt),sha256=file_sha(first_attempt)) if first_attempt.exists() else None
    atomic_json(p.with_suffix('.json'),dict(trials=trials,accuracy_proxy=accuracy,component_saved_seconds=seconds,
                                           passed=passed,GT_open_attempts=0,teacher_calls=0,invalid_initial_run=invalid))
    p.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 冻结源 TF32 组件精度与速度',
        '同一 A800、同一 DEV 视频、完整候选及同一 checkpoint。只改变内部矩阵乘和卷积的允许精度。',
        table(['原秒','TF32 秒','节省秒','源分符号翻转','受比较行','帧内首位相同率','平均 PCD 余弦 p01'],
              [[a['subprocess_seconds'],b['subprocess_seconds'],seconds,accuracy['sign_changes'],accuracy['rows'],
                accuracy['top1_agreement'],accuracy['pcd_mean_cosine_p01']]]),
        f'预登记组件晋级为 {passed}。本试验只测冻结源，官方 HOTA 和完整端到端仍以独立实测为准。'
        '原文件保留，候选框、时间及索引逐字节一致。',
        '初次试跑在加载模型之前设置 TF32，加载器随后重置为 FP32。初次两臂保留在原目录。'
        '本次设置移到模型加载后，并核对导出首尾的真实运行标志。',
        '[事前登记](face_source_tf32_20261202_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print('component gate',passed,accuracy,flush=True)


if __name__=='__main__':
    main()
