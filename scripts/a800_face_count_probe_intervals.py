"""Paired uncertainty for count estimation, keeping clips and simulation seeds correlated."""
from collections import defaultdict
import numpy as np
from scripts.a800_face_probability_sampling_double import OUT, SINGLE, MODES, PREVIOUS
from scripts.a800_face_probability_sampling import PAIRS, SEEDS, INVENTORY, PUBLIC, inputs, checked, read, json_rows, file_sha, atomic_json, table


def main():
    for d in (SINGLE,OUT):
        s=read(d/'before_eval.json')
        assert all(file_sha(d/(p+'.npz'))==h for p,h in s['units'].items())
    records={r['list_id']:r for r in inputs()}
    labels={r['list_id']:r for r in json_rows(checked(read(checked(read(INVENTORY)['post_search_GT_labels_seal']))['labels']))}
    result={};report=[]
    names=['同帧学权−同帧固定','同帧学权−逐帧单问固定','逐帧单问学权−逐帧单问固定']
    for p in PAIRS:
        with np.load(OUT/(p+'.npz')) as f:
            ids=f['ids'];d=f['estimates'][:,[MODES.index(m) for m in ('LEARNED','HALF')]]
        with np.load(SINGLE/(p+'.npz')) as f:
            np.testing.assert_array_equal(ids,f['ids']);s=f['estimates'][:,[PREVIOUS.index(m) for m in ('LEARNED','HALF')]]
        e=np.concatenate((d,s),axis=1);cells=defaultdict(list)
        for i,lid in enumerate(ids):
            v=records[lid]['video']
            group=v.split('_c')[0] if p in ('C3','C4') else v
            cells[group].append(i)
        ci=None
        g=np.array([labels[idx]['g'] for idx in ids])
        values=e-g[:,None,None]
        ss=np.array([(values[ix]**2).sum(0) for ix in cells.values()])
        n=np.array([len(ix) for ix in cells.values()])
        def deltas(counts):
            rmse=np.sqrt(np.einsum('bi,imk->bmk',counts,ss)/(counts@n)[:,None,None]).mean(2)
            return rmse[:,[0,0,2]]-rmse[:,[1,3,3]]
        point=deltas(np.ones((1,len(cells))))[0]
        if p not in ('C2','C5'):
            rand=np.random.RandomState(0).randint(len(n),size=(2000,len(n)))
            weights=np.eye(len(n))[rand].sum(1)
            ci=np.quantile(deltas(weights),[.025,.975],axis=0).T.tolist()
        result[p]=dict(videos=n.tolist(),raw_videos=list(cells),differences=point.tolist(),intervals=ci)
        for i,name in enumerate(names):
            report.append([p,len(cells),name,point[i],'点估计' if ci is None else '[%.3f, %.3f]'%tuple(ci[i])])
    name='face_count_probe_intervals_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=result,comparisons=names,draws=2000,seed=0))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 相同原视频上的配对不确定性',
        table(['方向','原视频数','比较','GT 数量 RMSE 差','原视频聚类 95% 区间'],report),
        '保留每个源视频的全部句子、帧和 16 条模拟流；Sports 同一场原视频的多个剪辑同进同出。每次重采样先按每条模拟流独立算 RMSE 再求平均。KITTI 仅给点估计。负差说明表中左项较好。各来源视频数较少，区间描述该开发探针的不确定性。'])+'\n')


if __name__=='__main__':main()
