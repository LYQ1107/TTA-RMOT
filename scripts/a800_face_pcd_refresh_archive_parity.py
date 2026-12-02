"""Compare virtual refresh on sealed dense rows to live sparse decode."""
from pathlib import Path

import numpy as np

from scripts import a800_face_causal_pcd_refresh as run
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pcd_refresh_countswap import parent
from scripts.a800_face_student_refresh import schedule

NAME = 'face_pcd_refresh_archive_parity_20261202'


def one(direction):
    guard = run.gaze.generation_guard()
    root = parent(direction)
    registry = root/'before_GT.json'
    manifest = run.read(registry)
    assert not manifest['GT_open_attempts']
    pins = {str(registry):run.sha(registry)}
    paths = [root/v/'units'/direction/'F25' for v in run.VARIANTS]
    features = []
    for path in paths:
        s = path/'sealed.json'
        source, appearance = (path/r for r in ('source/sealed.json','appearance.json'))
        clock = run.read(path/'wall.json')
        assert clock['unit']==manifest['units'][str(path)]==run.sha(s)
        assert run.sha(source)==clock['fresh_source'] and run.sha(appearance)==clock['fresh_appearance']
        pins.update({str(source):run.sha(source),str(appearance):run.sha(appearance)})
        features.append((run.read(source),run.read(appearance)))

    def check(path,expected):
        sha = run.sha(path)
        assert sha==expected
        pins[str(path)] = sha
        return np.load(path,mmap_mode='r')

    def feature(index,name):
        _,f = features[index]
        return check(Path(f['asset'])/name,f['hashes'][name])

    src,f = features[0]
    obs = feature(0,'observations.npy')
    np.testing.assert_array_equal(obs,feature(1,'observations.npy'))
    chosen = obs[np.isin(obs[:,0],schedule(obs))]
    sparse = features[1][0]
    np.testing.assert_array_equal(chosen,check(Path(sparse['asset'])/'observations.npy',sparse['hashes']['observations.npy']))
    loc = {(int(f),int(track)):i for i,(f,track) in enumerate(obs)}
    anchors = np.array([loc[int(f),int(track)] for f,track in chosen])
    indexed = run.fill_indices(obs,chosen)
    mid = obs[:,0] <= np.median(obs[:,0])
    shrunk = obs[mid]
    prefix = shrunk[np.isin(shrunk[:,0],schedule(shrunk))]
    np.testing.assert_array_equal(indexed[mid],run.fill_indices(shrunk,prefix))
    native = check(Path(src['asset'])/'margin.npy',src['hashes']['margin.npy']).reshape(-1,len(obs))
    statistics = {}
    arrays = {
        'margin':(native[:,anchors[indexed]].ravel(),check(paths[1]/'held_margin.npy',features[1][1]['held_margin'])),
        'PCD_mean':(feature(0,'features.npy')[anchors[indexed]],feature(1,'features.npy')),
        'valid':(feature(0,'valid.npy')[anchors[indexed]],feature(1,'valid.npy')),
    }
    for name,(a,b) in arrays.items():
        assert a.dtype==b.dtype and a.shape==b.shape
        statistics[name] = dict(values=int(a.size),changed=int(np.count_nonzero(a!=b)),
                                maximum_abs_error=float(np.max(np.abs(a.astype(np.float64)-b))),
                                exact=a.tobytes()==b.tobytes())
    assert not guard
    return dict(statistics=statistics,inputs=pins,observations=len(obs),anchors=len(chosen),GT_open_attempts=0)


def main():
    rows,values = [],{}
    for d in ('C1','C2','C3'):
        values[d] = one(d)
        for k,s in values[d]['statistics'].items():
            rows.append([d,k,s['values'],s['changed'],f'{s["maximum_abs_error"]:.9g}',s['exact']])
    passed = all(s['exact'] for r in values.values() for s in r['statistics'].values())
    p = run.PUBLIC/NAME
    run.write(p.with_suffix('.json'),dict(values=values,passed=passed,GPU_calls=0,teacher_calls=0,GT_open_attempts=0))
    p.with_suffix('.md').write_text('\n\n'.join((
        '# 从密集封存档恢复稀疏原图输入',
        '三段实际冻结模型的密集输出只在当前或过去的固定刷新时刻作为锚。身份未改变，截断前缀一致。'
        '没有执行模型、教师或 GT。逐项和真正从原图稀疏解码的数组比较。',
        table(['方向','输入','元素数','数值不同','最大误差','逐字节一致'],rows),
        f'三域输入等价验收 {passed}。封存档重建专用于精度扩展，墙钟仍来自冷启动。',
        f'[预注册]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(passed,rows,flush=True)


if __name__=='__main__':
    main()
