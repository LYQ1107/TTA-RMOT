"""Run the established causal source refresh policy through live FACE F25."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path

import numpy as np

from scripts import a800_face_raw_joined as join
from scripts.a800_face_measurement_tables import table

NAME='face_student_refresh_joined_20261202'
OUT=join.OUT.with_name(NAME)
CARDS={'C1':'2','C2':'7','C3':'4'}
MODES=('DENSE','STUDENT4')
MODULE='scripts.a800_face_student_refresh_joined'
read,sha,write=join.read,join.sha,join.write


def fill_indices(all_obs, selected):
    anchors = {}
    output = np.empty(len(all_obs), np.int64)
    measured = {(int(f),int(t)):i for i,(f,t) in enumerate(selected)}
    for i,(frame,track) in enumerate(all_obs):
        track=int(track)
        j=measured.get((int(frame),track))
        if j is not None:
            anchors[track]=j
        output[i]=anchors[track]
    assert np.array_equal(selected[output,1],all_obs[:,1])
    assert np.all(selected[output,0]<=all_obs[:,0])
    return output


def dense_overlay(direction):
    guard=join.gaze.generation_guard()
    root=join.dest_for(direction,'F25')
    seal=root/'source/sealed.json'
    source=read(seal)
    plan=root/'refresh_plan.json'
    assert source['student4'] and sha(plan)==source['refresh_plan_sha256']
    sparse=Path(source['asset'])
    ref=read(join.raw.OUT/'units'/direction/'SOURCE/sealed.json')
    dense=Path(ref['asset'])
    for key in ('observations.npy','metadata.json','index.npy','pcd.npy','margin.npy'):
        assert sha(sparse/key)==source['hashes'][key] and sha(dense/key)==ref['hashes'][key]
    a,b=(read(p/'metadata.json') for p in (dense,sparse))
    assert a['queries']==b['queries']
    qall=len(a['queries'])
    original, chosen=(np.load(p/'observations.npy') for p in (dense,sparse))
    assert np.array_equal(chosen,original[np.isin(original[:,0],read(plan)['frames'])])
    observed=np.isin(original[:,0],read(plan)['frames'])
    x=np.load(dense/'margin.npy',mmap_mode='r').reshape(qall,len(original))
    y=np.load(sparse/'margin.npy',mmap_mode='r').reshape(qall,len(chosen))
    np.testing.assert_array_equal(x[:,observed],y)
    first=int(original[0,0])
    n=int(np.count_nonzero(original[:,0]==first))
    # The original causal ranker only reads this first-frame PCD.
    p0=np.load(dense/'pcd.npy',mmap_mode='r').reshape(qall,len(original),768)
    p1=np.load(sparse/'pcd.npy',mmap_mode='r').reshape(qall,len(chosen),768)
    np.testing.assert_array_equal(p0[:,:n],p1[:,:n])
    held=fill_indices(original,chosen)
    end=len(original)//2
    past=chosen[chosen[:,0]<=original[end-1,0]]
    np.testing.assert_array_equal(held[:end],fill_indices(original[:end],past))
    file=root/'held_margin.npy'
    np.save(file,y[:,held].ravel())
    assert not guard
    write(root/'held_margin_seal.json',dict(file=str(file),margin_sha256=sha(file),source_sha256=sha(seal),
          reference_sha256=sha(dense/'margin.npy'),queries=qall,rows=len(original)*qall,
          observations=len(original),refreshed_observations=len(chosen),GT_open_attempts=0,
          sign_differences=int(np.count_nonzero((y[:,held]>0)!=(x>0)))))
    return file


def run_pair(item):
    i,(d,gpu)=item
    result={}
    for variant in MODES if i%2==0 else MODES[::-1]:
        # Each per-video thread calls the same driver with a unique output root.
        # Stage isolation is provided by the per-direction worker process below.
        join.OUT=OUT/variant
        flags=('--reuse-language',)
        if variant=='STUDENT4':
            flags+=('--student4',)
        paths=join.run_video((0,(d,gpu)),modes=('F25',),source_args=flags,module=MODULE,
                            process_env={'TTA_FACE_REFRESH_VARIANT':variant})
        path,digest=next(iter(paths.items()))
        result[path]=digest
    write(OUT/f'{d}_driver.json',result)
    return result


def launch():
    import subprocess
    import sys
    OUT.mkdir(parents=True,exist_ok=True)

    def worker(d):
        with (OUT/f'{d}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'pair',d],stdout=log,stderr=subprocess.STDOUT,check=True)
        return read(OUT/f'{d}_driver.json')

    with ThreadPoolExecutor(len(CARDS)) as pool:
        paths={p:d for rows in pool.map(worker,CARDS) for p,d in rows.items()}
    assert len(paths)==6
    tasks=[]
    for p,digest in paths.items():
        seal=Path(p)/'sealed.json'
        assert sha(seal)==digest
        row=read(seal)
        assert not row['GT_open_attempts'] and row['teacher']['cache_hits']==0
        variant=Path(p).parts[-4]
        tasks.append(dict(row['task'],method=variant))
    write(OUT/'before_GT.json',dict(units=paths,tasks=tasks,GT_open_attempts=0))


def report():
    p=OUT/'before_GT.json'
    ready=read(p)
    assert not ready['GT_open_attempts'] and len(ready['units'])==6
    official=join.gaze.official_part(p,OUT/'official.json')['official']
    results={}
    for task in ready['tasks']:
        folder=Path(task['folder']).parent
        seal=folder/'sealed.json'
        assert sha(seal)==ready['units'][str(folder)]
        metrics,_,error=join.cold.result([task])
        assert error<=1e-9
        source=read(folder/'source/sealed.json')
        cache=read(Path(source['asset'])/'seal.json')['cache']
        answers=folder/'answers.json'
        receipt=read(seal)
        assert sha(answers)==receipt['answers_sha']
        results.setdefault(task['pair'],{})[task['method']]=dict(metrics=metrics,error=error,
            wall=read(folder/'wall.json'),receipt=receipt,source=source,source_cache=cache,answers=str(answers))
    rows, attribution = [], []
    differences = {}
    passed=True
    for d,arms in sorted(results.items()):
        a,b=(arms[x] for x in MODES)
        ratio=a['wall']['wall_seconds']/b['wall']['wall_seconds']
        delta=b['metrics']['HOTA']-a['metrics']['HOTA']
        calls_a,calls_b=(z['receipt']['calls'] for z in (a,b))
        passed &= ratio>=1.15 and delta>=0 and calls_a==calls_b
        keys=('query_id','frame_id','track_id','view')
        ledger_a,ledger_b=(read(Path(z['answers'])) for z in (a,b))
        addresses=[Counter(tuple(item[k] for k in keys) for item in log) for log in (ledger_a,ledger_b)]
        common=sum((addresses[0]&addresses[1]).values())
        difference=dict(common_addresses=common, dense_addresses=calls_a, sparse_addresses=calls_b,
                        DetA=b['metrics']['DetA']-a['metrics']['DetA'],
                        AssA=b['metrics']['AssA']-a['metrics']['AssA'],
                        dense_backbone=a['source_cache']['backbone_calls'],
                        sparse_backbone=b['source_cache']['backbone_calls'])
        differences[d]=difference
        attribution.append([d, common, difference['dense_backbone'],difference['sparse_backbone'],
                            difference['DetA'],difference['AssA']])
        rows.append([d,CARDS[d],a['source']['frames'],b['source']['frames'],
                     a['wall']['stages']['source'],b['wall']['stages']['source'],a['wall']['wall_seconds'],
                     b['wall']['wall_seconds'],ratio,calls_a,calls_b,a['metrics']['HOTA'],b['metrics']['HOTA'],delta])
    public=join.cold.primary.PUBLIC
    write(public/(NAME+'.json'),dict(seal=sha(p),official=official,results=results,passed=passed,
          paired_differences=differences))
    (public/(NAME+'.md')).write_text('\n\n'.join((
        '# 独立 F25 与学生分帧刷新',
        '统一保留当帧稠密 DINO、同 Qwen 冻结权重、原因果问答。两臂从原图各自启动，'
        '各视频同一 A800 正常共享蒸馏队列。暖机、加载和前缀复算均按原阶段计入。',
        table(['方向','GPU','全量源帧','更新源帧','全源秒','刷新源秒','全端到端秒','刷新端到端秒',
               '倍率','原问答','刷新问答','原 HOTA','刷新 HOTA','差'],rows),
        table(['方向','重合问答地址','稠密 backbone 调用','刷新 backbone 调用','DetA 差','AssA 差'],attribution),
        '刷新可能改变原 F25 将预算用在哪个帧和候选，即使总调用量一致。重合统计按原 q、帧、ID 和视野计算。',
        f'三段共同晋级条件为 {"通过" if passed else "未通过"}。目标数据均为开发集。生成 GT 打开和教师缓存均为零。',
        '[固定定义]('+NAME+'_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('launch','pair','arm','appearance','report'))
    p.add_argument('direction',nargs='?',choices=tuple(CARDS))
    p.add_argument('mode',nargs='?')
    a=p.parse_args()
    if a.action in ('launch','report'):
        globals()[a.action]()
    elif a.action=='pair':
        i=list(CARDS).index(a.direction)
        run_pair((i,(a.direction,CARDS[a.direction])))
    else:
        variant=os.environ['TTA_FACE_REFRESH_VARIANT']
        assert variant in MODES and a.mode=='F25'
        join.OUT=OUT/variant
        if a.action=='appearance':
            join.appearance(a.direction,a.mode)
        else:
            held=dense_overlay(a.direction) if variant=='STUDENT4' else None
            join.arm(a.direction,a.mode,held_margin=held)


if __name__=='__main__':
    main()
