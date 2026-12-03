"""Relax only the two-second eligibility horizon on the immutable schedules."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_survival_debit as trial

NAME = trial.NAME+'_EXTENDED'
OUT = trial.OUT/'extended'
gaze, read, sha, write = trial.gaze, trial.read, trial.sha, trial.write


def freeze(item):
    guard = gaze.generation_guard()
    p,h = item
    f = Path(p)
    assert sha(f)==h
    r = read(f)
    source = Path(r['source'])
    assert not r['GT_open_attempts'] and sha(source)==r['source_sha']
    original = read(source)
    d,v,_,target,_,obs,base,_ = trial.clock.bank(original['unit'])
    fps = trial.clock.FPS[target]
    paid = original['paid']
    cutframe = original['cut']
    cut = obs[:,0]<=cutframe
    truncated = [x for x in paid if x[0]<=cutframe]
    horizon = int(obs[-1,0]-obs[0,0]+1)
    npz = f.with_name('scope.npz')
    assert sha(npz)==r['scope']
    masks={}
    with np.load(npz) as old:
        for mode,anchors in r['anchors'].items():
            long = trial.spread(obs,base,paid,anchors,fps,hold_frames=horizon)
            prefix = trial.spread(obs[cut],base[:,cut],truncated,
                                  [a for a in anchors if a[1]<=cutframe],fps,hold_frames=horizon)
            np.testing.assert_array_equal(long[:,cut],prefix)
            assert not (np.unpackbits(old[mode],axis=1,count=base.shape[1]).astype(bool)&~long).any()
            masks[mode]=np.packbits(long,axis=1)
    folder = OUT/d/v
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/'scope.npz'
    np.savez_compressed(path,**masks)
    assert not guard and not original['GT_open_attempts']
    manifest = folder/'extended.json'
    write(manifest,dict(input=p,input_sha=h,scope=sha(path),GT_open_attempts=0))
    return str(manifest),sha(manifest)


def generate():
    source=trial.OUT/'before_GT.json'
    z=read(source)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    with ProcessPoolExecutor(10) as pool:
        entries=dict(pool.map(freeze,z['units'].items()))
    write(OUT/'before_GT.json',dict(units=entries,source=sha(source),GT_open_attempts=0))
    print('SEALED extended scope',len(entries),flush=True)


def audit(item):
    p,h=item
    f=Path(p)
    assert sha(f)==h
    m=read(f)
    assert not m['GT_open_attempts']
    return trial.audit((m['input'],m['input_sha']),(f.with_name('scope.npz'),m['scope']))


def evaluate():
    marker=OUT/'before_GT.json'
    z=read(marker)
    before=trial.OUT/'before_GT.json'
    assert not z['GT_open_attempts'] and z['source']==sha(before)
    short=read(trial.PUBLIC/f'{trial.NAME}.json')
    assert short['source']==sha(before)
    with ProcessPoolExecutor(12) as pool:
        measurements=list(pool.map(audit,z['units'].items()))
    results={}
    display=[]
    for d in gaze.PAIRS:
        chosen=[x for direction,_,x in measurements if direction==d]
        results[d]={}
        for mode in trial.ARMS:
            x=[t['rows'][mode] for t in chosen]
            capacity=trial.hota(np.sum([r['upper'] for r in x],axis=0))
            counts=Counter()
            for r in x:
                counts.update(r['reach'])
            base=short['results'][d][mode]
            change=capacity-base['upper']
            assert change>=-1e-8
            display.append([d,mode,counts['support'],counts['adds'],counts['drops'],base['upper'],
                            capacity,change,base['relative']+change])
            results[d][mode]=dict(upper=capacity,delta=change,relative=base['relative']+change,reach=dict(counts))
    macro={a:mean(x[a]['relative'] for x in results.values()) for a in trial.ARMS}
    file=trial.PUBLIC/NAME
    write(file.with_suffix('.json'),dict(source=sha(marker),results=results,macro=macro,oracle_only=True,units=measurements))
    file.with_suffix('.md').write_text('\n\n'.join((
        '# 移除两秒时限后的换问容量',
        '【ORACLE，仅诊断】148 单元、3,506 表达和原 14,038 个槽。所有提名保持原样，仅放宽同轨连续可改时长。'
        '全量前缀一致且生成 GT 打开为零。上界保留了被撤原证据的其它作用。',
        trial.table(['方向','计划','可改行','真补入','真删除','两秒上界','延长上界','时限收益','延长上界减满额单框'],display),
        '六向延长上界相对单框为 '+ '、'.join(f'{a} {g:+.6f}' for a,g in macro.items())+' HOTA。',
        f'[登记]({NAME}_PROTOCOL.md) · [两秒结果]({trial.NAME}.md)',
    ))+'\n',encoding='utf-8')
    print('extended',macro,flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('generate','evaluate'))
    globals()[cli.parse_args().phase]()
