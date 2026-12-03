"""Read out relative identity evidence from same-scene correct and swapped crop assignments."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logit

from scripts import a800_face_branched_region as panel
from scripts.a800_face_measurement_tables import table

NAME=panel.NAME+'_CONTRAST'
MODES=('TWO_SINGLE','LARGE','OPEN','CROP_CONTRAST','FUSED')


def scores(arms,ids):
    odds=lambda a:logit(np.clip(arms[a]['p'],1e-6,1-1e-6))
    large=odds('LARGE')
    contrast=(large-odds('SWAP'))/2
    values=dict(TWO_SINGLE=odds('TWO_SINGLE'),LARGE=large,OPEN=odds('OPEN'),
                CROP_CONTRAST=contrast,FUSED=large+contrast)
    return {a:np.lexsort((ids,-large if a in ('CROP_CONTRAST','FUSED') else -val,-val)) for a,val in values.items()}


def contract():
    args={'TWO_SINGLE':{'p':[.7,.8]},'LARGE':{'p':[.7,.8]},'OPEN':{'p':[.4,.6]},'SWAP':{'p':[.3,.9]}}
    a=scores(args,[5,3])
    assert a['LARGE'][0]==1 and a['CROP_CONTRAST'][0]==0 and a['FUSED'][0]==0
    for key in args:
        args[key]['p'].reverse()
    b=scores(args,[3,5])
    assert all(a[x][0]==1-b[x][0] for x in MODES)


def measure(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    p=Path(f)
    d,v=p.parent.parent.name,p.parent.name
    row=panel.read(p)
    assert panel.sha(p)==h and not row['GT_open_attempts']
    input_file=p.with_name('rows.json')
    assert panel.sha(input_file)==row['rows_sha']
    target=panel.gaze.PAIRS[d][1]
    if not row['n']:
        return d,v,[]
    md=panel.gaze.subset_metadata(target,v)
    y=truth(md,target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    seen=[]
    for sample in panel.read(input_file):
        cols=sample['columns']
        tracks=sample['tracks']
        assert obs[cols].tolist()==[[sample['frame'],k] for k in tracks]
        lab=y[sample['query'],cols]
        n=int(lab.sum())
        k=sum(sample['prior'])
        row=scores(sample['arms'],tracks)
        status=dict(mixed=n==1,empty=n==0,double=n==2,count=k)
        best={a:int(lab[ix[0]]) for a,ix in row.items()}
        fixed={a:int(lab[ix[:k]].sum()) for a,ix in row.items()}
        seen.append((status,best,fixed))
    return d,v,seen


def main():
    contract()
    source=panel.OUT/'before_GT.json'
    z=panel.read(source)
    assert not z['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        measured=list(pool.map(measure,z['units'].items()))
    groups=defaultdict(Counter)
    for d,v,rows in measured:
        key=panel.archive.recording(v) if d in ('C3','C4') else v
        for status,rank,fixed in rows:
            t=groups[d,key]
            t.update(dict(n=1,**status))
            if status['mixed']:
                t.update({f'mixed_{a}':n for a,n in rank.items()})
            t.update({f'fixed_{a}':n for a,n in fixed.items()})
    result,rows={},[]
    for d in sorted(panel.gaze.PAIRS):
        cluster=[r for (name,_),r in groups.items() if name==d]
        totals=sum(cluster,Counter())
        vals={}
        bootstrap=np.random.RandomState(0).randint(len(cluster),size=(2000,len(cluster)))
        for a in MODES:
            n=totals[f'mixed_{a}']
            diff=n-totals['mixed_TWO_SINGLE']
            intervals=None
            if d not in ('C2','C5'):
                matched=np.array([[r[f'mixed_{a}']-r['mixed_TWO_SINGLE'],r['mixed']] for r in cluster])
                k,den=matched[bootstrap].sum(1).T
                intervals=np.quantile(k[den>0]/den[den>0],[.025,.975]).tolist()
            vals[a]=dict(mixed_n=totals['mixed'],correct=n,fixed_n=totals['count'],fixed=totals[f'fixed_{a}'],
                         relative=diff/max(1,totals['mixed']),interval=intervals)
            rows.append([d,a,n,totals['mixed'],n/max(1,totals['mixed']),vals[a]['relative'],totals[f'fixed_{a}'],
                         intervals if intervals is not None else '点估计'])
        result[d]=vals
    p=panel.PUBLIC/NAME
    panel.write(p.with_suffix('.json'),dict(scores=result,source=panel.sha(source),additional_teacher_calls=0,
                  existing_two_pass_visual=388,manifest=panel.sha(panel.PUBLIC/(NAME+'_PROTOCOL.md'))))
    p.with_suffix('.md').write_text('\n\n'.join([
       '# 同图交换特写的相对证据',
       '同一份实拍答复，仅用正确与交换两种候选特写访问方式构造相对排序。计算原名单固定人数，以及确有一个真目标时的排名。',
       table(['方向','读出','排首位真','恰一真组','正确率','对独立单问','固定人数命中','95% CI'],rows),
       '诊断使用两次实际面板计算，合计 388 视觉 token，不额外运行教师。对比数值不提供数量或存在性校准。',
       f'[预登记]({NAME}_PROTOCOL.md) · [结果及输入哈希]({NAME}.json)'])+'\n')
    print('CONTRAST',{d:tuple(round(x[a]['relative'],4) for a in ('CROP_CONTRAST','FUSED')) for d,x in result.items()},flush=True)


if __name__=='__main__':
    main()
