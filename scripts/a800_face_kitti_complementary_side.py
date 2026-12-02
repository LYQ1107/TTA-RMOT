"""Apply explicit current-frame position only to new two-channel admissions."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_complementary_recall as recall
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_complementary_side_20261202'
OUT = recall.OUT.with_name(NAME)
REPORT = recall.REPORT.with_name(NAME)
gaze,read,write,sha = recall.gaze,recall.read,recall.write,recall.sha
ARMS = ('SIDE','SHAM')
BOOKS = ('ORIGINAL','STATIC')


def cue(text):
    semantic = recall.signed.describe(text)
    if semantic is None:
        return None
    spoken = {x for m in recall.signed.EXPLICIT.findall(text.lower()) for x in m if x}
    possible = [q for q in ('left','right') if 'position:'+q in semantic]
    if len(possible)!=1 or spoken!=set(possible):
        return None
    return int(possible[0]=='right')


def project(base, additions, half, directions, invert=False):
    veto = np.zeros_like(additions)
    for i,value in enumerate(directions):
        if value is None:
            continue
        veto[i]=half==(value if invert else 1-value)
    return base | (additions & ~veto)


def contract():
    assert cue('white cars on the left')==0 and cue('cars moving on the right')==1
    assert cue('cars moving right') is None
    a=np.array([[True,False,False],[False,False,False]])
    z=np.array([[False,True,True],[True,True,True]])
    real = project(a,z,np.array([1,0,-1]),[0,1])
    np.testing.assert_array_equal(real,[[True,True,True],[True,False,True]])
    assert np.all(real[a])
    print('PASS source membership protection, one-sided known evidence, literal position',flush=True)


def one(job):
    guard = gaze.generation_guard()
    book,folder,key = job
    p = Path(folder)/'sealed.json'
    assert sha(p)==key
    d,v = p.parent.parts[-2:]
    row = read(p)
    assert not row['GT_open_attempts']
    md = gaze.subset_metadata('KITTI-V2',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as image:
        center = image.width/2
    boxes = np.array([r.split(',')[2:6] for r in bank['lines']],float)
    half = np.where(boxes[:,0]+boxes[:,2]<=center,0,np.where(boxes[:,0]>=center,1,-1))
    pure=list(map(cue,[e['query_text'] for e in md['episodes']]))
    parent = row['parent']
    raw = next(x for x in row['tasks'] if x['method']=='UNION')
    base = gaze.mask_from_seal(Path(parent['folder']),md)
    expanded = gaze.mask_from_seal(Path(raw['folder']),md)
    assert not (base&~expanded).any()
    extras = expanded&~base
    halfway = obs[:,0] <= (obs[:,0].max()+obs[:,0].min())//2
    root = OUT/book/d/v
    tasks=[]
    for name in ARMS:
        value=project(base,extras,half,pure,invert=name=='SHAM')
        small=project(base[:,halfway],extras[:,halfway],half[halfway],pure,invert=name=='SHAM')
        np.testing.assert_array_equal(value[:,halfway],small)
        assert not (value&~expanded).any() and value[base].all()
        output=root/name
        gaze.seal_mask(output,md,value.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=f'{book}_{name}',GT_open_attempts=len(guard))
        gaze.verify_predictions(output)
        tasks.append(dict(pair=d,video=v,method=f'{book}_{name}',folder=str(output)))
    assert not guard
    seal=root/'sealed.json'
    write(seal,dict(book=book,pair=d,video=v,tasks=tasks,union=dict(raw,method=f'{book}_UNION'),
                    source=key,GT_open_attempts=0))
    return str(root),sha(seal)


def generate():
    guard = gaze.generation_guard()
    jobs = []
    for name in BOOKS:
        folder=recall.OUT if name=='ORIGINAL' else recall.OUT.with_name(recall.OUT.name+'_static')
        m=read(folder/'before_GT.json')
        assert not m['GT_open_attempts'] and len(m['units'])==8
        jobs.extend((name,p,h) for p,h in m['units'].items())
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(one,jobs))
    tasks=[t for f in units for t in read(Path(f)/'sealed.json')['tasks']]
    assert not guard and len(units)==16 and len(tasks)==32
    write(OUT/'before_GT.json',dict(units=units,tasks=tasks,GT_open_attempts=0))


def offline(item):
    from scripts.a800_face_proxy_risk import truth

    folder,key=item
    p=Path(folder)/'sealed.json'
    assert sha(p)==key
    o=read(p)
    assert not o['GT_open_attempts']
    d,v=o['pair'],o['video']
    md=gaze.subset_metadata('KITTI-V2',v)
    y=truth(md,'KITTI-V2',v)
    before=gaze.mask_from_seal(Path(o['union']['folder']),md)
    removed = {}
    for t in o['tasks']:
        kept=gaze.mask_from_seal(Path(t['folder']),md)
        drop=before&~kept
        removed[t['method']]=dict(tp=int((drop&y).sum()),fp=int((drop&~y).sum()))
    return dict(pair=d,video=v,book=o['book'],drop=removed,union=o['union'])


def evaluate():
    b=OUT/'before_GT.json'
    m=read(b)
    assert not m['GT_open_attempts'] and len(m['tasks'])==32
    official=gaze.official_part(b,OUT/'official.json')['official']
    with ProcessPoolExecutor(8) as pool:
        units=list(pool.map(offline,m['units'].items()))
    tasks=[*m['tasks'],*(x['union'] for x in units)]
    rows,all_results = [],{}
    for book in BOOKS:
        all_results[book]={}
        for d in ('C2','C5'):
            values={}
            for arm in ('UNION',*ARMS):
                full=f'{book}_{arm}'
                positions=[x for x in tasks if x['pair']==d and x['method']==full]
                assert len(positions)==4
                metrics,_,error=recall.p.result(positions)
                assert error==0
                agg=Counter()
                for u in units:
                    if u['pair']==d and u['book']==book:
                        agg.update(u['drop'].get(full,{}))
                rows.append([book,d,arm,*[metrics[k] for k in ('HOTA','DetA','AssA','TP50','FP50')],agg['tp'],agg['fp']])
                values[arm]=metrics
            x,u,sham=(values[k] for k in ('SIDE','UNION','SHAM'))
            passed=all(x[k]>=u[k] for k in ('HOTA','AssA','TP50')) and x['HOTA']>sham['HOTA']
            all_results[book][d]=dict(values=values,passed=passed)
    gate=all(r['passed'] for v in all_results.values() for r in v.values())
    reference=REPORT.with_name('face_route1_fair_synthesis_20261202.json')
    per={}
    for d,row in read(reference)['results']['F25'].items():
        base=row['primary']['HOTA']
        new=all_results['ORIGINAL'].get(d,{}).get('values',{}).get('SIDE',{}).get('HOTA',base)
        per[d]=dict(F25=base,HOTA=new,delta=new-base,
                    vs_single_full=new-row['full']['SINGLE_SOFT_KD']['HOTA'],
                    vs_best_full=new-max(x['HOTA'] for x in row['full'].values()),
                    vs_best_same=new-max(x['HOTA'] for x in row['same'].values()))
    macro={key:mean(v[key] for v in per.values()) for key in per['C1']}
    composition=dict(macro=macro,directions=per,reference_sha256=sha(reference))
    write(REPORT.with_suffix('.json'),dict(scores=all_results,gate=gate,official=official,units=units,
                                          source=sha(b),GT_open_attempts=0,new_calls=0,new_GPU=0,
                                          composition=composition))
    text=(
        '# 赋予新补入行的方位反证\n\n'+
        f"两套付费选址的复现判据{'通过' if gate else '未通过'}。同一候选、原身份证据与预算。\n\n"+
        table(['账本','方向','策略','HOTA','DetA','AssA','官评 TP50','官评 FP50','去掉真行','去掉误选'],rows)+
        '\n\n全部预测独立封存再评测。新增教师、GPU、生成 GT 打开均为零。'
        'KITTI 四录像为 DEV。 [事前口径](face_kitti_complementary_side_20261202_PROTOCOL.md)\n')
    text+='\n六方向组合使用原选址和同原 25% 答复量，复评八个方向–视频。其余 140 个引用封存的 F25。\n\n'
    text+=table(['方向','原 F25','本轮组合','差','满额单框差','最强满额差','最强同调用差'],
                [[d,*m.values()] for d,m in (*per.items(),('宏平均',macro))])+'\n'
    REPORT.with_suffix('.md').write_text(text,encoding='utf-8')
    print('gate',gate,rows,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
