"""Disentangle type, side, and within-side recognition using only sealed experiment inputs."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_student_mirror as study
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_proxy_risk import truth

OUT = study.OUT
REPORT = study.REPORT.with_name(study.NAME+'_ATTRIBUTION')
PROTOCOL = REPORT.with_name(REPORT.name+'_PROTOCOL.md')
read, write, sha = study.read, study.write, study.sha
GROUPS = ('SAME_CLASS_SIDE','SAME_CLASS_OTHER_SIDE','OTHER_CLASS')
VIEWS = ('RAW','MIRROR','IMAGE_ONLY','MIX_MIRROR')


def credit(a):
    return .5 + .5*np.sign(a)


def one(entry):
    name,h=entry
    p=Path(name)
    assert sha(p)==h
    d,v=p.parts[-3:-1]
    saved=read(p)
    job=read(OUT/'plan.json')['units'][f'{d}/{v}']
    assert saved['file_sha256']==sha(p.with_name('margin.npz')) and not saved['GT_open_attempts']
    base=Path(job['path'])
    assert sha(base)==job['input_sha']
    old=read(base)
    _,_,_,_,meta,obs,_,margin=study.common.archive.bank(old['unit'])
    with np.load(p.with_name('margin.npz')) as z:
        qs=z['chosen']
        np.testing.assert_array_equal(obs,z['obs'])
        a,b=z['MIRROR'],z['IMAGE_ONLY']
        width=int(z['width'])
    kind,side=np.asarray([job['text'][str(q)][:2] for q in qs]).T
    types,_=study.typed_candidates(meta['videos'][v])
    xy=np.asarray([r.split(',')[2:6] for r in meta['videos'][v]['lines']],dtype=float)
    horizontal=np.sign(xy[:,0]+.5*xy[:,2]-width*.5)
    labels=truth(meta,study.TARGET,v)[qs]
    source_scores=margin[qs]
    qindex={int(q):i for i,q in enumerate(qs)}
    events=defaultdict(lambda:defaultdict(list))
    for f,q,t,_,score in old['paid']:
        if q in qindex:
            events[f][qindex[q]].append((t,score))
    rows={k:Counter() for k in GROUPS}
    witness=Counter()
    for f,ix in study.gaze.by_frame(obs).items():
        if len(ix)<2:
            continue
        y=labels[:,ix]
        distinct=y[:,:,None]&~y[:,None,:]
        if not distinct.any():
            continue
        genuine=kind[:,None]==types[ix]
        side_ok=side[:,None]==horizontal[ix]
        same_class=genuine[:,:,None]&genuine[:,None,:]
        inside_side=side_ok[:,:,None]&side_ok[:,None,:]
        distributions=(same_class&inside_side,same_class&~inside_side,~same_class)
        raw, correct, wrong = [study.frame_ranks(m[:,ix]) for m in (source_scores,a,b)]
        fusion=.5*(raw+correct)
        score=[raw,correct,wrong,fusion]
        for label, validity in zip(GROUPS,distributions,strict=True):
            pairs=distinct&validity
            indices=np.nonzero(pairs)
            summary=rows[label]
            n=len(indices[0])
            summary['pairs']+=n
            if not n:
                continue
            i,pos,neg=indices
            for arm, m in zip(VIEWS,score,strict=True):
                summary[arm]+=float(credit(m[i,pos]-m[i,neg]).sum())
        position={int(t):i for i,t in enumerate(obs[ix,1])}
        correct_half = genuine & side_ok
        for q,calls in events.get(f,{}).items():
            if len(calls)<2:
                continue
            selected=[(position[t],p) for t,p in calls if t in position and correct_half[q,position[t]]]
            yes=[(i,p) for i,p in selected if y[q,i]]
            no=[(i,p) for i,p in selected if not y[q,i]]
            for i,p1 in yes:
                for j,p0 in no:
                    witness.update(pairs=1, QWEN=float(credit(p1-p0)))
                    for arm,m in zip(VIEWS,score,strict=True):
                        witness[arm]+=float(credit(m[q,i]-m[q,j]))
    return d,v,rows,witness


def run():
    prediction=OUT/'before_GT.json'
    official=OUT/'official_receipts.json'
    source=OUT/'source_before_GT.json'
    a,b,c=(read(p) for p in (prediction,official,source))
    assert not (a['GT_open_attempts'] or c['GT_open_attempts'])
    assert a['sources'][str(source)]==sha(source) and c['plan']==sha(OUT/'plan.json')
    assert b['predictions']==sha(prediction) and b['exact_recompute_error']==0
    assert all(sha(Path(f))==h for f,h in b['files'].items())
    with ProcessPoolExecutor(8) as pool:
        workers=list(pool.map(one,sorted(c['pins'].items())))
    group=defaultdict(Counter)
    teacher=defaultdict(Counter)
    for d,v,rows,w in workers:
        for level,s in rows.items():
            for scope in ('all',v):
                group[d,scope,level].update(s)
        for scope in ('all',v):
            teacher[d,scope].update(w)
    spread=[]
    for (d,v,level),x in sorted(group.items()):
        n=x['pairs']
        total=sum(group[d,v,g]['pairs'] for g in GROUPS)
        spread.append([d,v,level,n,n/total,*[x[k]/n if n else None for k in VIEWS]])
    paid=[]
    for (d,v),x in sorted(teacher.items()):
        n=x['pairs']
        paid.append([d,v,n,*[x[k]/n if n else None for k in (*VIEWS,'QWEN')]])
    write(REPORT.with_suffix('.json'),dict(pairs=spread,prior_paid=paid,
          source_sha256=sha(source),official_sha256=sha(official),prereg=sha(PROTOCOL),
          GT_only_diagnostic=True,model_calls=0,teacher_calls=0))
    pages=[
        '# KITTI 方位表达中类别、方位及身份的排序贡献',
        '【GT，仅诊断】固定原候选，按一真一假候选对分组。每一对给正确方向一分、并列半分。'
        '图文同翻、仅翻图、翻图融合以原封存分数计算，候选排序分在同一个完整名单上归一化。',
        table(['方向','视频','配对类型','对数','占比',*VIEWS],spread),
        table(['方向','视频','同类同侧原教师已付费对',*VIEWS,'QWEN'],paid),
        '同类同侧的已付费对受原选题时钟影响。结果只描述该子集。多个帧来自同一物理轨迹，KITTI 只有四个 DEV 视频。',
        '[本诊断登记]('+PROTOCOL.name+') · [镜像官评]('+study.REPORT.name+'.md)'
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(pages)+'\n',encoding='utf-8')
    print([x for x in spread if x[1]=='all'],[x for x in paid if x[1]=='all'],flush=True)


if __name__=='__main__':
    run()
