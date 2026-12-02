"""Local edits to intact joint decoding using the sealed track-disjoint forecasts."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_kitti_crossfit as fold
from scripts import a800_face_kitti_joint_direct as direct
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table

NAME='face_kitti_consensus_20261202'
OUT=fold.OUT.with_name(NAME)
REPORT=fold.REPORT.with_name(NAME)
joint,gaze,read,write,sha=fold.joint,fold.gaze,fold.read,fold.write,fold.sha
ARMS=('ADD','REMOVE','SWAP')


def intervene(obs,order,base,direct_result,fold_result,known):
    add=(~base)&direct_result&fold_result&~known
    remove=base&(~direct_result)&(~fold_result)&~known
    swap=base.copy()
    for ix in gaze.by_frame(obs).values():
        candidates=np.flatnonzero(add[:,ix].any(1)&remove[:,ix].any(1))
        for q in candidates:
            in_group=ix[add[q,ix]]
            out_group=ix[remove[q,ix]]
            swap[q,in_group[np.argmax(order[q,in_group])]]=True
            swap[q,out_group[np.argmin(order[q,out_group])]]=False
        np.testing.assert_array_equal(swap[:,ix].sum(1),base[:,ix].sum(1))
    outcomes={'ADD':base|add,'REMOVE':base&~remove,'SWAP':swap}
    for mask in outcomes.values():
        np.testing.assert_array_equal(mask[known],base[known])
    return outcomes


def contract():
    obs=np.array([[0,1],[0,2],[0,3],[2,1],[2,2]])
    a=np.array([[True,False,True,False,True]])
    b=np.array([[False,True,False,True,False]])
    known=np.array([[False,False,True,False,True]])
    r=intervene(obs,np.arange(5)[None,:],a,b,b,known)
    np.testing.assert_array_equal(r['ADD'],[[True,True,True,True,True]])
    np.testing.assert_array_equal(r['REMOVE'],[[False,False,True,False,True]])
    np.testing.assert_array_equal(r['SWAP'],[[False,True,True,False,True]])
    print('PASS independent additions/removals, exact count and direct-answer protection',flush=True)


def unit(row):
    guard=gaze.generation_guard()
    case=row['unit']['case']
    base,book,old,meta,obs,setup=joint.input_for(row)
    d,v=case['pair'],case['evaluated_video']
    pred_root=joint.OUT/'units'/d/v/'STATIC'
    prefix=fold.OUT/'units'/d/v/'STATIC'
    own=direct.OUT/'units'/d/v
    roots=[(pred_root,joint.OUT),(prefix,fold.OUT),(own,direct.OUT)]
    for folder,global_path in roots:
        receipt=read(global_path/'before_GT.json')
        assert not receipt['GT_open_attempts']
        assert sha(folder/'sealed.json')==receipt['units'][str(folder)]
    r=read(pred_root/'sealed.json')
    c=read(prefix/'sealed.json')
    a=read(own/'sealed.json')
    assert not any(x['GT_open_attempts'] for x in (r,c,a))
    fp=pred_root/'actions.json'
    assert sha(fp)==r['actions']==c['book']==a['paid']['STATIC']
    t=r['tasks'][0]
    prior=gaze.mask_from_seal(Path(t['folder']),meta)
    mask=gaze.mask_from_seal(Path(next(k for k in a['tasks'] if k['method']=='STATIC_DIRECT')['folder']),meta)
    cross=gaze.mask_from_seal(Path(next(k for k in c['tasks'] if k['method']=='FOLD')['folder']),meta)
    ids={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    calls={}
    for answer in read(fp):
        key=ids[answer['query_id']],answer['track_id']
        calls.setdefault(key,[]).append((answer['frame_id'],answer['probability']))
    known=fold.direct_cells(obs,len(ids),calls)
    assert sha(pred_root/'order.npy')==r['order']
    order=np.load(pred_root/'order.npy',mmap_mode='r')
    new=intervene(obs,order,prior,mask,cross,known)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    keep=obs[:,0]<=cut
    test=intervene(obs[keep],order[:,keep],prior[:,keep],mask[:,keep],cross[:,keep],known[:,keep])
    tasks=[]
    root=OUT/'units'/d/v
    for name,bits in new.items():
        np.testing.assert_array_equal(test[name],bits[:,keep])
        dst=root/name
        gaze.seal_mask(dst,meta,bits.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=name,GT_open_attempts=len(guard))
        gaze.verify_predictions(dst)
        tasks.append(dict(pair=d,video=v,method=name,folder=str(dst)))
    assert not guard
    output=root/'sealed.json'
    write(output,dict(parent=dict(t,method='JOINT'),tasks=tasks,book=sha(fp),GT_open_attempts=0))
    return str(root),sha(output)


def generate():
    guard=gaze.generation_guard()
    with ProcessPoolExecutor(8) as pool:
        records=dict(pool.map(unit,joint.fixed.registration()))
    tasks=[t for path in records for t in read(Path(path)/'sealed.json')['tasks']]
    assert len(records)==8 and len(tasks)==24 and not guard
    write(OUT/'before_GT.json',dict(units=records,tasks=tasks,GT_open_attempts=0))


def evaluate():
    f=OUT/'before_GT.json'
    r=read(f)
    assert not r['GT_open_attempts']
    official=gaze.official_part(f,OUT/'official.json')['official']
    parents=[read(Path(p)/'sealed.json')['parent'] for p in r['units']]
    values={}
    rows=[]
    for d in ('C2','C5'):
        metrics={}
        for arm in ('JOINT',*ARMS):
            ts=[t for t in [*parents,*r['tasks']] if (t['pair'],t['method'])==(d,arm)]
            values_d,_,err=result(ts)
            assert len(ts)==4 and err<=1e-9
            metrics[arm]=values_d
        values[d]=metrics
        for arm,m in metrics.items():
            rows.append([d,arm,m['HOTA'],m['HOTA']-metrics['JOINT']['HOTA'],m['DetA'],m['AssA'],m['rows'],
                         m['TP50'],m['FP50']])
    write(REPORT.with_suffix('.json'),dict(official=official,seal=sha(f),values=values,GT_open_attempts=0,
                                          new_teacher_calls=0,new_GPU_calls=0))
    doc='# KITTI 保持联合读出的局部证据对照\n\n'
    doc+='比较 STATIC 的同一真实答复账本。源直接读出与跨轨折外读出同号时，才修改原完整模型的对应成员。ADD 和 REMOVE 测增减人数。SWAP 仅在同帧同句存在可换的两人时交换一对，沿用原排序处理多个备选。所有臂保留已明确的直接答复。此项是在看到跨折退步后登记的 DEV 诊断。\n\n'
    doc+=table(['方向','方法','HOTA','父差','DetA','AssA','行数','TP50','FP50'],rows)
    doc+='\n\n24 套预测封存后用官方复算。新增教师、GPU 及生成 GT 访问均为零。 [跨轨读出](face_kitti_crossfit_20261202.md)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
