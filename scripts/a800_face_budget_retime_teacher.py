"""Inspect off-policy overlap with previously purchased FACE observations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter


from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a800_face_action_audit import read_answers
from scripts.a800_face_budget_retime import METHODS, OUT as SCHEDULE
from scripts.a800_face_full_budget_fixed4800 import INVENTORY
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata,
)

NAME='face_budget_retime_teacher_20261202'
OUT=SCHEDULE.parent/NAME


def prepare_unit(item):
    plan_path,digest,ref=item
    guard=generation_guard()
    src=Path(plan_path)
    assert file_sha(src)==digest
    d,v=src.parent.name,src.stem
    plan=read(src)
    assert not plan['GT_open_attempts'] and plan['prefix']
    target=PAIRS[d][1]
    md=subset_metadata(target,v)
    obs=md['videos'][v]['observations']
    index={tuple(key):k for k,key in enumerate(obs)}
    n=len(obs)
    f=Path(ref['path'])
    assert ref['sha256']==file_sha(f)
    keys={}
    for r in read_answers(f):
        uid=int(r['uid'])
        assert uid//n==int(r['query']) and r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
        assert uid not in keys
        keys[uid]=r['requested_view']
    items={}
    totals={}
    for a in METHODS:
        seen=set()
        totals[a]=[0,0]
        matching=[]
        for serial,release,frame,old_q,q,track,add,view in plan['plan'][a]:
            uid=q*n+index[frame,track]
            totals[a][int(add)]+=1
            if keys.get(uid)==view:
                assert uid not in seen
                seen.add(uid)
                matching.append([uid,bool(add),bool(release!=frame or q!=old_q),serial])
        items[a]=matching
    assert not guard
    dest=OUT/'pairs'/d/(v+'.json')
    atomic_json(dest,dict(gt=0,plan=digest,source=ref,direction=d,video=v,uniform=len(keys),overlap=items,totals=totals))
    return str(dest),file_sha(dest),len(keys)


def prepare():
    guard=generation_guard()
    start=perf_counter()
    source=SCHEDULE/'before_GT.json'
    s=read(source)
    assert not s['gt'] and read(SCHEDULE/'before_eval.json')['seal']==file_sha(source)
    published=read(PUBLIC/'face_budget_retime_20261202.json')
    assert published['seal']==file_sha(source)
    inv=read(INVENTORY)
    assert not inv['GT_open_attempts']
    jobs=[(path,pin,inv['units'][Path(path).parent.name+'/'+Path(path).stem]['uniform']['FACE'])
          for path,pin in s['plans'].items()]
    with ProcessPoolExecutor(10) as pool:
        results=list(pool.map(prepare_unit,jobs))
    assert len(results)==148 and sum(x[2] for x in results)==55019 and not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={f:h for f,h,_ in results},schedule=file_sha(source),
                                       uniform=55019,wall=perf_counter()-start))
    print('148 independent audit address pairs sealed',flush=True)


def match(item):
    from scripts.a800_face_proxy_risk import truth

    path,digest=item
    p=Path(path)
    assert file_sha(p)==digest
    a=read(p)
    d,v=a['direction'],a['video']
    assert not a['gt']
    target=PAIRS[d][1]
    md=subset_metadata(target,v)
    f=Path(a['source']['path'])
    assert a['source']['sha256']==file_sha(f)
    past={int(r['uid']):float(r['probability']) for r in read_answers(f)}
    y=truth(md,target,v).ravel()
    data={}
    for arm in METHODS:
        out={k:Counter(planned=a['totals'][arm][int(k)]) for k in (False,True)}
        for uid,add,moved,_ in a['overlap'][arm]:
            p_yes=past[uid]
            predicted=(p_yes>=.5)==add
            actual=bool(y[uid])==add
            z=out[add]
            z.update(n=1,moved=int(moved),accept=int(predicted),actual=int(actual),
                     tp=int(predicted and actual),fp=int(predicted and not actual),
                     fn=int(not predicted and actual),tn=int(not predicted and not actual))
        data[arm]=[out[False],out[True]]
    return d,v,data


def report():
    now=perf_counter()
    p=OUT/'before_GT.json'
    seal=read(p)
    assert not seal['gt'] and len(seal['units'])==148 and seal['uniform']==55019
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(match,seal['units'].items()))
    stats=defaultdict(dict)
    table_rows=[]
    for d in (*PAIRS,'ALL'):
        for m in METHODS:
            for i,action in enumerate(('DROP','ADD')):
                box=Counter()
                for k,_,z in rows:
                    if d in (k,'ALL'):
                        box.update(z[m][i])
                assert box['tp']+box['fp']==box['accept']
                assert sum(box[k] for k in ('tp','fp','fn','tn'))==box['n']
                stats[d][m+'/'+action]=box
                table_rows.append([d,m,action,*[box[k] for k in ('planned','n','moved','actual','accept','tp','fp','fn','tn')]])
    elapsed=perf_counter()-now
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=stats,per_video=rows,seal=file_sha(p),new_gpu=0,new_calls=0,
                                       uniform=55019,seconds=[seal['wall'],elapsed]))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 重新排程的教师标签交集',
        '每项计划与 55,019 个封存 FACE 均匀地址只按物理身份、绝对帧、句子和请求视图对齐。'
        '不同视觉流用相同视图名称，仍可能渲染不同图块。结果只衡量交集中的已录制答案，'
        '没有对全量新地址的无偏推断，也未用它代替完整真实评测。阈值为 Yes≥.5。',
        table(['方向','臂','动作','安排数','交集','跨句/延时','真可纠错','教师采纳','真采纳',
               '错误采纳','漏掉纠错','正确拒绝'],table_rows),
        f'全部 148 单元先封存交集。生成与事后诊断 {seal["wall"]:.2f}/{elapsed:.2f} 秒。'
        '新增模型或 GPU 计算为零。',
        '[审计约定](face_budget_retime_teacher_protocol_20261202.md) · [机器数据](face_budget_retime_teacher_20261202.json)',
    ])+'\n')
    print(stats['ALL'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('prepare','report'))
    globals()[cli.parse_args().phase]()
