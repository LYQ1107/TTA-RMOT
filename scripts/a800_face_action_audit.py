"""Audit a frozen membership decision with disjoint same-interface teacher addresses."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA
from scripts.a800_face_action_calibration import (
    OUT as CAL, graph_inputs, load_unit, mask_from_seal, native_scores, proposed, replay,
)
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_cross_identity_graph import OUT as GRAPH
from scripts.a800_face_full_budget_fixed4800 import INVENTORY
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)
from scripts.a800_face_colour_constancy import frame_index

NAME='face_action_audit_20261202'
OUT=CAL.parent/NAME
POLICIES=('RAW','POOLED_COST')


def read_answers(path):
    with path.open() as handle:
        return [json.loads(s) for s in handle]


def prepare_unit(item):
    case, source, mainpath, checksum, uniform = item
    guard=generation_guard()
    d,v=case['pair'],case['evaluated_video']
    r=Path(mainpath)/'sealed.json'
    assert file_sha(r)==checksum
    state=read(r)
    assert not state['gt'] and state['prefix'] and file_sha(Path(source))==state['source']
    old=read(Path(source))
    _,_,md,ids,obs,base,_,_=load_unit(d,v,old['parent'])
    events,signed,geometry,color,kind,fps,_,_=graph_inputs(case,old,obs,md,ids)
    margin=expit(native_scores(d,v,md).astype(float))
    raw,checks,_=replay(obs,margin,base,events,signed,geometry,color,kind,fps)
    archived=GRAPH/'units'/d/v/'teacher_forecast.json'
    g=read(archived.with_name('sealed.json'))
    assert g['forecast']==file_sha(archived) and read(archived)==checks
    chosen={m:mask_from_seal(Path(next(x['folder'] for x in state['tasks'] if x['method']==m)),md)
            for m in POLICIES}
    path=Path(uniform['path'])
    assert file_sha(path)==uniform['sha256']
    n=len(obs)
    rows=read_answers(path)
    address=[]
    for a in rows:
        uid=int(a['uid'])
        q,i=divmod(uid,n)
        assert q==int(a['query']) and a['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
        frame,track=map(int,obs[i])
        address.append((frame,q,track,i,uid))
    assert len(set(address))==len(rows)
    first_paid={}
    for frame,history in sorted(events.items()):
        for q,track,_ in history:
            first_paid.setdefault((q,track),frame)
    columns=frame_index(obs)
    used=set()
    found=[]
    overlap=0
    for frame,q,track,i,uid in sorted(address):
        available=first_paid.get((q,track))
        if available is not None and frame>=available:
            overlap+=1
            continue
        if (q,track) in used:
            continue
        origin=bool(base[q,i])
        gap=raw['ADAPT'][q,i]-raw['BASE'][q,i]
        edit,prob,_=proposed(origin,margin[q,i],gap)
        if not edit:
            continue
        used.add((q,track))
        found.append([uid,q,i,int(origin),int(base[q,columns[frame]].any()),float(prob),
                      *[bool(x[q,i]!=origin) for x in chosen.values()]])
    assert not guard
    dest=OUT/'plans'/d/(v+'.json')
    atomic_json(dest,dict(unit=[d,v],answers=uniform,plan=checksum,all_rows=len(rows),
                          ineligible_prior_overlap=overlap,rows=found,GT_open_attempts=0))
    return str(dest),file_sha(dest),len(rows)


def prepare():
    guard=generation_guard()
    t0=perf_counter()
    a=read(CAL/'before_GT.json')
    c=read(CLOCK/'before_GT.json')
    cases={(z['pair'],z['evaluated_video']):z for z in cohort('full')}
    clocks={}
    for f,h in c['units'].items():
        p=Path(f)
        assert file_sha(p)==h
        u=read(p)
        clocks[u['direction'],u['video']]=f
    assert not a['gt'] and a['clock']==file_sha(CLOCK/'before_GT.json')
    inventory=read(INVENTORY)
    assert not inventory['GT_open_attempts']
    jobs=[]
    for result,h in a['units'].items():
        d,v=Path(result).parts[-2:]
        jobs.append((cases[d,v],clocks[d,v],result,h,inventory['units'][d+'/'+v]['uniform']['FACE']))
    with ProcessPoolExecutor(12) as pool:
        units=list(pool.map(prepare_unit,jobs))
    assert len(units)==148 and sum(z[2] for z in units)==55019 and not guard
    atomic_json(OUT/'before_GT.json',dict(inputs={x[0]:x[1] for x in units},rows=55019,gt=0,
                calibration=file_sha(CAL/'before_GT.json'),wall=perf_counter()-t0))
    print('independent FACE audit addresses sealed across all 148 units',flush=True)


def evaluate_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path,h=item
    p=Path(path)
    assert file_sha(p)==h
    spec=read(p)
    assert spec['GT_open_attempts']==0
    d,v=spec['unit']
    target=PAIRS[d][1]
    journal=Path(spec['answers']['path'])
    assert file_sha(journal)==spec['answers']['sha256']
    probabilities={int(x['uid']):x['probability'] for x in read_answers(journal)}
    if not spec['rows']:
        return d,v,[]
    gold=truth(subset_metadata(target,v),target,v)
    out=[]
    for uid,q,i,drop,occupied,prior,raw,cost in spec['rows']:
        true=bool(gold[q,i]) != bool(drop)
        teacher=1-probabilities[uid] if drop else probabilities[uid]
        out.append([drop,occupied,prior,int(true),teacher,int(raw),int(cost)])
    return d,v,out


def summarize(rows):
    x=np.asarray(rows).reshape(-1,7)
    p,truth,teacher=x[:,2:5].T
    chosen = []
    for i in (5,6):
        use=x[:,i]>0
        chosen.append([int(use.sum()),int(truth[use].sum()),float(teacher[use].sum())])
    return dict(n=len(x),truth=int(truth.sum()),teacher_sum=float(teacher.sum()),
                mismatch=int(((teacher>.5)!=truth).sum()),gt_brier=float(((p-truth)**2).mean()) if len(x) else None,
                tea_brier=float(((p-teacher)**2).mean()) if len(x) else None,
                selected=dict(zip(POLICIES,chosen,strict=True)))


def report():
    now=perf_counter()
    p=OUT/'before_GT.json'
    seal=read(p)
    assert len(seal['inputs'])==148 and not seal['gt'] and seal['rows']==55019
    with ProcessPoolExecutor(10) as pool:
        units=list(pool.map(evaluate_unit,seal['inputs'].items()))
    result={}
    cells=[]
    for d in (*PAIRS,'ALL'):
        rows=[x for k,_,r in units if d=='ALL' or d==k for x in r]
        for action,label in enumerate(('ADD','DROP')):
            for occupied,name in [(None,'合计'),(0,'空列表'),(1,'非空列表')]:
                a=summarize([r for r in rows if r[0]==action and (occupied is None or occupied==r[1])])
                result[d+'/'+label+'/'+name]=a
                n=a['n']
                cells.append([d,label,name,n,a['truth'],a['teacher_sum']/n if n else None,
                              a['mismatch'],a['gt_brier'],a['tea_brier'],*a['selected'].values()])
    elapsed=perf_counter()-now
    atomic_json(PUBLIC/(NAME+'.json'),dict(stats=result,total_candidates=55019,
          checks=[[d,v,len(k)] for d,v,k in units],sealed=file_sha(p),
          GT_open_attempts_in_generation=0,plan_seconds=seal['wall'],diagnostic_seconds=elapsed))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 用独立均匀问答核查增删提议',
        '复用冻结 Qwen 55,019 个同接口均匀地址。只纳入满足原编辑规则、且到当帧为止同句同轨未被主动采购的地址。'
        '同句同轨保留最早有效地址。先封存图提议与已完成的两臂输出，随后核查独立教师和 GT。全部为 DEV，未参与任何校准。',
        table(['方向','动作','父名单','核验数','GT 真纠正','教师软纠正均值','GT 和教师硬分歧',
               'GT Brier','教师 Brier','RAW 采纳/真纠正/教师软成功和','代价臂采纳/真纠正/教师软成功和'],cells),
        f'只审计现有名单，没有新增模型或教师。生成与独立核验 {seal["wall"]:.2f} / {elapsed:.2f} 秒。',
        '[审计登记](face_action_audit_protocol_20261202.md) · [机器结果](face_action_audit_20261202.json)',
    ])+'\n')
    print({k:v for k,v in result.items() if k.startswith('ALL')},flush=True)


if __name__=='__main__':
    cmd=ArgumentParser()
    cmd.add_argument('phase',choices=('prepare','report'))
    globals()[cmd.parse_args().phase]()
