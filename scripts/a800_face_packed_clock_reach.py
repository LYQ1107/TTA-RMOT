"""Separate sealed observation capacity from actual teacher and roster errors."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from scripts import a800_face_packed_clock_full as full
from scripts.a800_face_measurement_tables import table

NAME = full.NAME+'_REACH'
ROOT = full.OUT/'reach'
PROTOCOL = full.PUBLIC/(NAME+'_PROTOCOL.md')
archive, gaze, sha, read, write = full.archive, full.gaze, full.sha, full.read, full.write
ARM = 'ORACLE_FILL'


def support(obs, shape, paid, rows, ttl):
    edits, original = defaultdict(list), defaultdict(list)
    for t,q,k,*_ in paid:
        original[t].append((q,k))
    for r in rows:
        for q,_,_ in r['probabilities']:
            if q!=r['q']:
                edits[r['t']].append((q,r['track']))
    valid=np.zeros(shape,bool)
    state={}
    previous=None
    for t,ids in gaze.by_frame(obs).items():
        where={int(obs[j,1]):int(j) for j in ids}
        state={pair:f for pair,f in state.items() if t==previous+1 and t<f+ttl and pair[1] in where} if state else {}
        for pair in original[t]:
            state.pop(pair,None)
        for pair in edits[t]:
            state[pair]=t
        for q,k in state:
            valid[q,where[k]]=True
        assert all(not valid[q,where[k]] for q,k in original[t])
        previous=t
    return valid


def contract():
    obs=np.array([[0,1],[0,2],[1,1],[1,2],[2,1],[2,2],[4,1]])
    paid=[(1,0,1), (0,1,1)]
    rows=[dict(t=0,q=1,track=1,probabilities=[[1,'a',.5],[0,'b',.01]])]
    permitted=support(obs,(2,len(obs)),paid,rows,10)
    np.testing.assert_array_equal(permitted,[[1,0,0,0,0,0,0],[0,0,0,0,0,0,0]])
    np.testing.assert_array_equal(support(obs,(2,len(obs)),[(0,1,1)],rows,2)[0],[1,0,1,0,0,0,0])
    print('PASS forcing support independent of the answer, paid-row expiry and finite horizon',flush=True)


def inputs(path,h):
    f=Path(path)
    a=read(f)
    assert sha(f)==h and not a['GT_open_attempts']
    d,v=f.parent.parent.name,f.parent.name
    plan=full.OUT/'plans'/d/(v+'.json')
    assert sha(plan)==a['plan']
    p=read(plan)
    ref,digest=p['src']
    assert sha(Path(ref))==digest
    return f,a,p,read(Path(ref))


def plan_unit(item):
    guard=gaze.generation_guard()
    f,a,p,z=inputs(*item)
    d,v,_,target,md,obs,base,_=archive.bank(z['unit'])
    rows=f.with_name('scores.json')
    assert sha(rows)==a['scores']
    evidence=read(rows)
    ttl=archive.FPS[target]
    edits=support(obs,base.shape,z['paid'],evidence,ttl)
    keep=obs[:,0]<=p['mid']
    prefix=support(obs[keep],(base.shape[0],int(keep.sum())),
                    [x for x in z['paid'] if x[0]<=p['mid']],[x for x in evidence if x['t']<=p['mid']],ttl)
    np.testing.assert_array_equal(edits[:,keep],prefix)
    dest=ROOT/'support'/d/v
    dest.mkdir(parents=True,exist_ok=True)
    data=dest/'mask.npz'
    np.savez_compressed(data,shape=base.shape,bits=np.packbits(edits.ravel()))
    out=dest/'unit.json'
    assert not guard
    write(out,dict(source=item,data=sha(data),count=int(edits.sum()),GT_open_attempts=0))
    return str(out),sha(out)


def prepare(*, expected_units=148):
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    p=full.OUT/'before_GT.json'
    gen=read(p)
    evidence=full.OUT/'evidence_seal.json'
    seal=read(evidence)
    assert gen['sources'][str(evidence)]==sha(evidence) and not gen['GT_open_attempts']
    assert len(seal['units'])==expected_units and not seal['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(plan_unit,seal['units'].items()))
    assert len(units)==expected_units and not guard
    write(ROOT/'scope.json',dict(units=units,protocol=sha(PROTOCOL),generation=sha(p),seconds=perf_counter()-start,GT_open_attempts=0))
    print('ACTUAL SUPPORT SEALED',len(units),flush=True)


def oracle_unit(item):
    from scripts.a800_face_proxy_risk import truth

    f,h=item
    p=Path(f)
    s=read(p)
    assert sha(p)==h and not s['GT_open_attempts']
    _,_,_,z=inputs(*s['source'])
    d,v,source,target,md,obs,base,_=archive.bank(z['unit'])
    arr=p.with_name('mask.npz')
    assert sha(arr)==s['data']
    with np.load(arr) as payload:
        assert tuple(payload['shape'])==base.shape
        mask=np.unpackbits(payload['bits'],count=base.size).reshape(base.shape).astype(bool)
    assert mask.sum()==s['count']
    y=truth(md,target,v)
    missed, false=y&~base,~y&base
    changed=np.where(mask,y,base)
    out=ROOT/'oracle'/d/v
    gaze.seal_mask(out,md,changed.ravel(),target=target,model=source,method=ARM,
                   GT_open_attempts=len(md['episodes']),status='SEALED_ORACLE_AFTER_GT',
                   extra=dict(offline_oracle_uses_GT=True,input_scope_sha=h,source_GT_open_attempts=0))
    root=out/'unit.json'
    write(root,dict(direction=d,base=z['unit']['task'],task=dict(pair=d,video=v,method=ARM,folder=str(out)),
          hashes=[z['unit']['seal_sha256'],sha(out/'predictions_seal.json')],scope=h,oracle=True,
          coverage=dict(missed=int(missed.sum()),false=int(false.sum()),available=int(mask.sum()),
                        missed_available=int((missed&mask).sum()),false_available=int((false&mask).sum()))))
    return str(root),sha(root)


def oracle():
    start=perf_counter()
    p=ROOT/'scope.json'
    s=read(p)
    assert not s['GT_open_attempts'] and s['protocol']==sha(PROTOCOL)
    with ProcessPoolExecutor(12) as pool:
        units=dict(pool.map(oracle_unit,s['units'].items()))
    write(ROOT/'before_eval.json',dict(units=units,scope=sha(p),oracle=True,seconds=perf_counter()-start))
    print('ORACLE MASKS SEALED',len(units),flush=True)


def evaluate(*, title='打包实际选题的一秒范围容量', observation='实际新增问题', section=None,
             expected_units=148):
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_delayed_oracle import oracle_evaluate

    start=perf_counter()
    p=ROOT/'before_eval.json'
    receipt=read(p)
    assert receipt['oracle'] and receipt['scope']==sha(ROOT/'scope.json')
    groups=defaultdict(list)
    tasks=[]
    for f,h in receipt['units'].items():
        ref=Path(f)
        row=read(ref)
        assert sha(ref)==h and row['oracle']
        for a,key in enumerate(('base','task')):
            assert sha(Path(row[key]['folder'])/'predictions_seal.json')==row['hashes'][a]
        groups[row['direction']].append(row)
        tasks.append(row['task'])
    assert len(tasks)==expected_units
    with ProcessPoolExecutor(16) as pool:
        evaluated=list(pool.map(oracle_evaluate,tasks))
    completions={}
    for path in map(Path,evaluated):
        proof=path/'official_completion.json'
        result_row=read(proof)
        assert result_row['status']=='PASS' and result_row['offline_oracle_uses_GT']
        assert result_row['prediction_seal_sha256']==sha(path/'predictions_seal.json')
        assert result_row['detailed_sha256']==sha(path/'results/pedestrian_detailed.csv')
        completions[str(proof)]=sha(proof)
    scores,counts={},{}
    rows=[]
    for d,ds in sorted(groups.items()):
        vals={}
        for key in ('base','task'):
            values,_,error=result([a[key] for a in ds])
            assert error==0.
            vals[key]=values
        counts[d]=c=Counter()
        for row in ds:
            c.update(row['coverage'])
        scores[d]=vals
        rows.append([d,vals['base']['HOTA'],vals['task']['HOTA'],vals['task']['HOTA']-vals['base']['HOTA'],
                     c['missed_available'],100*c['missed_available']/max(c['missed'],1),
                     c['false_available'],100*c['false_available']/max(c['false'],1)])
    reference=read(full.PUBLIC/'face_latest_count_identity_20261203.json')['metrics']
    if expected_units==148:
        assert all(scores[d]['base']['HOTA']==x['BASE']['HOTA'] for d,x in reference.items())
    summary={a:mean(x[a]['HOTA'] for x in scores.values()) for a in ('base','task')}
    delta=summary['task']-summary['base']
    write(full.PUBLIC/(NAME+'.json'),dict(metrics=scores,scope_counts=counts,summary=summary,predictions=sha(p),
                     scope_seal=receipt['scope'],completions=completions,elapsed_seconds=perf_counter()-start,
                     exact_recompute_error=0.,GT_open_attempts_scope=0,offline_oracle_uses_GT=True))
    text=[f'# {title}',
          f'【ORACLE，仅诊断】固定 {expected_units} 个方向–视频上的{observation}、可见段和原地址。理想范围内纠正后，'
          f'宏 HOTA 从 {summary["base"]:.6f} 到 {summary["task"]:.6f}，差 {delta:+.6f}。',
          *([f'## {section}'] if section else []),
          table(['方向','正式 BASE','ORACLE_FILL','增益','可达漏选','可达漏选 %','可达误选','可达误选 %'],rows),
          '该诊断允许只在已封存范围中逐帧使用当前一对一匹配标签。原付费问题覆盖的同一对不受早期新答案影响。'
          '作用域构造 GT 打开数为 0，理想标签替换在单独评测进程进行。'
          '精确复算差为 0.0。没有新增教师和 GPU 调用。',
          f'[诊断登记]({PROTOCOL.name}) · [全部结果和散列]({NAME}.json)']
    (full.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print('ORACLE CAPACITY',summary,counts,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('prepare','oracle','evaluate'))
    globals()[cli.parse_args().stage]()
