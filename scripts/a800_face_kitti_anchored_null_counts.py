"""Isolate the causal null-derived count at maximum overlap with the formal roster."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_null_contrast as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_anchored_null_counts_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
common,gaze,read,write,sha,compact = prior.common,prior.gaze,prior.read,prior.write,prior.sha,prior.compact
ARMS = ('FRAME_NULL','FRAME_ADAPT','ADD_NULL','DROP_NULL')


def decode(obs,types,qtype,raw,base,locks,donors):
    output = {a:base.copy() for a in ARMS}
    for cols in gaze.by_frame(obs).values():
        for kind in (1,2):
            selected = cols[types[cols]==kind]
            selected = selected[np.argsort(obs[selected,1],kind='stable')]
            rows = np.flatnonzero(qtype==kind)
            if not len(rows) or not len(selected):
                continue
            x = np.ix_(rows,selected)
            free,old = ~locks[x],base[x]
            k = (old&free).sum(1)
            u,v = [(free&d[x]).sum(1) for d in donors]
            ranks = float(len(selected))-np.argsort(np.argsort(-raw[x],axis=1,kind='stable'),axis=1,kind='stable')
            priority = ranks+len(selected)*old
            for n,size in zip(ARMS,(u,v,np.maximum(k,u),np.minimum(k,u)),strict=True):
                chosen = prior.ranked(priority,free,size)
                assert int((chosen&~old).sum())==int(np.maximum(size-k,0).sum())
                assert int((old&free&~chosen).sum())==int(np.maximum(k-size,0).sum())
                output[n][x] = chosen | (old&~free)
    for n,d in zip(ARMS,donors,strict=False):
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(output[n][:,cols].sum(1),d[:,cols].sum(1))
    assert not (base&~output['ADD_NULL']).any() and not (output['DROP_NULL']&~base).any()
    return output


def unit(item):
    path,pin = item
    p = Path(path)
    start = perf_counter()
    guard = gaze.generation_guard()
    assert sha(p)==pin
    u = read(p)
    link, h = next(iter(u['source'].items()))
    f = Path(link)
    assert sha(f)==h and not u['GT_open_attempts']
    frozen = read(f)
    d,v,_,target,md,obs,base,raw = prior.archive.bank(frozen['unit'])
    donors = [common.fair.source_mask(u['tasks'][a],u['pins'][a],md) for a in ('NULL_JOINT','ADAPT_JOINT')]
    assert target=='KITTI-V2'
    types,_ = prior.typed_candidates(md['videos'][v])
    qtype = np.asarray([prior.intent(q['query_text'])[0] for q in md['episodes']])
    lock = prior.lock_rows(obs,base.shape,frozen['paid'])
    output = decode(obs,types,qtype,raw,base,lock,donors)
    cut = int((obs[0,0]+obs[-1,0])//2)
    early = obs[:,0]<=cut
    short = decode(obs[early],types[early],qtype,raw[:,early],base[:,early],lock[:,early],
                   [x[:,early] for x in donors])
    root = OUT/'units'/d/v
    ref = u['tasks']['BASE']
    named = {'BASE':ref,'NULL_DONOR':u['tasks']['NULL_JOINT'],'ADAPT_DONOR':u['tasks']['ADAPT_JOINT']}
    seen = {sha256(np.packbits(base)).digest():ref}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    for a,mode in output.items():
        np.testing.assert_array_equal(mode[:,early],short[a])
        np.testing.assert_array_equal(mode[lock],base[lock])
        mark = sha256(np.packbits(mode)).digest()
        if mark not in seen:
            seen[mark] = compact.save_mask(root/a,md,mode.ravel(),card,a,ref)
        named[a] = seen[mark]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=named,source={path:pin},
                       audit=dict(u['audit'],seconds=perf_counter()-start)))


def contract():
    obs = np.array([[1,t] for t in (5,7,8,9)])
    base = np.array([[True,False,True,False]])
    lock = np.array([[True,False,False,False]])
    raw = np.array([[-1.,3.,-2.,-3.]])
    null = np.array([[True,True,False,True]])
    adapt = lock.copy()
    modes = decode(obs,np.ones(4,int),np.array([1]),raw,base,lock,(null,adapt))
    np.testing.assert_array_equal(modes['FRAME_NULL'],[[True,True,True,False]])
    np.testing.assert_array_equal(modes['FRAME_ADAPT'],lock)
    np.testing.assert_array_equal(modes['ADD_NULL'],modes['FRAME_NULL'])
    np.testing.assert_array_equal(modes['DROP_NULL'],base)
    print('PASS minimal displacement, protected positives and exact per-frame count transfer',flush=True)


def generate():
    contract()
    guard = gaze.generation_guard()
    start = perf_counter()
    p = prior.OUT/'before_GT.json'
    parent = read(p)
    assert not parent['GT_open_attempts'] and len(parent['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,parent['units'].items()))
    assert not guard
    protocol = REPORT.with_name(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p),str(protocol):sha(protocol)},
         seconds=perf_counter()-start,totals=parent['totals'],GT_open_attempts=0))
    print('SEALED 8 anchor-preserving units',flush=True)


def evaluate():
    r = common.evaluate(OUT,methods=ARMS,expected_units=8,comparisons=[(a,'BASE') for a in ARMS])
    metrics = r['metrics']['native']
    before = OUT/'before_GT.json'
    master = read(before)
    with ProcessPoolExecutor(8) as pool:
        dx = dict(pool.map(prior.diagnosis,master['units'].items()))
    gates = {a:all(s[a]['HOTA']>=s['BASE']['HOTA']+.25 and s[a]['AssA']>=s['BASE']['AssA']
                  for s in metrics.values()) for a in ('FRAME_NULL','FRAME_ADAPT')}
    rows, scopes = [], []
    methods = ('BASE','NULL_DONOR','ADAPT_DONOR',*ARMS)
    for d,s in metrics.items():
        audits = [z for k,z in dx.items() if k.startswith(d+'/')]
        for a in methods:
            x = s[a]
            edits = np.sum([z['edits']['all'][a] for z in audits],axis=0).tolist()
            rows.append([d,a,x['HOTA'],x['HOTA']-s['BASE']['HOTA'],x['DetA'],x['AssA'],x['IDF1'],x['rows'],*edits])
        for scope in ('side','moving','still','direction','broad'):
            for a in ARMS:
                edits = np.sum([z['edits'][scope][a] for z in audits],axis=0).tolist()
                scopes.append([d,a,scope,*edits])
    write(REPORT.with_suffix('.json'),dict(r,gates=gates,diagnostics=dx))
    msg = ['# 保留正式成员优先级的 KITTI 人数交换',
           f'八个完整方向–视频、1,724 条方向–表达。门槛判定 {gates}。'
           'FRAME_NULL、FRAME_ADAPT 与原来的人数供体逐帧逐表达人数一致。',
           table(['方向','配置','HOTA','较正式差值','DetA','AssA','IDF1','行数','增真','增假','减真','减假'],rows),
           table(['方向','配置','范围','增真','增假','减真','减假'],scopes),
           f'生成及前缀复验 {r["generated_seconds"]:.2f} 秒，官方评测阶段 {r["eval_seconds"]:.2f} 秒。'
           '成熟冻结前端及问答完全复用。新增 GPU、教师及生成 GT 打开均为 0。'
           '对完整官评复算误差为 0.0。所有数据为 DEV。',
           f'[预登记]({NAME}_PROTOCOL.md) · [原人数供体]({prior.NAME}.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(msg)+'\n',encoding='utf-8')
    print(gates,[(x[0],x[1],x[3]) for x in rows],flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
