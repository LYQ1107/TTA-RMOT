"""Integrate already observed dual-candidate feedback at fixed paid addresses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import os
import subprocess
import sys

import numpy as np

from scripts import a800_face_branched_region as probe
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table

NAME = probe.NAME+'_REPLAY'
MODULE = 'scripts.a800_face_branched_region_replay'
OUT = probe.OUT/'replay'
PUBLIC = probe.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
shared=probe.clock.shared
archive, official, gaze = shared.archive, shared.official, shared.gaze
read, sha, write = shared.read, shared.sha, shared.write
primary = shared.parent.PRIMARY
METHODS = ('TARGET_ONLY','PAIR','PAIR_AT_BASE','BASE_AT_PAIR')


def projection(obs,rank,source,donor,paid):
    free=np.ones_like(source)
    locate={tuple(x):i for i,x in enumerate(obs)}
    for t,q,k,*_ in paid:
        free[q,locate[t,k]]=False
    out=source.copy()
    flags=Counter()
    for ids in gaze.by_frame(obs).values():
        ids=ids[np.argsort(obs[ids,1])]
        sub=free[:,ids].copy()
        old=source[:,ids]
        quota=donor[:,ids].sum(1)
        held=(old&~sub).sum(1)
        avail=sub.sum(1)
        impossible=(quota<held)|(quota>held+avail)
        sub[impossible]=True
        order=old+.1*np.tanh(rank[:,ids])
        k=quota-(old&~sub).sum(1)
        ranked=choose(order,old,sub,k)
        flags.update(relaxed_lists=int(impossible.sum()),paid_changed=int(((ranked!=old)&~free[:,ids]).sum()))
        out[:,ids]=ranked
        np.testing.assert_array_equal(ranked.sum(1),quota)
    return out,flags


def contract():
    obs=np.array([[0,5],[0,9],[1,5],[1,9]])
    y=np.array([[0,1,1,0]],bool)
    k=np.array([[0,0,1,1]],bool)
    raw=np.array([[.8,.3,.1,.9]])
    x,c=projection(obs,raw,y,k,[(0,0,9)])
    np.testing.assert_array_equal(x,k)
    assert c==dict(relaxed_lists=1,paid_changed=1)
    print('PASS count projection and precise relaxation accounting',flush=True)


def replay_with_clock(case,book,addresses,folder,half=None):
    base_class=primary.BudgetGaze

    class FixedClock(base_class):
        def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
            q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
            cols={int(t):i for i,t in enumerate(tracks)}
            needed=[(a,cols[b]) for a,b in addresses.get(frame,())]
            if needed==list(zip(q,k)):
                return q,k
            self.tested=[]
            self.selected_pairs=[]
            self.pending=[]
            for a,b in needed:
                tr=int(tracks[b])
                prev=self.parents.prev.get(tr)
                self.pending.append(dict(frame=int(frame),q=a,track=tr,
                    proposed=bool(prev[a]) if prev is not None else False,
                    fresh=(a,tr) not in self.parents.checked,
                    parent_mean=float(self.parents.num[a]/self.parents.den[a])))
            return tuple(np.asarray([x[i] for x in needed],int) for i in range(2))

    with patch.object(primary,'BudgetGaze',FixedClock):
        n,unused,stats,_=primary.replay_case(dict(case=case),'F25',folder,journal=book,cutoff=half)
    assert not unused
    assert stats['actual_calls']==sum(half is None or a['frame_id']<=half for a in book)
    return n


def build(task,pin,cases,guard):
    start=perf_counter()
    proof=Path(task)
    evidence=read(proof)
    assert sha(proof)==pin and not evidence['GT_open_attempts']
    d,v=proof.parent.parent.name,proof.parent.name
    p=probe.OUT/'plan'/d/(v+'.json')
    assert sha(p)==evidence['plan']
    ref,digest=read(p)['source']
    formal=read(Path(ref))
    assert sha(Path(ref))==digest and not formal['GT_open_attempts']
    _,_,_,target,md,obs,_,raw=archive.bank(formal['unit'])
    parent=read(shared.parent.independent.OUT/'units'/d/v/'sealed.json')
    origin=Path(parent['book'])
    assert sha(origin)==parent['answers_sha'] and not parent['GT_open_attempts']
    book=read(origin)
    focus=parent['task']
    expected=gaze.mask_from_seal(Path(focus['folder']),md)
    ids={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    paid=formal['paid']
    addresses=defaultdict(list)
    for x in book:
        assert max(x['causal_frames'])<=x['frame_id']
        addresses[x['frame_id']].append((ids[x['query_id']],x['track_id']))
    path=OUT/'units'/d/v
    receipt=path/'sealed.json'
    if receipt.exists():
        r=read(receipt)
        assert r['panel']==pin and not r['GT_open_attempts']
        return str(receipt),sha(receipt)
    path.mkdir(parents=True,exist_ok=True)
    case=cases[d,v]
    observed=proof.with_name('rows.json')
    assert sha(observed)==evidence['rows_sha']
    rows=read(observed)
    # Always prove that this older sealed F25 reproduces under the current closed-form reader.
    unpacked=replay_with_clock(case,book,addresses,path)
    np.testing.assert_array_equal(unpacked,expected,err_msg=f'Independent F25 {d}/{v}')
    recorded=list(book)
    upcoming=[]
    for r in rows:
        event=book[r['slot']]
        q=ids[event['query_id']]
        assert event['frame_id']==r['frame'] and event['track_id']==r['focal'] and q==r['query']
        positions=r['tracks']
        a=positions.index(r['focal'])
        x=r['arms']['SMALL']
        assert x['visual']==96
        pyes=x['p']
        recorded[r['slot']]=dict(event,probability=pyes[a])
        upcoming.append(dict(t=r['frame'],track=positions[1-a],q=-1,probabilities=[[q,x['images_sha256'],pyes[1-a]]]))
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    keep=obs[:,0]<=cut
    revised=replay_with_clock(case,recorded,addresses,path) if rows else expected
    prefix=replay_with_clock(case,recorded,addresses,path,half=cut)
    np.testing.assert_array_equal(revised[:,keep],prefix)
    ttl=archive.FPS[target]
    inferred=shared.replay(obs,raw,revised,paid,upcoming,ttl=ttl)['HOLD']
    prefix_pair=shared.replay(obs[keep],raw[:,keep],prefix,[a for a in paid if a[0]<=cut],
                        [a for a in upcoming if a['t']<=cut],ttl=ttl)['HOLD']
    np.testing.assert_array_equal(inferred[:,keep],prefix_pair)
    fixed,fp=projection(obs,raw,inferred,expected,paid)
    reverse,rf=projection(obs,raw,expected,inferred,paid)
    parent_sha=sha(Path(focus['folder'])/'predictions_seal.json')
    source=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=parent_sha)
    masks=dict(TARGET_ONLY=revised,PAIR=inferred,PAIR_AT_BASE=fixed,BASE_AT_PAIR=reverse)
    tasks={'BASE':focus,'FORMAL':formal['unit']['task']}
    for arm,value in masks.items():
        tasks[arm]=focus if np.array_equal(value,expected) else official.compact.save_mask(path/arm,md,value.ravel(),source,arm,focus)
    assert not guard
    upper=formal['unit']['tokens']-sum(100-r['arms']['SMALL']['visual'] for r in rows)
    return official.seal(path,dict(key=f'{d}/{v}',tasks=tasks,panel=pin,source_book=sha(origin),scope=len(rows),
                tokens_original=formal['unit']['tokens'],tokens_replay_upper=upper,audit=dict(fixed=fp,reverse=rf),
                seconds=perf_counter()-start))


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    z=read(OUT/'admission.json')
    source=probe.OUT/'before_GT.json'
    assert sha(source)==z['panels']
    sealed=read(source)
    cases=primary.case_table()
    issued={}
    for f in z['jobs'][gpu]:
        r,h=build(f,sealed['units'][f],cases,guard)
        issued[r]=h
        x=read(Path(r))
        print('REPLAY SEALED',x['key'],x['scope'],round(x['seconds'],2),flush=True)
    assert not guard
    write(OUT/f'worker_{gpu}.json',dict(units=issued,GT_open_attempts=0))


def launch():
    start=perf_counter()
    guard=gaze.generation_guard()
    contract()
    source=probe.OUT/'before_GT.json'
    a=read(source)
    qualified=read(PUBLIC/(probe.NAME+'.json'))
    assert qualified['qualifies']['SMALL'] and not a['GT_open_attempts'] and qualified['data_seal']==sha(source)
    assert len(a['units'])==148
    pending=[p for p in map(Path,a['units']) if not (OUT/'units'/p.parent.parent.name/p.parent.name/'sealed.json').exists()]
    if pending:
        snap=shared.parent.probe.full.run.cold.snapshot()
        cards=[g for g,r in sorted(snap.items(),key=lambda x:len(x[1]['jobs']))
               if 'A800' in r['name'] and int(r['memory.free'])>=20*1024]
        assert cards
        duties={g:[] for g in cards}
        costs={g:0 for g in cards}
        for p in sorted(pending,key=lambda y:-read(y)['n']):
            g=min(cards,key=costs.get)
            duties[g].append(str(p))
            costs[g]+=read(p)['n']+1
        write(OUT/'admission.json',dict(jobs=duties,panels=sha(source),snapshot=snap))
        def execute(g):
            with (OUT/f'worker_{g}.log').open('a') as f:
                subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],check=True,
                               stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g))
        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(execute,(g for g,p in duties.items() if p)))
    units={}
    for f,h in a['units'].items():
        p=Path(f)
        q=OUT/'units'/p.parent.parent.name/p.parent.name/'sealed.json'
        z=read(q)
        assert z['panel']==h and not z['GT_open_attempts']
        units[str(q)]=sha(q)
    totals={k:sum(read(Path(f))[k] for f in units) for k in ('scope','tokens_original','tokens_replay_upper')}
    assert totals['scope']==1199 and totals['tokens_original']==2422554 and not guard
    write(OUT/'before_GT.json',dict(units=units,totals=totals,sources={str(source):sha(source),str(PROTOCOL):sha(PROTOCOL)},
                                  GT_open_attempts=0,seconds=perf_counter()-start))
    print('TRACKING REPLAY SEALED',totals,flush=True)


def evaluate():
    r=official.evaluate(OUT,methods=METHODS,expected_units=148,comparisons=[(a,'BASE') for a in METHODS])
    vals=r['metrics']['native']
    macro={a:mean(g[a]['HOTA'] for g in vals.values()) for a in next(iter(vals.values()))}
    won=sum(z['PAIR']['HOTA']>z['BASE']['HOTA'] for z in vals.values())
    proposed=macro['PAIR']-macro['BASE']>=.3 and won>=4 and all(vals[d]['PAIR_AT_BASE']['HOTA']>=vals[d]['BASE']['HOTA']
                                                                for d in ('C2','C5'))
    r.update(macro=macro,winning=won,qualifies=proposed,historical=macro['FORMAL'],GT_open_attempts=0)
    r['released']={k:sum(a.get(j,{}).get(k,0) for a in r['audits'].values() for j in ('fixed','reverse'))
                   for k in ('relaxed_lists','paid_changed')}
    write(PUBLIC/(NAME+'.json'),r)
    summary=[[d,*[x[a]['HOTA'] for a in ('BASE','FORMAL',*METHODS)],x['PAIR']['HOTA']-x['BASE']['HOTA'],
              x['PAIR']['HOTA']-x['FORMAL']['HOTA']] for d,x in vals.items()]
    md=['# 先导双候选的同预算完整跟踪回放',
        f'1,199 个 SMALL 真实面板替换原付费地址中的相应观察。全 148 个方向–视频独立原 F25 逐行复现。'
        f'PAIR 较原独立 F25 的宏变化 {macro["PAIR"]-macro["BASE"]:+.6f}，正向 {won}/6，晋级 {proposed}。',
        table(['方向','独立 F25','正式组合',*METHODS,'PAIR 减独立','PAIR 减正式'],summary),
        f'视觉 token 保守上限 {r["scope"]["tokens_replay_upper"]:,}，原预算 {r["scope"]["tokens_original"]:,}。'
        f'两组投影合计解除 {r["released"]["relaxed_lists"]} 个名单的付费锁，共改变 {r["released"]["paid_changed"]} 个原付费观测位。'
        '未产生新教师问答；GPU 只用于重放原闭式模型。全名单封存再进独立 TrackEval，精确复算误差 0.0。',
        f'[登记]({PROTOCOL.name}) · [完整指标与回放收据]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(md)+'\n')
    print('REPLAY RESULTS',macro,won,proposed,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('contract','launch','worker','evaluate'))
    cli.add_argument('gpu',nargs='?')
    args=cli.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
