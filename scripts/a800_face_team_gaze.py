"""A real equal-token test of causal team-side information in acquisition and readout."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from flex_uda.active.team_evidence import RelativeSide, ProperMixture, contract, net_observation_value, team_posteriors
from scripts.a800_face_generic_reassign import MeteredTeacher, outputs
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_render_budget import (
    OUT as PARENT, RenderGaze, admit, atomic_json, classify_semantic_cortical_route,
    configure_worker, file_sha, generation_guard, official_part, panel, read, routes_for, run,
)
from scripts.a800_face_scene_tracker_null import generic_metric
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_spatial_factor import parse
from scripts.a800_face_stream25_report import official

NAME='face_team_gaze_20261202'
OUT=PARENT.parent/NAME
ARMS=('BASE_TEAM','STATIC_TEAM','RECURSIVE_TEAM')
READS=('HOLD','SCOPE','TEAM_RANK','TEAM_FREE')


def semantics(texts):
    partitions=defaultdict(list)
    sides={}
    for q,x in enumerate(texts):
        tag=parse(x)
        if tag and tag[1]=='team':
            sides[q]=-1 if tag[0]=='left' else 1
            partitions[tag[2]].append(q)
    groups=[]
    for q in partitions.values():
        if len(q)==2 and sides[q[0]]!=sides[q[1]]:
            groups.append(tuple(sorted(q)))
        else:
            groups.extend((i,) for i in q)
    return sides,groups


class TeamGaze(RenderGaze):
    def __init__(self,*args,mode,entry,**kw):
        super().__init__(*args,mode='BUDGET_FIXED',**kw)
        self.sides,self.groups=semantics(args[0])
        self.arm=mode
        self.team_trust=ProperMixture(*entry)
        self.side=RelativeSide()
        self.team_batches=0

    def descriptors_for_frame(self,frame,tracks,boxes,*args):
        self.relative=self.side.observe(tracks,boxes[:,0])
        self.frame_weight=self.team_trust.weight if self.arm==ARMS[2] else .5
        return super().descriptors_for_frame(frame,tracks,boxes,*args)

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        self.team_records={}
        eligible=[i for i,a in enumerate(q) if a in self.sides and self.render[a]==1 and i not in self.routes]
        if not eligible:
            return q,k
        a,b,z=team_posteriors(prediction,self.sides,self.groups,self.relative,self.frame_weight)
        owners={v:(g,j) for g in self.groups for j,v in enumerate(g,1)}
        benefit={v:net_observation_value(z[g],j) for v,(g,j) in owners.items() if self.render[v]==1}
        audit=self.team_batches%4 == 0
        self.team_batches+=1
        switch=None
        if not audit and self.arm!='BASE_TEAM':
            slot=min(eligible,key=lambda i:(benefit[q[i]][k[i]],i))
            used=set(zip(q,k,strict=True))
            current=(int(q[slot]),int(k[slot]))
            alternatives=[(v,j) for v in benefit for j,tr in enumerate(tracks)
                          if (v,j) not in used and (v,int(tr)) not in self.calls]
            if alternatives:
                best=min(alternatives,key=lambda x:(-benefit[x[0]][x[1]],x[0],int(tracks[x[1]])))
                if benefit[best[0]][best[1]]>benefit[current[0]][current[1]]+1e-12:
                    q=q.copy()
                    k=k.copy()
                    q[slot],k[slot]=best
                    self.tested=[item for item in self.tested if slot not in item[1:3]]
                    active=set(zip(q,k,strict=True))
                    self.selected_pairs=[(i,j,l) for i,j,l in self.selected_pairs if (i,j) in active and (i,l) in active]
                    i,j=best
                    tr=int(tracks[j])
                    prev=self.parents.prev.get(tr)
                    self.pending[slot]=dict(frame=int(frame),q=int(i),track=tr,
                       proposed=bool(prev[i]) if prev is not None else False,
                       fresh=(i,tr) not in self.parents.checked,
                       parent_mean=float(self.parents.num[i]/self.parents.den[i]))
                    switch=(slot,current,benefit[current[0]][current[1]])
        for slot in eligible:
            v,j=q[slot],k[slot]
            group,i=owners[v]
            old=switch if switch and switch[0]==slot else None
            self.team_records[slot]=dict(kind='team',frame=int(frame),q=int(v),track=int(tracks[j]),
                p0=float(a[group][i,j]),p1=float(b[group][i,j]),p=float(z[group][i,j]),
                weight=self.frame_weight,audit=audit,swapped=bool(old),value=float(benefit[v][j]),
                former=[int(old[1][0]),int(tracks[old[1][1]]),float(old[2])] if old else None)
        return q,k

    def local_evidence(self,frame,tracks,q,k,y):
        for slot,entry in self.team_records.items():
            answer=float(y[slot])
            if entry['audit'] and self.arm==ARMS[2]:
                self.team_trust.observe(entry['p0'],entry['p1'],answer)
            self.trace_new.append(dict(entry,answer=answer))
        return super().local_evidence(frame,tracks,q,k,y)

    def emit(self,margin,pred):
        ordinary=super().emit(margin,pred)
        _,_,z=team_posteriors(pred,self.sides,self.groups,self.relative,self.frame_weight)
        score=pred.copy()
        for q,p in z.items():
            score[list(q)]=p[1:]
        self.readouts['TEAM_SCORE']=score
        return ordinary


def decode(c,more,g,md,limit=None):
    result=outputs(c,more['LEARNED']>0,g,md,limit=limit)
    result['TEAM_RANK']=result['SCOPE'].copy()
    result['TEAM_FREE']=result['SCOPE'].copy()
    obs=np.asarray(md['videos'][c['evaluated_video']]['observations'])
    mask=np.ones(len(obs),bool) if limit is None else obs[:,0]<=limit
    scores=more['TEAM_SCORE'][:,mask]
    obs=obs[mask]
    covered=defaultdict(set)
    events=defaultdict(list)
    for (q,tr),values in g.calls.items():
        if q in g.sides:
            for f,_ in values:
                events[f].append((q,tr))
    for f in np.unique(obs[:,0]):
        ix=np.flatnonzero(obs[:,0]==f)
        for q,tr in events[f]:
            covered[q].add(tr)
        for q in g.sides:
            free=np.asarray([j for j in ix if obs[j,1] not in covered[q]],dtype=int)
            k=int(result['SCOPE'][q,free].sum())
            order=np.lexsort((obs[free,1],-scores[q,free]))
            result['TEAM_RANK'][q,free]=False
            result['TEAM_RANK'][q,free[order[:k]]]=True
            a=scores[q,free]
            result['TEAM_FREE'][q,free]=np.where(a==.5,result['SCOPE'][q,free],a>.5)
        np.testing.assert_array_equal(result['TEAM_RANK'][:,ix].sum(1),result['SCOPE'][:,ix].sum(1))
    return result


def worker(d):
    import torch

    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    plan=read(OUT/'plan.json')
    teacher=MeteredTeacher(OUT/f'{d}.sqlite')
    state=ProperMixture()
    pins={}
    notes={}
    for order,c in enumerate(plan['videos'][d]):
        v=c['evaluated_video']
        p=Path(c['temporal_queries'])
        assert file_sha(p)==c['temporal_queries_sha256']
        queries=read(p)['queries']
        entry=state.state()
        factory=partial(TeamGaze,entry=entry,render=routes_for(queries),views=[a['view'] for a in queries])
        for i in range(3):
            m=ARMS[(i+order)%3]
            path,h=run(c,m,teacher,ranker=factory,work_root=OUT,readout=decode)
            pins[path]=h
        root=OUT/ARMS[-1]/d/v
        target=read(root/'sealed.json')
        assert file_sha(root/'routes.json')==target['files']['routes.json']
        for x in read(root/'routes.json'):
            if x.get('kind')=='team' and x['audit']:
                state.observe(x['p0'],x['p1'],x['answer'])
        path=OUT/'state'/d/(v+'.json')
        value=dict(entry=entry,exit=state.state(),source=file_sha(root/'sealed.json'))
        if path.exists():
            assert read(path)==value
        atomic_json(path,value)
        notes[str(path)]=file_sha(path)
    frozen=teacher.client.backend.seal_frozen() if teacher.client else None
    if teacher.client:
        assert frozen['frozen_parameters_unchanged']
        teacher.client.close()
    atomic_json(OUT/(d+'.json'),dict(seals=pins,state=notes,frozen=frozen))


def launch():
    contract()
    guard=generation_guard()
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/'plan.json'
    if not p.exists():
        cards,snapshot=admit()
        assert cards
        usable={x.split(', ')[0] for x in snapshot['cards'] if int(x.split(', ')[-1])<75}
        free=[i for i in cards if i in usable] or cards[:1]
        selected=free[:2]
        videos={d:sorted((c for c in panel() if c['pair']==d),key=lambda c:c['evaluated_video']) for d in ('C3','C4')}
        atomic_json(p,dict(videos=videos,snapshot=snapshot,gpus=dict(zip(videos,(selected*2)[:2],strict=True))))
    z=read(p)

    def do(i):
        for d,g in z['gpus'].items():
            if g!=i or (OUT/(d+'.json')).exists():
                continue
            with (OUT/(d+'.log')).open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_team_gaze','worker','--direction',d],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=log,stderr=subprocess.STDOUT,check=True)

    devices=sorted(set(z['gpus'].values()))
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(do,devices))
    batches=defaultdict(dict)
    tasks=[]
    units={}
    records={}
    for d,cases in z['videos'].items():
        bundle=read(OUT/(d+'.json'))
        state=ProperMixture().state()
        for c in cases:
            v=c['evaluated_video']
            f=OUT/'state'/d/(v+'.json')
            assert file_sha(f)==bundle['state'][str(f)]
            saved=read(f)
            assert saved['entry']==state and saved['source']==file_sha(OUT/ARMS[-1]/d/v/'sealed.json')
            state=saved['exit']
            records[str(f)]=file_sha(f)
        for path,h in bundle['seals'].items():
            p=Path(path)
            assert file_sha(p/'sealed.json')==h
            s=read(p/'sealed.json')
            assert not s['gt'] and all(file_sha(p/k)==sha for k,sha in s['files'].items())
            m,_,v=p.parts[-3:]
            journal=read(p/'actions.json')
            assert len(journal)==s['cost']['calls'] and all(max(a['causal_frames'])<=a['frame_id'] and not a['cache_hit'] for a in journal)
            format_counts=Counter((x['frame_id'],classify_semantic_cortical_route(x['query_text'],x['view'])[0])
                                  for x in journal)
            batches[d,v][m]=(format_counts,s['cost']['tokens'])
            assert all(file_sha(Path(t['folder'])/'predictions_seal.json')==s['pins'][t['method']] for t in s['tasks'])
            tasks.extend(s['tasks'])
            units[path]=h
    assert len(units)==78 and len(tasks)==312 and not guard
    assert all(len(v)==3 and all(q==v[ARMS[0]] for q in v.values()) for v in batches.values())
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=units,tasks=tasks,state=records,cost_equality=True))
    print(len(units),len(tasks),flush=True)


def report():
    f=OUT/'before_GT.json'
    z=read(f)
    assert not z['gt'] and z['cost_equality'] and read(OUT/'official.json')['seal']==file_sha(f)
    cases={(c['pair'],c['evaluated_video']):c for c in panel()}
    stats=defaultdict(lambda:defaultdict(dict))
    totals=defaultdict(Counter)
    baseline_check=defaultdict(Counter)
    team_by_clip={}
    for name,h in z['units'].items():
        p=Path(name)
        assert file_sha(p/'sealed.json')==h
        s=read(p/'sealed.json')
        m,d,v=p.parts[-3:]
        stats[d][v].update({r['method']:r for r in s['tasks']})
        if m==ARMS[0]:
            for method in ('HOLD','SCOPE'):
                a=read(p/method/'predictions_seal.json')['episodes']
                b=read(PARENT/'BUDGET_FIXED'/d/v/method/'predictions_seal.json')['episodes']
                baseline_check[d].update(files=len(a), changed=sum(
                    (x['expression'],x['prediction_sha256'])!=(y['expression'],y['prediction_sha256'])
                    for x,y in zip(a,b,strict=True)))
        totals[d,m].update(s['cost'])
        totals[d,m].update(seconds=s['wall'])
        events=[a for a in read(p/'routes.json') if a.get('kind')=='team']
        totals[d,m].update(asked_team=len(events),swaps=sum(a['swapped'] for a in events),audits=sum(a['audit'] for a in events))
        if (d,v) not in team_by_clip:
            c=cases[d,v]
            q=read(Path(c['temporal_queries']))['queries']
            mask,_=semantics([a['query_text'] for a in q])
            team_by_clip[d,v]={q[i]['query_id'] for i in mask}
    summary,rows,spend,effects,admit_values={},[],[],[],[]
    for d,vids in sorted(stats.items()):
        per={v:{m:official([t]) for m,t in rows.items()} for v,rows in vids.items()}
        obs={}
        for m in ARMS:
            spend.append([d,m,*[totals[d,m][k] for k in ('calls','tokens','asked_team','swaps','audits','forward','seconds')]])
            for ro in READS:
                key=m+'_'+ro
                ts=[x[key] for x in vids.values()]
                h=metrics(ts)
                h['team_HOTA']=generic_metric([(t,team_by_clip[d,t['video']]) for t in ts])
                rows.append([d,m,ro,*[h[k] for k in ('HOTA','DetA','AssA','IDF1','IDSW','team_HOTA')]])
                obs[key]=h
        pairs=[('BASE_TEAM_TEAM_RANK','BASE_TEAM_SCOPE'),('STATIC_TEAM_TEAM_RANK','BASE_TEAM_TEAM_RANK'),
               ('RECURSIVE_TEAM_TEAM_RANK','STATIC_TEAM_TEAM_RANK'),('RECURSIVE_TEAM_TEAM_FREE','BASE_TEAM_SCOPE'),
               ('RECURSIVE_TEAM_TEAM_FREE','STATIC_TEAM_TEAM_FREE')]
        results={}
        for a,b in pairs:
            score=intervals(per,a,b,False)
            team=obs[a]['team_HOTA']-obs[b]['team_HOTA']
            effects.append([d,a,b,score['delta'],ci(score['ci95']),team])
            results[a+'-'+b]=dict(score,delta_team=team)
        primary=results['RECURSIVE_TEAM_TEAM_FREE-BASE_TEAM_SCOPE']
        rec=results['RECURSIVE_TEAM_TEAM_FREE-STATIC_TEAM_TEAM_FREE']
        admit_values.append(primary['delta']>=.2 and primary['ci95'][0]>0 and primary['delta_team']>=1 and rec['delta']>0)
        summary[d]=dict(scores=obs,costs={m:dict(totals[d,m]) for m in ARMS},effects=results)
    atomic_json(PUBLIC/(NAME+'.json'),dict(data=summary,passed=all(admit_values),seal=file_sha(f),gt=0,baseline_check=baseline_check))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 球队关系作为实际眼跳依据',
        '原录像首剪辑共 26 个。三臂从空答案缓存实际运行，逐帧单图和双图及实付视觉 token 匹配。'
        '固定、递归使用相同先验、同一球类查询状态和同一渲染限制。',
        f'后续扩展门槛{"通过" if all(admit_values) else "未通过"}。',
        table(['方向','策略','读出','HOTA','DetA','AssA','IDF1','IDSW','球队 HOTA'],rows),
        table(['方向','方法','对照','全 HOTA 差','95%原录像聚类区间','球队HOTA差'],effects),
        table(['方向','策略','调用','视觉 token','球队调用','直接换问','审计','前向秒','全流秒'],spend),
        table(['方向','基线输出文件','相对上一轮 SHA 有变'],
              [[d,r['files'],r['changed']] for d,r in sorted(baseline_check.items())]),
        '教师冻结，生成无 GT，预测和状态先封存，过去到当前的截断反演一致。所有结果为开发数据。',
        '[本轮口径](face_team_gaze_protocol_20261202.md)',
    ))+'\n')
    print(effects,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('mode',choices=('launch','worker','official','report','contract'))
    p.add_argument('--direction')
    a=p.parse_args()
    if a.mode=='worker':
        worker(a.direction)
    elif a.mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[a.mode]()
