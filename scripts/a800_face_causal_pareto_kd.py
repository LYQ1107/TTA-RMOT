"""Exactly 4800-step causal uniform controls for the real FACE budget curve."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from select import POLLIN, poll
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logit

from flex_uda.active.causal_full_features import CausalFullFeatures
from flex_uda.a100.runtime import ROOT
from flex_uda.active.teacher_client import LocalTeacher
from flex_uda.teacher.decompose_inputs import PairedViews
from flex_uda.teacher.peripheral_foveal_views import (
    EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, classify_semantic_cortical_route,
)
from scripts import a800_face_causal_pareto as primary
from scripts.a800_face_causal_uniform_kd import OnlineKD, UniformSchedule
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_frame_appearance import OUT as RAW
from scripts.a800_face_stream25 import CurrentFrameTeacher, V6

gaze, read, write, sha = primary.gaze, primary.read, primary.write, primary.sha
OUT=primary.OUT.parent/'face_causal_pareto_kd_20261202'
NAME=OUT.name
VIEWS=('FACE','SINGLE')
BUDGETS=(*primary.TAGS,'FULL')
FULL_FRAME_LIMIT=32


class FrameFeatures(CausalFullFeatures):
    def __init__(self, direction, video):
        super().__init__(direction,video)
        folder=RAW/self.target/video
        r=read(folder/'receipt.json')
        f=folder/'features.npy'
        assert not r['GT_open_attempts'] and r['rows']==len(self.obs) and sha(f)==r['fresh_sha']
        assert np.array_equal(np.load(folder/'observations.npy'),self.obs)
        self.dino=np.load(f,mmap_mode='r')
        self.dino_valid=np.load(folder/'valid.npy',mmap_mode='r')
        self.appearance_pin=r['fresh_sha']


class CurrentSingleTeacher:
    """Render the original crop with the worker's one frozen teacher instance."""
    def __init__(self, face):
        self.face=face
        self.cost=Counter()

    def ask(self,spec,requests):
        if self.face.client is None:
            self.face.client=PeripheralFovealTeacher(ROOT,[spec],self.face.cache_path,pf_mode='FACE_V6')
        owner=self.face.client
        client=SimpleNamespace(root=owner.root,views=PairedViews([spec],owner.backend.upstream),
                               backend=owner.backend,prompts=owner.prompts,image_shas={})
        crop=[dict(r,view='CROP') for r in requests]
        keys,images,prompts,provenance=zip(*(LocalTeacher.prepare(client,r) for r in crop))
        assert all(len(x)==1 for x in images)
        assert all(u['frame_id']==r['frame_id'] and u['clip'] is None for u,r in zip(provenance,crop,strict=True))
        answers=owner.backend.forward(list(images),list(prompts))
        assert len(answers)==len(crop)
        self.cost.update(calls=len(answers),batches=1,forward_seconds=answers[0]['batch_forward_seconds'])
        return [dict(a,request_id=k,clip=dict(causal_frames=[r['frame_id']]),cache_hit=False)
                for a,k,r in zip(answers,keys,crop,strict=True)]


def batches_of(rows):
    out=defaultdict(list)
    for i,(f,_) in enumerate(rows):
        out[int(f)].append(i)
    return sorted(out.items())


def make_schedule(nq,cap,tag):
    if tag=='FULL':
        return UniformSchedule(nq,cap,True,frame_limit=FULL_FRAME_LIMIT)
    return UniformSchedule(nq,cap,False,release=primary.RATIOS[tag],frame_limit=4)


def capacity(groups,obs,nq,cap,tag):
    seen=set()
    paid=0
    rate=.30 if tag=='FULL' else primary.RATIOS[tag]
    for _,indices in groups:
        seen.update(obs[indices,1].tolist())
        released=min(cap,max(1,round(rate*nq*len(seen))))
        paid+=min(FULL_FRAME_LIMIT if tag=='FULL' else 4,released-paid,nq*len(indices))
    return paid


def contract():
    obs=np.array([(f,tr) for f in range(1,9) for tr in range(f)])
    groups=batches_of(obs)
    for tag in BUDGETS:
        target=capacity(groups,obs,7,999,tag)
        for cap in range(1,target+1):
            one=make_schedule(7,cap,tag)
            two=make_schedule(7,cap,tag)
            total=0
            for f,ix in groups:
                a=one.step(obs[ix,1])
                assert a==two.step(obs[ix,1]) and len(a)==len(set(a))
                total+=len(a)
                assert total<=cap and all(k<len(ix) for _,k in a)
            assert total==cap
    assert make_schedule(7,14,'F25').step(np.array([1,2]))==UniformSchedule(7,14,False).step(np.array([1,2]))
    print('PASS all causal schedule caps, seed, prefix, and equal addresses',flush=True)


def reference(unit,tag):
    c=unit['case']
    d,v=c['pair'],c['evaluated_video']
    if tag=='F25':
        file=Path(unit['book'])
        assert sha(file)==unit['book_sha']
        return len(read(file)),unit['book_sha']
    if tag=='FULL':
        r=V6/'units'/d/v/'generation_complete.json'
        s=read(r)
        assert not s['GT_open_attempts']
        return s['full_logical_budget'],sha(r)
    p=primary.OUT/'units'/tag/d/v
    file=p/'sealed.json'
    s=read(file)
    assert not s['GT_open_attempts'] and s['input']==unit['parent_sha']
    assert s['book']==sha(p/'actions.json')
    return s['calls'],sha(file)


def scores(case,tag,cap,teacher,*,saved=None,cutoff=None):
    import torch

    f=FrameFeatures(case['pair'],case['evaluated_video'])
    qfile=Path(case['temporal_queries'])
    assert sha(qfile)==case['temporal_queries_sha256']
    queries=read(qfile)['queries']
    assert f.query_ids==[q['query_id'] for q in queries]
    params=read(V6/'registration.json')['hyperparams']
    assert params['ordinary_max_steps']==4800
    qn=len(queries)
    frames=batches_of(f.obs)
    assert capacity(frames,f.obs,qn,cap,tag)==cap,(case['pair'],case['evaluated_video'],tag,cap)
    schedule=make_schedule(qn,cap,tag)
    history=[]
    spec=dict(target=f.target,video_id=case['evaluated_video'],image_root=f.bank['image_root'],observations=history,
              image_offset=0,extension='.jpg' if f.target=='SportsMOT' else '.png',delta=f.stride)
    direct=np.full((qn,len(f.obs)),np.nan,dtype=np.float32)
    pooled=np.full_like(direct,np.nan)
    states={}
    seen=Counter()
    cost=Counter()
    rows=[]
    cursor=0
    model=None
    for frame,ix in frames:
        if cutoff is not None and frame>cutoff:
            break
        ids=np.asarray(ix,dtype=int)
        f.ingest(frame,ids)
        if model is None:
            model=OnlineKD(f,params,cap)
        for i,tr in zip(ids,f.tracks,strict=True):
            history.append(dict(frame_id=frame,track_id=int(tr),bbox_xywh=list(map(float,f.bank['lines'][i].split(',')[2:6]))))
        choices=schedule.step(f.tracks)
        if choices:
            calls=[dict(frame_id=frame,query_id=queries[q]['query_id'],query_text=queries[q]['query_text'],
                        track_id=int(f.tracks[k]),view=queries[q]['view'],target=f.target,video_id=spec['video_id'])
                   for q,k in choices]
            ans=[]
            if saved is None:
                for start in range(0,len(calls),4):
                    part=calls[start:start+4]
                    t0=perf_counter()
                    batch=teacher.ask(spec,part)
                    cost.update(teacher_seconds=perf_counter()-t0,samples=len(batch),batches=1,
                                forward_seconds=batch[0]['batch_forward_seconds'])
                    for u,v in zip(part,batch,strict=True):
                        assert not v['cache_hit'] and v['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                        assert max(v['clip']['causal_frames'])<=frame
                        ans.append(dict(request=u,answer={k:v[k] for k in ('request_id','yes_probability',
                                        'yes_logit','no_logit','visual_tokens','input_tokens')},
                                        causal_frames=v['clip']['causal_frames']))
                        cost.update(visual_tokens=v['visual_tokens'],input_tokens=v['input_tokens'])
            else:
                ans=saved[cursor:cursor+len(calls)]
                assert [r['request'] for r in ans]==calls
                cursor+=len(ans)
            rows.extend(ans)
            y=[a['answer']['yes_probability'] for a in ans]
            q,k=np.array(choices).T
            tick=perf_counter()
            x=f.rows(q,k)
            assert x.shape==(len(q),9352)
            model.update(x,y,q)
            torch.cuda.synchronize()
            cost['fit_seconds']+=perf_counter()-tick
        assert model.steps==4800*len(rows)//cap
        direct[:,ids]=model.emit(f)
        for i,tr in zip(ids,f.tracks,strict=True):
            tr=int(tr)
            seen[tr]+=1
            if tr not in states:
                states[tr]=np.zeros(qn)
            states[tr]+=expit(direct[:,i].astype(float))
            pooled[:,i]=logit((states[tr]/seen[tr]).clip(1e-4,1-1e-4))
    if cutoff is None:
        assert len(rows)==cap and model.steps==4800
        assert np.isfinite(direct).all() and np.isfinite(pooled).all()
    if saved is not None:
        assert cursor==sum(cutoff is None or a['request']['frame_id']<=cutoff for a in saved)
    return direct,pooled,rows,dict(cost=cost,steps=model.steps,appearance_sha=f.appearance_pin,obs=f.obs)


def run_unit(unit,tag,backends,*,audit_prefix=False):
    guard=gaze.generation_guard()
    c=unit['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    cap,pin=reference(unit,tag)
    root=OUT/'units'/tag/d/v
    r=root/'sealed.json'
    if r.exists():
        record=read(r)
        assert not record['GT_open_attempts'] and cap==record['calls'] and pin==record['budget_sha']
        for view,h in record['outputs'].items():
            assert sha(root/view/'answers.json')==h['answers_sha']
        for task in record['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return
    md=gaze.subset_metadata(t,v)
    visited=None
    tasks=[]
    outputs={}
    for view in VIEWS:
        dir0=root/view
        dir0.mkdir(parents=True,exist_ok=True)
        marker=dir0/'fit.json'
        if marker.exists():
            stat=read(marker)
            assert stat['budget_sha']==pin and stat['answers_sha']==sha(dir0/'answers.json')
            actual=read(dir0/'answers.json')
        else:
            t0=perf_counter()
            direct,pooled,actual,state=scores(c,tag,cap,backends[view])
            assert state['steps']==4800 and not guard
            if audit_prefix:
                obs=state['obs']
                cut=int((obs[:,0].min()+obs[:,0].max())//2)
                short=scores(c,tag,cap,None,saved=actual,cutoff=cut)
                early=obs[:,0]<=cut
                np.testing.assert_array_equal(short[0][:,early],direct[:,early])
                np.testing.assert_array_equal(short[1][:,early],pooled[:,early])
            write(dir0/'answers.json',actual)
            rows=[]
            for typ,arr in [('SOFT_KD',direct),('POOLED',pooled)]:
                name='_'.join((tag,view,typ))
                p=dir0/typ
                p.mkdir(exist_ok=True)
                np.save(p/'causal_scores.npy',arr)
                gaze.seal_mask(p,md,arr.ravel()>0,target=t,model=gaze.PAIRS[d][0],method=name,GT_open_attempts=len(guard))
                gaze.verify_predictions(p)
                rows.append(dict(pair=d,video=v,method=name,folder=str(p)))
            stat=dict(tasks=rows,answers_sha=sha(dir0/'answers.json'),budget_sha=pin,actual_calls=len(actual),
                      features=9352,steps=state['steps'],appearance_sha=state['appearance_sha'],
                      cost=dict(state['cost']),wall_seconds=perf_counter()-t0,GT_open_attempts=0,prefix=audit_prefix)
            write(marker,stat)
        current=[a['request'] for a in actual]
        if visited is None:
            visited=current
        else:
            assert visited==current
        assert not stat['GT_open_attempts'] and stat['steps']==4800 and stat['actual_calls']==cap
        outputs[view]=stat
        tasks.extend(stat['tasks'])
    assert len(tasks)==4 and not guard
    write(r,dict(tasks=tasks,outputs=outputs,calls=cap,queries=len(md['episodes']),budget_sha=pin,GT_open_attempts=0))
    print('sealed controls',tag,d,v,cap,flush=True)


def configure():
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    import torch

    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)


def worker(shard=None,*,smoke=False):
    configure()
    units=read(primary.OUT/'plan.json')['units']
    bd=OUT/f'worker{shard if not smoke else "smoke"}'
    bd.mkdir(parents=True,exist_ok=True)
    face=CurrentFrameTeacher(bd/'face.sqlite')
    single=CurrentSingleTeacher(face)
    backends=dict(FACE=face,SINGLE=single)
    t0=perf_counter()
    if smoke:
        work=[(next(i for i,x in enumerate(units) if (x['case']['pair'],x['case']['evaluated_video'])==primary.CASES[0]),'F25')]
    else:
        plan=read(OUT/'admission.json')
        assert plan['primary']==sha(primary.OUT/'before_GT.json')
        work=plan['jobs'][shard]
    for i,tag in work:
        run_unit(units[i],tag,backends,audit_prefix=smoke)
    final=face.client.close() if face.client else None
    if final is not None:
        assert final['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA
    write(bd/'done.json',dict(worker=shard,seconds=perf_counter()-t0,
             gpu=os.environ['CUDA_VISIBLE_DEVICES'],teacher=final,single_cost=single.cost))


def view_smoke():
    configure()
    guard=gaze.generation_guard()
    root=OUT/'view_smoke'
    root.mkdir(exist_ok=True,parents=True)
    face=CurrentFrameTeacher(root/'teacher.sqlite')
    single=CurrentSingleTeacher(face)
    all_cases=primary.case_table()
    order=list(primary.CASES)+[k for k in sorted(all_cases) if k not in primary.CASES]
    report=[]
    for route in ('DORSAL_SPATIAL','DORSAL_EGO_KINEMATIC'):
        for key in order:
            c=all_cases[key]
            q=Path(c['temporal_queries'])
            assert sha(q)==c['temporal_queries_sha256']
            label=next((x for x in read(q)['queries']
                        if classify_semantic_cortical_route(x['query_text'],x['view'])[0]==route),None)
            if label is not None:
                break
        assert label is not None
        d,v=key
        t=c['target']
        md=gaze.subset_metadata(t,v)
        data=md['videos'][v]
        obs=np.asarray(data['observations'])
        history=[]
        for frame,indices in batches_of(obs)[:7]:
            history.extend(dict(frame_id=frame,track_id=int(obs[i,1]),bbox_xywh=list(map(float,data['lines'][i].split(',')[2:6])))
                           for i in indices)
        track=int(obs[indices[0],1])
        spec=dict(target=t,video_id=v,image_root=data['image_root'],observations=history,image_offset=0,
                  extension='.jpg' if t=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[t])
        call=dict(frame_id=frame,query_id=label['query_id'],query_text=label['query_text'],track_id=track,
                  view=label['view'],target=t,video_id=v)
        a,=face.ask(spec,[call])
        b,=single.ask(spec,[call])
        assert a['clip']['route']==route and a['visual_tokens']>b['visual_tokens']
        assert max(a['clip']['causal_frames'])<=frame==max(b['clip']['causal_frames'])
        assert not a['cache_hit'] and not b['cache_hit']
        report.append(dict(pair=d,video=v,frame=frame,track=track,query=label['query_id'],route=route,
                           face_tokens=a['visual_tokens'],single_tokens=b['visual_tokens'],
                           face_frames=a['clip']['causal_frames'],single_frames=b['clip']['causal_frames'],
                           face_probability=a['yes_probability'],single_probability=b['yes_probability']))
    rec=face.client.close()
    assert rec['teacher_weight_sha256']==EXPECTED_WEIGHT_SHA and not guard
    write(root/'views.json',dict(tests=report,GT_open_attempts=0))
    print('PASS real spatial and kinematic dual views versus original single crop',flush=True)


def wait_primary():
    pid_file=primary.OUT/'controller.pid'
    pid=int(pid_file.read_text())
    try:
        descriptor=os.pidfd_open(pid)
    except ProcessLookupError:
        descriptor=None
    if descriptor is not None:
        try:
            command=Path(f'/proc/{pid}/cmdline')
            if command.exists():
                assert 'scripts.a800_face_causal_pareto' in command.read_bytes().decode()
            event=poll()
            event.register(descriptor,POLLIN)
            print('waiting on verified primary controller',pid,flush=True)
            event.poll()
        finally:
            os.close(descriptor)
    f=primary.OUT/'before_GT.json'
    record=read(f)
    completion=read(primary.OUT/'official.json')
    assert completion['seal']==sha(f) and not record['GT_open_attempts']
    assert len(record['tasks'])==740 and len(record['units'])==740
    official=completion['official']
    assert official['total_tasks']==740 and official['status']=='PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    report=read(primary.PUBLIC/(primary.NAME+'.json'))
    assert report['seal']==sha(f) and abs(report['macro']['F25']-43.660153324208046)<1e-12
    print('primary complete, verified, and ready for causal fixed-step controls',flush=True)


def launch():
    guard=gaze.generation_guard()
    source=primary.OUT/'before_GT.json'
    r=read(source)
    assert not r['GT_open_attempts'] and len(r['tasks'])==740
    cards,snapshot=gaze.admit()
    assert cards
    p=OUT/'admission.json'
    if not p.exists():
        units=read(primary.OUT/'plan.json')['units']
        jobs=[(i,b,x['case']['logical_budget']) for i,x in enumerate(units) for b in BUDGETS]
        shards=[[] for _ in cards]
        sizes=np.zeros(len(cards))
        for i,b,n in sorted(jobs,key=lambda x:-(100+x[2])):
            j=int(sizes.argmin())
            shards[j].append((i,b))
            sizes[j]+=100+n
        assert not guard
        write(p,dict(primary=sha(source),gpus=cards,snapshot=snapshot,jobs=shards))
    plan=read(p)
    assert plan['primary']==sha(source)
    pending=[i for i in range(len(plan['jobs'])) if not (OUT/f'worker{i}'/'done.json').exists()]
    assert len(pending)<=len(cards)
    def run(pair):
        i,gpu=pair
        with (OUT/f'worker{i}.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_causal_pareto_kd','worker',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),
                           stdout=stream,stderr=subprocess.STDOUT,check=True)
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,zip(pending,cards)))


def seal():
    guard=gaze.generation_guard()
    units=read(primary.OUT/'plan.json')['units']
    tasks=[]
    totals=defaultdict(Counter)
    leaves={}
    for u in units:
        c=u['case']
        d,v=c['pair'],c['evaluated_video']
        for b in BUDGETS:
            root=OUT/'units'/b/d/v
            p=root/'sealed.json'
            rec=read(p)
            calls,h=reference(u,b)
            assert not rec['GT_open_attempts'] and rec['calls']==calls and rec['budget_sha']==h
            for w,k in rec['outputs'].items():
                assert k['answers_sha']==sha(root/w/'answers.json') and k['steps']==4800
            for task in rec['tasks']:
                gaze.verify_predictions(Path(task['folder']))
            totals[b].update(queries=rec['queries'],calls=calls,controls=len(rec['tasks']))
            leaves[str(root)]=sha(p)
            tasks.extend(rec['tasks'])
    assert len(tasks)==148*6*4 and not guard
    assert all(x['queries']==3506 for x in totals.values())
    assert totals['F25']['calls']==14038 and totals['FULL']['calls']==55019
    write(OUT/'before_GT.json',dict(units=leaves,tasks=tasks,totals=totals,GT_open_attempts=0))


def evaluate():
    f=OUT/'before_GT.json'
    s=read(f)
    assert not s['GT_open_attempts']
    official=gaze.official_part(f,OUT/'official.json')['official']
    arms=defaultdict(list)
    for task in s['tasks']:
        arms[task['pair'],task['method']].append(task)
    result_rows={}
    for (d,key),tasks in arms.items():
        scores,_,error=result(tasks)
        result_rows.setdefault(d,{})[key]=dict(scores=scores,error=error)
    write(primary.PUBLIC/(NAME+'.json'),dict(results=result_rows,totals=s['totals'],official=official,
                                         seal=sha(f),GT_open_attempts=0))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','smoke','view_smoke','worker','wait_primary','launch','seal','evaluate'))
    parser.add_argument('shard',type=int,nargs='?')
    args=parser.parse_args()
    if args.phase=='worker':
        worker(args.shard)
    elif args.phase=='smoke':
        worker(smoke=True)
    else:
        globals()[args.phase]()
