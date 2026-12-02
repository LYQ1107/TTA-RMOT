"""Extend the adopted strictly causal readout to the other budget points."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_generic_reassign as gaze
from scripts.a800_face_causal_count_transport import native_scores
from scripts.a800_face_dance_early_presence import gate as dance_gate
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_tracker_type import apply as kitti_decode, intent, typed_candidates
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_team_occupancy import SIGNALS, predict as sports_decode
from scripts.a800_face_group_glance_scope import configure_worker
from scripts.a800_face_measurement_tables import PUBLIC

read, sha, write = gaze.read, gaze.file_sha, gaze.atomic_json
NAME = 'face_causal_pareto_20261202'
OUT = gaze.OUT.parent / NAME
TAGS = ('F10','F15','F20','F25','EARLY')
RATIOS = dict(F10=.030,F15=.045,F20=.060,F25=.075,EARLY=.075)
CASES = (('C1','dancetrack0004'),('C2','0005'),('C3','v_00HRwkvvjtQ_c001'),
         ('C4','v_00HRwkvvjtQ_c001'),('C5','0005'),('C6','dancetrack0004'))


def charge(tag, n_queries, seen, used, batch, probabilities, reserved):
    gross=max(1,round(RATIOS[tag]*n_queries*seen))
    credit=min(batch,max(0,gross-used))
    # At low ambiguity, postpone another paid observation, never reuse prior answers.
    # Keep an exploration path when the unused credit reaches two full batches.
    if (tag=='EARLY' and used>=2*n_queries and not reserved and gross-used<8
        and np.quantile(4*probabilities*(1-probabilities),.95)<.30):
        return 0,gross
    return credit,gross


class BudgetGaze(gaze.ReallocatedGaze):
    def __init__(self,*args,tag,**kw):
        super().__init__(*args,**kw)
        self.tag=tag
        self.skipped=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        allowed, gross=charge(self.tag,self.nq,len(self.positions),self.count,batch,
                              prediction,self.comparisons.pending is not None)
        if not allowed:
            self.skipped+=int(self.tag=='EARLY' and gross>self.count)
            return np.empty(0,dtype=int),np.empty(0,dtype=int)
        return super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,
                              allowed,min(gross,available),descriptors)


def contract():
    p=np.full((2,3),.001)
    assert charge('F10',10,10,0,4,p,False)==(3,3)
    assert charge('F25',10,10,6,4,p,False)==(2,8)
    assert charge('EARLY',1,100,2,4,p,False)[0]==0
    assert charge('EARLY',1,100,2,4,p,True)[0]==4
    assert charge('EARLY',1,160,2,4,p,False)[0]==4
    assert charge('EARLY',1,100,2,4,np.ones_like(p)*.5,False)[0]==4
    assert charge('F20',10,10,6,4,p,False)==(0,6)
    print('PASS causal credit, rounding, cap, early stop, and paid confirmation protection',flush=True)


def case_table():
    return {(c['pair'],c['evaluated_video']):c for c in gaze.cohort('full')}


def original_book(d,v,target):
    folder=(gaze.OUT/'FEEDBACK'/d/v if target=='SportsMOT' else gaze.EDGE/'RSI'/d/v)
    s=read(folder/'sealed.json')
    f=folder/'actions.json'
    assert sha(f)==s['files']['actions.json'] and not s.get('gt',s.get('GT_open_attempts'))
    return f


def plan():
    guard=gaze.generation_guard()
    cases=case_table()
    parents=adopted()
    assert set(cases)==set(parents) and len(cases)==148
    units=[]
    for (d,v),c in sorted(cases.items()):
        book=original_book(d,v,c['target'])
        assert sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
        record=Path(parents[d,v]['folder'])/'predictions_seal.json'
        assert not read(record)['GT_open_attempts']
        units.append(dict(case=c,parent=parents[d,v],parent_sha=sha(record),book=str(book),book_sha=sha(book)))
    assert sum(read(Path(u['parent']['folder'])/'predictions_seal.json')['episode_count'] for u in units)==3506
    assert not guard
    write(OUT/'plan.json',dict(units=units,GT_open_attempts=0,tags=TAGS))


def events(actions, ids):
    result=defaultdict(list)
    for row in actions:
        assert max(row['causal_frames'])<=row['frame_id']
        result[row['frame_id']].append((ids[row['query_id']],row['track_id'],row['probability']))
    return result


def masks(c, md, actions, output, learner, cutoff=None):
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    if 'width' not in bank:
        ext='.jpg' if t=='SportsMOT' else '.png'
        with Image.open(Path(bank['image_root'])/f'{int(obs[:,0].min()):06d}{ext}') as image:
            bank['width']=image.width
    keep=np.ones(len(obs),bool) if cutoff is None else obs[:,0]<=cutoff
    x=obs[keep]
    ids={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    ticket=events(actions,ids)
    decoded=gaze.outputs(c,output['LEARNED']>0,learner,md,limit=cutoff)
    if t=='Dance':
        return dance_gate(decoded['HOLD'],x,ticket)[0]['AFFIRMATIVE']
    if t=='KITTI-V2':
        texts=[q['query_text'] for q in read(Path(c['temporal_queries']))['queries']]
        types,_=typed_candidates(md['videos'][v])
        cols={}
        for tr in np.unique(x[:,1]):
            ix=np.flatnonzero(x[:,1]==tr)
            cols[tr]=ix[np.argsort(x[ix,0])]
        _,protect=gaze.live_masks(decoded['STRICT'],x,learner.calls,cols)
        return kitti_decode(decoded['HOLD'],protect,types[keep],[intent(q) for q in texts])['TYPE_GENERIC']
    q=SIGNALS/v/'sealed.json'
    z=read(q)
    assert not z['gt'] and read(SIGNALS/'before_GT.json')['outputs'][str(q)]==sha(q)
    sig=q.with_name('signals.npz')
    assert sha(sig)==z['data']
    queries={int(i):(-1 if a[0]=='left' else 1) for i,a in z['queries'].items() if a[2]=='SIDE_TEAM player'}
    with np.load(sig) as payload:
        coords=payload['prefix'][keep]
    passed={f:[(q,tr) for q,tr,_ in rows if q in queries] for f,rows in ticket.items()}
    m=sports_decode(decoded['SCOPE'],x,native_scores(d,v,md)[:,keep],coords,queries,passed)[0]
    return m['TWO_GROUP']


def replay_case(unit,tag,root,teacher=None,journal=None,cutoff=None):
    c=unit['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    agent=[]
    def factory(*args):
        x=BudgetGaze(*args,reader=gaze.Reader(c),dest=root,tag=tag,
                     mode='FEEDBACK' if t=='SportsMOT' else 'KEEP',video=v)
        agent.append(x)
        return x
    outputs={}
    _,paid,stats=gaze.stream(c,teacher,root,cutoff=cutoff,journal=journal,ranker_class=factory,
                         feature_root=gaze.INPUT/'student'/d,extra_readouts=outputs,external_budget=False)
    consumed=paid if journal is None else journal
    md=gaze.subset_metadata(t,v)
    selection=masks(c,md,consumed,outputs,agent[0],cutoff)
    return selection,paid,stats,agent[0].skipped


def verify_parent(unit,root):
    c=unit['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    old_book=Path(unit['book'])
    parent=unit['parent']
    assert sha(old_book)==unit['book_sha']
    assert sha(Path(parent['folder'])/'predictions_seal.json')==unit['parent_sha']
    journal=read(old_book)
    mask,paid,stats,_=replay_case(unit,'F25',root,journal=journal)
    meta=gaze.subset_metadata(t,v)
    assert not paid and stats['actual_calls']==len(journal)
    np.testing.assert_array_equal(mask,gaze.mask_from_seal(Path(parent['folder']),meta))
    return dict(task=dict(parent,method='F25'),calls=len(journal),queries=len(meta['episodes']),book=unit['book_sha'],
                new_calls=0,GT_open_attempts=0,reference=True)


def pilot_unit(unit):
    c=unit['case']
    d,v=c['pair'],c['evaluated_video']
    path=OUT/'pilot'/d/v
    path.mkdir(parents=True,exist_ok=True)
    t0=perf_counter()
    out=dict(verify_parent(unit,path),seconds=perf_counter()-t0)
    print('verified archived 25 percent',d,v,flush=True)
    return d+'/'+v,out


def pilot():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    units={(u['case']['pair'],u['case']['evaluated_video']):u for u in read(p)['units']}
    with ProcessPoolExecutor(len(CASES)) as pool:
        report=dict(pool.map(pilot_unit,(units[key] for key in CASES)))
    assert not guard
    write(OUT/'pilot.json',dict(units=report,plan=sha(p),GT_open_attempts=0))


def one(unit,tag,teacher):
    guard=gaze.generation_guard()
    c=unit['case']
    d,v,t=c['pair'],c['evaluated_video'],c['target']
    root=OUT/'units'/tag/d/v
    root.mkdir(parents=True,exist_ok=True)
    f=root/'sealed.json'
    if f.exists():
        row=read(f)
        assert not row['GT_open_attempts'] and row['input']==unit['parent_sha']
        if not row['reference']:
            assert row['book']==sha(root/'actions.json') and row['batches_sha']==sha(root/'batches.json')
        gaze.verify_predictions(Path(row['task']['folder']))
        return
    t0=perf_counter()
    if tag=='F25':
        row=verify_parent(unit,root)
    else:
        teacher.start()
        mask,actions,stats,skipped=replay_case(unit,tag,root,teacher=teacher)
        meta=gaze.subset_metadata(t,v)
        obs=np.asarray(meta['videos'][v]['observations'])
        assert len(actions)==stats['actual_calls']==teacher.usage['calls']
        assert all(not x['cache_hit'] for x in actions)
        assert len(actions)<=max(1,round(RATIOS[tag]*len(meta['episodes'])*len(np.unique(obs[:,1]))))
        middle=int((obs[:,0].min()+obs[:,0].max())//2)
        prefix,_,_,_=replay_case(unit,tag,root,journal=actions,cutoff=middle)
        np.testing.assert_array_equal(prefix,mask[:,obs[:,0]<=middle])
        dst=root/'predictions'
        gaze.seal_mask(dst,meta,mask.ravel(),target=t,model=gaze.PAIRS[d][0],method=tag,GT_open_attempts=len(guard))
        gaze.verify_predictions(dst)
        write(root/'actions.json',actions)
        write(root/'batches.json',teacher.batches)
        row=dict(task=dict(pair=d,video=v,method=tag,folder=str(dst)),calls=len(actions),new_calls=len(actions),
                queries=len(meta['episodes']),book=sha(root/'actions.json'),batches_sha=sha(root/'batches.json'),
                cost=dict(teacher.usage),observed=stats,skipped_frames=skipped,GT_open_attempts=0,reference=False)
    assert not guard
    write(f,dict(row,input=unit['parent_sha'],wall_seconds=perf_counter()-t0))
    print('sealed',tag,d,v,row['calls'],round(perf_counter()-t0,2),flush=True)


def worker(i):
    configure_worker()
    pin=OUT/'admission.json'
    config=read(pin)
    assert config['plan']==sha(OUT/'plan.json')
    units=read(OUT/'plan.json')['units']
    teacher=gaze.MeteredTeacher(OUT/f'worker{i}.sqlite')
    t0=perf_counter()
    for idx,tag in config['workers'][i]:
        one(units[idx],tag,teacher)
    model=teacher.client.close() if teacher.client else None
    write(OUT/f'worker{i}_done.json',dict(seconds=perf_counter()-t0,gpu=os.environ['CUDA_VISIBLE_DEVICES'],teacher=model))


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    assert read(OUT/'pilot.json')['plan']==sha(p)
    cards,snapshot=gaze.admit()
    assert cards
    f=OUT/'admission.json'
    if not f.exists():
        workers=[[] for _ in cards]
        load=np.zeros(len(cards))
        units=read(p)['units']
        jobs=[(idx,tag,c['case']['logical_budget']) for idx,c in enumerate(units) for tag in TAGS]
        for idx,tag,n in sorted(jobs,key=lambda x:-(100+x[2])*(.35 if x[1]=='F25' else 1)):
            j=int(np.argmin(load))
            workers[j].append((idx,tag))
            load[j]+=(100+n)*(.35 if tag=='F25' else 1)
        assert not guard
        write(f,dict(workers=workers,plan=sha(p),cards=cards,snapshot=snapshot))
    conf=read(f)
    assert conf['plan']==sha(p)
    todo=[i for i in range(len(conf['workers'])) if not (OUT/f'worker{i}_done.json').exists()]
    assert len(todo)<=len(cards)
    def run(x):
        i,gpu=x
        with (OUT/f'worker{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_causal_pareto','worker',str(i)],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,zip(todo,cards)))


def seal():
    guard=gaze.generation_guard()
    plan=OUT/'plan.json'
    verified={}
    tasks=[]
    stats=defaultdict(Counter)
    for u in read(plan)['units']:
        c=u['case']
        d,v=c['pair'],c['evaluated_video']
        for tag in TAGS:
            root=OUT/'units'/tag/d/v
            file=root/'sealed.json'
            row=read(file)
            assert row['input']==u['parent_sha'] and not row['GT_open_attempts']
            if not row['reference']:
                assert row['book']==sha(root/'actions.json') and row['batches_sha']==sha(root/'batches.json')
            gaze.verify_predictions(Path(row['task']['folder']))
            verified[str(root)]=sha(file)
            tasks.append(row['task'])
            stats[tag].update(calls=row['calls'],queries=row['queries'],new_calls=row['new_calls'])
    assert len(verified)==len(tasks)==740 and not guard
    assert all(r['queries']==3506 for r in stats.values()) and stats['F25']['calls']==14038
    write(OUT/'before_GT.json',dict(units=verified,tasks=tasks,coverage=stats,plan=sha(plan),GT_open_attempts=0))


def evaluate():
    path=OUT/'before_GT.json'
    r=read(path)
    assert not r['GT_open_attempts'] and r['plan']==sha(OUT/'plan.json')
    official=gaze.official_part(path,OUT/'official.json')['official']
    results={}
    means={}
    for tag in TAGS:
        values={}
        for d in gaze.PAIRS:
            tasks=[t for t in r['tasks'] if t['method']==tag and t['pair']==d]
            s,_,error=result(tasks)
            calls=sum(read(OUT/'units'/tag/d/m['video']/'sealed.json')['calls'] for m in tasks)
            values[d]=dict(metrics=s,exact_error=error,calls=calls,videos=len(tasks))
        means[tag]=float(np.mean([v['metrics']['HOTA'] for v in values.values()]))
        results[tag]=values
    assert abs(means['F25']-43.660153324208046)<1e-12
    write(PUBLIC/(NAME+'.json'),dict(results=results,macro=means,coverage=r['coverage'],official=official,
                                    seal=sha(path),GT_open_attempts=0))
    print(means,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plan','pilot','worker','launch','seal','evaluate'))
    parser.add_argument('shard',type=int,nargs='?')
    a=parser.parse_args()
    worker(a.shard) if a.phase=='worker' else globals()[a.phase]()
