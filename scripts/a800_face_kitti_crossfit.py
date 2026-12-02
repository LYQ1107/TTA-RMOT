"""Causal opposite-track-fold propagation with direct same-ID preservation."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.special import expit, logit

from flex_uda.active.prefix_rkhs import EvidenceStream, PrefixRanker
from scripts import a800_face_kitti_joint_clock as joint
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_measurement_tables import table

NAME='face_kitti_crossfit_20261202'
OUT=joint.OUT.with_name(NAME)
REPORT=joint.REPORT.with_name(NAME)
gaze, read, write, sha = joint.gaze, joint.read, joint.write, joint.sha
BOOKS=('P',*joint.ARMS)
ARMS=('FOLD','HALF','RECURSIVE','RECURSIVE_at_JOINT','JOINT_at_RECURSIVE')


class ConvexReadout:
    def __init__(self,groups):
        self.groups=np.asarray(groups)
        p=int(max(groups))+1
        self.gain=np.zeros(p)
        self.precision=np.full(p,8.)
        self.count=0
        self.brier=np.zeros(3)

    def weight(self):
        return np.clip(self.gain/self.precision,0.,1.)[self.groups,None]

    def add(self,q,prior,fold,answer,old_weight):
        delta=fold-prior
        np.add.at(self.gain,self.groups[q],delta*(answer-prior))
        np.add.at(self.precision,self.groups[q],delta**2)
        preds=np.stack([prior,fold,prior+old_weight[q,0]*delta])
        self.brier+=np.square(preds-answer).sum(1)
        self.count+=len(q)


class FoldReplay(PrefixRanker):
    def __init__(self,*args,clock,groups):
        super().__init__(*args)
        k=self.streams[0].query_kernel
        self.folds=[[EvidenceStream(k),EvidenceStream(k)] for _ in range(2)]
        self.clock=clock
        self.readout=ConvexReadout(groups)
        self.seen=set()
        self.calls=defaultdict(list)
        # The existing stream writer records pair-only counters on all learners.
        self.trace=[]
        self.next_changed=0
        self.pair_actions=0

    def forecast(self,tracks,features,margin):
        output=np.empty_like(margin,dtype=np.float64)
        for fold,banks in enumerate(self.folds):
            keep=tracks%2==fold
            if not keep.any():
                continue
            assert all((b.tracks%2!=fold).all() for b in banks)
            p=[expit(margin[:,keep]+b.residuals(b.track_cross(tracks[keep],x[keep])))
               for b,x in zip(banks,features,strict=True)]
            output[:,keep]=np.mean(p,axis=0)
        return output

    def step(self,frame,tracks,boxes,features,valid,margin,ask):
        desc=self.descriptors_for_frame(frame,tracks,boxes,features,valid)
        base=expit(margin.astype(float))
        fold=self.forecast(tracks,desc,margin)
        w=self.readout.weight()
        rows=self.clock.get(frame)
        if rows:
            cols={int(t):i for i,t in enumerate(tracks)}
            q=np.array([r[0] for r in rows])
            j=np.array([cols[r[1]] for r in rows])
            y=np.array(ask(q,j),dtype=float)
            keys=[(int(r),int(t)) for r,t in zip(q,tracks[j],strict=True)]
            new=np.array([k not in self.seen for k in keys],dtype=bool)
            if new.any():
                self.readout.add(q[new],base[q[new],j[new]],fold[q[new],j[new]],y[new],w)
            self.seen.update(keys)
            for key,reply in zip(keys,y,strict=True):
                self.calls[key].append((frame,float(reply)))
            for other,banks in enumerate(self.folds):
                select=tracks[j]%2!=other
                if select.any():
                    i,k=q[select],j[select]
                    ylogit=logit(y[select].clip(expit(-6),expit(6)))-margin[i,k]
                    for b,x in zip(banks,desc,strict=True):
                        b.append(i,tracks[k],x[k],ylogit)
            self.count+=len(q)
            fold=self.forecast(tracks,desc,margin)
        values={'FOLD':fold,'HALF':.5*(base+fold),'RECURSIVE':base+w*(fold-base)}
        self.readouts={k:logit(v.clip(1e-8,1-1e-8)) for k,v in values.items()}
        return self.readouts['RECURSIVE']


def contract():
    k=np.array([[1.,.1],[.1,1.]])
    bank=EvidenceStream(k)
    bank.append(np.array([0]),np.array([4]),np.array([[.1,.2]]),np.array([2.]))
    f=FoldReplay.__new__(FoldReplay)
    f.folds=[[EvidenceStream(k),EvidenceStream(k)],[bank,bank]]
    features=[np.array([[.1,.2],[.1,.2]])]*2
    a=f.forecast(np.array([4,7]),features,np.zeros((2,2)))
    np.testing.assert_array_equal(a[:,0],[.5,.5])
    assert (a[:,1]>.5).all()
    r=ConvexReadout([0,1])
    w=r.weight()
    r.add(np.array([0]),np.array([.2]),np.array([.8]),np.array([.9]),w)
    np.testing.assert_array_equal(w,[[0.],[0.]])
    assert 0<r.weight()[0,0]<1 and r.weight()[1,0]==0
    np.testing.assert_allclose(r.brier,[(.2-.9)**2,(.8-.9)**2,(.2-.9)**2])
    obs=np.array([[1,4],[1,7],[1,10],[2,4],[2,7],[2,10]])
    fixed=np.array([[False,False,False,True,False,False]])
    donor=np.array([[True,False,False,True,True,False]])
    p=protected_projection(obs,np.array([[3.,4.,9.,1.,7.,8.]]),donor,fixed)
    np.testing.assert_array_equal(p,[[False,False,True,True,False,True]])
    print('PASS disjoint track bank, causal initial weight, and closed-form fit',flush=True)


def direct_cells(obs,nq,calls):
    result=np.zeros((nq,len(obs)),dtype=bool)
    tracks={i:np.flatnonzero(obs[:,1]==i) for i in np.unique(obs[:,1])}
    for (q,k),rows in calls.items():
        cols=tracks[k]
        idx=np.searchsorted([f for f,_ in rows],obs[cols,0],side='right')-1
        answer=np.asarray([p for _,p in rows])
        result[q,cols]=(idx>=0)&(answer[idx]!=.5)
    return result


def protected_projection(obs,order,count_donor,fixed):
    output=count_donor & fixed
    for cols in gaze.by_frame(obs).values():
        needed=(count_donor[:,cols] & ~fixed[:,cols]).sum(1)
        rank=np.argsort(np.argsort(-np.where(fixed[:,cols],-np.inf,order[:,cols]),axis=1,kind='stable'),
                        axis=1,kind='stable')
        output[:,cols]|=(rank<needed[:,None])
        np.testing.assert_array_equal(output[:,cols].sum(1),count_donor[:,cols].sum(1))
    np.testing.assert_array_equal(output[fixed],count_donor[fixed])
    return output


def decode(case,folder,queries,journal,groups,*,cutoff=None):
    clock=defaultdict(list)
    for a in journal:
        clock[a['frame_id']].append((queries[a['query_id']],a['track_id']))
    held=[]
    def factory(*args):
        a=FoldReplay(*args,clock=clock,groups=groups)
        held.append(a)
        return a
    output={}
    _,paid,stats=gaze.stream(case,None,folder,journal=journal,cutoff=cutoff,ranker_class=factory,
                              feature_root=gaze.INPUT/'student'/case['pair'],external_budget=False,extra_readouts=output)
    assert not paid and stats['actual_calls']==sum(len(v) for f,v in clock.items() if cutoff is None or f<=cutoff)
    return output,held[0]


def evaluate_unit(job):
    row,arm=job
    guard=gaze.generation_guard()
    start=perf_counter()
    case=row['unit']['case']
    d,v=case['pair'],case['evaluated_video']
    root=OUT/'units'/d/v/arm
    root.mkdir(parents=True,exist_ok=True)
    marker=root/'sealed.json'
    base,book,parent,md,obs,setup=joint.input_for(row)
    j=joint.OUT/'units'/d/v/arm
    live=read(joint.OUT/'before_GT.json')
    assert not live['GT_open_attempts']
    if arm=='P':
        native_group=base['task']
        p=joint.OUT/'prior'/d/v
        r=read(p/'sealed.json')
        assert read(joint.OUT/'priors.json')['units'][str(p)]==sha(p/'sealed.json')
    else:
        assert sha(j/'sealed.json')==live['units'][str(j)]
        r=read(j/'sealed.json')
        assert not r['GT_open_attempts']
        native_group=r['tasks'][0]
        book=j/'actions.json'
        assert sha(book)==r['actions']
    assert not r['GT_open_attempts']
    if marker.exists():
        s=read(marker)
        assert s['book']==sha(book) and not s['GT_open_attempts']
        for t in s['tasks']:
            gaze.verify_predictions(Path(t['folder']))
        return str(root),sha(marker)
    journal=read(book)
    assert len(journal)==row['calls']
    ids={ep['expression_id']:q for q,ep in enumerate(md['episodes'])}
    vocabulary={x:i for i,x in enumerate(sorted(set(setup['groups'])))}
    groups=[vocabulary[g] for g in setup['groups']]
    output,learner=decode(case,root,ids,journal,groups)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    prefix,short=decode(case,root,ids,journal,groups,cutoff=cut)
    published=gaze.mask_from_seal(Path(native_group['folder']),md)
    tasks=[]
    masks={}
    order=None
    for key in ARMS[:3]:
        score=output[key]
        mask=joint.primary.masks(case,md,journal,{'LEARNED':score},learner)
        small=joint.primary.masks(case,md,[a for a in journal if a['frame_id']<=cut],
                                 {'LEARNED':prefix[key]},short,cutoff=cut)
        np.testing.assert_array_equal(small,mask[:,obs[:,0]<=cut])
        if key=='RECURSIVE':
            order=joint.swap.operational_order(score,mask,obs)
        masks[key]=mask
    protected=direct_cells(obs,len(md['episodes']),learner.calls)
    np.testing.assert_array_equal(masks['RECURSIVE'][protected],published[protected])
    alternate_order=(p if arm=='P' else j)/'order.npy'
    assert sha(alternate_order)==r['order']
    masks['RECURSIVE_at_JOINT']=protected_projection(obs,order,published,protected)
    masks['JOINT_at_RECURSIVE']=protected_projection(obs,np.load(alternate_order,mmap_mode='r'),
                                                     masks['RECURSIVE'],protected)
    for key,mask in masks.items():
        p=root/key
        gaze.seal_mask(p,md,mask.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],
                       method=key,GT_open_attempts=len(guard))
        gaze.verify_predictions(p)
        tasks.append(dict(pair=d,video=v,method=key,folder=str(p)))
    assert not guard
    write(marker,dict(tasks=tasks,original=dict(native_group,method='JOINT'),book=sha(book),calls=len(journal),
                      observed=learner.readout.count,brier=learner.readout.brier.tolist(),
                      seconds=perf_counter()-start,GT_open_attempts=0))
    print(d,v,arm,'sealed',len(journal),round(perf_counter()-start,1),flush=True)
    return str(root),sha(marker)


def generate():
    guard=gaze.generation_guard()
    work=[(row,arm) for row in joint.fixed.registration() for arm in BOOKS]
    with ProcessPoolExecutor(12) as pool:
        seals=dict(pool.map(evaluate_unit,work))
    tasks=[t for unit in seals for t in read(Path(unit)/'sealed.json')['tasks']]
    assert not guard and len(seals)==24 and len(tasks)==120
    write(OUT/'before_GT.json',dict(units=seals,tasks=tasks,GT_open_attempts=0))


def evaluate():
    f=OUT/'before_GT.json'
    receipt=read(f)
    assert not receipt['GT_open_attempts']
    official=gaze.official_part(f,OUT/'official.json')['official']
    jobs=defaultdict(lambda: defaultdict(list))
    audits=defaultdict(lambda: np.zeros(4))
    for path,h in receipt['units'].items():
        p=Path(path)
        assert sha(p/'sealed.json')==h
        r=read(p/'sealed.json')
        d,v,a=p.parts[-3:]
        for task in [r['original'],*r['tasks']]:
            jobs[d,a][task['method']].append(task)
        audits[d,a]+=np.array([r['observed'],*r['brier']])
    metrics={}
    rows=[]
    signals=[]
    passed={}
    for (d,a),arms in sorted(jobs.items()):
        m={}
        for method,ts in arms.items():
            x,_,err=result(ts)
            assert len(ts)==4 and err<=1e-9
            m[method]=x
        metrics.setdefault(d,{})[a]=m
        p=m['JOINT']['HOTA']
        values=[m[k]['HOTA'] for k in ARMS]
        rows.append([d,a,p,*values,values[2]-p,values[3]-p,values[2]-values[4]])
        count,*s=audits[d,a]
        signals.append([d,a,int(count),*[v/count for v in s]])
        if a=='STATIC':
            passed[d]=values[2]>max(p,values[1],values[4]) and values[3]>=p
    rec=dict(metrics=metrics,rows=rows,prequential=signals,official=official,passed=passed,
             GT_open_attempts=0,seal=sha(f),new_teacher_calls=0,new_GPU_calls=0)
    write(REPORT.with_suffix('.json'),rec)
    doc='# KITTI 因果跨轨留出读出\n\n'
    doc+=table(['方向','答复来源','完整 JOINT','FOLD','HALF','RECURSIVE','递归@JOINT','JOINT@递归',
                 '递归原生差','固定 JOINT 人数的排序差','固定递归人数的排序差'],rows)
    doc+='\n\n'+table(['方向','答复来源','首次同句同轨核对数','冻结 Brier','跨折 Brier','递归 Brier'],signals)
    doc+=f'\n\n两向共同晋级门槛{"通过" if all(passed.values()) else "未通过"}。'
    doc+='教师答复只用于留出预测损失与时序校准。零新增教师与 GPU，所有预测先封存再独立官评。 [登记](face_kitti_crossfit_20261202_PROTOCOL.md)\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    print(rows,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().phase]()
