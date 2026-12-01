"""Hold actual Sports acquisition addresses fixed while intervening on only generic evidence."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse

import numpy as np

from scripts.a800_face_generic_reassign import (
    OUT as LIVE, ReallocatedGaze, Reader, INPUT, DIRECTIONS, stream, outputs, PAIRS,
)
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import (
    atomic_json, cohort, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)

OUT=LIVE.parent/'face_generic_locked_20261202'
NAME='face_generic_locked_20261202'
ARMS=('LOCKED_DROP','LOCKED_PRIOR')


class Locked(ReallocatedGaze):
    def __init__(self,*args,arm,answers,**kw):
        self.arm=arm
        self.group=defaultdict(list)
        for a in answers:
            self.group[a['frame_id']].append(a)
        self.index={q:i for i,q in enumerate(kw.pop('ids'))}
        super().__init__(*args,mode='DROP' if arm=='LOCKED_DROP' else 'KEEP',**kw)
        self.shares=0

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        q,k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
        shot=self.group[frame]
        assert len(shot)==len(q)
        ix={int(tr):i for i,tr in enumerate(tracks)}
        rq=np.asarray([self.index[a['query_id']] for a in shot],int)
        rk=np.asarray([ix[a['track_id']] for a in shot],int)
        where={x:i for i,x in enumerate(zip(rq,rk))}
        keys=list(zip(q,k))
        self.tested=[(name,where[keys[a]],where[keys[b]],*rest)
                     for name,a,b,*rest in self.tested if keys[a] in where and keys[b] in where]
        self.selected_pairs=[(i,a,b) for i,a,b in self.selected_pairs if (i,a) in where and (i,b) in where]
        self.pending=[]
        for a,t in zip(rq,rk,strict=True):
            tr=int(tracks[t])
            past=self.parents.prev.get(tr)
            self.pending.append(dict(frame=int(frame),q=int(a),track=tr,proposed=bool(past[a]) if past is not None else False,
                                     fresh=(a,tr) not in self.parents.checked,parent_mean=float(self.parents.num[a]/self.parents.den[a])))
        return rq,rk

    def local_evidence(self,frame,tracks,q,k,y):
        generic=np.isin(q,list(self.generic))
        self.shares+=int(generic.sum())
        if self.arm=='LOCKED_DROP':
            return super().local_evidence(frame,tracks,q,k,y)
        result=super().local_evidence(frame,tracks,q,k,np.where(generic,.9,y))
        # The source prior updates the predictor but never becomes paid direct semantic evidence.
        for i,j in zip(q[generic],k[generic],strict=True):
            key=int(i),int(tracks[j])
            assert self.calls[key][-1]==(frame,.9)
            self.calls[key].pop()
            if not self.calls[key]:
                del self.calls[key]
        return result


def unit(c):
    guard=generation_guard()
    d,v=c['pair'],c['evaluated_video']
    root=OUT/d/v
    root.mkdir(parents=True,exist_ok=True)
    keep=LIVE/'KEEP'/d/v
    pin=read(keep/'sealed.json')
    f=keep/'actions.json'
    assert read(LIVE/'before_GT.json')['units'][str(keep)]==file_sha(keep/'sealed.json')
    assert not pin['gt'] and file_sha(f)==pin['files']['actions.json']
    actions=read(f)
    md=subset_metadata(c['target'],v)
    ids=[q['expression_id'] for q in md['episodes']]
    obs=np.asarray(md['videos'][v]['observations'])
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    useful=[]
    tasks=[]
    for m in ARMS:
        a=[]
        def factory(*args):
            model=Locked(*args,reader=Reader(c),dest=root,video=v,arm=m,answers=actions,ids=ids)
            a.append(model)
            return model
        full={};short={}
        stream(c,None,root,journal=actions,ranker_class=factory,feature_root=INPUT/'student'/d,
               external_budget=False,extra_readouts=full)
        source=outputs(c,full['LEARNED']>0,a[-1],md)
        amount=a[-1].shares
        assert amount==pin['generic']
        useful.append(amount)
        stream(c,None,root,journal=actions,ranker_class=factory,feature_root=INPUT/'student'/d,
               external_budget=False,extra_readouts=short,cutoff=cut)
        prefix=outputs(c,short['LEARNED']>0,a[-1],md,limit=cut)
        for n in ('HOLD','SCOPE'):
            np.testing.assert_array_equal(source[n][:,obs[:,0]<=cut],prefix[n])
            name=f'{m}_{n}'
            dst=root/name
            seal_mask(dst,md,source[n].ravel(),target=c['target'],model=PAIRS[d][0],method=name,GT_open_attempts=len(guard))
            verify_predictions(dst)
            tasks.append(dict(pair=d,video=v,method=name,folder=str(dst)))
    assert not guard
    atomic_json(root/'sealed.json',dict(gt=0,ref=file_sha(keep/'sealed.json'),tasks=tasks,calls=len(actions),masked=useful,
                             pins={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(root),file_sha(root/'sealed.json'),tasks


def seal():
    panel=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(panel)==90
    with ProcessPoolExecutor(10) as pool:
        files=list(pool.map(unit,panel))
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in files},
                tasks=[x for _,_,tasks in files for x in tasks]))


def report():
    p=OUT/'before_GT.json'
    g=read(p)
    assert g['gt']==0 and read(OUT/'official.json')['seal']==file_sha(p)
    combines=defaultdict(dict)
    for address,h in g['units'].items():
        loc=Path(address)
        s=read(loc/'sealed.json')
        assert file_sha(loc/'sealed.json')==h and s['gt']==0
        d,v=loc.parent.name,loc.name
        fresh=LIVE/'KEEP'/d/v/'sealed.json'
        assert file_sha(fresh)==s['ref']
        for t in s['tasks']:
            assert file_sha(Path(t['folder'])/'predictions_seal.json')==s['pins'][t['method']]
        combines[d][v]={t['method']:t for t in s['tasks']+read(fresh)['tasks']}
    records=[];results={}
    for d,case in sorted(combines.items()):
        modes=('KEEP',)+ARMS
        by_record={}
        for v,u in case.items():
            r=v.rsplit('_c',1)[0]
            r=by_record.setdefault(r,{m:np.zeros((2,19)) for m in u})
            for n,t in u.items():
                r[n]+=official([t])
        item={}
        for n in ('HOLD','SCOPE'):
            for m in modes:
                key=m+'_'+n
                h=metrics([u[key] for u in case.values()])
                effect=intervals(by_record,key,'KEEP_'+n,False)
                records.append([d,m,n,h['HOTA'],h['DetA'],h['AssA'],effect['delta'],ci(effect['ci95'])])
                item[key]=dict(metrics=h,delta=effect)
        results[d]=item
    atomic_json(PUBLIC/(NAME+'.json'),dict(replay_teacher_calls=1816,teacher_new=0,gt=0,results=results,seal=file_sha(p)))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 同址屏蔽或概率先验到底损失了多少',
        '实际问题地址来自已封存新 KEEP。两条回放只在当前帧取得这些地址，'
        '换入核的泛称答案。历史地址可能受对应 KEEP 的过去答复影响，'
        '这是条件干预对照。没有省去过去的调用。',
        table(['方向','方法','名单读出','HOTA','DetA','AssA','对同址 KEEP 差','95% 原录像聚类区间'],records),
        '弱先验 .9 进入原关系核和内部比较状态，未标成实际已问身份。'
        '其余答案原样复用。新增教师 0，所有预测先封存，生成 GT 打开 0。'
        '区间采用 2,000 次原录像聚类重采样、seed 0，全部开发集。',
        '[事后登记](face_generic_locked_protocol_20261202.md) · [动态精选结果](face_generic_reassign_20261201.md)',
    ))+'\n')
    print(records,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('cmd',choices=('seal','official','report'))
    mode=a.parse_args().cmd
    if mode=='official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[mode]()
