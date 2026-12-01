"""Factor changes to gaze targets and sentences at the same original causal clock."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import softmax
from flex_uda.active.membership_value import expected_gain, Roster
from scripts.a800_face_membership_value import (OUT as MAIN, Gaze,Teacher,Reader,configure_worker,FEATURES,
    cases,read,file_sha,atomic_json,generation_guard,stream,subset_metadata,PAIRS,seal_mask,verify_predictions,METHODS)
from scripts.a800_face_shared_scene import CORE
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_shared_scene_report import task,metrics
from scripts.a800_face_measurement_tables import table


OUT=MAIN.parent/'face_membership_axis_20261201'
ARMS=('SENTENCE_FIXED','IDENTITY_FIXED')


class AxisRoster(Roster):
    def __init__(self,nq,clock,axis):
        super().__init__(nq)
        self.clock=clock
        self.axis=axis

    def choose(self,frame,tracks,h,parent_q,parent_k,active):
        old=read(self.clock/f'{frame}.json')
        position={int(t):i for i,t in enumerate(tracks)}
        old=[(q,position[t]) for q,t in old]
        assert len(old)==len(parent_q)==len(set(old))
        gain=expected_gain(softmax(self.log_weights,axis=1),h,.2+.6*h[:,0],self.trust(True))
        selected=[]
        for j,(oq,ok) in enumerate(old):
            blocked=set(selected)|set(old[:j]+old[j+1:])
            if self.axis=='SENTENCE_FIXED':
                allowed=[(oq,k) for k in sorted(range(len(tracks)),key=lambda k:tracks[k])]
            else:
                allowed=[(q,ok) for q in range(len(h))]
            options=[pair for pair in allowed if pair not in blocked and
                     (pair[0],tracks[pair[1]]) not in self.seen and gain[pair]>1e-10]
            selected.append(max(options,key=lambda pair:gain[pair]) if options else (oq,ok))
        q,k=np.array(selected).T
        result=super().choose(frame,tracks,h,q,k,False)
        return result[0],result[1],len(set(selected)-set(zip(parent_q,parent_k)))


def selection():
    return [c for c in cases() if c['pair'] in ('C1','C2','C3') and c['evaluated_video']==CORE[c['target']]]


def prepare():
    for c in selection():
        p,v=c['pair'],c['evaluated_video']
        src=MAIN/'ORIGINAL'/p/v;dest=OUT/'coordinates'/p/v;dest.mkdir(exist_ok=True,parents=True)
        assert file_sha(src/'forecasts.json')==read(src/'sealed.json')['files']['forecasts.json']
        groups={}
        for r in read(src/'forecasts.json'):groups.setdefault(r['frame'],[]).append([r['q'],r['track']])
        for f,pairs in groups.items():atomic_json(dest/f'{f}.json',pairs)


def one(p):
    configure_worker()
    guard=generation_guard()
    c=next(c for c in selection() if c['pair']==p)
    v=c['evaluated_video'];md=subset_metadata(c['target'],v)
    q_names=[e['expression_id'] for e in md['episodes']]
    clock=OUT/'coordinates'/p/v
    teacher=Teacher(OUT/(p+'.sqlite'))
    for arm in ARMS:
        folder=OUT/arm/p/v;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'sealed.json').exists():continue
        def build(*args):
            obj=Gaze(*args,reader=Reader(c),policy='VALUE')
            obj.roster=AxisRoster(obj.nq,clock,arm)
            return obj
        teacher.begin(folder);extra={}
        scores,actions,stats=stream(c,teacher,folder,ranker_class=build,feature_root=FEATURES,
                                    external_budget=False,extra_readouts=extra)
        actual={}
        for a in actions:actual.setdefault(a['frame_id'],[]).append([q_names.index(a['query_id']),a['track_id']])
        coord=0 if arm=='SENTENCE_FIXED' else 1
        swap=Counter()
        assert len(actual)==len(list(clock.glob('*.json')))
        for f,pairs in actual.items():
            old=read(clock/f'{f}.json')
            assert [x[coord] for x in old]==[x[coord] for x in pairs]
            swap['total']+=len(pairs);swap['changed']+=len(set(map(tuple,pairs))-set(map(tuple,old)))
        assert not guard and sum(a['cache_hit'] for a in actions)==0
        tasks=[]
        for m in METHODS:
            d=folder/m;d.mkdir(exist_ok=True)
            seal_mask(d,md,(extra[m]>0).ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=0)
            tasks.append(dict(pair=p,video=v,folder=str(d),method=m))
        f=folder/'actions.json';atomic_json(f,actions)
        atomic_json(folder/'sealed.json',dict(tasks=tasks,swaps=swap,stats=stats,actions=file_sha(f),GT_open_attempts=0))
    if teacher.client:teacher.client.close()


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    tasks=[];dirs={}
    for c in selection():
        for a in ARMS:
            d=OUT/a/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
            assert file_sha(d/'actions.json')==s['actions'] and not s['GT_open_attempts']
            dirs[str(d)]=file_sha(d/'sealed.json')
            for t in s['tasks']:verify_predictions(Path(t['folder']))
            tasks+=s['tasks']
    assert len(tasks)==18
    atomic_json(OUT/'before_GT.json',dict(tasks=tasks,units=dirs,GT_open_attempts=0))
    atomic_json(OUT/'official_eval.json',evaluate_many(tasks,max_workers=4))
    from scripts.a800_face_membership_coverage import load_eval_gt, overlaps, matched_pairs,gt_root
    rows=[];data={}
    for c in selection():
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        md=subset_metadata(t,v);bank=md['videos'][v]
        obs=np.array(bank['observations']);mot=np.array([l.split(',')[:6] for l in bank['lines']],float)
        xy=mot[:,2:].copy();xy[:,2:]+=xy[:,:2]
        ofs,=np.unique(mot[:,0]-obs[:,0])
        truths={e['expression_id']:load_eval_gt(gt_root(t),v,e['expression_id']) for e in md['episodes']}
        ref=MAIN/'ORIGINAL'/p/v
        old=read(ref/'actions.json')
        for a in ('ORIGINAL',*ARMS,'VALUE'):
            d=(MAIN if a in ('ORIGINAL','VALUE') else OUT)/a/p/v
            events=read(d/'actions.json');positive=0
            for r in events:
                f=r['frame_id'];ix=np.flatnonzero(obs[:,0]==f)
                truth=truths[r['query_id']].get(int(f+ofs),[])
                assigned=matched_pairs(overlaps(xy[ix],[box for _,box in truth]),list(range(len(ix))))
                positive+=int(any(obs[ix[j],1]==r['track_id'] for j in assigned))
            def keys(records):return {(r['frame_id'],r['query_id'],r['track_id']) for r in records}
            vals={m:metrics([task(d,m)]) for m in METHODS}
            changed=len(keys(events)-keys(old))
            # Offline membership-level GT recovered/lost against the same pre-existing VISUAL control.
            from scripts.a800_face_membership_value import mask_from_seal
            first=mask_from_seal(ref/'VISUAL',md);second=mask_from_seal(d/'RSI',md)
            recovered=lost=0
            for q,e in enumerate(md['episodes']):
                for f in np.unique(obs[first[q]!=second[q],0]):
                    ix=np.flatnonzero(obs[:,0]==f)
                    boxes=truths[e['expression_id']].get(int(f+ofs),[])
                    io=overlaps(xy[ix],[b for _,b in boxes])
                    l=set(matched_pairs(io,np.flatnonzero(first[q,ix]).tolist()).values())
                    r=set(matched_pairs(io,np.flatnonzero(second[q,ix]).tolist()).values())
                    recovered+=len(r-l);lost+=len(l-r)
            rows.append([p,v,a,len(events),changed,positive,*[vals[m]['HOTA'] for m in METHODS],recovered,lost])
            data[p+'/'+a]=dict(metrics=vals,paid=len(events),changed=changed,paid_positive=positive,recovered=recovered,lost=lost)
    atomic_json(PUBLIC/'face_membership_axis_20261201.json',data)
    (PUBLIC/'face_membership_axis_20261201.md').write_text('# 固定句子或身份的配对实测\n\n'+table(
        ['方向','视频','固定轴','调用','换对','问到正轨迹观测','VISUAL','后验','递归融合','恢复GT','丢失GT'],rows)+
        '\n\n每个方向只有一个视频。原坐标及两维均可变的臂复用相同视频上已封存的付款和预测。两条单因素臂为真实新问，GT 只在整批预测封存之后使用。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('cmd',choices=['prepare','one','report']);ap.add_argument('--pair')
    a=ap.parse_args()
    if a.cmd=='prepare':prepare()
    elif a.cmd=='one':one(a.pair)
    else:report()

