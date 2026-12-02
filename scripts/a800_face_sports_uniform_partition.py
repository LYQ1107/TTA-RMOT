"""Causal relative jersey clusters for the two SportsMOT source directions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP
from scripts import a800_face_chromatic as chroma
from scripts import a800_face_sports_floor_scope as workflow

NAME='face_sports_uniform_partition_20261202'
OUT=workflow.OUT.with_name(NAME)
REPORT=workflow.REPORT.with_name(NAME)
gaze,read,write,sha=workflow.gaze,workflow.read,workflow.write,workflow.sha
SPORTS=workflow.sports.SPORTS
TARGET=workflow.TARGET
ARMS=('SCENE_SET','FEEDBACK','SCENE_AT_PARENT','PARENT_AT_SCENE')


def parsed(texts):
    rules={}
    for q,text in enumerate(texts):
        tags=workflow.describe(text)
        if not tags or 'player' not in tags:
            continue
        traits=tags-workflow.SPORTS-{'player'}
        if len(traits)!=1:
            continue
        name,=traits
        if name in ('team:light','team:dark'):
            rules[q]=('light',int(name.endswith('light')))
        if name.startswith('worn:') and name[5:] in _V4_COLOR_MAP:
            rules[q]=('color',_V4_COLOR_MAP[name[5:]])
    return rules


def distribution(row):
    torso,surround=row[0],row[3]
    if torso[10]<16 or surround[10]<16:
        return None
    inside=(torso[:9]+.5)/(torso[10]+4.5)
    outside=(surround[:9]+.5)/(surround[10]+4.5)
    difference=np.maximum(inside-outside,0)
    hue=difference/difference.sum() if difference.sum()>.10 else inside
    return np.r_[hue,torso[9]/torso[10]]


def partition(feature, *, continuous=False):
    n=len(feature)
    if n<4:
        return None
    z=np.column_stack((np.sqrt(feature[:,:9]),feature[:,9]))
    element=lambda a,b:((a-b)**2).sum(-1)
    seed=z[np.argmax(element(z,z.mean(0)))]
    centers=z[[np.argmax(element(z,z.mean(0))),np.argmax(element(z,seed))]]
    for _ in range(8):
        distance=element(z[:,None],centers)
        group=distance.argmin(1)
        freq=np.bincount(group,minlength=2)
        if freq.min()==0:
            return None
        centers=np.stack([z[group==j].mean(0) for j in range(2)])
    distance=element(z[:,None],centers)
    group=distance.argmin(1)
    freq=np.bincount(group,minlength=2)
    total=float(element(z,z.mean(0)).sum())
    if freq.min()<max(2,.15*n) or distance.min(1).sum()>=.72*total:
        return None
    confidence=np.abs(distance[:,0]-distance[:,1])/np.maximum(distance.sum(1),1e-9)
    reduced=np.stack([feature[group==j].mean(0) for j in range(2)])
    result = group,confidence>=.35,reduced
    return (*result,confidence) if continuous else result


def signed(feature,model,rule):
    group,certain,means=model[:3]
    family,index=rule
    values=means[:,9] if family=='light' else means[:,index]
    if np.ptp(values)<.12 or (family=='color' and values.max()<.20):
        return np.zeros(len(group),np.int8)
    which=int(np.argmax(values) if family=='color' or index else np.argmin(values))
    hit=group==which
    keep=certain if family=='light' else certain & np.where(hit,feature[:,index]>=.20,feature[:,index]<=.12)
    return np.where(keep,np.where(hit,1,-1),0).astype(np.int8)


def replay(obs,base,fixed,source,hist,index,times,events,rules,*,include_signs=False,scene_only=False,
           continuous=False):
    if not rules and scene_only:
        return base, Counter()
    masks={m:base.copy() for m in ARMS[:2]}
    sign_all=None if scene_only else np.zeros_like(base,dtype=np.int8)
    affinity = np.zeros_like(base,dtype=np.float32) if continuous else None
    prior={}
    count=Counter()
    outcome=defaultdict(lambda:np.array([2.,2.]))
    audited=defaultdict(set)
    last_frame=None
    for f,cols in gaze.by_frame(obs).items():
        prev=prior if last_frame==f-1 else {}
        prior={}
        last_frame=f
        tracker=obs[cols,1]
        loaded={}
        for j,t in enumerate(tracker):
            time=int(times[cols[j]])
            old_time,old=prev.get(int(t),(-1,None))
            if old is None or old_time!=time:
                current=distribution(hist[index[cols[j]]])
                value=current if old is None or current is None else .6*old+.4*current
            else:
                value=old
            if value is not None:
                prior[int(t)]=(time,value)
                loaded[j]=value
        if len(loaded)<4:
            continue
        active=np.array(list(loaded))
        feature=np.array(list(loaded.values()))
        model=partition(feature,continuous=continuous)
        if model is None:
            continue
        for q,rule in rules.items():
            signs=signed(feature,model,rule)
            ids=cols[active]
            if continuous:
                affinity[q,ids] = signs*model[3]
            free=~fixed[q,ids]
            edit=free&(signs!=0)
            masks['SCENE_SET'][q,ids[edit]]=signs[edit]>0
            count.update(positive=int((signs==1).sum()),negative=int((signs==-1).sum()))
            if scene_only:
                continue
            sign_all[q,ids]=signs
            for cue in (-1,1):
                key=rule[0],cue
                trials=outcome[key]
                if len(audited[key])>=4 and trials[0]/trials.sum()>=.70:
                    use=free&(signs==cue)
                    masks['FEEDBACK'][q,ids[use]]=cue>0
                    count['calibrated_rows']+=int(use.sum())
        count['group_frames']+=1
        if scene_only:
            continue
        local={int(t):j for t,j in zip(tracker,cols,strict=True)}
        for q,t,response in events.get(f,()):
            signal=sign_all[q,local[t]] if q in rules and t in local else 0
            if not signal:
                continue
            key=rules[q][0],int(signal)
            if t in audited[key]:
                continue
            audited[key].add(t)
            support=response if signal==1 else 1-response
            outcome[key]+=np.array([support,1-support])
    if scene_only:
        return masks['SCENE_SET'], count
    parent=workflow.operational_order(source,base,obs)
    proposed=masks['SCENE_SET']
    signed_order=workflow.operational_order(source,sign_all!=-1,obs)
    rank=workflow.operational_order(signed_order,proposed,obs)
    assert np.array_equal(workflow.protected_projection(obs,rank,proposed,fixed),proposed)
    masks['SCENE_AT_PARENT']=workflow.protected_projection(obs,rank,base,fixed)
    masks['PARENT_AT_SCENE']=workflow.protected_projection(obs,parent,proposed,fixed)
    history={str(k):dict(n=len(audited[k]),reliability=float(v[0]/v.sum())) for k,v in outcome.items()}
    if continuous:
        return masks,count,history,sign_all,affinity
    return (masks,count,history,sign_all) if include_signs else (masks,count,history)


def contract():
    x=np.zeros((6,10))
    x[:3,1]=.9
    x[3:,2]=.9
    x[:3,9]=.75
    x[3:,9]=.28
    model=partition(x)
    np.testing.assert_array_equal(signed(x,model,('light',1)),[1,1,1,-1,-1,-1])
    np.testing.assert_array_equal(signed(x,model,('color',2)),[-1,-1,-1,1,1,1])
    assert partition(np.repeat(x[:1],6,axis=0)) is None
    assert set(parsed(['player in red','dark-side team player','player','goalkeeper']))=={0,1}
    print('PASS relative uniform grouping, ambiguity abstention and exact lexical scopes',flush=True)


def one(job):
    guard=gaze.generation_guard()
    task,old_pin=job
    d,v=task['pair'],task['video']
    root=OUT/'units'/d/v
    marker=root/'sealed.json'
    if marker.exists():
        assert read(marker)['parent_sha']==old_pin
        return str(root),sha(marker)
    md=gaze.subset_metadata(TARGET,v)
    source=workflow.sports.native_scores(d,v,md)
    obs=np.asarray(md['videos'][v]['observations'])
    provider=workflow.sports.context.swap.INDEPENDENT/'units'/d/v/'sealed.json'
    assert sha(provider)==old_pin
    receipt=read(provider)
    assert not receipt['GT_open_attempts']
    book=Path(receipt['book'])
    assert sha(book)==receipt['answers_sha']
    past=gaze.mask_from_seal(Path(task['folder']),md)
    rd=chroma.Reader(dict(target=TARGET,evaluated_video=v))
    assert np.array_equal(rd.obs,obs) and (rd.times[rd.index]<=obs[:,0]).all()
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    clock=defaultdict(list)
    records=defaultdict(list)
    for a in read(book):
        q,t,f,p=ids[a['query_id']],a['track_id'],a['frame_id'],a['probability']
        assert max(a['causal_frames'])<=f
        clock[f].append((q,t,p))
        records[q,t].append((f,p))
    fixed=workflow.sports.direct_cells(obs,len(ids),records)
    rules=parsed([q['query_text'] for q in md['episodes']])
    measured=rd.times[rd.index]
    out,use,trust=replay(obs,past,fixed,source,rd.hist,rd.index,measured,clock,rules)
    early=obs[:,0]<=(int(obs[:,0].max())+int(obs[:,0].min()))//2
    prefix=replay(obs[early],past[:,early],fixed[:,early],source[:,early],rd.hist,rd.index[early],
                  measured[early],clock,rules)[0]
    arms={}
    root.mkdir(parents=True,exist_ok=True)
    for key,pred in out.items():
        np.testing.assert_array_equal(pred[:,early],prefix[key])
        np.testing.assert_array_equal(pred[fixed],past[fixed])
        added,dropped=int((pred&~past).sum()),int((~pred&past).sum())
        dst=None
        if added or dropped:
            home=root/key
            gaze.seal_mask(home,md,pred.ravel(),target=TARGET,model=gaze.PAIRS[d][0],method=key,GT_open_attempts=len(guard))
            gaze.verify_predictions(home)
            dst=dict(pair=d,video=v,method=key,folder=str(home))
        arms[key]=dict(task=dst,added=added,dropped=dropped)
    assert not guard
    write(marker,dict(parent=dict(task,method='PARENT'),parent_sha=old_pin,arms=arms,
          scope=list(rules),generic=[],usage=use,trust=trust,evidence=rd.sha,GT_open_attempts=0))
    return str(root),sha(marker)


def generate():
    guard=gaze.generation_guard()
    base=workflow.sports.context.swap.INDEPENDENT/'before_GT.json'
    seal=read(base)
    assert not seal['GT_open_attempts']
    jobs=[(t,seal['units'][str(base.parent/'units'/t['pair']/t['video'])]) for t in seal['tasks'] if t['pair'] in SPORTS]
    with ProcessPoolExecutor(10) as pool:
        pins=dict(pool.map(one,jobs))
    acquired={}
    for v in {t['video'] for t,_ in jobs}:
        src=chroma.OUT/'measurements'/TARGET/v/'sealed.json'
        row=read(src)
        assert row['GT_open_attempts']==0
        root=OUT/'observations'/v
        root.mkdir(parents=True,exist_ok=True)
        mark=root/'sealed.json'
        write(mark,dict(source=str(src),source_pin=sha(src),data=row['sha']))
        acquired[v]=sha(mark)
    assert not guard and len(pins)==90 and len(acquired)==45
    write(OUT/'observations.json',dict(units=acquired,GT_open_attempts=0))
    tasks=[a['task'] for p in pins for a in read(Path(p)/'sealed.json')['arms'].values() if a['task']]
    write(OUT/'before_GT.json',dict(units=pins,tasks=tasks,GT_open_attempts=0,original=sha(base)))
    print(len(tasks),'changed official units',flush=True)


def evaluate():
    workflow.evaluate(out=OUT,destination=REPORT,modes=ARMS,primary='SCENE_SET',
                      at_parent='SCENE_AT_PARENT',title='SportsMOT 相对队服图式')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
