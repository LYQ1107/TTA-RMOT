"""Apply measured same-clock evidence, building official predictions without GT."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts.a800_face_disagreement_gaze import typed_output
from scripts.a800_face_generic_reassign import INPUT, Reader, outputs, stream
from scripts.a800_face_kitti_type_transfer import LockedType, TARGET, typed_candidates
from scripts.a800_face_reserve_live import MEASUREMENTS, OUT as BUY_OUT, old_inputs
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, seal_mask, verify_predictions,
)

OUT=BUY_OUT
SLOT_OUT=BUY_OUT.parent/'face_reserve_slot_causal_20261202'
SLOT_ARMS=('KEEP','DROP','FIXED')
ARMS=(*SLOT_ARMS,'FEEDBACK')
SLOT_ONLY=False
CHOICES=MEASUREMENTS[:2]


def view_rates():
    return {k:[.5,2] for k in CHOICES}


def router_key(video,a):
    return int(sha256(f'0/{video}/{a["frame_id"]}/{a["query_id"]}/{a["track_id"]}'.encode()).hexdigest()[:16],16)


def replace(answer,question):
    frames=answer['causal_frames']
    assert max(frames)==question['frame_id']
    return dict(question,probability=answer['yes_probability'],key=answer['key'],
                causal_frames=frames,cache_hit=True)


def causal_journal(video,original,plan,measurements,arm,cutoff=None,*,slot_only=False):
    doc={i:(k,z) for k,z in enumerate(plan) for i in ((z['donor'],) if slot_only else (z['initial'],z['donor']))}
    assert len(doc)==(1 if slot_only else 2)*len(plan) and len(plan)==len(measurements)
    if slot_only:
        assert arm in SLOT_ARMS
    chosen={}
    families=defaultdict(view_rates)
    actions=[]
    trace=[]
    drop=[]
    feedback=[]
    for frame,ids in groupby(range(len(original)),key=lambda i:original[i]['frame_id']):
        if cutoff is not None and frame>cutoff:
            break
        updates=[]
        for i in ids:
            a=original[i]
            if i not in doc:
                actions.append(a)
                continue
            j,p=doc[i]
            answers=measurements[j]
            rates=families[p['family']]
            if i==p['initial']:
                assert p['first_frame']==frame
                seed=router_key(video,a)
                explore=seed%10<2
                arm_index=seed//10%2 if explore else 0
                if arm=='FEEDBACK' and not explore:
                    arm_index=min((0,1),key=lambda k:rates[CHOICES[k]][0]/rates[CHOICES[k]][1])
                channel=CHOICES[arm_index]
                selected=answers[channel]
                chosen[j]=(channel,selected['yes_probability'])
                trace.append(dict(slot=i,frame=frame,index=j,family=p['family'],channel=channel,explore=explore,
                    rates={k:v[0]/v[1] for k,v in rates.items()}))
                actions.append(replace(selected,a))
            else:
                assert p['last_frame']==frame and p['first_frame']<min(answers['VERIFY']['causal_frames'])
                if arm in ('KEEP','DROP'):
                    actions.append(replace(answers['DONOR'],a))
                    if arm=='DROP':
                        drop.append((frame,a['query_id'],a['track_id']))
                else:
                    review=answers['VERIFY']
                    actions.append(replace(review,p['review']))
                    if arm=='FEEDBACK':
                        channel,value=chosen[j]
                        loss=(value-review['yes_probability'])**2
                        updates.append((p['family'],channel,loss))
                        feedback.append(dict(frame=frame,slot=i,index=j,family=p['family'],
                            prior=p['first_frame'],channel=channel,loss=loss))
        for tag,channel,loss in updates:
            state=families[tag][channel]
            state[0]+=loss
            state[1]+=1
    return dict(actions=actions,trace=trace,drop=drop,feedback=feedback)


def contract():
    question=dict(query_text='example',frame_id=10,query_id='q',track_id=2)
    donor=dict(query_text='other',frame_id=19,query_id='p',track_id=8)
    appointment=dict(initial=0,donor=1,first_frame=10,last_frame=19,family='other',
                     review=dict(question,frame_id=19))
    def one(t, p, key):
        return dict(causal_frames=[t-6,t],yes_probability=p,key=key)
    raw=[dict(zip(MEASUREMENTS,[one(10,.25,'a'),one(10,.75,'b'),one(19,.2,'c'),one(19,.1,'d')],strict=True))]
    serialized=causal_journal('video',[question,donor],[appointment],raw,'FEEDBACK')
    assert serialized['actions'][-1]['track_id']==2 and len(serialized['feedback'])==1
    raw[0].pop('INITIAL_LINKED' if serialized['trace'][0]['channel']=='INITIAL_CURRENT' else 'INITIAL_CURRENT')
    assert causal_journal('video',[question,donor],[appointment],raw,'FEEDBACK')==serialized
    assert not causal_journal('video',[question,donor],[appointment],raw,'FEEDBACK',18)['feedback']
    for arm in SLOT_ARMS:
        slot=causal_journal('video',[question,donor],[appointment],raw,arm,slot_only=True)
        assert slot['actions'][0]==question and not slot['trace']
        prefix=causal_journal('video',[question,donor],[appointment],raw,arm,18,slot_only=True)
        assert prefix==causal_journal('video',[question,donor],[],[],arm,18,slot_only=True)
    print('causal journal contract: verify frames, single initial answer and delayed update',flush=True)


def build_journals(params):
    guard=generation_guard()
    c,pins=params
    d,v,t=(c[k] for k in ('pair','evaluated_video','target'))
    folder=BUY_OUT/'answers'/d/v
    leaf=folder/'sealed.json'
    assert file_sha(leaf)==pins[str(folder)]
    receipt=read(leaf)
    assert not receipt['GT_open_attempts'] and not receipt['cache_hits']
    design=BUY_OUT/'plan'/d/(v+'.json')
    assert file_sha(design)==receipt['plan']
    book=folder/'answers.json'
    assert file_sha(book)==receipt['sha']
    plan=read(design)
    old=Path(plan['source'])
    assert file_sha(old)==plan['source_sha']
    actions=read(old)
    items=plan['appointments']
    measurements=read(book)
    assert len(items)==receipt['n']==len(measurements)
    for z in measurements:
        assert len({e['visual_tokens'] for e in z.values()})==1
    cut=(actions[0]['frame_id']+actions[-1]['frame_id'])//2 if actions else 0
    root=OUT/'journals'/d/v
    cert={}
    references={}
    details={}
    for arm in ARMS:
        record=causal_journal(v,actions,items,measurements,arm,slot_only=SLOT_ONLY)
        p=OUT/'journals'/d/v/(arm+'.json')
        assert len(record['actions'])==len(actions)
        assert [a['frame_id'] for a in record['actions']]==[a['frame_id'] for a in actions]
        assert len({(a['frame_id'],a['query_id'],a['track_id']) for a in record['actions']})==len(actions)
        m=causal_journal(v,actions,items,measurements,arm,cut,slot_only=SLOT_ONLY)
        assert m['actions']==[a for a in record['actions'] if a['frame_id']<=cut]
        for k in ('trace','feedback'):
            assert m[k]==[a for a in record[k] if a['frame']<=cut]
        assert m['drop']==[a for a in record['drop'] if a[0]<=cut]
        if SLOT_ONLY:
            mask=[{k:a[k] for k in ('DONOR','VERIFY')} for a in measurements]
            assert not record['trace'] and not record['feedback']
            assert all(record['actions'][a['initial']]==actions[a['initial']] for a in items)
            # Removing appointments that will not have arrived cannot change results at the cutoff.
            done=[(a,b) for a,b in zip(items,mask,strict=True) if a['last_frame']<=cut]
            prefix_plan=[i for i,_ in done]
            prefix_measurements=[j for _,j in done]
            assert causal_journal(v,actions,prefix_plan,prefix_measurements,arm,cut,slot_only=True)==m
        else:
            mask=[{i:a[i] for i in ('DONOR','VERIFY',item['channel'])}
                  for a,item in zip(measurements,sorted(record['trace'],key=lambda x:x['index']),strict=True)]
        assert causal_journal(v,actions,items,mask,arm,slot_only=SLOT_ONLY)==record
        atomic_json(p,record)
        cert[arm]=file_sha(p)
        fingerprint=sha256(str((record['actions'],record['drop'])).encode()).hexdigest()
        references[arm]=next((name for name,h in details.items() if h==fingerprint),arm)
        details[arm]=fingerprint
    assert not guard
    seal=root/'sealed.json'
    atomic_json(seal,dict(journals=cert,buy=file_sha(leaf),logical=len(actions),references=references,
                          appointments=len(items),audited_before=cut,GT_open_attempts=0))
    return d,v,file_sha(seal)


def prepare():
    contract()
    guard=generation_guard()
    source=BUY_OUT/'answers_before_GT.json'
    ledger=read(source)
    assert ledger['registry']==file_sha(BUY_OUT/'registry.json') and not ledger['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        records=list(pool.map(build_journals,[(c,ledger['units']) for c in cohort('full')]))
    assert not guard and len(records)==148
    atomic_json(OUT/'journals_before_GT.json',dict(units={d+'/'+v:h for d,v,h in records},
                          answers=file_sha(source),GT_open_attempts=0))
    print('sealed journals for all 148 videos',flush=True)


def predict_unit(params):
    guard=generation_guard()
    c,mode,expected=params
    d,v,t=(c[k] for k in ('pair','evaluated_video','target'))
    base=OUT/'journals'/d/v
    assert file_sha(base/'sealed.json')==expected
    capture=read(base/'sealed.json')
    assert not capture['GT_open_attempts'] and capture['references'][mode]==mode
    ledger=base/(mode+'.json')
    assert file_sha(ledger)==capture['journals'][mode]
    facts=read(ledger)
    root=OUT/'tracking'/d/v/mode
    seal=root/'sealed.json'
    if seal.exists():
        saved=read(seal)
        assert not saved['GT_open_attempts'] and saved['observed']==file_sha(ledger)
        assert saved['prediction']==file_sha(root/'predictions'/'predictions_seal.json')
        verify_predictions(root/'predictions')
        return str(root),file_sha(seal)
    root.mkdir(parents=True,exist_ok=True)
    started=perf_counter()
    _,_,queries,md=old_inputs(c)
    ids=[z['expression_id'] for z in md['episodes']]
    lookup={q:i for i,q in enumerate(ids)}
    texts=[queries[q]['query_text'] for q in ids]
    bank=md['videos'][v]
    data=np.asarray(bank['observations'])
    start=int(data[:,0].min())
    suffix='.jpg' if t=='SportsMOT' else '.png'
    with Image.open(Path(bank['image_root'])/f'{start:06d}{suffix}') as f:
        bank['width']=f.width
    types=typed_candidates(bank)[0] if t==TARGET else None
    path=INPUT/'student'/d/t/v/'sealed.json'
    assert path.is_file()
    assert all(file_sha(path.parent/f)==h for f,h in read(path).items())
    drops={(time,lookup[q],tr) for time,q,tr in facts['drop']}
    actions=facts['actions']

    def decode(cut=None):
        agents=[]
        def factory(*args):
            obj=LockedType(*args,reader=Reader(c),dest=root,video=v,ids=ids,answers=actions,drop=drops)
            agents.append(obj)
            return obj
        extra={}
        _,_,stats=stream(c,None,root,journal=actions,cutoff=cut,ranker_class=factory,
                         external_budget=False,feature_root=INPUT/'student'/d,extra_readouts=extra)
        assert stats['actual_calls']==sum(cut is None or a['frame_id']<=cut for a in actions)
        agent=agents[-1]
        if t==TARGET:
            return typed_output(c,md,data,types,texts,agent,extra['LEARNED'],cut)
        common=outputs(c,extra['LEARNED']>0,agent,md,cut)
        return common['SCOPE' if t=='SportsMOT' else 'HOLD']

    mask=decode()
    wall=perf_counter()-started
    cut=(int(data[:,0].min())+int(data[:,0].max()))//2
    # A complete causal prefix rerun also checks masks after an early changed slot.
    np.testing.assert_array_equal(mask[:,data[:,0]<=cut],decode(cut))
    dst=root/'predictions'
    seal_mask(dst,md,mask.ravel(),target=t,model=PAIRS[d][0],method=mode,GT_open_attempts=len(guard))
    result=verify_predictions(dst)
    assert result['episode_count']==len(ids) and not guard
    atomic_json(seal,dict(GT_open_attempts=0, observed=file_sha(ledger),
                          prediction=file_sha(dst/'predictions_seal.json'),wall=wall,cut=cut,rows=result['prediction_rows'],
                          episodes=len(ids),slot_count=len(actions),spent_without_evidence=len(drops)))
    if capture['appointments']:
        print(d,v,mode,'sealed',result['prediction_rows'],round(wall,1),flush=True)
    return str(root),file_sha(seal)


def tracking():
    guard=generation_guard()
    source=OUT/'journals_before_GT.json'
    state=read(source)
    assert state['answers']==file_sha(BUY_OUT/'answers_before_GT.json') and not state['GT_open_attempts']
    jobs=[]
    requested=[]
    for c in cohort('full'):
        d,v=c['pair'],c['evaluated_video']
        root=OUT/'journals'/d/v
        seal=root/'sealed.json'
        digest=state['units'][d+'/'+v]
        assert digest==file_sha(seal)
        doc=read(seal)
        for mode,actual in doc['references'].items():
            folder=OUT/'tracking'/d/v/actual/'predictions'
            requested.append(dict(pair=d,video=v,method=mode,folder=str(folder)))
            if mode==actual:
                jobs.append((c,mode,digest))
    # The four long KITTI videos lead the queue; the cores process other directions concurrently.
    length={k:read(OUT/'journals'/k/'sealed.json')['logical'] for k in state['units']}
    jobs.sort(key=lambda x:-length[x[0]['pair']+'/'+x[0]['evaluated_video']])
    start=perf_counter()
    with ProcessPoolExecutor(24) as pool:
        results=dict(pool.map(predict_unit,jobs))
    assert len(requested)==148*len(ARMS) and not guard
    episode_count=sum(read(Path(x['folder']).parent/'sealed.json')['episodes'] for x in requested)
    assert episode_count==3506*len(ARMS)
    atomic_json(OUT/'tracking_before_GT.json',dict(gt=0,units=results,tasks=requested,
                                              registry=file_sha(source),wall=perf_counter()-start,episodes=episode_count,
                                              schedule_scope='slot_only' if SLOT_ONLY else 'retrospective'))
    print('sealed',len(results),'physical masks for',len(requested),'condition-video tasks',flush=True)


def official():
    from scripts.a800_face_identity_edge_full import official_part

    original=OUT/'tracking_before_GT.json'
    m=read(original)
    if m.get('schedule_scope')!='slot_only':
        raise RuntimeError('Retrospectively enrolled initial questions cannot enter official GT evaluation')
    # Evaluate each physical folder exactly once. All aliases have the same sealed TrackEval input.
    unique={a['folder']:a for a in reversed(m['tasks'])}
    source=OUT/'trackeval_inputs.json'
    atomic_json(source,dict(m,tasks=list(unique.values()),original_manifest=file_sha(original)))
    official_part(source,OUT/'trackeval.json')


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('contract','prepare','tracking','official'))
    p.add_argument('--slot-only',action='store_true')
    opts=p.parse_args()
    SLOT_ONLY=opts.slot_only
    if SLOT_ONLY:
        OUT,ARMS=SLOT_OUT,SLOT_ARMS
    globals()[opts.stage]()
