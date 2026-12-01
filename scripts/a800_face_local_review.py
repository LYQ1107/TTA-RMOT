"""Only use a paid review on the observed query/track, and route later reviews."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts.a800_face_local_review_buy import BUY, OUT, previous
from scripts.a800_face_reserve_tracking import SLOT_OUT, router_key
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)
from scripts.a800_face_verification_reserve import segment_entries

ARMS=('LOCAL_RAW','LOCAL_BLEND','ROUTE_FIXED','ROUTE_ADAPT')
PRIOR=('KEEP','DROP','FIXED')
MODES=PRIOR+ARMS


def collect_routes(video,plan,acts,measured,method,cutoff=None):
    state=defaultdict(lambda:{'CURRENT':[.5,2],'LINKED':[.5,2]})
    route=[]
    ordered=sorted(enumerate(plan),key=lambda x:(x[1]['last_frame'],x[1]['donor']))
    for frame,reviews in groupby(ordered,key=lambda row:row[1]['last_frame']):
        if cutoff is not None and frame>cutoff:
            break
        pending=[]
        for i,r in reviews:
            action=acts[r['initial']]
            assert action['frame_id']==r['first_frame']<frame
            stats=state[r['family']]
            rho={arm:total/n for arm,(total,n) in stats.items()}
            view='CURRENT'
            coin=router_key(video,r['review'])
            explore=coin%10<2
            if method in ('ROUTE_FIXED','ROUTE_ADAPT'):
                if explore:
                    view=('CURRENT','LINKED')[coin//10%2]
                elif method=='ROUTE_ADAPT':
                    view=min(rho,key=rho.__getitem__)
            observation=measured[i][view]
            assert max(action['causal_frames'])<min(observation['causal_frames'])
            assert frame==max(observation['causal_frames'])
            p=observation['yes_probability']
            loss=(p-action['probability'])**2
            route.append(dict(i=i, frame=frame, query=r['review']['query_id'],track=r['review']['track_id'],
                              view=view,p=p,stats=rho,explore=explore,proxy_loss=loss))
            if method=='ROUTE_ADAPT':
                pending.append((r['family'],view,loss))
        for tag,view,loss in pending:
            pair=state[tag][view]
            pair[0]+=loss
            pair[1]+=1
    return route


def local_mask(base,native,obs,normal,paid,ids,lag,raw=False):
    """Apply observed evidence without updating the shared graph or candidate list."""
    footprint=np.zeros_like(base)
    mask=base.copy()
    groups=defaultdict(list)
    for i,(frame,tr) in enumerate(obs):
        groups[int(frame)].append((int(tr),i))
    schedule=defaultdict(list)
    for e in paid:
        schedule[e['frame']].append((ids[e['query']],e['track'],e['p']))
    known=defaultdict(list)
    for a in normal:
        known[a['frame_id']].append((ids[a['query_id']],a['track_id']))
    starts=segment_entries(sorted(tuple(o) for o in obs))
    active={}
    for frame,rows in sorted(groups.items()):
        current=dict(rows)
        for key in known[frame]:
            active.pop(key,None)
        for q,tr,p in schedule[frame]:
            assert (q,tr) not in known[frame]
            active[q,tr]=(frame,p)
        expired=[]
        for (q,tr),(opened,p) in active.items():
            if frame-opened>lag or (tr in current and starts[frame,tr]>opened):
                expired.append((q,tr))
                continue
            if tr not in current:
                continue
            i=current[tr]
            footprint[q,i]=True
            decision=base[q,i]
            if raw:
                value=p
            else:
                prior=expit(abs(native[q,i])*(1 if decision else -1))
                value=.5*(p+prior)
            mask[q,i]=(value>.5) if value!=.5 else decision
        for key in expired:
            del active[key]
    assert not ((mask!=base)&~footprint).any()
    return mask,footprint


def contract():
    base=np.zeros((2,6),bool)
    native=np.tile(np.arange(6,dtype=float)-2,(2,1))
    obs=np.array([[4,1],[5,1],[5,2],[6,1],[7,1],[10,1]])
    normal=[dict(frame_id=7,query_id='q',track_id=1)]
    paid=[dict(frame=5,query='q',track=1,p=.9)]
    d,k=local_mask(base,native,obs,normal,paid,{'q':0,'s':1},3,True)
    np.testing.assert_array_equal(d[0],[False,True,False,True,False,False])
    assert not d[1].any() and int(k.sum())==2
    # A gap terminates an active review even while its lifetime remains.
    d,_=local_mask(base,native,obs,[],paid,{'q':0,'s':1},6,True)
    assert not d[0,-1]
    acts=[dict(frame_id=4,causal_frames=[1,4],probability=.2),
          dict(frame_id=5,causal_frames=[2,5],probability=.85)]
    plan=[dict(first_frame=4,last_frame=9,initial=0,donor=2,family='m',
          review=dict(frame_id=9,query_id='v',track_id=1)),
          dict(first_frame=5,last_frame=9,initial=1,donor=3,family='m',
          review=dict(frame_id=9,query_id='q',track_id=2))]
    values=[dict(CURRENT=dict(causal_frames=[8,9],yes_probability=.8),
                 LINKED=dict(causal_frames=[8,9],yes_probability=.4)) for _ in plan]
    got=collect_routes('v',plan,acts,values,'ROUTE_ADAPT')
    assert all(set(r['stats'].values())=={.25} for r in got)
    assert collect_routes('v',plan,acts,values,'ROUTE_ADAPT',8)==[]
    assert collect_routes('v',plan,acts,[{r['view']:y[r['view']]} for r,y in zip(got,values,strict=True)],
                          'ROUTE_ADAPT')==got
    print('verified locality, expiry, same-frame snapshot, causal proxy, and hidden alternative',flush=True)


def unit(argument):
    guard=generation_guard()
    (d,v),controls,seal,source=argument
    path=OUT/'answers'/d/v
    pin=path/'sealed.json'
    assert file_sha(pin)==seal
    ledger=read(pin)
    p=BUY/'plan'/d/(v+'.json')
    assert ledger['plan']==file_sha(p) and not ledger['GT_open_attempts']
    assert file_sha(path/'historical.json')==ledger['sha']
    data=read(p)
    parent=Path(data['source'])
    assert file_sha(parent)==data['source_sha']
    assert read(source)['units'][str(Path(controls['DROP']['folder']).parent)]==file_sha(Path(controls['DROP']['folder']).parent/'sealed.json')
    prior=Path(controls['DROP']['folder'])
    tasks=[]
    t=data['target']
    root=OUT/'predictions'/d/v
    expected=root/'sealed.json'
    if expected.exists():
        existing=read(expected)
        assert existing['parent']==file_sha(prior/'predictions_seal.json') and existing['historical']==seal
        assert not existing['GT_open_attempts']
        for n,h in existing['physical'].items():
            verify_predictions(Path(n))
            assert file_sha(Path(n)/'predictions_seal.json')==h
        return str(root),file_sha(expected),existing['tasks']
    md=subset_metadata(t,v)
    obs=np.asarray(md['videos'][v]['observations'],dtype=int)
    ids={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    episodes=len(ids)
    assert episodes==read(prior/'predictions_seal.json')['episode_count']
    costs=Counter()
    by_method={}
    physical={}
    plan=data['appointments']
    history=read(path/'historical.json')
    prior_cost,before=previous(p)
    assert ledger['n']==len(history)==len(plan)==len(before)
    if plan:
        costs.update(appointments=len(plan),current_tokens=prior_cost['cost']['VERIFY']['tokens'],
                     linked_tokens=ledger['tokens'],current_forward=prior_cost['cost']['VERIFY']['seconds'],
                     linked_forward=ledger['forward'])
        assert costs['current_tokens']==costs['linked_tokens']
        acts=read(parent)
        normal=[a for i,a in enumerate(acts) if i not in {j['donor'] for j in plan}]
        evidence=[dict(CURRENT=x['VERIFY'],LINKED=y) for x,y in zip(before,history,strict=True)]
        prior_input=margin_bank(t,PAIRS[d][0])
        relevant=[q for q in metadata(t)['episodes'] if q['video_id']==v]
        assert [q['expression_id'] for q in relevant]==list(ids)
        native=np.stack([prior_input[r['start']:r['stop']] for r in relevant])
        base=mask_from_seal(prior,md)
        cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
        prefix=obs[:,0]<=cut
        for method in ARMS:
            routes=collect_routes(v,plan,acts,evidence,method)
            assert collect_routes(v,plan,acts,evidence,method,cut)==[z for z in routes if z['frame']<=cut]
            chosen={z['i']:z['view'] for z in routes}
            assert collect_routes(v,plan,acts,[{chosen[i]:r[chosen[i]]} for i,r in enumerate(evidence)],method)==routes
            y,k=local_mask(base,native,obs,normal,routes,ids,data['lag'],method=='LOCAL_RAW')
            a,b=local_mask(base[:,prefix],native[:,prefix],obs[prefix],
                [x for x in normal if x['frame_id']<=cut],[x for x in routes if x['frame']<=cut],ids,
                data['lag'],method=='LOCAL_RAW')
            np.testing.assert_array_equal(y[:,prefix],a)
            np.testing.assert_array_equal(k[:,prefix],b)
            added=int((y&~base).sum())
            removed=int((base&~y).sum())
            folder=prior
            if added+removed:
                folder=root/method
                seal_mask(folder,md,y.ravel(),target=t,model=PAIRS[d][0],method=method,
                          GT_open_attempts=len(guard))
                verify_predictions(folder)
                physical[str(folder)]=file_sha(folder/'predictions_seal.json')
            tasks.append(dict(pair=d,video=v,method=method,folder=str(folder)))
            by_method[method]=dict(routes=routes, footprint=int(k.sum()),add=added,remove=removed)
    else:
        tasks.extend(dict(pair=d,video=v,method=method,folder=str(prior)) for method in ARMS)
    tasks.extend(controls[code] for code in PRIOR)
    assert not guard
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(expected,dict(tasks=tasks,episodes=episodes,physical=physical,
               parent=file_sha(prior/'predictions_seal.json'),historical=seal,
               methods=by_method,cost=costs,GT_open_attempts=0))
    return str(root),file_sha(expected),tasks


def generate():
    guard=generation_guard()
    contract()
    old=SLOT_OUT/'tracking_before_GT.json'
    source=read(old)
    assert source['schedule_scope']=='slot_only' and not source['gt']
    controls=defaultdict(dict)
    for row in source['tasks']:
        controls[row['pair'],row['video']][row['method']]=row
    v=OUT/'before_GT_answers.json'
    master=read(v)
    assert master['current']==file_sha(BUY/'answers_before_GT.json') and not master['GT_open_attempts']
    start=perf_counter()
    tasks=[]
    pins={}
    work=[(k,r,master['units'][str(OUT/'answers'/k[0]/k[1])],old) for k,r in controls.items()]
    assert len(work)==148
    with ProcessPoolExecutor(12) as pool:
        for w,h,m in pool.map(unit,work):
            pins[w]=h
            tasks.extend(m)
    assert len(tasks)==148*len(MODES) and not guard
    episodes=sum(read(Path(folder)/'sealed.json')['episodes'] for folder in pins)
    assert episodes==3506
    atomic_json(OUT/'before_GT.json',dict(gt=0,units=pins,tasks=tasks,
                answer=file_sha(v),teacher_sources=[file_sha(v), master['current']],baseline=file_sha(old),
                episodes=episodes,wall=perf_counter()-start))
    print('sealed',len(tasks),'comparison videos with',sum(len(read(Path(f)/'sealed.json')['physical']) for f in pins),
          'new output masks',flush=True)


def evaluate():
    from scripts.a800_face_identity_edge_full import official_part

    doc=OUT/'before_GT.json'
    source=read(doc)
    assert not source['gt'] and source['episodes']==3506
    assert source['baseline']==file_sha(SLOT_OUT/'tracking_before_GT.json')
    for f,h in source['units'].items():
        leaf=Path(f)/'sealed.json'
        assert file_sha(leaf)==h and not read(leaf)['GT_open_attempts']
    fresh={a['folder']:a for a in source['tasks'] if Path(a['folder']).is_relative_to(OUT)}
    registry=OUT/'official_inputs.json'
    assert len(source['tasks'])==1036
    atomic_json(registry,dict(source,tasks=list(fresh.values()),all_manifest=file_sha(doc)))
    official_part(registry,OUT/'official.json')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
