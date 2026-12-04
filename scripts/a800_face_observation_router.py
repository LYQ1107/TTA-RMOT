"""Causal choice between independently observed equal-budget teacher batches."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_shared_predicates as answered

OUT=Path('/dev/shm/face_observation_router_20261204')
PROTOCOL=OUT/'PROTOCOL.md'
SOURCE=answered.OUT
gaze,archive,run=answered.gaze,answered.archive,answered.run
read,write,pin,verify,sha=answered.read,answered.write,answered.pin,answered.verify,answered.sha
MODES=('ALT','COVER','COVER_FEEDBACK')
READOUTS=(*MODES,*(a+'_FIXED' for a in MODES),'COVER_AT_WHOLE','WHOLE_AT_COVER')


class History:
    def __init__(self):
        self.root=defaultdict(dict)
        self.atom=defaultdict(dict)
        self.whole=defaultdict(dict)
        self.visible={}
        self.checked=set()
        self.errors={a:np.zeros(2,dtype=int) for a in ('WHOLE','ATOM')}
        self.by_track={a:defaultdict(lambda:np.zeros(2,dtype=int)) for a in self.errors}

    def advance(self,t,visible,fps):
        keep={k for k in visible if self.visible.get(k) is not None and self.visible[k]==t-1}
        for bank in (self.root,self.whole,self.atom):
            for k in list(bank):
                if k not in keep:
                    del bank[k]
                else:
                    bank[k]={a:(at,p) for a,(at,p) in bank[k].items() if t-at<10*fps}
                    if not bank[k]:
                        del bank[k]
        self.visible=dict.fromkeys(visible,t)

    def observe(self,t,arm,entries):
        bag=self.atom if arm=='ATOM' else self.whole
        for k,a,s,p in entries:
            bag[k][a]=(t,p)

    def confirmed(self,excluded):
        support={}
        for side in ('WHOLE','ATOM'):
            aggregate=self.errors[side].copy()
            for k in excluded:
                aggregate-=self.by_track[side].get(k,0)
            n,right=map(int,aggregate)
            support[side]=(n,(right+1)/(n+2))
        return support

    def validate_roots(self,t,roots,requirements,sides):
        check=[]
        for q,k,p in roots:
            exact=discretize(p)
            if exact and self.atom.get(k):
                a=certificate(requirements[q],self.atom[k],sides[k],t)
                if a[0]:
                    check.append(('ATOM',q,k,a[0],exact))
            old=self.whole.get(k,{}).get(q)
            if exact and old is not None:
                w=discretize(old[1])
                if w:
                    check.append(('WHOLE',q,k,w,exact))
            self.root[k][q]=(t,p)
        return check

    def feedback(self,root_checks,stat):
        for a,q,k,p,root in root_checks:
            key=(a,q,k)
            if key in self.checked:
                continue
            self.checked.add(key)
            delta=np.array([1,int(root==p)])
            self.errors[a]+=delta
            self.by_track[a][k]+=delta
            stat[a+'_assessed']+=1
            stat[a+'_right']+=int(root==p)


def discretize(p):
    if p>=.90:
        return 1
    if p<=.10:
        return -1
    return 0


def certificate(requirements,history,side,t):
    if not requirements:
        return 0,-1
    reached=[]
    contradicted=[]
    for a in requirements:
        if a.startswith('position:'):
            wanted=-1 if a=='position:left' else 1
            at,p=t,.5 if not side else float(side==wanted)
        else:
            at,p=history.get(a,(-1,.5))
        code=discretize(p)
        if code==1:
            reached.append(at)
        elif code==-1:
            contradicted.append(at)
    if contradicted:
        return -1,max(contradicted)
    if len(reached)==len(requirements):
        return 1,min(reached)
    return 0,-1


def merge(q,k,clauses,s):
    now=clauses.get(q,(0,-1))
    before=s.get(k,{}).get(q)
    if before is None:
        return now[0]
    choice=discretize(before[1])
    # An equivocal whole answer does not invent a negative or negate an existing independent certificate.
    if choice and (not now[0] or before[0]>=now[1]):
        return choice
    return now[0]


def address_only(rows):
    subsets={}
    for arm in ('ATOM','WHOLE'):
        by=defaultdict(set)
        for k,a,s,_ in rows[arm]['extra']:
            by[k].add(a)
        subsets[arm]=by
    assert set(subsets['ATOM'])==set(subsets['WHOLE'])
    assert all(len(subsets['ATOM'][k])==len(subsets['WHOLE'][k]) for k in subsets['ATOM'])
    return subsets


def opportunities(h,addresses,requirements,typed,actual,sides):
    a=0
    w=sum(sum(q not in h.root.get(k,{}) for q in group) for k,group in addresses['WHOLE'].items())
    for k,possible in addresses['ATOM'].items():
        observed={p for p,(f,value) in h.atom.get(k,{}).items() if discretize(value)}
        if sides[k]:
            observed.update(('position:left','position:right'))
        lock=h.root.get(k,{})
        q=[q for q in typed.get(actual[k],()) if q not in lock]
        new=[q for q in q if requirements[q]<=observed|possible and not requirements[q]<=observed]
        incidence=Counter(x for j in new for x in requirements[j]&possible)
        a+=sum(any(incidence[p]>1 for p in requirements[q]&possible) for q in new)
    return a,w


def choose(h,mode,at,wh,seq,tracked):
    if mode=='WHOLE':
        return 'WHOLE'
    if mode=='ALT':
        return 'ATOM' if seq%2==0 else 'WHOLE'
    winner='ATOM' if at>wh and at>=2 else 'WHOLE'
    if mode=='COVER_FEEDBACK':
        rates=h.confirmed(tracked)
        if min(r[0] for r in rates.values())>=5:
            if at>=2 and at*rates['ATOM'][1]>wh*rates['WHOLE'][1]:
                return 'ATOM'
            return 'WHOLE'
    return winner


def process(mode,obs,base,margin,requirements,query_type,types,sides,rows,roots,fps):
    history=History()
    signed=np.zeros(base.shape,np.int8)
    protect=np.zeros(base.shape,bool)
    z=base.copy()
    f=base.copy()
    costs=Counter()
    choices={}
    rule=defaultdict(list)
    for q,req in enumerate(requirements):
        if req:
            rule[query_type[q]].append(q)
    for t,ix in gaze.by_frame(obs).items():
        loc={int(obs[j,1]):j for j in ix}
        sided={k:int(sides[j]) for k,j in loc.items()}
        history.advance(t,loc,fps)
        feedback=history.validate_roots(t,roots.get(t,()),requirements,sided)
        if t in rows:
            entry=rows[t]
            planned=address_only(entry)
            watched=set(planned['ATOM'])
            any_types={k:types[loc[k]] for k in watched}
            at,wh=opportunities(history,planned,requirements,rule,any_types,sided)
            selected=choose(history,mode,at,wh,len(choices),watched)
            if mode=='COVER_FEEDBACK' and selected!=choose(history,'COVER',at,wh,len(choices),watched):
                costs['decisions_changed_by_feedback']+=1
            observed=entry[selected]
            history.observe(t,selected,observed['extra'])
            costs.update({selected+'_frames':1,'observed_questions':len(observed['extra']),
                          'visual':observed['visual'],'language':observed['language'],
                          'seconds':observed['seconds'],'prepare':observed['prepare']})
            choices[t]={'arm':selected,'potential':[at,wh]}
        for k,j in loc.items():
            lock=history.root.get(k,{})
            if lock:
                protect[list(lock),j]=True
            w=history.whole.get(k,{})
            a=history.atom.get(k,{})
            if not a and not w:
                continue
            history_a={}
            if a:
                history_a={q:certificate(requirements[q],a,sided[k],t) for q in rule[types[j]]}
            for q in (set(w)|set(history_a))-set(lock):
                signed[q,j]=merge(q,k,history_a,history.whole)
        signed_t=signed[:,ix]
        z[:,ix]=(base[:,ix]|(signed_t==1))&~(signed_t==-1)
        for q in np.flatnonzero(signed_t.any(axis=1)):
            f[q,ix]=answered.edit_count(base[q,ix],protect[q,ix],signed[q,ix],margin[q,ix],obs[ix,1])
        history.feedback(feedback,costs)
    return dict(native=z,fixed=f,signed=signed,protect=protect,cost=costs,route=choices)


def crossed(base,margin,obs,proposed,whole):
    assert np.array_equal(proposed['protect'],whole['protect'])
    p=proposed['native']
    q=whole['native']
    left=p.copy()
    right=q.copy()
    for ix in gaze.by_frame(obs).values():
        for j in np.flatnonzero(((p[:,ix]!=q[:,ix])|(p[:,ix]!=base[:,ix])).any(axis=1)):
            a=base[j,ix]
            fixed=whole['protect'][j,ix]
            v=margin[j,ix]
            ids=obs[ix,1]
            left[j,ix]=answered.transfer_count(a,fixed,proposed['signed'][j,ix],q[j,ix],v,ids)
            right[j,ix]=answered.transfer_count(a,fixed,whole['signed'][j,ix],p[j,ix],v,ids)
    return left,right


def contract():
    spec=(frozenset(('car','moving')),frozenset(('car',)))
    h=History()
    h.atom[1]={'car':(1,.95)}
    assert certificate(spec[0],h.atom[1],0,2)==(0,-1)
    h.atom[1]['moving']=(2,.05)
    assert certificate(spec[0],h.atom[1],0,2)==(-1,2)
    h.whole[1][0]=(2,.99)
    assert merge(0,1,{0:(-1,2)},h.whole)==1
    h.visible={1:2}
    h.advance(4,{1},20)
    assert not h.atom and not h.whole
    rows={'ATOM':dict(extra=[[1,'car',0,.1],[1,'moving',0,.9]]),'WHOLE':dict(extra=[[1,0,0,.9],[1,1,0,.1]])}
    clean=address_only(rows)
    rows['ATOM']['extra'][0][-1]=1.
    assert clean==address_only(rows)
    assert choose(h,'ALT',9,0,1,{1})=='WHOLE'
    assert choose(h,'COVER_FEEDBACK',3,1,0,{1})=='ATOM'
    print('PASS causal continuity, recency conflicts, unselected-answer exclusion, and matched scheduler',flush=True)


def register():
    guard=gaze.generation_guard()
    contract()
    f=SOURCE/'tracking'/'before_GT.json'
    e=SOURCE/'evidence.json'
    source={verify(i)['key']:list(i) for i in read(f)['units'].items()}
    found=read(e)
    assert len(source)==len(found['units'])==148 and not found['GT_open_attempts']
    write(OUT/'routing_plan.json',dict(tracking=pin(f),evidence=pin(e),units=found['units'],source=source,
                                     protocol=pin(PROTOCOL),GT_open_attempts=0))
    assert not guard


def along(job):
    guard=gaze.generation_guard()
    key,answers,old=job
    d,v=key.split('/')
    model,target=gaze.PAIRS[d]
    md=gaze.subset_metadata(target,v)
    obs=np.asarray(md['videos'][v]['observations'])
    ref=verify(old)
    asset=verify(answers)
    p=verify(asset['plan'])
    pack=verify(p['parent'])
    assert p['key']==ref['key']==key
    assert not any(i['GT_open_attempts'] for i in (ref,asset,p,pack))
    task=ref['tasks']['BASE']
    base=run.official.fair.source_mask(task,ref['pins']['BASE'],md)
    txt=[r['query_text'] for r in md['episodes']]
    ids={e['expression_id']:q for q,e in enumerate(md['episodes'])}
    types=answered.parent.clock.KINDS.typed_candidates(md['videos'][v])[0] if target=='KITTI-V2' else np.ones(len(obs),int)
    cls=np.asarray([answered.parent.clock.KINDS.intent(t)[0] for t in txt]) if target=='KITTI-V2' else np.ones(len(txt),int)
    m=answered.margin_cube(target,model,md,v)
    video=md['videos'][v]
    ext='.jpg' if target=='SportsMOT' else '.png'
    boxes=np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    with Image.open(Path(video['image_root'])/f'{int(obs[0,0]):06d}{ext}') as im:
        sides=answered.positions(boxes[:,0]+boxes[:,2]/2,im.width)
    root={t:[(ids[r['query_id']],r['track_id'],r['probability']) for r in rs]
          for t,rs in answered.event_frames(verify(pack['book'])).items()}
    series={r['frame']:r for r in verify(asset['data'])}
    spec=list(map(frozenset,p['clauses']))
    history={a:process(a,obs,base,m,spec,cls,types,sides,series,root,archive.FPS[target]) for a in (*MODES,'WHOLE')}
    original=run.official.fair.source_mask(ref['tasks']['WHOLE'],ref['pins']['WHOLE'],md)
    np.testing.assert_array_equal(original,history['WHOLE']['native'])
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    kept=obs[:,0]<=cut
    for a in MODES:
        part=process(a,obs[kept],base[:,kept],m[:,kept],spec,cls,types[kept],sides[kept],
                     {t:r for t,r in series.items() if t<=cut},{t:r for t,r in root.items() if t<=cut},archive.FPS[target])
        r=history[a]
        for b in ('native','fixed'):
            np.testing.assert_array_equal(r[b][:,kept],part[b])
        assert part['route']=={t:a for t,a in r['route'].items() if t<=cut}
        for f in ('visual','observed_questions'):
            assert r['cost'][f]==history['WHOLE']['cost'][f]
    left,right=crossed(base,m,obs,history['COVER'],history['WHOLE'])
    masks={a:r['native'] for a,r in history.items() if a in MODES}
    masks.update({a+'_FIXED':history[a]['fixed'] for a in MODES})
    masks.update(COVER_AT_WHOLE=left,WHOLE_AT_COVER=right)
    dest=OUT/'routing'/'masks'/key
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=ref['pins']['BASE'])
    tasks={'BASE':task,**{a:ref['tasks'][a] for a in ('WHOLE','ATOM')}}
    tasks.update({a:run.official.compact.save_mask(dest/a,md,x.ravel(),card,a,task)
             if not np.array_equal(x,base) else task for a,x in masks.items()})
    audit={a:dict(cost=r['cost'],schedule=r['route']) for a,r in history.items()}
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=tasks,audit=audit,evidence=answers,checked_prefix=True))


def generate():
    guard=gaze.generation_guard()
    st=perf_counter()
    src=OUT/'routing_plan.json'
    z=read(src)
    assert not z['GT_open_attempts'] and len(z['units'])==148
    with ProcessPoolExecutor(18) as pool:
        units=dict(pool.map(along,((k,p,z['source'][k]) for k,p in z['units'].items())))
    assert len(units)==148 and not guard
    write(OUT/'routing'/'before_GT.json',dict(units=units,sources=dict(map(pin,(src,PROTOCOL))),
          seconds=perf_counter()-st,totals=dict(videos=148,queries=3506),GT_open_attempts=0))
    print('ALL ROUTED MASKS SEALED',perf_counter()-st,flush=True)


def evaluate():
    path=OUT/'routing'
    comparisons=[(a,'BASE') for a in (*READOUTS,'WHOLE','ATOM')]
    comparisons.extend((a,'WHOLE') for a in MODES)
    comparisons.extend([('COVER_FEEDBACK','COVER'),('COVER_AT_WHOLE','WHOLE'),('COVER','WHOLE_AT_COVER')])
    order=[verify(p)['key'] for p in read(answered.parent.formal.previous.OUT/'before_GT.json')['units'].items()]
    r=run.official.evaluate(path,methods=(*READOUTS,'WHOLE','ATOM'),expected_units=148,unit_order=order,
                           comparisons=comparisons,aggregate_existing=(path/'official_receipts.json').exists())
    x=r['metrics']['native']
    terms=('BASE','WHOLE','ATOM',*READOUTS)
    macro={a:float(np.mean([row[a]['HOTA'] for row in x.values()])) for a in terms}
    reference=read(SOURCE/'RESULT.json')['macro']
    np.testing.assert_allclose([macro[a] for a in terms[:3]],[reference[a] for a in terms[:3]],rtol=0,atol=1e-10)
    group={d:defaultdict(Counter) for d in x}
    for k,r0 in r['audits'].items():
        d=k.split('/')[1]
        for a,detail in r0.items():
            group[d][a].update(detail['cost'])
    for inside in group.values():
        assert len({r['visual'] for r in inside.values()})==len({r['observed_questions'] for r in inside.values()})==1
    write(OUT/'ROUTING.json',dict(macro=macro,cost=group,official=r))
    print('ROUTING TRACKING RESULTS',macro,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('stage')
    globals()[ap.parse_args().stage]()
