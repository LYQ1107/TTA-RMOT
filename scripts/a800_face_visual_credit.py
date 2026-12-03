"""Test causal visual budget release under a fixed production question ledger."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, classify_semantic_cortical_route
from scripts import a800_face_causal_pareto as face
from scripts import a800_face_causal_pareto_counts as exchange
from scripts import a800_face_native_resolution as resolution
from scripts.a800_face_kitti_joint_clock import JointClock, RiskTable
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_route1_fair_report import independent_cost
from scripts.a800_face_stream25_counts import project_framewise

NAME = 'face_visual_credit_20261203'
OUT = face.OUT.with_name(NAME)
gaze, read, sha, write = face.gaze, face.read, face.sha, face.write
pilot = resolution.pilot
MODES = ('RESCALE', 'REDIRECT')
SWAPS = (('C2', '0005'), ('C5', '0005'), ('C3', 'v_00HRwkvvjtQ_c001'))


def view_arm(target, route):
    if route == 'DORSAL_EGO_KINEMATIC':
        return 'F64'
    if target == 'SportsMOT' and route == 'DORSAL_SPATIAL':
        return 'P50'
    return 'BASE'


def charged_views(views, target, route, processor):
    return resolution.native_views(views, view_arm(target, route), processor)


def grid_tokens(images, processor):
    return sum(h*w for h,w in (resolution.image_grid(image, processor) for image in images))


def cost_for_scale(width, height, target, processor):
    scale = min(1., 704/max(width, height))
    crop = Image.new('RGB', (320, 320))
    scene = Image.new('RGB', (max(32, round(width*scale)), max(32, round(height*scale))))
    original, low = {}, {}
    for route in ('FOVEAL_CLEAN', 'DORSAL_EGO_KINEMATIC', 'DORSAL_SPATIAL'):
        views = [crop] if route == 'FOVEAL_CLEAN' else [scene,crop]
        original[route] = grid_tokens(views, processor)
        low[route] = grid_tokens(charged_views(views,target,route,processor),processor)
    return original, low


def allowed_candidates(paid, asked, compatible, credit, costs):
    available = ~asked & compatible & (costs[:,None] <= credit)
    for q, track_column in paid:
        available[q,track_column] = False
    return available


def contract():
    from types import SimpleNamespace
    proc = SimpleNamespace(patch_size=16,merge_size=2,size=dict(shortest_edge=65536,longest_edge=16777216))
    full, low = cost_for_scale(1242,375,'KITTI-V2',proc)
    assert full['FOVEAL_CLEAN'] == low['FOVEAL_CLEAN'] == 100
    assert full['DORSAL_SPATIAL'] == low['DORSAL_SPATIAL']
    assert full['DORSAL_EGO_KINEMATIC']-low['DORSAL_EGO_KINEMATIC'] == 36
    sport, compressed = cost_for_scale(1920,1080,'SportsMOT',proc)
    assert compressed['DORSAL_SPATIAL'] < sport['DORSAL_SPATIAL']
    asked=np.array([[False,True],[False,False]])
    valid=allowed_candidates([(0,0)],asked,np.ones_like(asked),150,np.array([100,151]))
    assert not valid.any()
    valid=allowed_candidates([(0,0)],asked,np.ones_like(asked),151,np.array([100,151]))
    assert valid.tolist()==[[False,False],[True,True]]
    print('PASS eye-route token roles, exact causal spending cutoff, prior-address exclusion',flush=True)


def prepare(keys=None):
    from transformers import AutoProcessor
    guard = gaze.generation_guard()
    contract()
    processor = AutoProcessor.from_pretrained(pilot.ROOT/'assets/teacher_Qwen3-VL-2B-Instruct',
                                              local_files_only=True).image_processor
    seal = exchange.INDEPENDENT/'before_GT.json'
    manifest = read(seal)
    assert not manifest['GT_open_attempts'] and len(manifest['units']) == 148
    plan_path = face.OUT/'plan.json'
    cases = {(u['case']['pair'], u['case']['evaluated_video']):u for u in read(plan_path)['units']}
    if keys is None:
        keys = {key for key in cases if key[0] in ('C2','C5')} | set(face.CASES)
    chosen = sorted(keys)
    units, cards = {}, {}
    for d,v in chosen:
        unit = cases[d,v]
        c = unit['case']
        target = c['target']
        source = exchange.INDEPENDENT/'units'/d/v
        ref = source/'sealed.json'
        assert sha(ref) == manifest['units'][str(source)]
        baseline = read(ref)
        book = Path(baseline['book'])
        original = read(book)
        assert sha(book)==baseline['answers_sha'] and len(original)==baseline['calls'] and not baseline['GT_open_attempts']
        assert all(not r['cache_hit'] and max(r['causal_frames']) <= r['frame_id'] for r in original)
        queries = Path(c['temporal_queries'])
        assert sha(queries) == c['temporal_queries_sha256']
        meta = gaze.subset_metadata(target,v)
        bank = meta['videos'][v]
        with Image.open(Path(bank['image_root'])/f"{bank['observations'][0][0]:06d}{'.jpg' if target=='SportsMOT' else '.png'}") as im:
            whole, reduced = cost_for_scale(im.width,im.height,target,processor)
        route = [classify_semantic_cortical_route(q['query_text'],q['view'])[0]
                 for q in read(queries)['queries']]
        mapping = {q['expression_id']:i for i,q in enumerate(meta['episodes'])}
        original_tokens = sum(whole[route[mapping[a['query_id']]]] for a in original)
        reduced_tokens = sum(reduced[route[mapping[a['query_id']]]] for a in original)
        baseline_cost = independent_cost(baseline,book)
        assert original_tokens==baseline_cost['tokens'], (d,v,original_tokens,baseline_cost)
        cards[f'{d}/{v}'] = dict(unit=unit,baseline=str(ref),baseline_sha=sha(ref),
                                baseline_cost=dict(baseline_cost),query_sha=sha(queries),route=route,
                                whole=whole,reduced=reduced,gross=original_tokens,planned_saving=original_tokens-reduced_tokens)
        for arm in MODES:
            if arm=='RESCALE' or original_tokens!=reduced_tokens:
                units[f'{arm}/{d}/{v}']=list(range(len(original))) if original_tokens!=reduced_tokens else [0]
        print('input',d,v,len(original),original_tokens,original_tokens-reduced_tokens,flush=True)
    assert len(cards)==len(chosen) and not guard
    write(OUT/'plan.json',dict(cards=cards,units=units,source={str(seal):sha(seal),str(plan_path):sha(plan_path)},
                               GT_open_attempts=len(guard)))


def input_for(card):
    case = card['unit']['case']
    d,v,target = (case[k] for k in ('pair','evaluated_video','target'))
    path=Path(card['baseline'])
    assert sha(path)==card['baseline_sha']
    baseline=read(path)
    book=Path(baseline['book'])
    original=read(book)
    assert sha(book)==baseline['answers_sha'] and not baseline['GT_open_attempts']
    meta=gaze.subset_metadata(target,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    texts=Path(case['temporal_queries'])
    assert sha(texts)==card['query_sha']
    queries=read(texts)['queries']
    assert [q['query_id'] for q in queries]==[q['expression_id'] for q in meta['episodes']]
    ids={q['query_id']:i for i,q in enumerate(queries)}
    claims=defaultdict(list)
    for rec in original:
        q=ids[rec['query_id']]
        assert max(rec['causal_frames'])<=rec['frame_id'] and rec['view']==queries[q]['view']
        claims[rec['frame_id']].append((q,rec['track_id']))
    categories=None
    by_frame=None
    if target=='KITTI-V2':
        typ,_=typed_candidates(meta['videos'][v])
        by_frame={f:typ[ix] for f,ix in gaze.by_frame(obs).items()}
        categories=np.array([intent(q['query_text'])[0] for q in queries])
    return baseline,original,meta,obs,dict(clock=claims,types=by_frame,category=categories,
              basis=np.array([card['whole'][r] for r in card['route']]),
              rate=np.array([card['reduced'][r] for r in card['route']]),
              groups=card['route'])


class CreditGaze(face.BudgetGaze):
    """Keep original requests and use only realized visual credits for new addresses."""
    def __init__(self,*args,clock,types,category,basis,rate,groups,arm,**kw):
        super().__init__(*args,**kw)
        self.clock=clock
        self.types=types
        self.category=category
        self.basis=basis
        self.rate=rate
        self.arm=arm
        self.bought=set()
        self.charges=[]
        self.booked_calls=0
        self.budget=self.spent=0
        self.estimate=RiskTable(groups)
        self.bonus=None

    def available_questions(self):
        return self.count+4

    def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
        booked=self.clock.get(frame,())
        baseq=np.array([q for q,_ in booked],dtype=int)
        baset=np.array([self.edge_ids[tr] for _,tr in booked],dtype=int)
        self.budget+=int(self.basis[baseq].sum())
        self.spent+=int(self.rate[baseq].sum())
        assert self.spent<=self.budget and len(booked)<=batch
        self.bonus=None
        q,k=baseq.tolist(),baset.tolist()
        if booked:
            running_count=self.count
            self.count=self.booked_calls
            try:
                cap = super().available_questions()
                proposed_q,proposed_k=super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,
                                                     len(booked),cap,descriptors)
            finally:
                self.count=running_count
        else:
            proposed_q,proposed_k=np.empty(0,int),np.empty(0,int)
            self.tested,self.selected_pairs,self.routes=[],[],{}
        self.booked_calls+=len(booked)
        if self.arm=='REDIRECT' and len(q)<batch and self.budget-self.spent>=int(self.rate.min()):
            self.select_bonus(frame,tracks,margin,probs,prediction,crosses,mix,q,k)
        if q:
            changed={i for i,(a,b) in enumerate(zip(proposed_q,proposed_k))
                     if i>=len(q) or (a,b)!=(q[i],k[i])}
            self.routes={i:r for i,r in self.routes.items() if i not in changed and i<len(booked)}
            self.bought.update((a,int(tracks[b])) for a,b in zip(q,k,strict=True))
            self.charges.append(dict(frame=int(frame),reserved=int(self.budget),spent=int(self.spent),
                                     booking=len(booked),bonus=[q[-1],int(tracks[k[-1]])] if len(q)>len(booked) else None,
                                     tokens=[int(self.rate[a]) for a in q]))
        return JointClock.finish_selection(self,frame,tracks,proposed_q,proposed_k,q,k)

    def select_bonus(self,frame,tracks,margin,probs,prediction,crosses,mix,q,k):
        asked=np.array([[(i,int(tr)) in self.bought for tr in tracks] for i in range(self.nq)])
        compatible=np.ones_like(asked) if self.category is None else (
            (self.category[:,None]==0) | (self.category[:,None]==self.types[frame]))
        available=allowed_candidates(zip(q,k,strict=True),asked,compatible,self.budget-self.spent,self.rate)
        rows,cols=np.where(available)
        if not len(rows):
            return
        base,_=gaze.pre_visual(self,margin,prediction)
        source=expit(margin.astype(float))
        raw=np.where(base,1-source,source)
        risk=self.estimate.predictions(base,raw)
        merit=(4*prediction*(1-prediction)+np.abs(probs[0]-probs[1]))*risk
        keep=np.argsort(-merit[rows,cols],kind='stable')[:64]
        rows,cols=rows[keep],cols[keep]
        variance=sum(w*s.variance(x,rows,cols) for w,s,x in zip(mix,self.streams,crosses,strict=True))
        utility=merit[rows,cols]*np.maximum(0,variance)/self.rate[rows]
        j=np.lexsort((tracks[cols],rows,-utility))[0]
        a,b=int(rows[j]),int(cols[j])
        q.append(a)
        k.append(b)
        self.spent+=int(self.rate[a])
        self.bonus=(a,bool(base[a,b]),float(raw[a,b]),float(risk[a,b]))

    def local_evidence(self,frame,tracks,q,k,y):
        if self.bonus is not None:
            ri,member,before,estimate=self.bonus
            assert q[-1]==ri
            self.estimate.update(ri,member,before,float(y[-1]))
            self.charges[-1]['feedback']=dict(prev=before,estimate=estimate,y=float(y[-1]),member=member)
        return super().local_evidence(frame,tracks,q,k,y)


class LiveTeacher:
    def __init__(self, path):
        self.client=resolution.previous.native.parent.main.raw.IncrementalTeacher(
            pilot.ROOT,[],path,pf_mode='FACE_V6')
        self.usage=Counter()
        self.book=[]

    def reset(self):
        self.usage.clear()
        self.book.clear()

    def ask(self,spec,requests):
        started=perf_counter()
        self.client.set_videos([spec])
        images,prompts,entries=[],[],[]
        for req in requests:
            key,raw,prompt,info=self.client.prepare(req)
            route=info['clip']['route']
            assert max(info['clip']['causal_frames'])<=req['frame_id']
            shape=charged_views(raw,req['target'],route,self.client.backend.processor.image_processor)
            proof=images_sha(shape)
            encoded=key if view_arm(req['target'],route)=='BASE' else sha256(f'{key}/{proof}'.encode()).hexdigest()
            images.append(shape)
            prompts.append(prompt)
            entries.append(dict(route=route,clip=info['clip'],request_id=encoded,cache_hit=False,
                                input_sha=proof,original_key=key))
        answers=self.client.backend.forward(images,prompts)
        meter=dict(frame=requests[0]['frame_id'],logs=[dict(z,**r) for z,r in zip(answers,entries,strict=True)])
        self.book.append(meter)
        self.usage.update(calls=len(answers),tokens=sum(x['visual_tokens'] for x in answers),
                          path_seconds=perf_counter()-started,forward_seconds=answers[0]['batch_forward_seconds'])
        self.usage['peak_bytes']=max(self.usage['peak_bytes'],answers[0]['allocated_peak_bytes'])
        return meter['logs']


def walk(card,root,arm,context,*,journal=None,teacher=None,cutoff=None,record_order=False):
    root.mkdir(parents=True,exist_ok=True)
    c=card['unit']['case']
    d,v,target = (c[k] for k in ('pair','evaluated_video','target'))
    baseline,original,meta,obs,args = context
    agent=[]
    reads={}
    def factory(*inp):
        common=dict(reader=gaze.Reader(c),dest=root,tag='F25',mode='FEEDBACK' if target=='SportsMOT' else 'KEEP',
                    video=v,record_order=record_order)
        x=face.BudgetGaze(*inp,**common) if arm=='BASE' else CreditGaze(*inp,**common,**args,arm=arm)
        agent.append(x)
        return x
    _,paid,stats=gaze.stream(c,teacher,root,cutoff=cutoff,journal=journal,ranker_class=factory,
                             feature_root=gaze.INPUT/'student'/d,extra_readouts=reads,external_budget=False)
    moves=paid if journal is None else [r for r in journal if cutoff is None or r['frame_id']<=cutoff]
    result=face.masks(c,meta,moves,reads,agent[0],cutoff)
    return result,reads.get('DEPLOY_ORDER'),paid,stats,agent[0]


def compact_predictions(root,meta,mask,card,name,base):
    c=card['unit']['case']
    d,v,target=(c[k] for k in ('pair','evaluated_video','target'))
    old=read(Path(base['folder'])/'predictions_seal.json')
    base_paths={r['prediction_sha256']:Path(r['prediction_path']) for r in old['episodes']}
    bank=meta['videos'][v]
    for ep in meta['episodes']:
        prediction=root/'results'/v/ep['expression_id']/'predict.txt'
        if prediction.exists():
            continue
        fragment=mask[ep['start']:ep['stop']]
        text=''.join(bank['lines'][i]+'\n' for i in np.flatnonzero(fragment))
        h=sha256(text.encode()).hexdigest()
        prediction.parent.mkdir(parents=True,exist_ok=True)
        if h in base_paths:
            os.link(base_paths[h],prediction)
        else:
            blobs=OUT/'blobs'/h[:2]
            blobs.mkdir(parents=True,exist_ok=True)
            path=blobs/h
            if not path.exists():
                tmp=path.with_name(h+f'.tmp.{os.getpid()}')
                tmp.write_text(text)
                os.replace(tmp,path)
            os.link(path,prediction)
    gaze.seal_mask(root,meta,mask,target=target,model=gaze.PAIRS[d][0],method=name,GT_open_attempts=0)
    gaze.verify_predictions(root)
    return dict(pair=d,video=v,method=name,folder=str(root))


def verify_clock(moves,original,tokens):
    baseline=defaultdict(list)
    current=defaultdict(list)
    for row in original:
        baseline[row['frame_id']].append((row['query_id'],row['track_id']))
    for row in moves:
        current[row['frame_id']].append((row['query_id'],row['track_id']))
    usage={r['frame']:r for r in tokens}
    assert set(usage)==set(current) and set(baseline)<=set(current)
    for frame, addresses in current.items():
        booked=baseline[frame]
        meter=usage[frame]
        assert addresses[:len(booked)]==booked and len(addresses)==len(set(addresses))<=4
        assert len(addresses)-len(booked)==int(meter['bonus'] is not None)
        assert meter['spent']<=meter['reserved']


def score(key, plan, fingerprint, teacher, *, publish=compact_predictions, verify=None):
    arm,d,v=key.split('/')
    verify = gaze.verify_predictions if verify is None else verify
    card=plan['cards'][f'{d}/{v}']
    root=OUT/'units'/key
    root.mkdir(parents=True,exist_ok=True)
    f=root/'sealed.json'
    if f.exists():
        z=read(f)
        assert z['plan']==fingerprint and not z['GT_open_attempts']
        for row in z['tasks']:
            verify(Path(row['folder']))
        return str(f),sha(f)
    context=input_for(card)
    base,original,meta,obs,_=context
    old=gaze.mask_from_seal(Path(base['task']['folder']),meta)
    if not card['planned_saving']:
        body,_,paid,_,_=walk(card,root/'original','BASE',context,journal=original)
        np.testing.assert_array_equal(body,old)
        alias=dict(base['task'])
        write(f,dict(plan=fingerprint,GT_open_attempts=0,tasks=[dict(alias,method=a) for a in MODES],
                     cost=dict(card['baseline_cost']),budget=card['gross'],planned_saving=0,unchanged=True))
        return str(f),sha(f)
    start=perf_counter()
    teacher.reset()
    swap=(d,v) in SWAPS and arm=='REDIRECT'
    result,order,paid,stats,agent=walk(card,root/'live',arm,context,teacher=teacher,record_order=swap)
    wall=perf_counter()-start
    assert stats['actual_calls']==len(paid)==teacher.usage['calls']
    assert sum(sum(x['tokens']) for x in agent.charges)==agent.spent==teacher.usage['tokens']
    assert len(teacher.book)==len(agent.charges)
    for invoice,measured in zip(agent.charges,teacher.book,strict=True):
        assert invoice['frame']==measured['frame'] and invoice['tokens']==[a['visual_tokens'] for a in measured['logs']]
    assert agent.budget==card['gross'] and all(not r['cache_hit'] for r in paid)
    verify_clock(paid,original,agent.charges)
    mid=int((obs[0,0]+obs[-1,0])//2)
    sub,_,replay,_,earlier=walk(card,root/'prefix',arm,context,journal=paid,cutoff=mid)
    assert not replay and earlier.charges==[r for r in agent.charges if r['frame']<=mid]
    np.testing.assert_array_equal(result[:,obs[:,0]<=mid],sub)
    path=root/'predictions'
    tasks=[publish(path,meta,result.ravel(),card,arm,base['task'])]
    if swap:
        parent,rank,reused,_,_=walk(card,root/'base_order','BASE',context,journal=original,record_order=True)
        assert not reused
        np.testing.assert_array_equal(parent,old)
        p=exchange.operational_order(order,result,obs)
        o=exchange.operational_order(rank,old,obs)
        for name,mat in [('REDIRECT_AT_BASE',project_framewise(p,old,obs)),
                         ('BASE_AT_REDIRECT',project_framewise(o,result,obs))]:
            tasks.append(publish(root/name,meta,mat.ravel(),card,name,base['task']))
    write(root/'actions.json',paid)
    write(root/'batches.json',teacher.book)
    write(root/'credits.json',agent.charges)
    write(f,dict(plan=fingerprint,GT_open_attempts=0,tasks=tasks,stats=stats,cost=dict(teacher.usage),
                 budget=agent.budget,planned_saving=card['planned_saving'],
                 observed_spare=agent.budget-agent.spent,wall=wall,prefix=mid,unchanged=False,
                 bonuses=sum(r['bonus'] is not None for r in agent.charges),
                 files={n:sha(root/n) for n in ('actions.json','batches.json','credits.json')}))
    print(key,'calls',len(paid),'new',len(paid)-len(original),'tokens',teacher.usage['tokens'],flush=True)
    return str(f),sha(f)


def worker(index):
    guard=gaze.generation_guard()
    pilot.configure_worker()
    path=OUT/'plan.json'
    fingerprint=sha(path)
    plan,admission=read(path),read(OUT/'admission.json')
    assert not plan['GT_open_attempts'] and admission['plan']==fingerprint
    root=OUT/f'worker_{index}'
    root.mkdir(exist_ok=True)
    teacher=LiveTeacher(root/'unused.sqlite')
    done=dict(score(name,plan,fingerprint,teacher) for name in admission['groups'][index])
    frozen=teacher.client.backend.seal_frozen()
    teacher.client.close()
    assert not guard and frozen['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    write(root/'receipt.json',dict(units=done,weights=frozen,GT_open_attempts=len(guard)))


def launch():
    pilot.launch(OUT,'scripts.a800_face_visual_credit',
                 lambda gpu:'A800' in gpu['name'] and int(gpu['memory.free'])>=24*1024)


def attribution(meta, truth, base_mask, resized_mask, updated_mask, new_rows):
    difference = {}
    for name,left,right in [('RESCALE_minus_BASE',base_mask,resized_mask),
                            ('REDIRECT_minus_RESCALE',resized_mask,updated_mask)]:
        added,removed = right & ~left, left & ~right
        difference[name] = dict(recovered=int((added & truth).sum()), lost=int((removed & truth).sum()),
                                new_unmatched=int((added & ~truth).sum()), removed_unmatched=int((removed & ~truth).sum()))
    video=next(iter(meta['videos']))
    positions={tuple(k):i for i,k in enumerate(meta['videos'][video]['observations'])}
    stats=Counter()
    for r in new_rows:
        q,track=r['bonus']
        col=positions[r['frame'],track]
        label=bool(truth[q,col])
        positive=r['feedback']['y']>=.5
        stats.update(added_questions=1, true_matches=int(label), positive_answers=int(positive),
                     true_yes=int(positive and label), false_yes=int(positive and not label),
                     selected_after=int(updated_mask[q,col]), selected_before=int(resized_mask[q,col]),
                     previously_excluded_true=int(label and not resized_mask[q,col]))
    return dict(differences=difference, bonus=dict(stats))


def evaluate():
    from scripts.a800_face_measurement_tables import table
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_proxy_risk import truth
    seal_path=OUT/'before_GT.json'
    seal=read(seal_path)
    elapsed=seal_path.stat().st_mtime-(OUT/'admission.json').stat().st_mtime
    plan=read(OUT/'plan.json')
    assert seal['plan']==sha(OUT/'plan.json') and not seal['GT_open_attempts']
    for path,fingerprint in seal['workers'].items():
        r=read(Path(path))
        assert sha(Path(path))==fingerprint and not r['GT_open_attempts']
        assert r['weights']['final_parameter_sha256']==EXPECTED_WEIGHT_SHA
    for path,fingerprint in seal['units'].items():
        assert sha(Path(path))==fingerprint and not read(Path(path))['GT_open_attempts']
        for file,digest in read(Path(path)).get('files',{}).items():
            assert sha(Path(path).parent/file)==digest
    rows={}
    tasks={}
    for key,card in plan['cards'].items():
        base=read(Path(card['baseline']))['task']
        group={'BASE':base}
        receipts={}
        for arm in MODES:
            path=OUT/'units'/arm/key/'sealed.json'
            if not path.exists():
                assert not card['planned_saving']
                path=OUT/'units'/'RESCALE'/key/'sealed.json'
            r=read(path)
            group.update({m['method']:m for m in r['tasks']})
            receipts[arm]=r
        assert all(gaze.verify_predictions(Path(m['folder'])) for m in group.values())
        rows[key]=dict(tasks=group,receipts=receipts,baseline_cost=card['baseline_cost'])
        tasks.update({m['folder']:m for m in group.values() if m['folder']!=base['folder']})
    official=evaluate_many(list(tasks.values()),max_workers=12,use_cache=False)
    directions,detail={},[]
    consistency=[]
    for key,z in rows.items():
        group=z['tasks']
        d,v=key.split('/')
        target=gaze.PAIRS[d][1]
        meta=gaze.subset_metadata(target,v)
        m=[gaze.mask_from_seal(Path(group[a]['folder']),meta) for a in ('BASE',*MODES)]
        ledger=OUT/'units'/'REDIRECT'/key/'credits.json'
        new_rows=[r for r in read(ledger) if r['bonus'] is not None] if ledger.is_file() else []
        z['attribution']=attribution(meta,truth(meta,target,v),*m,new_rows)
        z['metrics']={}
        for a,m in group.items():
            result,_,error=face.result([m])
            z['metrics'][a]=result
            consistency.append(error)
        v=z['metrics']
        d,vid=key.split('/')
        for arm,r in z['receipts'].items():
            measures=r['cost']
            detail.append([d,vid,arm,v['BASE']['HOTA'],v[arm]['HOTA'],v[arm]['HOTA']-v['BASE']['HOTA'],
                          z['baseline_cost']['calls'],measures['calls'],r.get('bonuses',0),
                          z['baseline_cost']['tokens'],measures['tokens'],r.get('wall','封存复用')])
    for d in gaze.PAIRS:
        w=[x['tasks'] for k,x in rows.items() if k.startswith(d+'/')]
        vals={}
        for name in ('BASE',*MODES):
            a,_,e=face.result([x[name] for x in w])
            vals[name]=a
            consistency.append(e)
        directions[d]=vals
    gates={d:directions[d]['REDIRECT']['HOTA']-directions[d]['BASE']['HOTA']>=.2 for d in ('C2','C5')}
    swaps={f'{d}/{v}':rows[f'{d}/{v}']['metrics']['REDIRECT_AT_BASE']['HOTA']>rows[f'{d}/{v}']['metrics']['BASE']['HOTA']
           for d,v in SWAPS}
    passed=all(gates.values()) and sum(swaps.values())>=2
    public=face.PUBLIC/NAME
    directions_why={}
    for d in gaze.PAIRS:
        parts=[r['attribution'] for name,r in rows.items() if name.startswith(d+'/')]
        counts={}
        for op in ('RESCALE_minus_BASE','REDIRECT_minus_RESCALE'):
            result=Counter()
            for p in parts:
                result.update(p['differences'][op])
            counts[op]=dict(result)
        answers=Counter()
        for p in parts:
            answers.update(p['bonus'])
        directions_why[d]=dict(changes=counts, answers=dict(answers))
    final=dict(directions=directions,attribution=directions_why,videos=rows,official=official,passed=passed,kit_gate=gates,rank_gate=swaps,
               maximum_exact_recomputation_error=max(consistency),generation_GT_attempts=0,
               seal={str(seal_path):sha(seal_path)},from_admission_to_seal_seconds=elapsed)
    write(public.with_suffix('.json'),final)
    text=['# 固定付费时钟下的视野缩放与新增核验',
          f"预注册晋级{'通过' if passed else '未通过'}。KITTI 两个方向均覆盖完整四视频，Dance 和 SportsMOT 各一个物理视频的双方向结果。",
          table(['方向','BASE HOTA','RESCALE HOTA','REDIRECT HOTA','REDIRECT−BASE'],
               [[d,u['BASE']['HOTA'],u['RESCALE']['HOTA'],u['REDIRECT']['HOTA'],
                 u['REDIRECT']['HOTA']-u['BASE']['HOTA']] for d,u in directions.items()]),
          table(['方向','视频','方法','BASE','HOTA','差','原调用','实调用','新增','原视觉 token','实视觉 token','从封存源输入起的墙钟秒'],
                detail),
          '## 双向固定人数',
          table(['方向/视频','BASE','R@O','O@R','REDIRECT','R@O 是否提高'],[
              [k,*(rows[k]['metrics'][a]['HOTA'] for a in ('BASE','REDIRECT_AT_BASE','BASE_AT_REDIRECT','REDIRECT')),ok]
              for k,ok in swaps.items()]),
          '## 错误归因',
          table(['方向','干预','真匹配恢复','真匹配丢失','新增无匹配','删除无匹配'],[
              [d, op, *(r[k] for k in ('recovered','lost','new_unmatched','removed_unmatched'))]
              for d,a in directions_why.items() for op,r in a['changes'].items()]),
          table(['方向','追加问题','GT 匹配','教师肯定','真实肯定','错误肯定'],[
              [d, *(a['answers'].get(k,0) for k in ('added_questions','true_matches','positive_answers','true_yes','false_yes'))]
              for d,a in directions_why.items()]),
          '表中匹配基于 IoU 0.5 的固定候选一对一离线标签。匹配行的增删与 TrackEval 重分配后的 TP/FP 指标分别保留。',
          f"生成 GT 打开 0，新增账本逐帧与模型报告的实际视觉位置相同，截断回放复现预算和预测。"
          f"冻结参数 SHA 逐进程一致。精确复算最大误差 {max(consistency):.12g}。",
          f"从准入到全量封存 {elapsed:.1f} 秒，含首次四个分片的目录错误和恢复间隔。"
          '修复只创建预测器写诊断文件所需的目录。保留已完成单位及正在运行的其他分片。'
          '原主方案预算使用同一原问题的封存记录。BASE 计时来自历史独立实验，表内新方法时间从已封存的源输入开始。'
          '全部数据为 DEV。客观评估在结束封存之后单独运行。候选框和 ID 保持固定。',
          '[实验协议](face_visual_credit_20261203_PROTOCOL.md) · [封存、检测与关联指标、实际费用](face_visual_credit_20261203.json)']
    public.with_suffix('.md').write_text('\n\n'.join(text)+'\n')
    print('official',gates,swaps,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('contract','prepare','worker','launch','evaluate'))
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.action=='worker':
        worker(args.index)
    else:
        globals()[args.action]()
