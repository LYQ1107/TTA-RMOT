"""Spend fixed KITTI F25 slots on reusable object attributes and audit causal transfer."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit, softmax

from flex_uda.active import attribute_fixation as color
from flex_uda.active.team_evidence import ProperMixture
from scripts import a800_face_causal_association_gain as official
from scripts import a800_face_causal_f25_independent as independent
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_kitti_vehicle_heading as heading
from scripts import a800_face_road_motion as motion
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_latest_count_identity import choose
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_object_evidence_20261204'
MODULE = 'scripts.a800_face_kitti_object_evidence'
OUT = Path('/dev/shm') / NAME
PUBLIC = official.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
TARGET = 'KITTI-V2'
DIRECTIONS = ('C2','C5')
gaze, archive, read, sha, write = official.gaze, official.archive, official.read, official.sha, official.write
PRIMARY = independent.primary
ASK = ('ORIGINAL','ATTRIBUTE')
METHODS = ('LOCAL','FIXED','RECURSIVE','FIXED_AT_LOCAL','LOCAL_AT_FIXED')
TITLE = 'Consider only the marked object. '
BLOCKED = re.compile(r'\b(?:not|never|neither|without|than|except|or|faster|slower|closest|farthest|behind|ahead)\b|\b(?:left|right) of\b')
HORIZON = 10
ORDINAL = 'ABCDEFGHIJ'


def rules(text):
    """A partial rule certifies only predicate violations, never full membership."""
    lower = text.lower()
    kind,_ = motion.intent(lower)
    if not kind or BLOCKED.search(lower):
        return None
    pos = parse(lower)
    side = 0 if not pos or pos[1]!='location' else {'left':-1,'right':1}[pos[0]]
    atoms = {}
    direction = heading.scope(lower)
    if direction and kind==1:
        atoms['facing'] = (direction[0],)
    verb,_ = motion.query_group(lower)
    if verb in ('moving','still'):
        atoms['motion'] = (0 if verb=='moving' else 1,)
    for name,values in color.query_rules([lower])[0]:
        if (name.startswith('body'))==(kind==1):
            atoms[name] = values
    if not atoms:
        return None
    tags = predicate(lower)
    complete = bool(tags and all(a in {'person','car','vehicle','moving','stationary','position:left','position:right',
                                        'shirt','tshirt','pants','jeans','shorts','jacket','coat'}
                                 or a.startswith(('body:','worn:','shirt:','tshirt:','pants:','jeans:',
                                                  'shorts:','jacket:','coat:')) for a in tags)
                    and (not tags & {'moving','stationary'} or 'motion' in atoms)
                    and (not any(a.startswith('position:') for a in tags) or side)
                    and 'facing' not in atoms)
    return dict(kind=kind, side=side, atoms=atoms, complete=complete)


def select(rows, scopes, types, obs):
    incidence = Counter(name for r in scopes.values() if r for name in r['atoms'])
    kinds = dict(zip(map(tuple,obs),types,strict=True))
    last = {}
    seen = []
    for x in rows:
        f,q,k = (x[a] for a in ('frame_id','query_id','track_id'))
        scope = scopes[q]
        if not scope or scope['kind']!=kinds[f,k] or int(probe.digest(x['video_id'],f,q,k),16)%2:
            continue
        fields = sorted(scope['atoms'], key=lambda a: (0 if a=='motion' else 1 if a=='facing' else 2,a))
        field = next((a for a in fields if incidence[a]>=2 and f-last.get((k,a),-HORIZON)>=HORIZON),None)
        if field is not None:
            seen.append(dict(x,field=field))
            last[k,field] = f
    return seen


def palette(field, info):
    if field=='motion':
        states = ('the object is moving relative to the road or ground',
                  'the object is stationary relative to the road or ground',
                  'object motion is not observable or could be caused entirely by camera movement')
        cue = info['clip'].get('ego_info',{}).get('text','')
        return states, f'Use camera motion compensation when supported by the views. {cue} '
    if field=='facing':
        return ('clear front grille or headlights face the camera',
                'clear rear trunk or tail lights face the camera',
                'side view, neither end visible clearly, or not a motor vehicle'), 'Identify only the visible end. '
    return color.vocabulary(field), f'Identify the appearance of the {color.SUBJECT[field]}. '


def permute(f,k,field,size):
    return np.random.RandomState(int(probe.digest(f,k,field)[:8],16)).permutation(size)


def render(arm,row,images,prompt,info,teacher):
    if arm=='ORIGINAL':
        return images,prompt
    field = row['field']
    states,instruction = palette(field,info)
    order = permute(info['frame_id'],info['track_id'],field,len(states))
    choices = ' '.join(f'{a}. {states[b]}.' for a,b in zip(ORDINAL,order))
    return images,f'{TITLE}{instruction}{choices} Answer with one letter only.'


def capture(backend):
    tokens = [backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in ORDINAL]
    assert all(len(a)==1 for a in tokens)
    ids = [a[0] for a in tokens]
    forward = backend.forward

    def scored(images,prompts):
        if not prompts[0].startswith(TITLE):
            return forward(images,prompts)
        values = []

        def hook(_,args,kwargs,output):
            values.extend(output.logits[:,-1,ids].detach().float().cpu().tolist())

        handle = backend.model.register_forward_hook(hook,with_kwargs=True)
        try:
            result = forward(images,prompts)
        finally:
            handle.remove()
        for row,logits in zip(result,values,strict=True):
            row['extra_evidence'] = dict(logits=logits)
        return result

    backend.forward = scored


def bounds(rule, facts, side):
    lows, highs = [], []
    if rule['side'] and side==-rule['side']:
        return 0.,0.
    if rule['side'] and side==0:
        lows.append(0.)
        highs.append(1.)
    for name,choices in rule['atoms'].items():
        if name in facts:
            p = facts[name]
            value = float(p[list(choices)].sum())
            lows.append(value)
            highs.append(min(1.,value+float(p[-1])))
        else:
            lows.append(0.)
            highs.append(1.)
    lower = max(0.,sum(lows)-len(lows)+1) if rule['complete'] else 0.
    return lower,min(highs)


def certificate(obs, kinds, side, native, local, scopes, tape, facts):
    """Transfer only from prior compatible attributes, with scoring feedback after emission."""
    events = defaultdict(list)
    for slot,row in enumerate(tape):
        events[row[0]].append((slot,*row[1:]))
    inherited = defaultdict(dict)
    weights = defaultdict(ProperMixture)
    audit = defaultdict(Counter)
    cross = {a:local.copy() for a in ('FIXED','RECURSIVE')}
    direct = lock_rows(obs,local.shape,[row for j,row in enumerate(tape) if j not in facts])
    queries = defaultdict(set)
    for q,r in enumerate(scopes):
        if r:
            for a in r['atoms']:
                queries[a].add(q)
    last = {}
    for t,rr in gaze.by_frame(obs).items():
        here = {int(obs[j,1]):j for j in rr}
        for k in here:
            if last.get(k,-2)!=t-1:
                inherited.pop(k,None)
            last[k] = t
        # Snapshot the strictly earlier, different-query forecast for later calibration.
        outcomes = []
        for slot,q,k,p in events.get(t,()):
            if slot in facts:
                continue
            rule = scopes[q]
            if rule and rule['complete'] and len(rule['atoms'])==1:
                flag = next(iter(rule['atoms']))
                prior = inherited[k].get(flag)
                ix = here[k]
                if prior and prior[1]!=q and t-prior[0]<HORIZON and kinds[ix]==rule['kind']:
                    lo,hi = bounds(rule,{flag:prior[2]},side[ix])
                    x = float(expit(native[q,ix]))
                    z = float(np.clip(x,lo,hi))
                    if lo>=.8 or hi<=.2:
                        outcomes.append((flag,x,z,p))
        for slot,q,k,_ in events.get(t,()):
            if slot in facts:
                field,p = facts[slot]
                inherited[k][field] = (t,q,p)
        for k,j in here.items():
            usable = {a:z for a,z in inherited.get(k,{}).items() if t-z[0]<HORIZON}
            candidates = set().union(*(queries[a] for a in usable))
            for q in candidates:
                r = scopes[q]
                if direct[q,j] or r['kind']!=kinds[j]:
                    continue
                relevant = {a:z[2] for a,z in usable.items() if z[1]!=q and a in r['atoms']}
                if not relevant:
                    continue
                # Use the same direct geometry check for all variants.
                lo,hi = bounds(r,relevant,side[j])
                value = True if lo>=.8 else False if hi<=.2 else None
                for a in relevant:
                    audit[a].update(uses=1, decisive=value is not None)
                if value is None:
                    continue
                cross['FIXED'][q,j] = value
                trusted = {a:p for a,p in relevant.items() if audit[a]['verified']>=8 and weights[a].weight>=.5}
                if trusted:
                    l2,h2 = bounds(r,trusted,side[j])
                    if l2>=.8 or h2<=.2:
                        cross['RECURSIVE'][q,j] = l2>=.8
        for a,x,z,p in outcomes:
            w = weights[a]
            audit[a].update(verified=1,source_Brier=(x-p)**2,field_Brier=(z-p)**2,
                            recursive_Brier=(x+w.weight*(z-x)-p)**2)
            w.observe(x,z,p)
    fixed = cross['FIXED']
    same = {a:local.copy() for a in ('FIXED_AT_LOCAL','LOCAL_AT_FIXED')}
    for rr in gaze.by_frame(obs).values():
        free = ~direct[:,rr]
        logits = .1*np.tanh(native[:,rr])
        a,b = local[:,rr],fixed[:,rr]
        same['FIXED_AT_LOCAL'][:,rr] = choose(b+logits,a,free,(a&free).sum(1))
        same['LOCAL_AT_FIXED'][:,rr] = choose(a+logits,a,free,(b&free).sum(1))
    assert all(np.array_equal(m[direct],local[direct]) for m in (*cross.values(),*same.values()))
    return dict(LOCAL=local,**cross,**same), {k:dict(v,weight=weights[k].weight) for k,v in audit.items()}


def contract():
    assert rules('red cars')['atoms']['body']==(3,)
    assert rules('moving cars')['atoms']['motion']==(0,)
    assert rules('cars driving in the opposite direction')['atoms']['facing']==(0,)
    assert rules('cars left of the yellow car') is None
    assert rules('cars that are not moving') is None
    a = np.zeros(10)
    a[3],a[-1]=.9,.1
    np.testing.assert_allclose(bounds(rules('red cars'),{'body':a},0),(.9,1))
    np.testing.assert_allclose(bounds(rules('red cars'),{},0),(0,1))
    obs = np.array([[0,7],[1,7],[3,7]])
    x = np.zeros((2,len(obs)),bool)
    src = np.zeros_like(x,float)
    q = [rules('red cars')]*2
    book = [(0,0,7,.4)]
    out,_ = certificate(obs,np.ones(3),np.zeros(3),src,x,q,book,{0:('body',a)})
    np.testing.assert_array_equal(out['FIXED'],[[0,0,0],[1,1,0]])
    np.testing.assert_array_equal(out['FIXED_AT_LOCAL'],x)
    print('PASS scoped predicates, known/unknown bounds, distinct-query reuse, exact count and gap reset',flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    manifest = archive.OUT/'before_GT.json'
    manifest_seal = read(manifest)
    assert not manifest_seal['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in manifest_seal['margin_hashes'].items())
    original = independent.OUT/'before_GT.json'
    independent_seal = read(original)
    cases = defaultdict(dict)
    for f,h in manifest_seal['plans'].items():
        file = Path(f)
        d,v = file.parent.name,file.stem
        if d not in DIRECTIONS:
            continue
        assert sha(file)==h
        unit = read(file)['unit']
        pin = independent.OUT/'units'/d/v/'sealed.json'
        refs = read(pin)
        assert independent_seal['units'][str(pin.parent)]==sha(pin) and not refs['GT_open_attempts']
        book = Path(refs['book'])
        assert sha(book)==refs['answers_sha']
        clock = read(book)
        assert len(clock)==unit['calls'] and all(max(x['causal_frames'])<=x['frame_id'] for x in clock)
        meta = gaze.subset_metadata(TARGET,v)
        tracking = meta['videos'][v]
        obs = np.asarray(tracking['observations'])
        types,_ = motion.typed_candidates(tracking)
        scopes = {q['expression_id']:rules(q['query_text']) for q in meta['episodes']}
        selected = select(clock,scopes,types,obs)
        t0 = (int(obs[0,0])+int(obs[-1,0]))//2
        assert [a for a in selected if a['frame_id']<=t0]==select([a for a in clock if a['frame_id']<=t0],scopes,types,obs)
        groups = {}
        for x in selected:
            key = x['frame_id'],x['query_id'],x['view'],x['field']
            target = groups.setdefault(key,dict(frame=key[0],side=0,field=key[3],tracks=[],
                 query={k:x[k] for k in ('query_id','query_text','view')}))
            target['tracks'].append(x['track_id'])
        cases[d][v] = dict(lists=list(groups.values()), statement=(str(file),h), book=(str(book),sha(book)),
                          independent=(str(pin),sha(pin)), total_calls=len(clock),selected=selected,prefix=t0)
    assert sum(z['total_calls'] for ds in cases.values() for z in ds.values())==10456 and not guard
    proof = {str(f):sha(f) for f in (manifest,original,PROTOCOL)}
    for d,value in cases.items():
        write(OUT/d/'plan.json',dict(cases=value,source=proof,GT_open_attempts=0))
    print('PLAN', {d:{v:dict(Counter(x['field'] for x in z['selected'])) for v,z in ds.items()}
                   for d,ds in cases.items()},flush=True)


def launch(stage):
    guard = gaze.generation_guard()
    start = perf_counter()
    units = [(d,v) for d in DIRECTIONS for v in read(OUT/d/'plan.json')['cases']]
    assert len(units)==8
    snapshot = probe.full.run.cold.snapshot()
    cards = [g for g,s in sorted(snapshot.items(),key=lambda x:len(x[1]['jobs']))
             if 'A800' in s['name'] and int(s['memory.free'])>=30*1024]
    assert cards
    if stage=='worker':
        pending = [(d,v) for d,v in units if not (OUT/d/v/'sealed.json').exists()]
        costs = {(d,v):len(read(OUT/d/'plan.json')['cases'][v]['selected']) for d,v in pending}
    else:
        pending = [(d,v) for d,v in units if not (OUT/'native'/d/v/'sealed.json').exists()]
        costs = {(d,v):read(OUT/d/'plan.json')['cases'][v]['total_calls'] for d,v in pending}
    pending.sort(key=lambda x:-costs[x])
    jobs = {g:pending[i::len(cards)] for i,g in enumerate(cards) if i<len(pending)}
    log_root = OUT/stage
    log_root.mkdir(parents=True,exist_ok=True)
    write(log_root/'admission.json',dict(snapshot=snapshot,jobs=jobs))

    def run(item):
        gpu,chosen = item
        for d,v in chosen:
            assert int(probe.full.run.cold.snapshot()[gpu]['memory.free'])>=30*1024
            with (log_root/f'{d}_{v}.log').open('a') as out:
                subprocess.run([sys.executable,'-u','-m',MODULE,stage,d,v],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=out,stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(run,jobs.items()))
    paths = [(OUT/d/v if stage=='worker' else OUT/'native'/d/v)/'sealed.json' for d,v in units]
    assert not guard
    for f in paths:
        assert not read(f)['GT_open_attempts']
    name = 'observations' if stage=='worker' else 'before_GT'
    source = {str(OUT/d/'plan.json'):sha(OUT/d/'plan.json') for d in DIRECTIONS}
    if stage=='replay_worker':
        source[str(OUT/'observations.json')] = sha(OUT/'observations.json')
    tokens = sum(read(Path(read(OUT/d/'plan.json')['cases'][v]['statement'][0]))['unit']['tokens'] for d,v in units)
    assert tokens==1927866
    write(OUT/(name+'.json'),dict(units={str(p):sha(p) for p in paths},sources=source,
              totals=dict(queries=1724,calls=10456,tokens=tokens),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',name,len(paths),flush=True)


def ledger(d,v):
    p = OUT/d/'plan.json'
    plan = read(p)['cases'][v]
    marker = OUT/d/v/'sealed.json'
    acquisition = read(OUT/'observations.json')
    data = read(marker)
    assert not data['GT_open_attempts'] and sha(marker)==acquisition['units'][str(marker)]
    assert data['plan']==sha(p) and data['scores_sha']==sha(marker.with_name('scores.json'))
    original,pin = plan['book']
    original = Path(original)
    assert sha(original)==pin
    book = read(original)
    key = lambda x:(x['frame_id'],x['query_id'],x['track_id'])
    ids = {key(a):i for i,a in enumerate(book)}
    assert len(ids)==len(book)
    fields = {key(x):x for x in plan['selected']}
    facts,values = {},[]
    for x in read(marker.with_name('scores.json')):
        known = fields[key(x)]
        slots = x['arms']
        assert known['key']==x['key'] and known['causal_frames']==x['causal_frames']
        assert slots['ORIGINAL']['visual']==slots['ATTRIBUTE']['visual']
        assert slots['ORIGINAL']['tokens']==slots['ATTRIBUTE']['tokens']
        field = known['field']
        size = len(palette(field,{'clip':{}})[0])
        order = permute(x['frame_id'],x['track_id'],field,size)
        p_attr = softmax(slots['ATTRIBUTE']['logits'][:size])[np.argsort(order)]
        facts[ids[key(x)]] = (field,p_attr)
        values.append(abs(float(slots['ORIGINAL']['prob'])-float(known['probability'])))
    assert len(book)==plan['total_calls'] and len(facts)==len(fields)==data['rows']
    return plan,book,facts,dict(max_direct_replay_error=max(values,default=0.),new_calls=len(facts)*2,
                               controls=data['costs'],source=sha(marker))


def project_slots(meta,obs,raw,book,facts,v):
    ids = {q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    scopes = [rules(q['query_text']) for q in meta['episodes']]
    bank = meta['videos'][v]
    with Image.open(Path(bank['image_root'])/f'{int(obs[0,0]):06d}.png') as frame:
        mid = frame.width/2
    xy = np.array([line.split(',')[2:6] for line in bank['lines']],float)
    sides = np.where(xy[:,0]+xy[:,2]<=mid,-1,np.where(xy[:,0]>=mid,1,0))
    indices = {tuple(x):i for i,x in enumerate(obs)}
    tape = [(r['frame_id'],ids[r['query_id']],r['track_id'],r['probability']) for r in book]
    values = {}
    for slot,(name,p) in facts.items():
        t,q,k,_ = tape[slot]
        j = indices[t,k]
        lo,hi = bounds(scopes[q],{name:p},sides[j])
        values[slot] = float(np.clip(expit(raw[q,j]),lo,hi))
    return values,tape,sides,scopes


def replay_worker(d,v):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    clock = perf_counter()
    plan,book,facts,measurement = ledger(d,v)
    f,pin = plan['statement']
    original = read(Path(f))
    assert sha(Path(f))==pin and not original['GT_open_attempts']
    formal = original['unit']['task']
    f,pin = plan['independent']
    standard = read(Path(f))['task']
    assert sha(Path(f))==pin
    _,_,_,_,meta,obs,_,raw = archive.bank(original['unit'])
    independent_mask = gaze.mask_from_seal(Path(standard['folder']),meta)
    tab = meta['videos'][v]
    kinds,_ = motion.typed_candidates(tab)
    values,tape,sides,scopes = project_slots(meta,obs,raw,book,facts,v)
    addresses = defaultdict(list)
    for t,q,k,_ in tape:
        addresses[t].append((q,k))
    replacement = list(book)
    for slot,prob in values.items():
        replacement[slot] = dict(book[slot],probability=prob)
    base_class = PRIMARY.BudgetGaze

    class FixedClock(base_class):
        def choose(self,frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors):
            q,k = super().choose(frame,tracks,margin,logits,probs,prediction,crosses,mix,batch,available,descriptors)
            pos = {int(t):i for i,t in enumerate(tracks)}
            must = [(a,pos[b]) for a,b in addresses.get(frame,())]
            if must==list(zip(q,k)):
                return q,k
            self.tested = []
            self.selected_pairs = []
            self.pending = []
            for a,b in must:
                track = int(tracks[b])
                visited = self.parents.prev.get(track)
                self.pending.append(dict(frame=int(frame),q=a,track=track,
                    proposed=bool(visited[a]) if visited is not None else False,
                    fresh=(a,track) not in self.parents.checked,
                    parent_mean=float(self.parents.num[a]/self.parents.den[a])))
            return tuple(np.asarray([x[i] for x in must],int) for i in range(2))

    root = OUT/'native'/d/v
    root.mkdir(parents=True,exist_ok=True)
    case = PRIMARY.case_table()[d,v]
    u = dict(case=case)
    with patch.object(PRIMARY,'BudgetGaze',FixedClock):
        base,_,xs,_ = PRIMARY.replay_case(u,'F25',root,journal=book)
        assert xs['actual_calls']==len(book)
        np.testing.assert_array_equal(base,independent_mask,err_msg=f'Original replay {d}/{v}')
        local,_,ls,_ = PRIMARY.replay_case(u,'F25',root,journal=replacement)
        early,_,_,_ = PRIMARY.replay_case(u,'F25',root,journal=replacement,cutoff=plan['prefix'])
    assert ls['actual_calls']==len(book)
    keep = obs[:,0]<=plan['prefix']
    np.testing.assert_array_equal(local[:,keep],early)
    output,audit = certificate(obs,kinds,sides,raw,local,scopes,tape,facts)
    prefix = certificate(obs[keep],kinds[keep],sides[keep],raw[:,keep],early,scopes,
                         [r for r in tape if r[0]<=plan['prefix']],{j:a for j,a in facts.items() if tape[j][0]<=plan['prefix']})[0]
    work = {'BASE':standard,'FORMAL':formal}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=sha(Path(standard['folder'])/'predictions_seal.json'))
    for label,m in output.items():
        np.testing.assert_array_equal(m[:,keep],prefix[label])
        work[label] = official.compact.save_mask(root/label,meta,m.ravel(),card,label,standard)
    assert not guard
    official.seal(root,dict(key=f'{d}/{v}',tasks=work,audit=dict(audit,measurement=measurement),
                   calls=len(book),replacement=len(facts),seconds=perf_counter()-clock))
    print('REPLAY SEALED',d,v,len(book),len(facts),flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_kitti_paraphrase_pool import equivalent_groups

    result = official.evaluate(OUT,methods=METHODS,expected_units=8)
    metrics = result['metrics']['native']
    summary = defaultdict(Counter)
    for key,value in result['audits'].items():
        d = key.split('/')[1]
        for name,row in value.items():
            if name!='measurement':
                summary[d].update({f'{name}/{a}':b for a,b in row.items() if a!='weight'})
    gates = {m:{d:rows[m]['HOTA']>rows['FORMAL']['HOTA'] and rows[m]['HOTA']-rows['BASE']['HOTA']>=.25
                      and rows['FIXED_AT_LOCAL']['HOTA']>rows['LOCAL']['HOTA'] for d,rows in metrics.items()}
             for m in ('FIXED','RECURSIVE')}
    n = sum(x['measurement']['new_calls'] for x in result['audits'].values())
    status = any(all(row.values()) for row in gates.values())
    teacher = read(OUT/'observations.json')
    pairing = defaultdict(Counter)
    previous_direct = defaultdict(Counter)
    for ref,digest in read(OUT/'before_GT.json')['units'].items():
        path = Path(ref)
        u = read(path)
        assert sha(path)==digest and not u['GT_open_attempts']
        d,v = u['key'].split('/')
        plan,book,attributes,_ = ledger(d,v)
        source,digest = plan['statement']
        assert sha(Path(source))==digest
        _,_,_,_,meta,observations,_,raw = archive.bank(read(Path(source))['unit'])
        masks = {a:official.fair.source_mask(u['tasks'][a],u['pins'][a],meta)
                 for a in ('LOCAL','FIXED','FIXED_AT_LOCAL','LOCAL_AT_FIXED')}
        for rows in gaze.by_frame(observations).values():
            for a,b in (('FIXED_AT_LOCAL','LOCAL'),('LOCAL_AT_FIXED','FIXED')):
                np.testing.assert_array_equal(masks[a][:,rows].sum(1),masks[b][:,rows].sum(1))
        y = truth(meta,TARGET,v)
        q = {a['expression_id']:i for i,a in enumerate(meta['episodes'])}
        obs = {tuple(x):i for i,x in enumerate(meta['videos'][v]['observations'])}
        projections,_,_,_ = project_slots(meta,observations,raw,book,attributes,v)
        measured = {(r['frame_id'],r['query_id'],r['track_id']):r['arms']['ORIGINAL']['prob']
                    for r in read(OUT/d/v/'scores.json')}
        families = {meta['episodes'][i]['expression_id']:int(group[0])
                    for group,_ in equivalent_groups([e['query_text'] for e in meta['episodes']]) for i in group}
        asked,group_asked = {},{}
        for j,r in enumerate(book):
            f,k,query = r['frame_id'],r['track_id'],r['query_id']
            group = families.get(query,query)
            if j in attributes:
                previous_direct[d].update(addresses=1,exact=int(f-asked.get((query,k),-100)<=10),
                                          paraphrase=int(f-group_asked.get((group,k),-100)<=10))
            else:
                asked[query,k] = f
                group_asked[group,k] = f
        for j,prob in projections.items():
            r = book[j]
            f,k,query = r['frame_id'],r['track_id'],r['query_id']
            target = bool(y[q[query],obs[f,k]])
            controls = measured[f,query,k]
            a = pairing[d,attributes[j][0]]
            a.update(n=1,positive=int(target),direct_sq=(controls-target)**2,projected_sq=(prob-target)**2,
                     correct_direct=int((controls>.5)==target),correct_projected=int((prob>.5)==target))
    assert sum(x['n'] for x in pairing.values())*2==n
    result.update(teacher_new_calls=n,eligible=status,checks=gates,summary=summary,teacher=teacher,root=str(OUT),
                  matched_slot_diagnostic={f'{d}/{a}':dict(row) for (d,a),row in pairing.items()},
                  max_redundant_direct_slots=previous_direct,matched_count_verified=8)
    write(PUBLIC/(NAME+'.json'),result)
    rows = [[d,m,x['HOTA'],x['HOTA']-g['BASE']['HOTA'],x['HOTA']-g['FORMAL']['HOTA'],x['DetA'],x['AssA'],x['IDF1'],x['rows']]
            for d,g in metrics.items() for m,x in g.items()]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# KITTI 原预算的物体属性账本',
        f'在原 F25 时钟覆盖完整四视频与两向 1,724 条表达。两向原部署账本共 10,456 个地址，实际配对复问 {n} 次。晋级结果为 {status}。',
        table(['方向','方案','HOTA','减独立 F25','减正式 F25','DetA','AssA','IDF1','行数'],rows),
        table(['单元','替换位','同像素视觉 token 每臂','原问题前向秒','属性前向秒'],[
             [k,z['measurement']['new_calls']//2,z['measurement']['controls']['ORIGINAL']['tokens'],
              z['measurement']['controls']['ORIGINAL']['forward'],z['measurement']['controls']['ATTRIBUTE']['forward']]
             for k,z in result['audits'].items()]),
        table(['方向／属性','配对地址','真候选','原问 Brier','属性投影 Brier','原问答对','投影答对'],[
            [f'{d}/{a}',r['n'],r['positive'],r['direct_sq']/r['n'],r['projected_sq']/r['n'],
             r['correct_direct'],r['correct_projected']] for (d,a),r in sorted(pairing.items())]),
        table(['方向','替换位','前十帧同轨同句已直接问','前十帧同轨严格同义句已直接问'],[
            [d,z['addresses'],z['exact'],z['paraphrase']] for d,z in sorted(previous_direct.items())]),
        '以上历史冗余只按地址和严格同义判断，尚未限制轨迹连续性，是本次候选槽可复用的乐观计数。',
        f'生成 GT 打开 0，严格因果前缀逐行一致，官方复算误差 0.0。真实问答采集墙钟 {teacher["seconds"]:.3f} 秒，回放墙钟 {result["generated_seconds"]:.3f} 秒。四个 KITTI DEV 视频只报点估计。',
        f'[预登记]({PROTOCOL.name}) · [逐属性、全量指标及封存]({NAME}.json)',
    ])+'\n',encoding='utf-8')
    print('HOTA',{d:{m:round(x['HOTA'],6) for m,x in r.items()} for d,r in metrics.items()},gates,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('contract','plan','launch','launch_replay','worker','replay_worker','evaluate'))
    parser.add_argument('direction',nargs='?')
    parser.add_argument('video',nargs='?')
    args=parser.parse_args()
    if args.stage=='worker':
        probe.worker(args.video,output=OUT/args.direction,arms=ASK,render=render,observe=capture,native_routes=True)
    elif args.stage=='replay_worker':
        replay_worker(args.direction,args.video)
    elif args.stage in ('launch','launch_replay'):
        launch('worker' if args.stage=='launch' else 'replay_worker')
    else:
        globals()[args.stage]()
