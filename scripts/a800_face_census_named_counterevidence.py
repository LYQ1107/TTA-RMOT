"""Test named contradictions with physical corroboration on sealed follow-up addresses."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import re

import cv2
import numpy as np
import torch
from scipy.special import softmax

from scripts import a800_face_object_census as census
from scripts import a800_face_kitti_foreground_flow as flow
from scripts import a800_face_chroma_necessity as chroma
from scripts import a800_face_road_motion as road
from scripts.a800_face_spatial_factor import parse

NAME = 'face_census_named_counterevidence_20261204'
MODULE = 'scripts.a800_face_census_named_counterevidence'
OUT = Path('/dev/shm') / NAME
PUBLIC = census.live.PUBLIC
PROTOCOL = PUBLIC / (NAME + '_PROTOCOL.md')
clock,gaze = census.clock,census.gaze
read,write,sha,pin,verified = census.read,census.write,census.sha,census.pin,census.verified
MODES = ('REPEAT','GENERIC','NAMED')
DECISIONS = (*MODES,'VERIFIED','PHYSICAL')
LETTERS = 'ABCDEF'
AMBIGUOUS = re.compile(r'\b(?:not|except|without|or|than|neither)\b',re.I)
STATES = dict(match='All requirements are clearly met.',
              unknown='There is not enough visual evidence to decide.',
              other='A visible detail contradicts the description.')


def required(text):
    if AMBIGUOUS.search(text):
        return {}
    named = {}
    x = parse(text)
    if x and x[1] == 'location':
        named['side'] = x[0]
    motion,_ = road.query_group(text)
    if motion in ('moving','still'):
        named['motion'] = motion
    color = chroma.color_scope(text)
    if color:
        named['colour'] = list(color)
    return named


def followup(verification,roots):
    qkeys = {(t,q,k):(view,prob) for t,q,k,view,prob in roots}
    rows = []
    for origin,t,q,k,old,follow in verification:
        view,p = qkeys[t,q,k]
        assert origin < t and follow == p and (old >= .9 or old <= .1)
        rows.append([origin,t,q,k,old,follow,view])
    return rows


def plan():
    guard = gaze.generation_guard()
    contract()
    p = census.OUT/'feedback_addresses_seal.json'
    frozen = read(p)
    assert not frozen['GT_open_attempts']
    verified(frozen['source'])
    f = flow.OUT/'before_GT.json'
    pixels = read(f)
    assert not pixels['GT_open_attempts']
    master = read(census.OUT/'plan.json')
    units,totals = {},Counter()
    for key,pair in sorted(frozen['units'].items()):
        d,v = key.split('/')
        if d not in census.KITTI:
            continue
        verify = verified(pair)
        assert not verify['GT_open_attempts']
        source = census.OUT/'plans'/d/(v+'.json')
        prior = verified((source,master['units'][str(source)]))
        paid = verified(prior['src'])['paid']
        rows = followup(verify['rows'],paid)
        mid = prior['mid']
        assert followup([x for x in verify['rows'] if x[1] <= mid],[x for x in paid if x[0] <= mid]) == [
            x for x in rows if x[1] <= mid]
        assert len({tuple(x[1:4]) for x in rows}) == len(rows)
        measure = flow.FIRST_ATTEMPT/'measurements'/v/'seal.json'
        pin_sensor = [str(measure),pixels['sensors'][str(measure)]]
        assert not verified(pin_sensor)['GT_open_attempts']
        out = OUT/'plans'/d/(v+'.json')
        write(out,dict(key=key,source=pin(source),feedback=pair,optics=pin_sensor,rows=rows,
                       calls=len(rows),GT_open_attempts=0))
        units[str(out)] = sha(out)
        totals.update(calls=len(rows),tokens=prior['tokens'],old_yes=sum(x[4] >= .9 for x in rows))
    assert len(units) == 8 and totals['calls'] == 550 and totals['old_yes'] == 184 and not guard
    write(OUT/'plan.json',dict(units=units,protocol=sha(PROTOCOL),feedback=pin(p),
                              optics=pin(f),totals=totals,GT_open_attempts=0))
    print('COUNTEREVIDENCE ADDRESSES SEALED',dict(totals),flush=True)


def prompt(text,cues,seed,named,n_images):
    choices = dict(STATES)
    if named and 'side' in cues:
        opposite = 'right' if cues['side'] == 'left' else 'left'
        choices['side'] = f'The marked object is visibly on the {opposite} side of the current image.'
    if named and 'motion' in cues:
        opposite = 'stationary' if cues['motion'] == 'moving' else 'moving'
        choices['motion'] = f'The marked object is visibly {opposite} relative to the ground.'
    if named and 'colour' in cues:
        colour,section = cues['colour']
        subject = {'body':'body','upper':'upper garment','lower':'lower garment'}[section]
        choices['colour'] = f'The visible {subject} contradicts the required colour ({colour}).'
    order = sorted(choices,key=lambda label:sha256(f'{seed}/{label}'.encode()).digest())
    enumeration = ' '.join(f'{code}. {choices[state]}' for code,state in zip(LETTERS,order,strict=False))
    target = ('the person or object in the crop' if n_images == 1
              else 'the boxed person or object in the current scene, enlarged in the close-up')
    return (f'Assess only {target}. Description: "{text}" '
            'Select a concrete visible contradiction if you can identify one. '
            f'{enumeration} Answer with one letter only.',order)


def choice_scores(backend,images,prose,order):
    tokenizer = backend.processor.tokenizer
    ids = [tokenizer.encode(c,add_special_tokens=False) for c in LETTERS[:len(order)]]
    assert all(len(t) == 1 for t in ids)
    logits = []
    def hook(_,args,kwargs,result):
        logits.append(result.logits[0,-1,[a[0] for a in ids]].detach().float().cpu().numpy())
    listener = backend.model.register_forward_hook(hook,with_kwargs=True)
    try:
        row, = backend.forward([images],[prose])
    finally:
        listener.remove()
    raw, = logits
    row['choice_probabilities'] = dict(zip(order,softmax(raw.astype(float)).tolist(),strict=True))
    row['choice_logits'] = dict(zip(order,raw.tolist(),strict=True))
    return row


def geometry(cues,col,x,measured,counts):
    result = {}
    if 'side' in cues:
        sign = x > .58 if cues['side'] == 'left' else x < .42
        result['side'] = bool(sign)
    if 'motion' in cues and np.all(counts[:,col] >= 5) and np.isfinite(measured[:,:,col]).all():
        foot,body,noise = measured[:,:,col].T
        result['motion'] = bool(np.all(body-noise >= .035) if cues['motion'] == 'still'
                                else np.all(np.maximum(foot,body)+noise < .015))
    return result


def chromatic(teacher,key,t,k,scope,known,boxes):
    frames = range(t-4,t+1)
    if any((f,k) not in known for f in frames):
        return None,None
    color,part = scope
    hue = chroma.COLORS.index(color)
    readings = []
    interface = teacher.backend.upstream
    for f in frames[::2]:
        image = teacher.views.frame(key,f)[0]
        x,y,w,h = boxes[known[f,k]]
        limits = interface['xywh_to_xyxy_with_margin']((x,y,w,h),image.size,.2,None,8)
        patch = interface['crop_with_margin'](image,(x,y,w,h),.2,None,8).resize((320,320))
        pos = chroma.region((limits,(x,y,x+w,y+h)),patch.size,part)
        hsv = cv2.cvtColor(np.asarray(patch),cv2.COLOR_RGB2HSV)
        if not pos.any():
            return None,None
        sat = hsv[:,:,1] >= 51
        color_id = np.digitize(hsv[:,:,0],chroma.CUTS)%len(chroma.COLORS)
        denom = int(pos.sum())
        readings.append([f,float((pos & sat).sum()/denom),float((pos & sat & (color_id==hue)).sum()/denom)])
    return all(s >= .2 and c < .02 for _,s,c in readings),readings


def decisions(repeat,generic,named,physical):
    veto = {c:p for c,p in named.items() if c not in ('match','unknown')}
    return dict(REPEAT=repeat < .5,GENERIC=generic['other'] >= .8,
                NAMED=sum(veto.values()) >= .8,VERIFIED=sum(p for c,p in veto.items() if physical.get(c,False)) >= .8,
                PHYSICAL=any(physical.values()))


def contract():
    prompt_text,order = prompt('moving red cars on the left',dict(side='left',motion='moving',colour=['red','body']),
                               'seed/scene',True,2)
    assert all(x in order for x in ('match','unknown','other','side','motion','colour'))
    assert 'right side of the current image' in prompt_text and 'stationary' in prompt_text
    assert not required('cars moving faster than our car')
    readings = np.array([[[.1],[.09],[.028]],[[.08],[.078],[.015]]])
    got = geometry(dict(side='left',motion='still'),0,.8,readings,np.array([[6],[5]]))
    assert got == dict(side=True,motion=True)
    assert geometry(dict(motion='still'),0,.8,readings,np.array([[6],[4]])) == {}
    got = decisions(.99,dict(other=.85),dict(match=.01,unknown=.05,other=.9,side=.04),dict(side=True))
    assert got == dict(REPEAT=False,GENERIC=True,NAMED=True,VERIFIED=False,PHYSICAL=True)
    print('PASS explicit interpretations, independent support, UNKNOWN and threshold gates',flush=True)


def acquire(file,digest,teacher,guard):
    t0 = perf_counter()
    job = verified((file,digest))
    d,v = job['key'].split('/')
    root = OUT/'evidence'/d/v
    marker,output = root/'sealed.json',root/'scores.json'
    if marker.exists():
        z = read(marker)
        assert z['plan'] == digest and z['scores'] == sha(output) and not z['GT_open_attempts']
        return
    source = verified(job['source'])
    reference = verified(source['book'])
    input_rows = verified(source['src'])['paid']
    slot = {(t,q,k):i for i,(t,q,k,_,_) in enumerate(input_rows)}
    target = 'KITTI-V2'
    md = gaze.subset_metadata(target,v)
    video = md['videos'][v]
    obs = np.asarray(video['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in video['lines']],float)
    known = {tuple(x):i for i,x in enumerate(obs)}
    proof = verified(job['optics'])
    payload = Path(job['optics'][0]).with_name('flows.npz')
    assert sha(payload) == proof['file'] and not proof['GT_open_attempts']
    with np.load(payload) as sensor:
        np.testing.assert_array_equal(obs,sensor['obs'])
        measured = sensor['per_lag']
        counts = sensor['counts']
    history,record,err = [],[],[]
    cost = Counter()
    fields = defaultdict(Counter)
    spec = dict(target=target,video_id=v,image_root=video['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    old = 0
    for i,(earlier,t,q,k,old_ans,next_ans,view) in enumerate(job['rows']):
        latest = np.searchsorted(obs[:,0],t,side='right')
        if old != latest:
            history.extend(dict(frame_id=int(f),track_id=int(k0),bbox_xywh=b.tolist())
                           for (f,k0),b in zip(obs[old:latest],boxes[old:latest],strict=True))
            teacher.set_videos([spec])
            old = latest
        key,images,original,info = clock.prepare_for(teacher,md,v,target,t,k,view,q)
        before = reference[slot[t,q,k]]
        frames = info['clip']['causal_frames']
        assert key == before['key'] and frames == before['causal_frames'] and max(frames) <= t
        query = md['episodes'][q]['query_text']
        cues = required(query)
        te = teacher.backend
        center = (boxes[known[t,k],0]+.5*boxes[known[t,k],2])/teacher.views.frame((target,v),t)[0].width
        physical = geometry(cues,known[t,k],center,measured,counts)
        colour_readings = None
        if 'colour' in cues:
            signal,colour_readings = chromatic(teacher,(target,v),t,k,cues['colour'],known,boxes)
            if signal is not None:
                physical['colour'] = signal
        values = {}
        order = MODES[i%3:] + MODES[:i%3]
        for arm in order:
            begin = perf_counter()
            if arm == 'REPEAT':
                result, = te.forward([images],[original])
            else:
                prose,states = prompt(query,cues,key,arm == 'NAMED',len(images))
                result = choice_scores(te,images,prose,states)
            fields[arm].update(seconds=perf_counter()-begin,tokens=result['visual_tokens'],
                               language_tokens=result['language_tokens'],calls=1)
            values[arm] = result
        vis = {r['visual_tokens'] for r in values.values()}
        assert len(vis) == 1
        cost.update(calls=1,tokens=vis.pop())
        err.append(abs(values['REPEAT']['yes_probability']-next_ans))
        record.append(dict(origin=earlier,frame=t,query=q,track=k,visual_sha=info['input']['visual'],
                           causal_frames=frames,key=key,source_positive=old_ans >= .9,source_repeat=next_ans,
                           request=cues,physical=physical,colour=colour_readings,results=values,
                           decision=decisions(values['REPEAT']['yes_probability'], values['GENERIC']['choice_probabilities'],
                                              values['NAMED']['choice_probabilities'],physical)))
    assert not guard and len(record) == job['calls']
    teacher.backend.check_versions()
    write(output,record)
    write(marker,dict(key=job['key'],plan=digest,scores=sha(output),errors=err,cost=cost,arms=fields,
                      wall=perf_counter()-t0,peak_bytes=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    print('COUNTEREVIDENCE ANSWERS SEALED',job['key'],len(record),flush=True)


def offline_unit(item):
    from scripts.a800_face_proxy_risk import truth

    seal = verified(item)
    folder = Path(item[0]).parent
    answers = verified((folder/'scores.json',seal['scores']))
    assert not seal['GT_open_attempts']
    d,v = seal['key'].split('/')
    md = gaze.subset_metadata('KITTI-V2',v)
    labels = truth(md,'KITTI-V2',v)
    columns = {tuple(x):i for i,x in enumerate(md['videos'][v]['observations'])}
    counts,causes,arm_scores = defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    for row in answers:
        i = columns[row['frame'],row['track']]
        q = row['query']
        label = bool(labels[q,i])
        old = bool(labels[q,columns[row['origin'],row['track']]])
        pre = row['source_positive']
        root_yes = row['source_repeat'] >= .5
        for arm in MODES:
            ans = row['results'][arm]
            m = ans['yes_probability'] if arm == 'REPEAT' else (
                ans['choice_probabilities']['match'] + .5*ans['choice_probabilities']['unknown'])
            arm_scores[arm].update(n=1,brier=(m-label)**2,prediction_correct=(m>=.5)==label)
        if not pre:
            continue
        counts['OLD'].update(n=1,true=label,false=not label,double_yes_bad=root_yes and not label,
                              gt_state_shift=old!=label)
        for arm,vote in row['decision'].items():
            counts[arm].update(reject=int(vote),correct_reject=vote and not label,harm=vote and label,
                               rescued_repeat_error=vote and root_yes and not label)
        for cause in row['request']:
            measured = row['physical'].get(cause)
            prob = row['results']['NAMED']['choice_probabilities'][cause]
            causes[cause].update(scope=1,physical_observed=measured is not None,
                                 physical_reject=bool(measured),physical_wrong=bool(measured) and label,
                                 high=prob >= .8,high_wrong=prob >= .8 and label)
    return d,v,counts,causes,arm_scores


def evaluate():
    p = OUT/'evidence_seal.json'
    e = read(p)
    assert e['passed'] and not e['GT_open_attempts'] and len(e['units']) == 8
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(offline_unit,e['units'].items()))
    counts = {k:defaultdict(lambda:defaultdict(Counter)) for k in ('choices','causes','scores')}
    for d,v,*r in rows:
        for k,block in zip(counts,r,strict=True):
            for kind,a in block.items():
                counts[k][d][kind].update(a)
    choices = counts['choices']
    assert sum(c['OLD']['double_yes_bad'] for c in choices.values()) == 53
    admit = all(a['VERIFIED']['rescued_repeat_error'] >= 6 and a['VERIFIED']['harm'] <= 3 for a in choices.values())
    write(OUT/'result.json',dict(seal=pin(p),by_direction=counts,
                                 cases={f'{d}/{v}':x for d,v,*x in rows},admit=admit,evidence=e))
    print('COUNTEREVIDENCE OFFLINE',dict(choices),admit,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('gpu',nargs='?')
    args = parser.parse_args()
    clock.NAME,clock.OUT,clock.PROTOCOL,clock.MODULE = NAME,OUT,PROTOCOL,MODULE
    clock.acquire = acquire
    if args.step == 'launch':
        clock.launch(expected_units=8,exact_budget=False)
    elif args.step == 'worker':
        clock.worker(args.gpu)
    else:
        globals()[args.step]()
