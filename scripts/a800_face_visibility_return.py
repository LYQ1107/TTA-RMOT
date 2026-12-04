"""Leave-one-track-out visibility return checks on a frozen candidate bank."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import re

import numpy as np
from PIL import Image
from scipy.special import expit

from scripts import a800_face_formal_reader_crossed as formal
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_same_object_conflict import root_lock
from scripts.a800_face_wide_shared_tape_controls import project

NAME = 'face_visibility_return_20261204'
OUT = Path('/dev/shm') / NAME
PUBLIC,run = formal.run.PUBLIC,formal.run
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
read,write,sha,pinned,verified = formal.read,formal.write,formal.sha,formal.pinned,formal.verified
ARMS = ('SMOOTH','VISIBLE','ADAPT','SHAM')
METHODS = (*ARMS,'ADAPT_AT_ACTIVE','ACTIVE_AT_ADAPT')
APPEARANCE = re.compile(r'\b(?:white|black|blue|red|orange|yellow|green|brown|grey|gray|pink|'
                        r'purple|silver|dark|light|shirts?|t-shirts?|jeans|shorts|pants|skirts?|'
                        r'dresses?|jackets?|coats?|hoodies?|shoes|vests?|jerseys?|clothes|clothing|'
                        r'upper|lower|tops?|striped|sleeves?|blond|blonde|bald)\b',re.I)
DYNAMIC = re.compile(r'\b(?:mov(?:e\w*|ing)|motion|stand\w*|static|stationary|still|park\w*|'
                     r'walk\w*|run\w*|driv\w*|drove|danc(?:ing|es?|ed)|play(?:s|ing|ed)|kick\w*|jump\w*|'
                     r'throw\w*|swing\w*|catch\w*|carry\w*|refere\w*|behind|ahead|'
                     r'direction|near\w*|far\w*|oncoming|approach\w*|turn\w*|before|after|'
                     r'first|last|left\w*|right\w*|front|back|side|middle)\b|'
                     r'\b(?:top|bottom) of\b',re.I)


def stable(text):
    return bool(APPEARANCE.search(text) and not DYNAMIC.search(text))


def quality_group(box, kinds, canvas):
    width,height = canvas
    lo = box[:,:2]
    hi = lo+box[:,2:]
    clipped_lo = np.maximum(lo,0.)
    clipped_hi = np.minimum(hi,[width,height])
    area = np.maximum(clipped_hi-clipped_lo,0.).prod(1)
    intersect = np.maximum(np.minimum(clipped_hi[:,None],clipped_hi[None,:]) -
                           np.maximum(clipped_lo[:,None],clipped_lo[None,:]),0.).prod(2)
    front = (hi[:,None,1] < hi[None,:,1]) & (kinds[:,None] == kinds[None,:])
    obscured = np.max(np.where(front,intersect,0.),axis=1)/np.maximum(1.,area)
    at_edge = ((lo <= 2) | (hi >= np.array([width,height])-2)).any(1)
    return (np.sqrt(area)/(.12*height)).clip(0.,1.) * (1.-obscured) * np.where(at_edge,.5,1.)


def visibility(obs,boxes,kinds,canvas):
    quality,sham = (np.empty(len(obs),dtype=np.float32) for _ in range(2))
    for cols in run.gaze.by_frame(obs).values():
        quality[cols] = quality_group(boxes[cols],kinds[cols],canvas)
        for kind in np.unique(kinds[cols]):
            group = cols[kinds[cols] == kind]
            group = group[np.argsort(obs[group,1],kind='stable')]
            sham[group] = np.roll(quality[group],1)
    return quality,sham


def weight(total,own,support):
    if support < 4:
        return .6
    n,d = total-own
    return float(np.clip((.5+n)/(1.+d),0.,1.))


def replay(obs,raw,base,qs,lock,quality,fps,arms):
    preds = {a:base.copy() for a in arms}
    trace = []
    if not len(qs):
        return preds,dict()
    p = expit(raw[qs,:])
    memories = {}
    tracks = defaultdict(lambda:np.zeros(2))
    total = np.zeros(2)
    count = Counter()
    for t,cols in run.gaze.by_frame(obs).items():
        feedback = []
        for j in cols:
            k = int(obs[j,1])
            old, clear, low, used = memories.get(k,(-1,-1,-1,.6))
            if old < 0 or obs[old,0] != t-1 or (clear >= 0 and t-obs[clear,0] >= fps):
                clear,low = -1,-1
            current = p[:,j]
            q = quality[j]
            loose = bool(clear >= 0 and q <= .5)
            if loose:
                count['stable_candidate_cells'] += len(qs)
                count['low_observations_with_history'] += 1
                low = int(j)
                used = weight(total,tracks.get(k,np.zeros(2)),len(tracks)-(k in tracks))
                count['low_with_other_track_fit'] += len(tracks)-(k in tracks) >= 4
                count['history_weight_sum'] += used
                candidates = (.75 >= current) & (current >= .25) & ~lock[qs,j]
                before = current >= .5
                for m in arms:
                    previous, amount = (p[:,old],.6) if m == 'SMOOTH' else (
                        p[:,clear],used if m == 'ADAPT' else .6)
                    blended = current+(previous-current)*amount >= .5
                    change = candidates & (blended != before)
                    preds[m][qs[change],j] = blended[change]
            if q >= .75:
                if low >= 0 and clear >= 0:
                    dx = p[:,clear]-p[:,low]
                    dy = current-p[:,low]
                    feedback.append((k,np.array([np.mean(dx*dy),np.mean(dx**2)])))
                    trace.append((int(clear),int(low),int(j),used))
                clear,low = int(j),-1
            memories[k] = int(j),clear,low,used
        for k,delta in feedback:
            tracks[k] += delta
            total += delta
    count.update(return_episodes=len(trace),feedback_tracks=len(tracks),
                 low=int((quality <= .5).sum()),clear=int((quality >= .75).sum()))
    return preds,dict(counters=dict(count),trace=trace)


def contract():
    box = np.array([[10,10,30,30],[15,25,30,30],[0,75,30,15]],float)
    q = quality_group(box,np.ones(3),(100,100))
    assert q[1] == 1. and q[0] < q[1] and q[2] == .5
    assert stable('people wearing green shirts') and not stable('moving red cars')
    assert stable('males with a green top') and not stable('green cars at the top of the image')
    assert weight(np.array([3.,3.]),np.zeros(2),3) == .6
    assert weight(np.array([4.,4.]),np.array([3.,3.]),4) == .75
    obs = np.array([[0,1],[1,1],[2,1],[4,1]])
    raw = np.asarray([[2.,-.2,2.,-.2]])
    qual = np.array([1.,0.,1.,0.])
    base = np.array([[False]*4])
    lock = np.zeros_like(base)
    use = np.arange(1)
    got,audit = replay(obs,raw,base,use,lock,qual,10,ARMS[:3])
    np.testing.assert_array_equal(got['VISIBLE'],[[False,True,False,False]])
    assert len(audit['trace']) == 1
    cut,_ = replay(obs[:2],raw[:,:2],base[:,:2],use,lock[:,:2],qual[:2],10,ARMS[:3])
    assert all(np.array_equal(a[:,:2],cut[k]) for k,a in got.items())
    print('PASS causal visibility, within-track expiry, cross-track exclusion and prefixes',flush=True)


def capture(item):
    k,entries = item
    target,video = k.split('/')
    guard = run.gaze.generation_guard()
    md = run.gaze.subset_metadata(target,video)['videos'][video]
    obs = np.asarray(md['observations'])
    boxes = np.array([r.split(',')[2:6] for r in md['lines']],float)
    ext = '.jpg' if target == 'SportsMOT' else '.png'
    image = Path(md['image_root'])/f'{int(obs[0,0]):06d}{ext}'
    with Image.open(image) as rgb:
        canvas = rgb.size
    kinds = typed_candidates(md)[0] if target == 'KITTI-V2' else np.ones(len(obs),int)
    quality,sham = visibility(obs,boxes,kinds,canvas)
    end = (obs[0,0]+obs[-1,0])//2
    prefix = obs[:,0] <= end
    q,s = visibility(obs[prefix],boxes[prefix],kinds[prefix],canvas)
    np.testing.assert_array_equal(quality[prefix],q)
    np.testing.assert_array_equal(sham[prefix],s)
    assert not guard
    f = OUT/'visual'/k/'samples.npz'
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,obs=obs,quality=quality,sham=sham,kinds=kinds)
    unit = f.with_name('sealed.json')
    write(unit,dict(key=k,inputs=entries,first_image=pinned(image),canvas=list(canvas),
                    matrix=pinned(f),observations=len(obs),GT_open_attempts=0))
    return k,pinned(unit)


def plan():
    guard = run.gaze.generation_guard()
    contract()
    start = perf_counter()
    config = formal.OUT/'plan.json'
    prev = verified(read(config)['previous_plan'])
    frozen = verified(prev['registration'])
    source = formal.OUT/'before_GT.json'
    candidates = read(source)
    assert len(frozen['units']) == len(candidates['units']) == 148 and not guard
    assert not candidates['GT_open_attempts'] and not frozen['GT_open_attempts']
    assert all(sha(Path(f)) == h for f,h in candidates['sources'].items())
    q = read(run.archive.OUT/'before_GT.json')
    assert not q['GT_open_attempts'] and all(sha(Path(f)) == h for f,h in q['margin_hashes'].items())
    by_video = defaultdict(list)
    for key,u in frozen['units'].items():
        d,v = key.split('/')
        target = run.gaze.PAIRS[d][1]
        by_video[f'{target}/{v}'].append(key)
    with ProcessPoolExecutor(12) as pool:
        pictures = dict(pool.map(capture,by_video.items()))
    assert len(pictures) == 74 and not guard
    write(OUT/'plan.json',dict(image_records=pictures,protocol=pinned(PROTOCOL),source=pinned(source),
                              slot_index=prev['registration'],geometry_seconds=perf_counter()-start,GT_open_attempts=0))
    print('VISIBILITY PLAN SEALED',len(pictures),flush=True)


def generate_unit(item):
    guard = run.gaze.generation_guard()
    start = perf_counter()
    desc,src,visual = item
    key,unit,plan,source,_,target,md,obs,_,raw,_ = formal.inputs(desc)
    d,v = key.split('/')
    parent = verified(src)
    assert parent['key'] == key and not parent['GT_open_attempts']
    base = run.official.fair.source_mask(parent['tasks']['ACTIVE_HOLD'],parent['pins']['ACTIVE_HOLD'],md)
    sight = verified(visual)
    assert not sight['GT_open_attempts']
    data = Path(sight['matrix'][0])
    assert sha(data) == sight['matrix'][1]
    with np.load(data) as f:
        np.testing.assert_array_equal(f['obs'],obs)
        quality,sham,kinds = (f[k] for k in ('quality','sham','kinds'))
    tapes = run.addresses(unit)[2]['ACTIVE']
    paid = [(t,j,k) for t,q,k,_,extra in tapes for j in (q,*extra)]
    fps = run.archive.FPS[target]
    lock = root_lock(obs,base.shape,paid,fps)
    qs = np.flatnonzero([stable(e['query_text']) for e in md['episodes']])
    outputs,stats = replay(obs,raw,base,qs,lock,quality,fps,ARMS[:3])
    wrong,sstat = replay(obs,raw,base,qs,lock,sham,fps,('SHAM',))
    outputs.update(wrong)
    keep = obs[:,0] <= plan['mid']
    for z,arms0 in ((quality,ARMS[:3]),(sham,('SHAM',))):
        prefix,st = replay(obs[keep],raw[:,keep],base[:,keep],qs,lock[:,keep],z[keep],fps,arms0)
        for a,short in prefix.items():
            np.testing.assert_array_equal(outputs[a][:,keep],short)
    pred = outputs['ADAPT']
    raw_donor = operational_order(raw,base,obs)
    adapt_donor = operational_order(raw,pred,obs)
    outputs['ADAPT_AT_ACTIVE'] = project(adapt_donor,base,lock,obs)
    outputs['ACTIVE_AT_ADAPT'] = project(raw_donor,pred,lock,obs)
    where = OUT/'outputs'/key
    tasks = dict(BASE=parent['tasks']['ACTIVE_HOLD'],FORMAL=parent['tasks']['BASE'])
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=parent['pins']['ACTIVE_HOLD'])
    other = {}
    for label,z in outputs.items():
        np.testing.assert_array_equal(z[lock],base[lock])
        same = next((k for k,a in other.items() if np.array_equal(a,z)),None)
        if np.array_equal(z,base):
            tasks[label] = tasks['BASE']
        elif same:
            tasks[label] = tasks[same]
        else:
            tasks[label] = run.official.compact.save_mask(where/label,md,z.ravel(),card,label,tasks['BASE'])
        other[label] = z
    assert not guard
    trace = where/'returns.json'
    write(trace,dict(key=key,queries=qs.tolist(),indices=stats.get('trace',[]),original_score=source['unit'],
                     GT_open_attempts=0))
    return run.official.seal(where,dict(key=key,tasks=tasks,parent=src,scope=pinned(trace),audit=dict(
        stats=stats.get('counters',{}),sham=sstat.get('counters',{}),eligible_queries=len(qs),queries=len(raw),
        calls=len(tapes),additional=sum(len(x[-1]) for x in tapes),tokens=plan['tokens'],
        changes={k:int((z!=base).sum()) for k,z in outputs.items()},seconds=perf_counter()-start,prefix=True)))


def generate():
    guard = run.gaze.generation_guard()
    start = perf_counter()
    p = OUT/'plan.json'
    r = read(p)
    assert not r['GT_open_attempts'] and tuple(r['protocol']) == pinned(PROTOCOL)
    source = verified(r['source'])
    index = verified(r['slot_index'])
    assert len(index['units']) == len(source['units']) == 148
    units = []
    for key,desc in index['units'].items():
        d,v = key.split('/')
        target = run.gaze.PAIRS[d][1]
        parent = str(formal.OUT/'predictions'/key/'sealed.json')
        units.append(((key,desc),(parent,source['units'][parent]),r['image_records'][f'{target}/{v}']))
    with ProcessPoolExecutor(14) as pool:
        pred = dict(pool.map(generate_unit,units))
    assert len(pred) == 148 and not guard
    totals = Counter()
    for path,h in pred.items():
        audit = verified((path,h))['audit']
        totals.update({k:audit[k] for k in ('queries','eligible_queries','calls','additional','tokens')})
    assert totals['queries'] == 3506 and totals['calls'] == 14038 and totals['tokens'] == 2422554
    write(OUT/'before_GT.json',dict(units=pred,totals=totals,sources=dict([pinned(p),pinned(PROTOCOL)]),
                                    seconds=perf_counter()-start,GT_open_attempts=0))
    print('VISIBILITY PREDICTIONS SEALED',dict(totals),flush=True)


def return_check(item):
    from scripts.a800_face_proxy_risk import truth

    u = verified(item)
    assert not u['GT_open_attempts']
    event = verified(u['scope'])
    d,v = event['key'].split('/')
    if not event['indices']:
        return d,{}
    _,_,_,target,md,obs,_,raw = run.archive.bank(event['original_score'])
    y = truth(md,target,v)
    clear,low,now,w = np.asarray(event['indices']).T
    clear,low,now = (a.astype(int) for a in (clear,low,now))
    assert (obs[clear,0] < obs[low,0]).all() and (obs[low,0] < obs[now,0]).all()
    q = event['queries']
    x = expit(raw[q][:,low])
    h = expit(raw[q][:,clear])
    actual = expit(raw[q][:,now])
    y0,y1 = y[q][:,low],y[q][:,now]
    return d,dict(labels=x.size,gt_changes=int((y0!=y1).sum()),
                  ordinary_GT=float(np.sum((x-y1)**2)),constant_GT=float(np.sum((.4*x+.6*h-y1)**2)),
                  adaptive_GT=float(np.sum((x+(h-x)*w-y1)**2)),
                  ordinary_source=float(np.sum((x-actual)**2)),constant_source=float(np.sum((.4*x+.6*h-actual)**2)),
                  adaptive_source=float(np.sum((x+(h-x)*w-actual)**2)))


def evaluate():
    pre = OUT/'before_GT.json'
    r = read(pre)
    assert not r['GT_open_attempts']
    prior = read(formal.previous.OUT/'before_GT.json')
    order = [verified(pin)['key'] for pin in prior['units'].items()]
    outcome = run.official.evaluate(OUT,methods=METHODS,expected_units=148,
                 comparisons=[(a,'BASE') for a in (*METHODS,'FORMAL')]+[('ADAPT','ACTIVE_AT_ADAPT')],
                 unit_order=order)
    native = outcome['metrics']['native']
    historical = read(PUBLIC/(formal.NAME+'.json'))['scores']['metrics']['native']
    for d in native:
        for a,reference in (('BASE','ACTIVE_HOLD'),('FORMAL','BASE')):
            assert native[d][a]['HOTA'] == historical[d][reference]['HOTA']
    macro = {a:mean(native[d][a]['HOTA'] for d in native) for a in next(iter(native.values()))}
    wins = sum(d['ADAPT']['HOTA'] > d['BASE']['HOTA'] for d in native.values())
    gate = (macro['ADAPT'] - macro['BASE'] >= .3 and wins >= 4 and macro['ADAPT_AT_ACTIVE'] > macro['BASE']
            and macro['ADAPT'] > macro['ACTIVE_AT_ADAPT'])
    with ProcessPoolExecutor(12) as pool:
        feedback = list(pool.map(return_check,r['units'].items()))
    by = defaultdict(Counter)
    for d,stats in feedback:
        by[d].update(stats)
    write(OUT/'result.json',dict(scores=outcome,validation=by,macro=macro,wins=wins,gate=gate,seal=pinned(pre)))
    print('VISIBILITY RESULTS',macro,'wins',wins,'admit',gate,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('step',choices=('contract','plan','generate','evaluate'))
    globals()[parser.parse_args().step]()
