"""Matched spend on a competitor's visual evidence or on both identities."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from scripts.a800_face_observable_clock import by_frame
from scripts.a800_face_parallel_ballot import measure_crop
from scripts.a800_face_shared_candidate_prefix import (
    EXPECTED_WEIGHT_SHA, FPS, REPO, PeripheralFovealTeacher, admit, atomic_json,
    configure_worker, digest, file_sha, generation_guard, inputs, read,
)
from scripts.a800_face_track_allocation import OUT as PRIOR, PAIRS, subset_metadata, seal_mask
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_identity_edge_full import official_part

OUT = PRIOR.parent / 'face_local_evidence_20261201'
ARMS = ('A', 'B', 'CENTER', 'CORNERS')
METHODS = ('PARENT', 'DIRECT', 'FOCUS', 'RIM', 'RECURSIVE', 'B_ONLY')
WINDOWS = ('NOW', 'HOLD')


@lru_cache(maxsize=2)
def roster(d, video):
    model, target = PAIRS[d]
    md = subset_metadata(target, video)
    parent_path = PRIOR / 'live' / d / video / 'LAST'
    mask = mask_from_seal(parent_path, md)
    md_rows = md['videos'][video]
    obs = np.asarray(md_rows['observations'])
    eps = {e['expression_id']: i for i, e in enumerate(md['episodes'])}
    return md, parent_path, mask, obs, by_frame(obs), eps


def candidates():
    guard = generation_guard()
    OUT.mkdir(parents=True, exist_ok=True)
    prior = PRIOR / 'before_GT.json'
    master = read(prior)
    source = {(t['pair'], t['video']): t['folder']
              for t in master['tasks'] if t['method'] == 'LAST'}
    frames, bank = inputs()
    events = defaultdict(list)
    operations = {}
    parents = {}
    for (target, video), frame_group in grouped_frames(frames).items():
        pairs = [d for d, (_, t) in PAIRS.items() if t == target]
        for direction in pairs:
            model, _ = PAIRS[direction]
            md, parent_path, mask, obs, frames_to_indices, episodes = roster(direction, video)
            assert source[direction, video] == str(parent_path)
            root = parent_path.parent
            assert master['units'][str(root)] == file_sha(root/'sealed.json')
            assert read(root/'sealed.json')['gt'] == 0
            ln = parent_path / 'predictions_seal.json'
            parents[str(ln)] = file_sha(ln)
            starts = [e['start'] for e in metadata(target)['episodes'] if e['video_id'] == video]
            assert len(starts) == len(episodes)
            scores = margin_bank(target, model)
            for frame in frame_group:
                now = frame['t']
                ix = frames_to_indices[now]
                rows = []
                for query in frame['queries']:
                    entry = bank[query['id']]
                    q = query['query']
                    assert frame['track_ids'] == entry['track_ids']
                    assert set(obs[ix, 1]) == set(entry['track_ids'])
                    row = episodes[q]
                    tabs = mask[row, ix]
                    inside, outside = ix[tabs], ix[~tabs]
                    if not len(inside) or not len(outside):
                        continue
                    a = int(obs[min(inside, key=lambda i: (scores[starts[row]+i], obs[i,1])),1])
                    b = int(obs[min(outside, key=lambda i: (-scores[starts[row]+i], obs[i,1])),1])
                    boxes = dict(zip(entry['track_ids'], entry['boxes'], strict=True))
                    key = digest(f'0/{target}/{video}/{now}/{q}/{a}/{b}')
                    item = dict(target=target, video=video, t=now, frame=frame['frame'],
                                q=q, text=query['text'], tracks=[a,b], boxes=[boxes[a],boxes[b]],
                                image=frame['image'], image_sha=frame['image_sha'])
                    rows.append((digest(f'0/{target}/{video}/{now}/{q}'), key, item))
                for _, key, item in sorted(rows)[:3]:
                    assert operations.setdefault(key, item) == item
                    events[direction+'/'+video].append(dict(key=key,t=now,q=item['q']))
    for seq in events.values():
        seq.sort(key=lambda x: (x['t'],x['q']))
        for index, r in enumerate(seq):
            r['audit'] = index % 4 == 0
    assert not guard and len(operations) and set(s.split('/')[0] for s in events) == set(PAIRS)
    plan = dict(operations=operations, events=events, parents=parents,
                donor=file_sha(prior), gt=0)
    atomic_json(OUT/'plan.json', plan)
    print(f'{len(operations)} physical events across {len(events)} direction–video streams', flush=True)


def grouped_frames(frames):
    collected = defaultdict(list)
    for r in sorted(frames, key=lambda x: (x['target'],x['video'],x['t'])):
        key = r['target'],r['video']
        if len(r['track_ids']) >= 3 and len(collected[key]) < 4:
            collected[key].append(r)
    assert sum(map(len,collected.values())) == 96
    return collected


def rectangles(bounds):
    """Four equal middle tiles and their four equal corner tiles."""
    left, top, right, bottom = bounds
    width, height = (right-left)//4, (bottom-top)//4
    assert width > 0 and height > 0
    left += ((right-left) - 4*width)//2
    top += ((bottom-top) - 4*height)//2
    def rect(col, row):
        x, y = left + col*width, top + row*height
        return x,y,x+width,y+height
    return ([rect(x,y) for x,y in ((1,1),(1,2),(2,1),(2,2))],
            [rect(x,y) for x,y in ((0,0),(0,3),(3,0),(3,3))])


def cut_views(image, box, upstream):
    # Keep the factual path byte-identical to the normal 320-square view.
    crop = upstream['crop_with_margin'](image, box, .2, None, 8)
    full = crop.resize((320,320))
    x,y,w,h = box
    left,top,right,bottom = upstream['xywh_to_xyxy_with_margin'](box,image.size,.2,None,8)
    assert (right-left,bottom-top) == crop.size
    bounds = (max(0,round(320*(x-left)/crop.width)),
              max(0,round(320*(y-top)/crop.height)),
              min(320,round(320*(x+w-left)/crop.width)),
              min(320,round(320*(y+h-top)/crop.height)))
    middle, rim = rectangles(bounds)
    masked = []
    for tiles in (middle,rim):
        alternate = full.copy()
        for tile in tiles:
            alternate.paste((128,128,128), tile)
        masked.append(alternate)
    return (full,*masked), (middle,rim)


def assess(teacher, item, ordinal, time_matched=False):
    start = perf_counter()
    path = Path(item['image'])
    assert file_sha(path) == item['image_sha']
    with Image.open(path) as opened:
        image = opened.convert('RGB')
    b = teacher.backend
    a = b.upstream['crop_with_margin'](image,item['boxes'][0],.2,None,8).resize((320,320))
    views, region = cut_views(image, item['boxes'][1], b.upstream)
    images = (a,*views)
    a_prompt,b_prompt = [
        teacher.prompts['official_single'].format(
            coord=f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}',sentence=item['text'])
        for x,y,w,h in item['boxes']]
    prompts = (a_prompt,b_prompt,b_prompt,b_prompt)
    prep = perf_counter()-start
    torch.cuda.reset_peak_memory_stats()
    order = np.roll(np.arange(4), ordinal%4)
    rows,cost = measure_crop(b,[images[i] for i in order],[prompts[i] for i in order])
    restored = dict(zip((ARMS[i] for i in order),rows,strict=True))
    assert len({restored[name]['tokens_sha'] for name in ARMS[1:]}) == 1
    assert all(np.isfinite(r['yes']-r['no']) for r in rows)
    timings = {}
    jobs = (('DIRECT',(0,1)),('FOCUS',(1,2)),('RIM',(1,3)))
    if time_matched:
        for j in np.roll(np.arange(3),ordinal%3):
            name, indices = jobs[j]
            _, timing = measure_crop(b,[images[i] for i in indices],[prompts[i] for i in indices])
            timings[name] = dict(timing, end_to_end=prep+timing['wall'])
    b.check_versions()
    cost.update(decoding_and_crops=prep, peak=torch.cuda.max_memory_allocated())
    return dict(values=restored,cost=cost,timing=timings,region=region,
                pixels=[sha256(im.tobytes()).hexdigest() for im in images],
                prompt_sha=[digest(p) for p in prompts])


def worker(shard, phase):
    configure_worker()
    torch.cuda.set_per_process_memory_fraction(.16)
    guard = generation_guard()
    plan = read(OUT/'plan.json')
    assignment = read(OUT/'assignment.json')
    assert assignment['plan'] == file_sha(OUT/'plan.json') and plan['gt'] == 0
    keys = assignment['shards'][shard]
    selected = keys[:1] if phase == 'pilot' else keys[1:]
    teacher = PeripheralFovealTeacher(REPO,[],OUT/f'{phase}_{shard}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha == EXPECTED_WEIGHT_SHA
    files = {}
    for ordinal, key in enumerate(selected):
        item = plan['operations'][key]
        path = OUT/'observations'/item['target']/item['video']/(key+'.json')
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            result = read(path)
            assert result['plan'] == assignment['plan'] and result['key'] == key
        else:
            result = assess(teacher,item,ordinal,time_matched=phase=='pilot')
            atomic_json(path,dict(result,key=key,plan=assignment['plan']))
        files[str(path)] = file_sha(path)
    status = teacher.backend.seal_frozen()
    teacher.close()
    assert not guard and status['frozen_parameters_unchanged']
    atomic_json(OUT/f'{phase}_{shard}.json',dict(files=files,gt=len(guard),weights=status))


def observe():
    guard = generation_guard()
    plan = read(OUT/'plan.json')
    assert plan['gt'] == 0
    keys = sorted(plan['operations'])
    old = OUT/'assignment.json'
    if old.exists():
        assignment = read(old)
        assert assignment['plan'] == file_sha(OUT/'plan.json')
        cards = assignment['cards']
    else:
        cards,snapshot = admit()
        cards = cards[:6]
        assert cards
        assignment = dict(cards=cards, snapshot=snapshot,
                          shards={str(i):keys[i::len(cards)] for i in range(len(cards))},
                          plan=file_sha(OUT/'plan.json'))
        atomic_json(old, assignment)
    files = {}
    for phase in ('pilot','collect'):
        def job(slot):
            i,gpu = slot
            if (OUT/f'{phase}_{i}.json').exists():
                return
            with (OUT/f'{phase}_{i}.log').open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_local_evidence','worker',str(i),phase],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu), stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(job,enumerate(cards)))
        n = 0
        for i in range(len(cards)):
            x = read(OUT/f'{phase}_{i}.json')
            assert x['gt'] == 0 and x['weights']['frozen_parameters_unchanged']
            n += len(x['files'])
            files.update(x['files'])
        print(f'{phase} completed, {n} physical four-input interventions',flush=True)
    assert not guard and len(files) == len(keys)
    assert all(file_sha(Path(p)) == h for p,h in files.items())
    atomic_json(OUT/'observed.json',dict(files=files,gt=len(guard),plan=assignment['plan'],cache_hits=0,
                weight=EXPECTED_WEIGHT_SHA, physical_samples=len(keys)*4+len(cards)*6,
                physical_batches=len(keys)+len(cards)*3, timing_samples=len(cards)*6,
                assignment=file_sha(old)))


def decisions(margins, audit, brier):
    a,b,center,corners = margins
    direct = b > a
    focus = (b > 0) and (b > center)
    rim = (b > 0) and (b > corners)
    actions = dict(DIRECT=direct, FOCUS=direct if audit else focus, RIM=direct if audit else rim,
                   RECURSIVE=focus if brier<0 and not audit else direct, B_ONLY=b>0)
    update = 0.
    if audit:
        referee = .5 + .5*(expit(b)-expit(a))
        update = float((expit(b-.5*center)-referee)**2-(expit(b)-referee)**2)
    return actions, update


def replay(base, frames, obs, eps, events, measurements, ttl, cutoff=None):
    decisions_now = {m:base.copy() for m in METHODS[1:]}
    decisions_hold = {m:base.copy() for m in METHODS[1:]}
    picked = defaultdict(list)
    for row in events:
        picked[row['t']].append(row)
    brier = 0.
    counts = Counter()
    active = {m:{} for m in METHODS[1:]}
    trace = []
    for frame, ix in frames.items():
        if cutoff is not None and frame > cutoff:
            break
        lookup = dict(zip(obs[ix,1],ix,strict=True))
        next_loss = 0.
        for event in picked[frame]:
            r,item = measurements[event['key']]
            a,b = item['tracks']
            q = eps[event['q']]
            audit = event['audit']
            actions, delta = decisions(r, audit, brier)
            assert base[q,lookup[a]] and not base[q,lookup[b]]
            counts['audit'] += int(audit)
            counts['focus_selected'] += int(not audit and brier < 0)
            next_loss += delta
            trace.append(dict(event=dict(event), tracks=[a,b], decisions=actions, past_brier=brier, update=delta))
            for m, swap in actions.items():
                previous = active[m]
                if swap:
                    previous[q] = (a,b,frame+ttl,frame-1)
                    decisions_now[m][q,lookup[a]] = False
                    decisions_now[m][q,lookup[b]] = True
                else:
                    previous.pop(q,None)
        # Scores at an audit frame affect only the following frame.
        brier += next_loss
        for m, state in active.items():
            finished = []
            for q,(a,b,end,last) in state.items():
                ia,ib = lookup.get(a),lookup.get(b)
                if frame>end or frame!=last+1 or ia is None or ib is None or not base[q,ia] or base[q,ib]:
                    finished.append(q)
                else:
                    decisions_hold[m][q,ia] = False
                    decisions_hold[m][q,ib] = True
                    state[q] = (a,b,end,frame)
            for q in finished:
                del state[q]
    return decisions_now, decisions_hold, trace, counts


def load_measurements(plan, observed):
    found = {}
    for src, expected in observed['files'].items():
        path = Path(src)
        assert file_sha(path) == expected
        r = read(path)
        assert r['plan'] == observed['plan']
        margins = [r['values'][m]['yes']-r['values'][m]['no'] for m in ARMS]
        found[r['key']] = (margins,plan['operations'][r['key']])
    return found


def unit(x):
    guard = generation_guard()
    key,events = x
    direction,video = key.split('/')
    model,target = PAIRS[direction]
    plan_path = OUT/'plan.json'
    plan,observed = read(plan_path),read(OUT/'observed.json')
    assert plan['gt'] == observed['gt'] == 0
    assert observed['plan'] == file_sha(plan_path)
    relevant = {j['key'] for j in events}
    small = dict(observed, files={p:h for p,h in observed['files'].items() if Path(p).stem in relevant})
    measured = load_measurements(plan,small)
    assert set(measured)==relevant
    md,parent_path,mask,obs,frames,eps = roster(direction,video)
    pin = parent_path/'predictions_seal.json'
    assert plan['parents'][str(pin)] == file_sha(pin)
    ttl = int(.5*FPS[target])
    args = (mask,frames,obs,eps,events,measured,ttl)
    now,hold,trace,counts = replay(*args)
    cut = (min(frames)+max(frames))//2
    partial = replay(*args,cutoff=cut)
    assert partial[2]==[r for r in trace if r['event']['t']<=cut]
    live = obs[:,0] <= cut
    root = OUT/'outputs'/direction/video
    root.mkdir(parents=True,exist_ok=True)
    tasks = [dict(pair=direction,video=video,method='PARENT',folder=str(parent_path))]
    for w,out,prefix in zip(WINDOWS,(now,hold),partial[:2],strict=True):
        for name, p in out.items():
            np.testing.assert_array_equal(p[:,live],prefix[name][:,live])
            for ix in frames.values():
                np.testing.assert_array_equal(p[:,ix].sum(1),mask[:,ix].sum(1))
            path = root/(w+'_'+name)
            seal_mask(path,md,p.ravel(),target=target,model=model,method=w+'_'+name,GT_open_attempts=len(guard))
            tasks.append(dict(pair=direction,video=video,method=w+'_'+name,folder=str(path)))
    assert not guard
    atomic_json(root/'sealed.json',dict(trace=trace,counts=counts,gt=len(guard),ttl=ttl,cut=cut,tasks=tasks,
                observed= file_sha(OUT/'observed.json'),
                seals={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(root),file_sha(root/'sealed.json'),tasks


def generate():
    plan = read(OUT/'plan.json')
    with ProcessPoolExecutor(10) as pool:
        out = list(pool.map(unit,sorted(plan['events'].items())))
    atomic_json(OUT/'before_GT.json',dict(units={p:h for p,h,_ in out},
                tasks=[x for _,_,tasks in out for x in tasks],
                observed=file_sha(OUT/'observed.json'),gt=0))


def contract():
    reg = rectangles((5,7,305,213))
    areas = [{(x,y) for l,t,r,b in panel for x in range(l,r) for y in range(t,b)} for panel in reg]
    assert len(areas[0])==len(areas[1]) and not areas[0]&areas[1]
    score = [2.,1.,-2.,2.]
    original, change = decisions(score,False,0.)
    assert not original['DIRECT'] and original['FOCUS'] and not original['RIM'] and not change
    assert decisions(score,True,-1.)[0]['RECURSIVE'] is False
    assert decisions(score,False,-1.)[0]['RECURSIVE'] is True
    obs = np.array([(1,1),(1,2),(2,1),(2,2),(3,1),(4,1),(4,2),(5,1),(5,2)])
    parent = (obs[:,1]==1).reshape(1,-1)
    events = [dict(key='x',t=1,q='q',audit=False)]
    measurements = {'x':(score,dict(tracks=[1,2]))}
    _,h,_,_ = replay(parent,by_frame(obs),obs,{'q':0},events,measurements,ttl=5)
    np.testing.assert_array_equal(h['FOCUS'][0],np.r_[~parent[0,:4],parent[0,4:]])
    print('equal area, independent choice, audit timing, and gap reset: PASS',flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('command',choices=('contract','plan','observe','worker','generate','official'))
    cli.add_argument('shard',nargs='?')
    cli.add_argument('phase',nargs='?')
    args = cli.parse_args()
    if args.command == 'worker':
        worker(args.shard,args.phase)
    elif args.command == 'plan':
        candidates()
    elif args.command == 'official':
        official_part(OUT/'before_GT.json',OUT/'official.json')
    else:
        globals()[args.command]()
