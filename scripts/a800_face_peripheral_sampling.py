"""Compare peripheral sampling while keeping the two real foveal crops and token ledger."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import a800_face_double_clean as pair

OUT = Path('/dev/shm/face_peripheral_sampling_20261204')
ARMS = ('FOVEAL_XY', 'FOVEAL_Y')
gaze, official, ledger = pair.gaze, pair.official, pair.ledger
read, write, pin, verify = pair.read, pair.write, pair.pin, pair.verify
METHODS = ('OLD', 'UNIFORM_FIXED', 'UNIFORM_RANK',
           *(f'{arm}{suffix}' for arm in ARMS for suffix in ('', '_FIXED', '_RANK')))


def axis_geometry(center, extent, active):
    center = float(np.clip(center, 0., 1.))
    if not active or not 0. < center < 1.:
        identity = np.array([0., 1.])
        return identity, identity.copy()
    r = min(.5 * extent + .015, .4 * min(center, 1. - center))
    original = np.array([0., center-r, center, center+r, 1.])
    expanded = np.array([0., center-2*r, center, center+2*r, 1.])
    assert (np.diff(original) > 0).all() and (np.diff(expanded) > 0).all()
    return original, expanded


def peripheral(image, box, history, arm):
    w, h = image.size
    n = pair.focus.SIDE
    a,b,bw,bh = np.asarray(box, dtype=float) / [w,h,w,h]
    ox, ex = axis_geometry(a + bw/2, bw, arm == 'FOVEAL_XY')
    oy, ey = axis_geometry(b + bh/2, bh, True)
    grid = (np.arange(n) + .5) / n
    x = np.interp(grid, ex, ox) * w - .5
    y = np.interp(grid, ey, oy) * h - .5
    cx, cy = (z.astype(np.float32) for z in np.meshgrid(x, y))
    pixels = cv2.remap(np.asarray(image), cx, cy, cv2.INTER_CUBIC,
                       borderMode=cv2.BORDER_REPLICATE)
    scene = Image.fromarray(pixels)
    draw = ImageDraw.Draw(scene)
    def location(px, py):
        return (int(round(n * np.interp(px, ox, ex))),
                int(round(n * np.interp(py, oy, ey))))
    if len(history) > 1:
        draw.line([location(px/w, py/h) for px, py in history], fill=(16,234,243), width=2)
    draw.rectangle((*location(a,b), *location(a+bw,b+bh)), outline=(255,30,40), width=2)
    return scene


def contract():
    knots, out = axis_geometry(.21, .09, True)
    grid = np.linspace(0, 1, 1001)
    dx = np.interp(grid, knots, out)
    assert (np.diff(dx)>0).all()
    np.testing.assert_allclose(np.interp(dx, out, knots), grid, atol=1e-14)
    np.testing.assert_allclose(np.interp([0.,.21,1.], knots, out), [0.,.21,1.])
    identity = axis_geometry(.21,.09,False)
    np.testing.assert_array_equal(np.interp(grid, *identity), grid)
    im = Image.new('RGB',(320,160),(40,50,60))
    box, xy = [40,40,32,40], [(42,50),(60,57)]
    a = peripheral(im, box, xy, ARMS[0])
    b = peripheral(im, box, xy, ARMS[1])
    assert im.getpixel((40,40))==(40,50,60)
    assert a.size==b.size==(256,256) and not np.array_equal(a,b)
    assert all(np.count_nonzero(np.asarray(x)[:,:,0]==255)>0 for x in (a,b))
    pair.contract()
    print('PASS monotone invertible sampling, center and bounds invariant, original pixels read only',flush=True)


def history(coords, obs, cols, tids, when):
    column = {int(obs[j,0]): j for j in cols}
    result = []
    for t in tids:
        assert t <= when
        r = coords[column[t]]
        result.append((r[0]+r[2]/2, r[1]+r[3]/2))
    return result, coords[column[when]]


def trial(key, original, teacher):
    import torch

    start = perf_counter()
    old = verify(original)
    source = verify(old['parent'])
    plan = verify(source['plan'])
    _,md,obs,_,_,_,_,fps,_,_,_ = pair.parent.setup(key,plan['basis'])
    v = key.split('/')[1]
    video = md['videos'][v]
    coord = np.array([line.split(',')[2:6] for line in video['lines']], dtype=float)
    tracks = pair.focus.lifetime.tracks(obs)
    results = {a: [] for a in ARMS}
    costs = {a: Counter() for a in ARMS}
    deviations = {a: [] for a in ARMS}
    originals = old['records']
    prefix_end = plan['mid']
    prefix = obs[:,0] <= prefix_end
    local_tracks = pair.focus.lifetime.tracks(obs[prefix])
    for i, row in enumerate(originals):
        t,a,b = row['t'],row['old'],row['new']
        start_render = perf_counter()
        with Image.open(Path(video['image_root'])/f'{t:06d}.png') as opened:
            im = opened.convert('RGB')
        actual = [pair.parent.views_for(im,coord,tracks[k],t,obs,fps) for k in (a,b)]
        expected = [row['hash_old'],row['hash_new']]
        assert [pair.backend_code.images_sha(z[0]) for z in actual] == expected
        assert [z[2] for z in actual] == [row['at'],row['bt']]
        info = [history(coord,obs,tracks[k],z[2],t) for k,z in zip((a,b),actual,strict=True)]
        prompt = [pair.focus.PROMPT.format(sentence=md['episodes'][q]['query_text'])
                  for q in row['queries']]
        shared = perf_counter() - start_render
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        for arm in order:
            render = perf_counter()
            views = [[peripheral(im, box, points, arm), z[0][1]]
                     for (points,box),z in zip(info,actual,strict=True)]
            pix = [pair.backend_code.images_sha(z) for z in views]
            if t <= prefix_end:
                short = []
                for k,(points,box),z in zip((a,b),info,actual,strict=True):
                    clean,_,times = pair.parent.views_for(im,coord[prefix],local_tracks[k],t,obs[prefix],fps)
                    small,box0 = history(coord[prefix],obs[prefix],local_tracks[k],times,t)
                    assert times==z[2] and small==points and np.array_equal(box,box0)
                    short.append(pair.backend_code.images_sha([peripheral(im,box0,small,arm),clean[1]]))
                assert pix==short
            costs[arm]['render'] += perf_counter() - render + shared
            st = perf_counter()
            packed = [pair.backend_code.branch_data(teacher.backend,images,prompt) for images in views]
            torch.cuda.synchronize()
            costs[arm]['prepare'] += perf_counter()-st
            st = perf_counter()
            answer, expense = pair.backend_code.forward(teacher.backend,packed)
            torch.cuda.synchronize()
            costs[arm]['forward_seconds'] += perf_counter()-st
            assert len(answer)==16 and expense==row['expense']
            costs[arm].update(forward=1,visual=expense['visual'],language=expense['language'],answers=16)
            if i < 2:
                st = perf_counter()
                check = teacher.backend.forward([views[0]]*8+[views[1]]*8,prompt+prompt)
                torch.cuda.synchronize()
                deviations[arm].extend(abs(x-y['yes_probability_fp32']) for x,y in zip(answer,check,strict=True))
                costs[arm].update(audit_steps=1,audit_answers=16,audit_seconds=perf_counter()-st,
                                  audit_visual=sum(x['visual_tokens'] for x in check),
                                  audit_language=sum(x['language_tokens'] for x in check))
            results[arm].append(dict(row,p_old=answer[:8],p_new=answer[8:],
                                    hash_old=pix[0],hash_new=pix[1]))
            teacher.backend.check_versions()
    where = OUT/'evidence'/key/'sealed.json'
    write(where,dict(key=key,source=original,variants=results,costs=costs,deviations=deviations,
                     total_wall=perf_counter()-start,GT_open_attempts=0,prefix=True))
    return pin(where)


def worker(gpu):
    import torch
    from scripts.a800_face_causal_pareto_kd import configure

    admission = read(OUT/'admission.json')
    source = verify(admission['input'])
    guard = gaze.generation_guard()
    configure()
    torch.cuda.set_per_process_memory_fraction(.22,0)
    teacher = pair.backend_code.native.IncrementalTeacher(
        pair.backend_code.native.cold.kd.ROOT,[],OUT/f'worker_{gpu}.sqlite',pf_mode='FACE_V6')
    pair.backend_code.packed.FP32_HEAD = True
    completed = {k:trial(k,source['units'][k],teacher) for k in admission['jobs'][gpu]}
    sealed = teacher.close()
    assert sealed['teacher_weight_sha256']==pair.backend_code.EXPECTED_WEIGHT_SHA
    assert not sealed['cache_hits'] and sealed['backend_unmodified'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=completed,teacher=sealed,GT_open_attempts=0,
          peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))


def launch():
    guard = gaze.generation_guard()
    start = perf_counter()
    path = pair.OUT/'evidence.json'
    source = read(path)
    assert not source['GT_open_attempts'] and len(source['units'])==8
    snap = pair.backend_code.native.cold.snapshot()
    valid = [gpu for gpu,info in sorted(snap.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
             if 'A800' in info['name'] and int(info['memory.free'])>=20480]
    weights = {k:len(verify(s)['records']) for k,s in source['units'].items()}
    assert valid and sum(weights.values())==642
    jobs, loads = defaultdict(list), dict.fromkeys(valid,0)
    for k,n in sorted(weights.items(),key=lambda kv:-kv[1]):
        g = min(valid,key=loads.__getitem__)
        loads[g] += n
        jobs[g].append(k)
    write(OUT/'admission.json',dict(jobs=jobs,resources=snap,loads=loads,input=pin(path),
                                   regimen=pin(OUT/'PROTOCOL.md'),memory_fraction=.22))
    print('ADMITTED',dict(jobs),loads,flush=True)
    def run(g):
        log_path = OUT/f'gpu_{g}.log'
        with log_path.open('a') as log:
            subprocess.run([sys.executable, '-u', __file__, 'worker', str(g)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(g)),stdout=log,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(run,jobs))
    units, costs, audit = {}, defaultdict(Counter), defaultdict(list)
    workers = [pin(OUT/f'worker_{g}.json') for g in jobs]
    for ref in workers:
        receipt = verify(ref)
        assert not receipt['GT_open_attempts']
        units.update(receipt['units'])
        for unit in receipt['units'].values():
            r = verify(unit)
            for arm in ARMS:
                costs[arm].update(r['costs'][arm])
                audit[arm].extend(r['deviations'][arm])
    assert not guard and set(units)==set(weights)
    p99 = {arm:float(np.quantile(audit[arm],.99)) for arm in ARMS}
    for a in ARMS:
        assert costs[a]['forward']==642
        for k in ('visual','language','answers'):
            assert costs[a][k]==source['cost'][k]
    write(OUT/'evidence.json',dict(units=units,costs=costs,p99=p99,workers=workers,wall=perf_counter()-start,
                                  GT_open_attempts=0,protocol=pin(OUT/'PROTOCOL.md')))
    print('EVIDENCE SEALED',dict(costs),p99,flush=True)
    assert all(v<=.075 for v in p99.values())


def decode_unit(item):
    live, archived = item
    guard = gaze.generation_guard()
    r, old = verify(live), verify(archived)
    orig = verify(r['source'])
    key = r['key']
    assert orig['key']==old['key']==key and not r['GT_open_attempts']
    tasks = dict(BASE=old['tasks']['DOUBLE_NATIVE'],UNIFORM_FIXED=old['tasks']['DOUBLE_FIXED'],
                 UNIFORM_RANK=old['tasks']['DOUBLE_RANK'],OLD=old['tasks']['OLD'])
    folder = OUT/'tracking'/'masks'/key
    d,v = key.split('/')
    md = gaze.subset_metadata(gaze.PAIRS[d][1],v)
    mask_hashes = {}
    for name,t in tasks.items():
        existing = official.fair.source_mask(t,pair.focus.sha(official.stamp_for(t)),md)
        mask_hashes[np.packbits(existing).tobytes()] = t
    counts = {}
    for a in ARMS:
        _,masks,swaps,eligible = pair.scan(key,dict(parent=orig['parent'],records=r['variants'][a]))
        card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=old['pins']['BASE'])
        for suffix,method in (('','DOUBLE_NATIVE'),('_FIXED','DOUBLE_FIXED'),('_RANK','DOUBLE_RANK')):
            label = a+suffix
            pred = masks[method]
            signature = np.packbits(pred).tobytes()
            if signature not in mask_hashes:
                mask_hashes[signature] = official.compact.save_mask(
                    folder/label,md,pred.ravel(),card,label,tasks['BASE'])
            tasks[label] = mask_hashes[signature]
        counts[a] = dict(swaps=swaps,qualified=eligible)
    assert not guard
    return official.seal(folder,dict(key=key,tasks=tasks,audit=dict(source=live,
                                       prior=archived,edits=counts,prefix=True)))


def generate():
    start = perf_counter()
    guard = gaze.generation_guard()
    src = OUT/'evidence.json'
    anchor = pair.OUT/'tracking'/'before_GT.json'
    r = read(src)
    old = ledger.sources(anchor)
    assert all(v<=.075 for v in r['p99'].values())
    assert not r['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(decode_unit,[(s,old[k]) for k,s in r['units'].items()]))
    assert len(units)==8 and not guard
    write(OUT/'tracking'/'before_GT.json', dict(units=units,totals=dict(videos=8,queries=1724),
          sources=dict(map(pin,(src,anchor,OUT/'PROTOCOL.md'))),seconds=perf_counter()-start,GT_open_attempts=0))


def paired_quality(ref):
    from scripts.a800_face_proxy_risk import truth

    sealed = verify(ref)
    row = verify(sealed['audit']['source'])
    prior = verify(row['source'])
    d,v = row['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    loc = {tuple(cell):i for i,cell in enumerate(md['videos'][v]['observations'])}
    y = truth(md,target,v)
    tags = pair.focus.parse_v4_query_semantics([q['query_text'] for q in md['episodes']])
    slices = ['MOTION' if x['mot'] else 'SPATIAL' if x['side'] or x['hdir'] else 'OTHER' for x in tags]
    score = defaultdict(lambda:defaultdict(Counter))
    for a,records in {'UNIFORM':prior['records'],**row['variants']}.items():
        for event in records:
            t = event['t']
            ja,jb = (loc[t,event[s]] for s in ('old','new'))
            for q,p1,p2 in zip(event['queries'],event['p_old'],event['p_new'],strict=True):
                ga,gb = bool(y[q,ja]),bool(y[q,jb])
                for scope in ('ALL',slices[q]):
                    score[a][scope].update(questions=1,mixed=ga!=gb,
                        correct=((.5 if p1==p2 else int((p1>p2)==ga)) if ga!=gb else 0),
                        squared_error=(p1-ga)**2+(p2-gb)**2)
        if a in ARMS:
            for t,q,hi,lo,_ in sealed['audit']['edits'][a]['swaps']:
                ya,yb = bool(y[q,loc[t,hi]]),bool(y[q,loc[t,lo]])
                score[a]['ALL'].update(swaps=1,helps=ya and not yb,hurts=yb and not ya)
    return d,{a:{b:dict(x) for b,x in t.items()} for a,t in score.items()}


def evaluate():
    start = perf_counter()
    ledger.canonical_oracle()
    root = OUT/'tracking'
    side = [(f'{a}{suffix}',{'':'BASE','_FIXED':'UNIFORM_FIXED','_RANK':'UNIFORM_RANK'}[suffix])
            for a in ARMS for suffix in ('','_FIXED','_RANK')]
    result = official.evaluate(root,methods=METHODS,expected_units=8,comparisons=side,
                               aggregate_existing=(root/'official_receipts.json').exists())
    staged = read(root/'before_GT.json')
    score = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    with ProcessPoolExecutor(8) as pool:
        for d,r in pool.map(paired_quality,staged['units'].items()):
            for a,w in r.items():
                for key,x in w.items():
                    score[d][a][key].update(x)
    native = result['metrics']['native']
    prior = read(pair.OUT/'RESULT.json')['result']['metrics']['native']
    for d, values in native.items():
        for a, b in (('BASE','DOUBLE_NATIVE'),('UNIFORM_FIXED','DOUBLE_FIXED'),
                     ('UNIFORM_RANK','DOUBLE_RANK'),('OLD','OLD')):
            assert abs(values[a]['HOTA']-prior[d][b]['HOTA'])<1e-9
    rate = {d:{a:r['ALL']['correct']/r['ALL']['mixed'] for a,r in x.items()} for d,x in score.items()}
    gates = {a:{d:dict(
        ordering=rate[d][a]-rate[d]['UNIFORM']>=.04,
        native=native[d][a]['HOTA']-native[d]['BASE']['HOTA']>=.10,
        fixed=native[d][a+'_RANK']['HOTA']>=native[d]['UNIFORM_RANK']['HOTA'] and
              native[d][a+'_FIXED']['HOTA']>=native[d]['UNIFORM_FIXED']['HOTA'])
        for d in native} for a in ARMS}
    passes = {a:all(all(r.values()) for r in gate.values()) for a,gate in gates.items()}
    print('OFFICIAL', {d:{a:float(x['HOTA']) for a,x in r.items()} for d,r in native.items()},
          rate,passes,flush=True)
    write(OUT/'RESULT.json',dict(result=result,quality=score,rate=rate,promote=passes,gates=gates,
                                prediction=pin(root/'before_GT.json'),seconds=perf_counter()-start))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','launch','worker','generate','evaluate'))
    parser.add_argument('gpu',nargs='?')
    args = parser.parse_args()
    if args.stage=='worker':
        worker(args.gpu)
    else:
        globals()[args.stage]()
