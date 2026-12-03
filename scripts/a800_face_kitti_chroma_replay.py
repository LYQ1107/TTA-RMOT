"""Measure the frozen KITTI color veto on whole-video formal F25 predictions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from flex_uda.a100.runtime import relocate
from scripts import a800_face_chroma_holdout as colour
from scripts import a800_face_entry_budget as clock
from scripts.a800_face_causal_pareto_counts import operational_order
from scripts.a800_face_kitti_crossfit import direct_cells, protected_projection

NAME = 'face_kitti_chroma_replay_20261203'
OUT = clock.OUT.with_name(NAME)
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write
ARMS = ('BASE','DROP','ORDER_AT_BASE','BASE_AT_DROP','SHAM_DROP','SHAM_AT_BASE')
PARTS = tuple(colour.parent.SECTION)
HUES = colour.parent.COLORS


def capture(video,md,obs):
    data = md['videos'][video]
    boxes = np.asarray([r.split(',')[2:6] for r in data['lines']],float)
    sensor = np.zeros((len(PARTS),len(obs),len(HUES)+1))
    dims = set(scope[1] for q in md['episodes'] if (scope:=colour.parent.color_scope(q['query_text'])))
    root = relocate(data['image_root'])
    hashes = {}
    upstream = colour.upstream()
    for t,indices in gaze.by_frame(obs).items():
        path = root/f'{t:06d}.png'
        with Image.open(path) as handle:
            im = handle.convert('RGB')
        hashes[int(t)] = sha(path)
        for j in indices:
            x,y,w,h = boxes[j]
            bounds = upstream['xywh_to_xyxy_with_margin'](boxes[j],im.size,.2,None,8)
            crop = upstream['crop_with_margin'](im,boxes[j],.2,None,8).resize((320,320),Image.Resampling.BICUBIC)
            hsv = cv2.cvtColor(np.asarray(crop),cv2.COLOR_RGB2HSV)
            hue = np.digitize(hsv[:,:,0],colour.parent.CUTS)%len(HUES)
            for part in dims:
                roi = colour.parent.region((bounds,(x,y,x+w,y+h)),crop.size,part)
                denom = int(roi.sum())
                if denom:
                    saturated = roi&(hsv[:,:,1]>=51)
                    bands = np.bincount(hue[saturated],minlength=len(HUES))/denom
                    sensor[PARTS.index(part),j] = np.r_[bands,saturated.sum()/denom]
    return sensor,hashes


def scan(obs,sensor):
    ages = colour.parent.visible_age(obs)
    lookup = {tuple(r):i for i,r in enumerate(obs)}
    evidence = np.zeros(sensor[:,:,:len(HUES)].shape,bool)
    for j in np.flatnonzero(ages>=5):
        f,tr = obs[j]
        ix = [lookup[t,tr] for t in (f-4,f-2,f)]
        assert (obs[ix,0]<=f).all() and obs[ix[-1],0]==f
        z = sensor[:,ix]
        evidence[:,j] = (z[:,:,-1]>=.20).all(1)[:,None]&(z[:,:,:len(HUES)]<.02).all(1)
    return evidence


def decode(obs, base, margin, q, evidence, fixed):
    matched = np.zeros_like(base)
    sham = np.zeros_like(base)
    for i,scope in q.items():
        hue,part = scope
        p,c = PARTS.index(part),HUES.index(hue)
        matched[i] = evidence[p,:,c] & ~fixed[i]
        sham[i] = evidence[p,:,(c+3)%len(HUES)] & ~fixed[i]
    base_order = operational_order(margin,base,obs)
    chosen = base&~matched
    adopted = operational_order(base_order,~matched,obs)
    alternate = operational_order(base_order,~sham,obs)
    output = dict(BASE=base,DROP=chosen,ORDER_AT_BASE=protected_projection(obs,adopted,base,fixed),
                  BASE_AT_DROP=protected_projection(obs,base_order,chosen,fixed),
                  SHAM_DROP=base&~sham,SHAM_AT_BASE=protected_projection(obs,alternate,base,fixed))
    assert all(np.array_equal(x[fixed],base[fixed]) for x in output.values())
    np.testing.assert_array_equal(protected_projection(obs,base_order,base,fixed),base)
    return output,dict(real=int(matched.sum()),sham=int(sham.sum()))


def contract():
    obs = np.array([[f,t] for f in range(7) for t in (2,8)])
    z = np.zeros((len(PARTS),len(obs),len(HUES)+1))
    z[0,:,0] = .25
    z[0,:,-1] = .3
    evidence = scan(obs,z)
    assert not evidence[:,:10].any()
    np.testing.assert_array_equal(evidence[0,10:,0],np.zeros(4,bool))
    assert evidence[0,10:,1].all()
    base = np.zeros((1,len(obs)),bool)
    base[:,::2]=True
    fixed = np.zeros_like(base)
    fixed[0,10]=True
    raw = np.zeros_like(base,dtype=float)
    evidence[0,11:,1] = False
    evidence[0,12,1] = True
    out,_ = decode(obs,base,raw,{0:('orange','body')},evidence,fixed)
    assert out['DROP'][0,10] and not out['DROP'][0,12] and out['ORDER_AT_BASE'][0,13]
    for v in out.values():
        assert v[0,10]
    print('PASS causal triplet, protection, real/sham scopes and protected count projection',flush=True)


def seal_selection(folder,md,parent_task,pred,base,d,arm):
    original = gaze.verify_predictions(Path(parent_task['folder']))
    changed = (pred!=base).any(axis=1)
    for q,episode in enumerate(original['episodes']):
        if not changed[q]:
            p = folder/'results'/episode['video']/episode['expression']/'predict.txt'
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():
                p.symlink_to(episode['prediction_path'])
    return clock.full.publish_prediction(folder,md,pred,d,arm)


def unit(parts):
    guard = gaze.generation_guard()
    sources,pins = zip(*parts,strict=True)
    entries = []
    for f,h in zip(sources,pins,strict=True):
        source = Path(f)
        assert sha(source)==h
        z = read(source)
        assert not z['GT_open_attempts']
        entries.append(z)
    first = entries[0]
    _,v,_,target,md,obs,_,_ = clock.bank(first['unit'])
    assert target=='KITTI-V2'
    begin = perf_counter()
    sensor,images = capture(v,md,obs)
    evidence = scan(obs,sensor)
    assert first['cut']==entries[1]['cut']
    cut = obs[:,0]<=first['cut']
    np.testing.assert_array_equal(evidence[:,cut],scan(obs[cut],sensor[:,cut]))
    exposure = perf_counter()-begin
    rules = {i:scope for i,x in enumerate(md['episodes']) if (scope:=colour.parent.color_scope(x['query_text']))}
    receipts = {}
    for z,p,h in zip(entries,sources,pins,strict=True):
        d,_,_,_,md2,obs2,base,margin = clock.bank(z['unit'])
        assert md2['episodes']==md['episodes'] and np.array_equal(obs,obs2)
        stamp = perf_counter()
        events = defaultdict(list)
        for f,q,tr,_,score in z['paid']:
            events[q,tr].append((f,score))
        protected = direct_cells(obs,len(base),events)
        p_short = direct_cells(obs[cut],len(base),{key:[r for r in seq if r[0]<=z['cut']]
                                                    for key,seq in events.items()
                                                    if seq[0][0]<=z['cut'] and key[1] in obs[cut,1]})
        np.testing.assert_array_equal(p_short,protected[:,cut])
        all_mask,counts = decode(obs,base,margin,rules,evidence,protected)
        short,_ = decode(obs[cut],base[:,cut],margin[:,cut],rules,evidence[:,cut],p_short)
        parent = dict(z['unit']['task'],method='BASE')
        path = OUT/d/v
        path.mkdir(parents=True,exist_ok=True)
        taskset,added,tallies = {},[],{}
        known = [(base,parent)]
        for arm,mask in all_mask.items():
            np.testing.assert_array_equal(mask[:,cut],short[arm])
            reuse = next((prior for existing,prior in known if np.array_equal(existing,mask)),None)
            if reuse:
                task = dict(reuse,method=arm)
            else:
                task = seal_selection(path/arm,md,parent,mask,base,d,arm)
                added.append(task)
                known.append((mask,task))
            taskset[arm] = task
            tallies[arm] = dict(plus=int((mask&~base).sum()),minus=int((base&~mask).sum()))
        task_pins = {arm:sha(Path(t['folder'])/'predictions_seal.json') for arm,t in taskset.items()}
        f = path/'sealed.json'
        assert not guard
        write(f,dict(input=p,input_sha=h,tasks=taskset,task_pins=task_pins,new=added,tally=tallies,
                     total={k:z['unit'][k] for k in ('episodes','calls','tokens')},support=counts,
                     calculation=perf_counter()-stamp,images=images,pixel_readout=exposure,GT_open_attempts=len(guard)))
        receipts[str(f)] = sha(f)
    return receipts


def generate():
    contract()
    guard = gaze.generation_guard()
    source = clock.OUT/'before_GT.json'
    z = read(source)
    assert not z['GT_open_attempts']
    slots = defaultdict(list)
    for f,h in z['plans'].items():
        x = Path(f)
        d,v = x.parent.name,x.stem
        if d in ('C2','C5'):
            slots[v].append((f,h))
    assert len(slots)==4 and all(len(x)==2 for x in slots.values())
    begin = perf_counter()
    with ProcessPoolExecutor(4) as pool:
        units = {p:h for group in pool.map(unit,slots.values()) for p,h in group.items()}
    assert not guard and len(units)==8
    write(OUT/'before_GT.json',dict(source=sha(source),units=units,wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED all four KITTI videos and both directions',flush=True)


def edit_truth(row):
    from scripts.a800_face_proxy_risk import truth

    path = Path(row['input'])
    assert sha(path)==row['input_sha']
    z = read(path)
    d,v,_,target,md,_,base,_ = clock.bank(z['unit'])
    y = truth(md,target,v)
    result = {}
    for arm,t in row['tasks'].items():
        pred = gaze.mask_from_seal(Path(t['folder']),md)
        a,b = pred&~base,base&~pred
        assert int(a.sum())==row['tally'][arm]['plus'] and int(b.sum())==row['tally'][arm]['minus']
        result[arm] = [int(x.sum()) for x in (a&y,a&~y,b&y,b&~y)]
    return d,v,result


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result

    path = OUT/'before_GT.json'
    z = read(path)
    assert not z['GT_open_attempts'] and z['source']==sha(clock.OUT/'before_GT.json')
    rows,new = [],[]
    for f,h in z['units'].items():
        p = Path(f)
        assert sha(p)==h
        s = read(p)
        assert not s['GT_open_attempts']
        rows.append(s)
        new.extend(s['new'])
        for arm,t in s['tasks'].items():
            folder = Path(t['folder'])
            assert sha(folder/'predictions_seal.json')==s['task_pins'][arm]
            gaze.verify_predictions(folder)
    assert len(rows)==8 and sum(r['total']['calls'] for r in rows)==10456
    start = perf_counter()
    official = OUT/'official_receipts.json'
    previous = read(official) if official.exists() else None
    if previous is not None:
        assert previous['source']==sha(path)
    elif new:
        metrics = evaluate_many(new,max_workers=12,use_cache=False)
        assert metrics['evaluated_tasks']==len(new) and not metrics['cache_hits']
    receipts = {}
    for t in new:
        folder = Path(t['folder'])
        f = folder/'official_completion.json'
        status = read(f)
        assert status['status']=='PASS' and status['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert status['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        receipts[str(f)]=sha(f)
    if previous:
        assert previous['receipts']==receipts
    else:
        write(official,dict(source=sha(path),receipts=receipts,wall=perf_counter()-start))
    with ProcessPoolExecutor(8) as pool:
        labels = list(pool.map(edit_truth,rows))
    baseline = read(colour.pilot.PUBLIC/'face_latest_count_identity_20261203.json')
    data,table,clips = {},[],[]
    for d in ('C2','C5'):
        group = [r for r in rows if r['tasks']['BASE']['pair']==d]
        assert len(group)==4 and sum(r['total']['calls'] for r in group)==5228
        scores = {}
        for arm in ARMS:
            tasks = [r['tasks'][arm] for r in group]
            m,videos,error = result(tasks)
            assert error==0 and len(videos)==4
            tally = [sum(item[arm][i] for direction,_,item in labels if direction==d) for i in range(4)]
            scores[arm] = dict(m,truth_edits=tally)
            for t in tasks:
                clip = read(Path(t['folder'])/'official_completion.json')
                basepath = next(x['tasks']['BASE']['folder'] for x in group if x['tasks']['BASE']['video']==t['video'])
                anchor = read(Path(basepath)/'official_completion.json')['HOTA_unrounded']
                clips.append([d,t['video'],arm,clip['HOTA_unrounded'],clip['HOTA_unrounded']-anchor])
        base = scores['BASE']
        assert abs(base['HOTA']-baseline['metrics'][d]['BASE']['HOTA'])<1e-8
        for arm,m in scores.items():
            table.append([d,arm,*[m[k] for k in ('HOTA','DetA','AssA','DetRe','TP50','FP50')],
                          m['HOTA']-base['HOTA'],m['HOTA']-baseline['single_box_reference'][d]['single'],
                          *m['truth_edits']])
        passed = (scores['DROP']['HOTA']-base['HOTA']>=.2 and
                  scores['ORDER_AT_BASE']['HOTA']>max(base['HOTA'],scores['SHAM_AT_BASE']['HOTA']) and
                  base['DetRe']-scores['DROP']['DetRe']<=1.)
        data[d] = dict(scores=scores,passed=bool(passed),calls=5228,tokens=sum(r['total']['tokens'] for r in group))
    passes = all(x['passed'] for x in data.values())
    dest = colour.pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(results=data,clips=clips,passed=passes,units=len(rows),
                                       new_evaluations=len(new),GT_open_attempts=0,source=sha(path),
                                       elapsed=z['wall'],official_wall=read(official)['wall']))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 的冻结颜色反证跟踪试验',
        f'C2/C5 四视频完整跟踪，沿用 10,456 个原教师答复，新增教师和 GPU 调用均为零。'
        f'生成读取 GT 次数为 0。新独立官评 {len(new)} 套，精确汇总误差 0.0。先导条件通过：{passes}。',
        colour.pilot.table(['方向','读出','HOTA','DetA','AssA','DetRe','TP50','FP50','较正式','较满额单框',
                            '添真','添假','删真','删假'],table),
        colour.pilot.table(['方向','视频','读出','HOTA','HOTA差'],clips),
        f'CPU 像素计算、前缀检查和封存墙钟 {z["wall"]:.3f} 秒。'
        f'独立 TrackEval 墙钟 {read(official)["wall"]:.3f} 秒。'
        '已答复位置逐行保持，固定人数对照逐帧相等。来源四视频为 DEV。',
        f'[预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json)',
    ))+'\n',encoding='utf-8')
    print(dict(new=len(new),passed=passes,results={d:{k:q['HOTA'] for k,q in r['scores'].items()}
                                                  for d,r in data.items()}),flush=True)



def slices():
    from csv import DictReader

    from scripts import a800_face_causal_fair_kitti_slices as groups
    from scripts.analyze_pf_video_uncertainty import HOTA, unpack

    source = OUT/'before_GT.json'
    official = OUT/'official_receipts.json'
    registration = read(groups.counts.main.OUT/'plan.json')['units']
    z = read(source)
    assert read(official)['source']==sha(source) and not z['GT_open_attempts']
    metric = HOTA({'PRINT_CONFIG':False})
    data,table = {},[]
    for d in ('C2','C5'):
        annotation = groups.slice_labels(registration,d)
        grouped = defaultdict(dict)
        for f,h in z['units'].items():
            unit = read(Path(f))
            if unit['tasks']['BASE']['pair']!=d:
                continue
            assert sha(Path(f))==h and not unit['GT_open_attempts']
            video = unit['tasks']['BASE']['video']
            md = gaze.subset_metadata('KITTI-V2',video)
            for ep in md['episodes']:
                seq = video+'+'+ep['expression_id']
                if colour.parent.color_scope(ep['query_text']):
                    annotation[seq].append('chromatic')
            for arm,t in unit['tasks'].items():
                folder = Path(t['folder'])
                r = read(folder/'official_completion.json')
                assert r['prediction_seal_sha256']==unit['task_pins'][arm]
                path = folder/'results/pedestrian_detailed.csv'
                assert sha(path)==r['detailed_sha256']
                with path.open() as stream:
                    for row in DictReader(stream):
                        seq = row['seq']
                        if seq=='COMBINED':
                            continue
                        stats = unpack(row,metric)
                        for label in annotation[seq]:
                            grouped[arm,label][seq] = stats
        result = defaultdict(dict)
        for (arm,label),episodes in grouped.items():
            numbers = metric.combine_sequences(episodes)
            result[label][arm] = dict(queries=len(episodes),
                **{k:float(numbers[k].mean()*100) for k in ('HOTA','DetA','AssA','DetRe')})
        main = read(colour.pilot.PUBLIC/(NAME+'.json'))['results'][d]['scores']
        assert all(abs(result['ALL'][arm]['HOTA']-main[arm]['HOTA'])<1e-9 for arm in ARMS)
        data[d] = dict(result)
        for label,m in sorted(result.items()):
            base = m['BASE']
            table.append([d,label,base['queries'],base['HOTA'],*[m[arm]['HOTA']-base['HOTA'] for arm in ARMS[1:]]])
    target = colour.pilot.PUBLIC/(NAME+'_SLICES')
    write(target.with_suffix('.json'),dict(results=data,official=sha(official),category=sha(groups.CATEGORY)))
    target.with_suffix('.md').write_text('\n\n'.join((
        '# KITTI 按类别、方位、动静和色相切面复算',
        '独立读取已封存逐序列官方评测，切面允许重叠。四视频仅报告点值。',
        colour.pilot.table(['方向','切面','表达','正式HOTA',*ARMS[1:]],table),
        f'[主报告]({NAME}.md)',
    ))+'\n',encoding='utf-8')
    print('PASS category and predicate slices, full HOTA replicated',flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate','slices'))
    globals()[p.parse_args().phase]()
