"""Measure whether the frozen teacher can distinguish past and current match states."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.special import expit, softmax
from scipy.stats import rankdata

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts import a800_face_causal_association_gain as common
from scripts.a800_face_causal_cold import snapshot
from scripts.a800_face_earlier_witness import ROOT, configure_worker, family
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_two_time_verification_20261203'
OUT = common.OUT.with_name(NAME)
archive, gaze = common.archive, common.gaze
read, sha, write = common.read, common.sha, common.write
ARMS = ('NOW', 'PAIR', 'REVERSE')
TAGS = {'KITTI-V2': ('moving', 'still', 'direction', 'side'),
        'Dance': ('clothing',), 'SportsMOT': ('goalkeeper', 'libero')}
TARGETS = ('Dance', 'KITTI-V2', 'SportsMOT')


def prompts(text):
    query = json.dumps(text, ensure_ascii=False)
    layout = 'Each image shows one time, its red outlined object above and the close-up below. The outlined track is the same object. '
    states = f'For {query}, answer A if it matches only earlier, B if it matches only now, C if it matches at both times, or D if it matches at neither time. Answer with one letter.'
    order = 'Image 1 is earlier. Image 2 is current. '
    return {
        'NOW': layout + order + f'Does the outlined object in the current image match {query}? Answer Yes or No.',
        'PAIR': layout + order + states,
        'REVERSE': layout + 'Image 1 is current. Image 2 is earlier. ' + states,
    }


def probabilities(logits):
    if len(logits) == 2:
        return [None, float(expit(logits[0] - logits[1]))]
    a,b,c,_ = softmax(logits)
    return [float(a+c), float(b+c)]


def sample(obs, paid, margin, groups, lag, cut=None):
    positions = {tuple(x): i for i,x in enumerate(obs) if cut is None or x[0] <= cut}
    seen = set()
    number = Counter()
    picked = []
    for now,q,track,_,prior in sorted(paid, key=lambda row: tuple(row[:3])):
        if cut is not None and now > cut:
            break
        if groups[q] is None or (q,track) in seen or not all((t,track) in positions for t in range(now-lag,now+1)):
            continue
        old, new = positions[now-lag,track], positions[now,track]
        change = bool((margin[q,old] > 0) != (margin[q,new] > 0))
        if number[change] == 4:
            continue
        number[change] += 1
        seen.add((q,track))
        picked.append([int(now), q, track, old, new, change, prior])
    return picked


def view(path, box):
    with Image.open(path) as source:
        img = source.convert('RGB')
    x,y,w,h = box
    extent = (x,y,x+w,y+h)
    marked = img.copy()
    draw = ImageDraw.Draw(marked)
    draw.rectangle(extent, outline=(255,32,32), width=max(2, round(min(img.size)/120)))
    crop = img.crop((max(0,int(x-w*.2)),max(0,int(y-h*.2)),
                     min(img.width,int(x+w*1.2)+1),min(img.height,int(y+h*1.2)+1)))
    canvas = Image.new('RGB',(336,336),(52,52,52))
    for original,top in ((marked,0),(crop,168)):
        shown = ImageOps.contain(original,(336,168),Image.Resampling.BICUBIC)
        canvas.paste(shown,((336-shown.width)//2, top+(168-shown.height)//2))
    return canvas


def contract():
    obs = np.array([(t,3) for t in (0,1,2,4,5,6,7)])
    paid = [[2,0,3,'CROP',.6],[4,1,3,'CROP',.7],[6,1,3,'CROP',.8],[7,0,3,'CROP',.9]]
    margins = np.array([[-1,-1,1,1,1,1,1],[-1]*7])
    out = sample(obs,paid,margins,['side','moving'],2)
    assert [r[0] for r in out] == [2,6] and out[0][5] and not out[1][5]
    assert sample(obs,paid,margins,['side','moving'],2,5) == out[:1]
    assert probabilities([0.,0.]) == [None,.5]
    assert probabilities([8.,0.,0.,0.])[0] > .99 and probabilities([8.,0.,0.,0.])[1] < .01
    assert probabilities([0.,0.,8.,0.])[1] > .99
    assert 'Image 1 is current.' in prompts('red car')['REVERSE']
    print('PASS causal sample prefix, discontinuity handling and temporal state marginals', flush=True)


def prepare(item):
    guard = gaze.generation_guard()
    path,pin = item
    assert sha(Path(path)) == pin
    old = read(Path(path))
    assert not old['GT_open_attempts']
    d,v,_,target,md,obs,_,margins = archive.bank(old['unit'])
    case = archive.full.independent.primary.case_table()[d,v]
    query_path = Path(case['temporal_queries'])
    assert sha(query_path) == case['temporal_queries_sha256']
    queries = read(query_path)['queries']
    assert [r['query_id'] for r in queries] == [q['expression_id'] for q in md['episodes']]
    labels = [family(target,r['query_text']) for r in queries]
    if target == 'KITTI-V2':
        attributes = parse_v4_query_semantics([r['query_text'] for r in queries])
        labels = ['side' if name == 'other' and attrs['side'] else name
                  for name,attrs in zip(labels,attributes,strict=True)]
    groups = [tag if tag in TAGS[target] else None for tag in labels]
    lag = round(.6*archive.FPS[target])
    rows = sample(obs,old['paid'],margins,groups,lag)
    cut = int(old['cut'])
    assert sample(obs,old['paid'],margins,groups,lag,cut) == [a for a in rows if a[0] <= cut]
    bank = md['videos'][v]
    root = Path(bank['image_root'])
    extension = '.jpg' if target == 'SportsMOT' else '.png'
    manifest = []
    for now,q,tr,previous,current,change,prior in rows:
        assert obs[previous].tolist() == [now-lag,tr] and obs[current].tolist() == [now,tr]
        image_files = [root / f'{t:06d}{extension}' for t in (now-lag, now)]
        boxes = [[float(k) for k in bank['lines'][i].split(',')[2:6]] for i in (previous,current)]
        manifest.append(dict(direction=d, target=target, video=v, frames=[now-lag,now], columns=[previous,current],
                             q=q, track=tr, text=queries[q]['query_text'], family=groups[q], margin_changes=change,
                             prior=prior, boxes=boxes, files=list(map(str,image_files)), hashes=[sha(p) for p in image_files]))
    assert not guard
    return f'{d}/{v}',manifest


def plan():
    contract()
    guard = gaze.generation_guard()
    p = common.oracle_archive.OUT/'before_GT.json'
    asset = read(p)
    prereg = PUBLIC/(NAME+'_PROTOCOL.md')
    assert len(asset['plans']) == 148 and not asset['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(prepare,asset['plans'].items()))
    scopes = Counter((a['target'],a['family']) for rows in units.values() for a in rows)
    n = sum(scopes.values())
    assert n > 0 and len(units) == 148 and not guard
    write(OUT/'plan.json',dict(inputs={str(p):sha(p),str(prereg):sha(prereg)},units=units,GT_open_attempts=0))
    print('SEALED PLAN', n, dict(scopes), flush=True)


def forward(backend, images, texts, ids):
    raw = []

    def capture(_model, _args, _kwargs, output):
        raw.extend(output.logits[:,-1,list(ids)].detach().float().cpu().tolist())

    handle = backend.model.register_forward_hook(capture, with_kwargs=True)
    try:
        rows = backend.forward(images,texts)
    finally:
        handle.remove()
    assert len(rows) == len(raw) == len(images) and np.isfinite(raw).all()
    assert all(r['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA for r in rows)
    result = [dict(logits=z, probability=probabilities(z), top_option=r['top_token_id'] in ids,
                   language=r['language_tokens'], visual=r['visual_tokens']) for z,r in zip(raw,rows,strict=True)]
    return result, dict(forward=rows[0]['batch_forward_seconds'],peak=rows[0]['allocated_peak_bytes'])


def run_unit(name, rows, backend, ids, signature):
    p = OUT/'answers'/name/'sealed.json'
    if p.exists():
        last = read(p)
        assert last['source'] == signature and len(last['rows']) == len(rows) and not last['GT_open_attempts']
        return str(p),sha(p)
    guard = gaze.generation_guard()
    book = []
    costs = {arm: Counter() for arm in ARMS}
    for start in range(0,len(rows),4):
        batch = rows[start:start+4]
        images = []
        for row in batch:
            assert row['frames'][0] < row['frames'][1]
            assert all(sha(Path(f)) == h for f,h in zip(row['files'],row['hashes'],strict=True))
            images.append([view(f,b) for f,b in zip(row['files'],row['boxes'],strict=True)])
        questions = [prompts(r['text']) for r in batch]
        rotated = (int(sha256(name.encode()).hexdigest(),16) + start//4)%len(ARMS)
        measured = {}
        for arm in ARMS[rotated:]+ARMS[:rotated]:
            inputs = [x[::-1] for x in images] if arm == 'REVERSE' else images
            values, cost = forward(backend,inputs,[q[arm] for q in questions],ids[arm])
            stats = costs[arm]
            stats.update(calls=len(batch),visual=sum(x['visual'] for x in values),
                         language=sum(x['language'] for x in values),forward=cost['forward'])
            stats['peak'] = max(cost['peak'], stats['peak'])
            measured[arm] = values
        for i,row in enumerate(batch):
            outputs = {a:measured[a][i] for a in ARMS}
            assert len({x['visual'] for x in outputs.values()}) == 1
            book.append(dict(row,outputs=outputs))
    assert not guard
    write(p,dict(source=signature,rows=book,costs=costs,GT_open_attempts=0))
    return str(p),sha(p)


def worker(lane):
    guard = gaze.generation_guard()
    configure_worker()
    p = OUT/'plan.json'
    job = read(OUT/'admission.json')
    units = read(p)['units']
    signature = sha(p)
    assert job['plan'] == signature
    teacher = PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{lane}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    codes = [backend.processor.tokenizer.encode(x,add_special_tokens=False) for x in 'ABCD']
    assert all(len(z)==1 for z in codes) and len({z[0] for z in codes}) == 4
    ids = tuple(z[0] for z in codes)
    tokens = dict(NOW=(backend.yes_id,backend.no_id), PAIR=ids, REVERSE=ids)
    receipts = dict(run_unit(key,units[key],backend,tokens,signature) for key in job['lanes'][lane])
    proof = backend.seal_frozen()
    teacher.close()
    assert proof['frozen_parameters_unchanged'] and proof['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA and not guard
    write(OUT/f'worker_{lane}.json',dict(receipts=receipts,weight=proof,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    p = OUT/'plan.json'
    units = read(p)['units']
    config = OUT/'admission.json'
    if not config.exists():
        state = snapshot()
        cards = sorted((g for g,r in state.items() if 'A800' in r['name'] and int(r['memory.free']) >= 24*1024),
                       key=lambda g:(len(state[g]['jobs']),int(state[g]['utilization.gpu']),-int(state[g]['memory.free']),int(g)))
        assert cards
        lanes = {g:[] for g in cards}
        load = Counter({g:0 for g in cards})
        for key in sorted((k for k,u in units.items() if u),key=lambda k:-len(units[k])):
            g = min(cards,key=load.get)
            lanes[g].append(key)
            load[g] += len(units[key])
        write(config,dict(lanes={k:v for k,v in lanes.items() if v},memory_fraction=.16,plan=sha(p)))
    settings = read(config)
    assert settings['plan'] == sha(p)
    pending = [g for g in settings['lanes'] if not (OUT/f'worker_{g}.json').is_file()]
    state = snapshot()
    assert all(int(state[g]['memory.free']) >= 24*1024 for g in pending)

    def run(g):
        with (OUT/f'worker_{g}.log').open('a') as stream:
            subprocess.run([sys.executable,'-u','-m',__spec__.name,'worker',g],
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=g), stdout=stream,stderr=subprocess.STDOUT,check=True)

    started = perf_counter()
    if pending:
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    receipts = {}
    for g in settings['lanes']:
        done = read(OUT/f'worker_{g}.json')
        assert not done['GT_open_attempts'] and done['weight']['final_parameter_sha256'] == EXPECTED_WEIGHT_SHA
        receipts.update(done['receipts'])
    assert len(receipts) == sum(bool(u) for u in units.values()) and not guard
    assert all(sha(Path(f)) == h for f,h in receipts.items())
    write(OUT/'before_GT.json',dict(receipts=receipts,plan=sha(p),admission=sha(config),
                                  wall=perf_counter()-started,GT_open_attempts=0))
    print('SEALED ALL',len(receipts), 'cards', list(settings['lanes']),flush=True)


def attach(item):
    from scripts.a800_face_proxy_risk import truth
    f,h = item
    path = Path(f)
    data = read(path)
    assert sha(path) == h and not data['GT_open_attempts']
    rows = data['rows']
    head = rows[0]
    target,v = head['target'],head['video']
    labels = truth(gaze.subset_metadata(target,v),target,v)
    for r in rows:
        r['truth'] = [bool(labels[r['q'],col]) for col in r['columns']]
    return rows,data['costs']


def stats(rows, arm):
    actual = np.array([r['truth'][1] for r in rows],dtype=bool)
    p = np.array([r['outputs'][arm]['probability'][1] for r in rows])
    if not len(actual):
        return dict(n=0,positive=0,brier=None,recall=None,auc=None,valid=None)
    npos = int(actual.sum())
    nneg = len(actual)-npos
    auc = float((rankdata(p)[actual].sum()-npos*(npos+1)/2)/(npos*nneg)) if npos and nneg else None
    return dict(n=len(rows),positive=npos,brier=float(np.mean((p-actual)**2)),auc=auc,
                recall=float(np.mean(p[actual]>=.5)) if npos else None,
                valid=float(np.mean([r['outputs'][arm]['top_option'] for r in rows])))


def interval(target, rows, arm):
    if target == 'KITTI-V2' or not rows:
        return None
    scores = defaultdict(lambda: np.zeros(2))
    for r in rows:
        video = archive.recording(r['video']) if target == 'SportsMOT' else r['video']
        y = r['truth'][1]
        a,b = [r['outputs'][k]['probability'][1] for k in (arm,'NOW')]
        scores[video] += [(a-y)**2-(b-y)**2,1.]
    cluster = np.stack(list(scores.values()))
    n = len(cluster)
    draw = np.random.RandomState(0).randint(n,size=(2000,n))
    total = cluster[draw].sum(axis=1)
    return np.quantile(total[:,0]/total[:,1],[.025,.975]).tolist()


def evaluate():
    p = OUT/'before_GT.json'
    seal = read(p)
    assert not seal['GT_open_attempts'] and seal['plan'] == sha(OUT/'plan.json')
    with ProcessPoolExecutor(10) as pool:
        collected = list(pool.map(attach,seal['receipts'].items()))
    rows = [r for group,_ in collected for r in group]
    costs = {a:Counter() for a in ARMS}
    for _,raw in collected:
        for a,cost in raw.items():
            peak = max(cost['peak'],costs[a]['peak'])
            costs[a].update(cost)
            costs[a]['peak'] = peak
    by_target = {}
    table_rows = []
    for target in TARGETS:
        selected = [r for r in rows if r['target']==target]
        slices = {'ALL':selected,
                  'GT_CHANGED':[r for r in selected if r['truth'][0]!=r['truth'][1]],
                  'GT_STABLE':[r for r in selected if r['truth'][0]==r['truth'][1]],
                  'MARGIN_CHANGED':[r for r in selected if r['margin_changes']],
                  'MARGIN_STABLE':[r for r in selected if not r['margin_changes']]}
        slices.update((tag,[r for r in selected if r['family']==tag]) for tag in sorted({r['family'] for r in selected}))
        measures = {}
        for label,group in slices.items():
            measures[label] = {a:dict(stats(group,a),ci=interval(target,group,a) if a!='NOW' else None) for a in ARMS}
            for arm,s in measures[label].items():
                table_rows.append([target,label,arm,s['n'],s['positive'],s['brier'],s['auc'],s['recall'],s['valid'],ci(s['ci'])])
        agree = float(np.mean([(r['outputs']['PAIR']['probability'][1]>=.5)==
                               (r['outputs']['REVERSE']['probability'][1]>=.5) for r in selected])) if selected else None
        by_target[target] = dict(slices=measures,order_agreement=agree,videos=len({r['video'] for r in selected}))
    gates = {}
    for target in TARGETS:
        slices = by_target[target]['slices']
        b,a = [slices['ALL'][k] for k in ('NOW','PAIR')]
        gates[target] = a['n']>0 and a['brier']-b['brier'] <= (.01 if target=='Dance' else -.02)
        if target!='Dance':
            change = slices['GT_CHANGED']
            gates[target] = bool(gates[target] and a['recall'] is not None and a['recall']>=b['recall'] and
                                 change['PAIR']['n']>0 and change['PAIR']['brier']<change['NOW']['brier'])
    result = dict(targets=by_target,gates=gates,promoted=all(gates.values()),costs=costs,
                  directions=Counter(r['direction'] for r in rows),actual_videos=len(seal['receipts']),
                  plan=seal['plan'],seal=sha(p),wall=seal['wall'],GT_open_attempts=0)
    write(PUBLIC/(NAME+'.json'),result)
    doc = ['# 同轨两时刻联合裁决',
           f'共 {len(rows)} 个配对地址，来自 {len(seal["receipts"])} 个方向–视频。生成 GT 打开 0 次，三臂逐址视觉 token 相同。晋级 {result["promoted"]}。',
           table(['目标','切面','方法','地址','当前真匹配','Brier','AUROC','召回','首 token 合规率','较 NOW Brier 的 95% CI'],table_rows),
           table(['目标','物理视频','PAIR 和 REVERSE 当前裁决一致率','晋级门槛'],
                 [[t,r['videos'],r['order_agreement'],gates[t]] for t,r in by_target.items()]),
           table(['方法','前向样本','视觉 token','语言 token','GPU 前向秒','峰值 GiB'],
                 [[a,x['calls'],x['visual'],x['language'],x['forward'],x['peak']/2**30] for a,x in costs.items()]),
           f'GPU 采集墙钟 {seal["wall"]:.2f} 秒。配对抽样 DEV；GT 只用于封存后的匹配。此处是证据比较，未做跟踪名单替换。',
           f'[固定协议]({NAME}_PROTOCOL.md) · [机器结果与封存摘要]({NAME}.json)']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(doc)+'\n')
    print('RESULT', gates, dict(costs), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('lane',nargs='?')
    options = parser.parse_args()
    if options.phase == 'worker':
        worker(options.lane)
    else:
        globals()[options.phase]()
