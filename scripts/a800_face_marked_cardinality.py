"""Measure the frozen teacher's count of marked MOT identities at equal visual cost."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.special import softmax

from scripts import a800_face_kitti_reference_line as ref
from scripts import a800_face_kitti_spatial_scope as source
from scripts.a800_face_measurement_tables import PUBLIC, ci, table

NAME = 'face_marked_cardinality_20261204'
OUT = ref.OUT.with_name(NAME)
REPORT = PUBLIC/NAME
PROTOCOL = REPORT.with_name(NAME+'_PROTOCOL.md')
INPUT = source.source.official_parent.OUT/'comparison_plan.json'
ARMS = ('SCENE','FOVEA_NOW','FOVEA_TIME')
gaze,read,sha,write = ref.gaze,ref.read,ref.sha,ref.write
MOD = 'scripts.a800_face_marked_cardinality'
TARGETS = {'KITTI-V2':('C2','C5'),'SportsMOT':('C3','C4'),'Dance':('C1','C6')}
HORIZON = {'KITTI-V2':3,'SportsMOT':8,'Dance':6}
CANVAS = (504,392)
MARKS = 'ABCDEFGHIJKLM'


def fingerprint(*parts):
    return sha256('/'.join(map(str,parts)).encode()).hexdigest()


def recording(t,v):
    return v.rsplit('_c',1)[0] if t=='SportsMOT' else v


def family(sentence):
    text = sentence.lower()
    side = bool(re.search(r'\b(?:left|right|center|centre)\b',text))
    moving = bool(re.search(r'\b(?:moving|stationary|parked|standing|walking|direction|driving|running)\b',text))
    colour = bool(re.search(r'\b(?:black|white|blue|red|green|grey|gray|silver|yellow|brown|purple|dark|light)\b',text))
    role = bool(re.search(r'\b(?:referee|goalkeeper|goalie|libero|coach)\b',text))
    names = [k for k,b in zip(('side','motion','color','role'),(side,moving,colour,role),strict=True) if b]
    return '+'.join(names) if names else 'other'


def panel_plan(target, video, bank, queries):
    obs = np.asarray(bank['observations'])
    frames = gaze.by_frame(obs)
    eligible = {f:ix for f,ix in frames.items() if 2<=len(ix)<=12}
    addresses = set(map(tuple,obs))
    intervals = np.linspace(obs[0,0],obs[-1,0]+1,13)
    rows = []
    used = []
    for start,end in zip(intervals[:-1],intervals[1:],strict=True):
        options = [f for f in eligible if start<=f<end]
        if not options:
            continue
        t = int(min(options,key=lambda f:(abs(f-(start+end)/2),f)))
        used.append(t)
        order = sorted(queries,key=lambda q:fingerprint(video,t,q['query_id']))
        if len(order)>1:
            first = family(order[0]['query_text'])
            second = next((q for q in order[1:] if family(q['query_text'])!=first),order[1])
            order = [order[0],second]
        tracks = sorted(map(int,obs[eligible[t],1]))
        past = t-HORIZON[target]
        history = [k for k in tracks if all((i,k) in addresses for i in range(past,t+1))]
        for q in order:
            kind = family(q['query_text'])
            permutation = np.random.RandomState(int(fingerprint(video,t,q['query_id'],'count')[:8],16)).permutation(len(tracks)+1)
            rows.append(dict(frame=t,tracks=tracks,history=history,past=past,query=q['query_id'],
                             text=q['query_text'],family=kind,choices=permutation.tolist()))
    assert len(set((r['frame'],r['query']) for r in rows))==len(rows)
    return rows,dict(frames=len(frames),eligible=len(eligible),samples=len(used),empty_intervals=12-len(used))


def plan():
    guard = gaze.generation_guard()
    contract()
    pairs = defaultdict(dict)
    for r in read(INPUT)['rows']:
        c = r['case']
        pairs[c['target'],c['evaluated_video']][c['pair']] = r
    selected = []
    for target,ds in TARGETS.items():
        groups = defaultdict(list)
        for t,v in pairs:
            if t==target:
                groups[recording(t,v)].append(v)
        keys = sorted(groups,key=lambda v:fingerprint(target,v))
        if target!='KITTI-V2':
            keys = keys[:(8 if target=='SportsMOT' else 4)]
        for group in keys:
            v = min(groups[group],key=lambda s:fingerprint(target,group,s))
            selected.append((target,v,ds))
    assert len(selected)==16
    cases = {}
    for target,v,ds in selected:
        original = pairs[target,v]
        job = original[ds[0]]
        c = job['case']
        q = Path(c['temporal_queries'])
        assert sha(q)==c['temporal_queries_sha256']
        md = gaze.subset_metadata(target,v)
        bank = md['videos'][v]
        entries = read(q)['queries']
        assert [e['query_id'] for e in entries]==[e['expression_id'] for e in md['episodes']]
        rows,counts = panel_plan(target,v,bank,entries)
        case = {}
        for d in ds:
            a = original[d]
            pred = Path(a['formal']['folder'])/'predictions_seal.json'
            assert sha(pred)==a['formal_sha']
            case[d] = dict(task=a['formal'],sha=a['formal_sha'])
        cases[target+'/'+v] = dict(rows=rows,survey=counts,query_file=str(q),query_sha=sha(q),
                                   references=case,tracker_sha=fingerprint(*bank['lines']))
    assert not guard
    write(OUT/'plan.json',dict(cases=cases,protocol=sha(PROTOCOL),source={str(INPUT):sha(INPUT)},GT_open_attempts=0))
    print('PLAN',{k:(len(v['rows']),v['survey']['eligible']) for k,v in cases.items()},flush=True)


def panel(im, size):
    patch = ImageOps.contain(im,size)
    board = Image.new('RGB',size,(19,19,19))
    offset = ((size[0]-patch.width)//2,(size[1]-patch.height)//2)
    board.paste(patch,offset)
    return board,offset,(patch.width/im.width,patch.height/im.height)


def crop(im, xywh):
    x,y,w,h = xywh
    return im.crop((max(0,int(x)),max(0,int(y)),min(im.width,max(1,int(np.ceil(x+w)))),
                    min(im.height,max(1,int(np.ceil(y+h))))))


def render(arm, row, now, earlier, boxes):
    f,past = row['frame'],row['past']
    scope = (CANVAS[0],CANVAS[1] if arm=='SCENE' else 196)
    scene,offset,scale = panel(now,scope)
    draw = ImageDraw.Draw(scene)
    trail = (207,222,233)
    def pos(x,y):
        return round(offset[0]+scale[0]*x),round(offset[1]+scale[1]*y)
    for i,k in enumerate(row['tracks']):
        x,y,w,h = boxes[f,k]
        if k in row['history']:
            points = [pos(a+c/2,b+d) for a,b,c,d in (boxes[t,k] for t in range(past,f+1))]
            draw.line(points,fill=trail,width=1)
        left,top = pos(x,y)
        right,bottom = pos(x+w,y+h)
        draw.rectangle((left,top,right,bottom),outline='white',width=1)
        draw.text((left,max(0,top-11)),MARKS[i],fill='white',stroke_width=1,stroke_fill='black')
    if arm=='SCENE':
        return scene
    out = Image.new('RGB',CANVAS,(18,18,18))
    out.paste(scene,(0,0))
    paint = ImageDraw.Draw(out)
    for i,k in enumerate(row['tracks']):
        x,y = (i%4)*126,196+(i//4)*65
        label_height = 12
        paint.text((x+2,y),MARKS[i],fill='white')
        current = crop(now,boxes[f,k])
        if arm=='FOVEA_NOW':
            tile,*_ = panel(current,(122,51))
            out.paste(tile,(x+2,y+label_height))
        else:
            if k in row['history']:
                tile,*_ = panel(crop(earlier,boxes[past,k]),(60,51))
                out.paste(tile,(x+2,y+label_height))
            tile,*_ = panel(current,(60,51))
            out.paste(tile,(x+64,y+label_height))
    return out


def question(row,arm):
    n = len(row['tracks'])
    detail = {'SCENE':'The full panel is the current scene.',
              'FOVEA_NOW':'The top is the current scene. Below are current closeups of the same marked objects.',
              'FOVEA_TIME':'The top is the current scene. Each tile below shows an earlier view on the left and the current closeup on the right.'}[arm]
    options = ' '.join(f'{letter}: {i}.' for letter,i in zip(MARKS,row['choices'],strict=False))
    return (f'{detail} In the current scene count distinct objects marked with white boxes A through {MARKS[n-1]} '
            f'that match the referring phrase: "{row["text"]}". Unmarked objects do not count. Different views '
            f'of the same letter still represent one object. Count only matches, so zero is possible. '
            f'{options} Reply with one answer letter only.')


def distribution(logits, permutation):
    prob = np.zeros(len(permutation),float)
    prob[permutation] = softmax(np.asarray(logits[:len(prob)],float))
    return prob


def contract():
    row = dict(frame=3,past=0,tracks=[4,9],history=[4],text='the car',choices=[1,0,2])
    boxes = {(t,k):(12+t,14,20,18) for t in range(4) for k in (4,9)}
    image = Image.new('RGB',(80,60),'grey')
    boards = [render(a,row,image,image,boxes) for a in ARMS]
    assert all(a.size==CANVAS for a in boards) and len(set(a.tobytes() for a in boards))==3
    assert distribution([5.,1.,0.],row['choices']).argmax()==1 and '0.' in question(row,'SCENE')
    assert 0<=row['past']<row['frame'] and 'the car' in question(row,'FOVEA_TIME')
    print('PASS matched pixel budget, cyclic count labels, and causal render',flush=True)


def observe(backend):
    import torch

    ids = [backend.processor.tokenizer.encode(x,add_special_tokens=False) for x in MARKS]
    assert all(len(i)==1 for i in ids) and len({tuple(i) for i in ids})==len(MARKS)
    chosen = [i[0] for i in ids]
    def read_logits(module,args,kw,response):
        logits = response.logits[:,-1,:].detach().float()
        subset = logits[:,chosen]
        normal = torch.logsumexp(logits,dim=1)
        for rec,a,b in zip(backend.capture,subset.cpu().tolist(),normal.cpu().tolist(),strict=True):
            rec.update(label_logits=a,vocab_logsumexp=b)
    return backend.model.register_forward_hook(read_logits,with_kwargs=True)


def worker(case_keys):
    from scripts.a800_face_causal_pareto_kd import configure
    from flex_uda.teacher.decompose_inputs import images_sha

    guard = gaze.generation_guard()
    configure()
    planfile = OUT/'plan.json'
    master = read(planfile)
    assert master['protocol']==sha(PROTOCOL) and not master['GT_open_attempts']
    raw = ref.full.run.raw
    start = perf_counter()
    completed = []
    with TemporaryDirectory(dir='/dev/shm',prefix='tta-count-') as tmp:
        teacher = raw.IncrementalTeacher(ref.full.run.cold.kd.ROOT,[],Path(tmp)/'answers.sqlite',pf_mode='FACE_V6')
        handle = observe(teacher.backend)
        try:
            for key in case_keys:
                target,v = key.split('/')
                case = master['cases'][key]
                md = gaze.subset_metadata(target,v)
                bank = md['videos'][v]
                assert fingerprint(*bank['lines'])==case['tracker_sha']
                assert sha(Path(case['query_file']))==case['query_sha']
                root = OUT/'units'/key
                if not case['rows']:
                    continue
                records = []
                spend = {arm:Counter() for arm in ARMS}
                imgroot = Path(bank['image_root'])
                ext = '.jpg' if target=='SportsMOT' else '.png'
                boxes = {tuple(x):tuple(map(float,r.split(',')[2:6])) for x,r in zip(bank['observations'],bank['lines'],strict=True)}
                for offset in range(0,len(case['rows']),4):
                    rows = case['rows'][offset:offset+4]
                    imgs = {}
                    for f in {r['frame'] for r in rows}|{r['past'] for r in rows if r['history']}:
                        with Image.open(imgroot/f'{f:06d}{ext}') as image:
                            imgs[f] = image.convert('RGB')
                    motion = [dict(r, causal_frames=sorted({r['frame']} | (set(range(r['past'],r['frame']+1)) if r['history'] else set())),
                                   answers={}) for r in rows]
                    for arm in ARMS:
                        t0 = perf_counter()
                        board = [[render(arm,r,imgs[r['frame']],imgs.get(r['past']),boxes)] for r in rows]
                        prompts = [question(r,arm) for r in rows]
                        answers = teacher.backend.forward(board,prompts)
                        assert len({a['visual_tokens'] for a in answers})==1
                        assert all(a['visual_tokens']>0 and a['frozen_weight_sha256']==raw.visual.EXPECTED_WEIGHT_SHA for a in answers)
                        for r,img,p,a,dst in zip(rows,board,prompts,answers,motion,strict=True):
                            assert max(dst['causal_frames'])<=r['frame']
                            assert all(b['visual']==a['visual_tokens'] for b in dst['answers'].values())
                            n = len(r['choices'])
                            logits = a['label_logits']
                            prob = distribution(logits,r['choices'])
                            mass = float(np.exp(np.asarray(logits[:n])-a['vocab_logsumexp']).sum())
                            dst['answers'][arm] = dict(logits=logits[:n], probability=prob.tolist(),legal_mass=mass,
                                 top_token=a['top_token'],visual=a['visual_tokens'],language=a['language_tokens'],
                                 pixel_sha=images_sha(img),prompt_sha=fingerprint(p))
                        spend[arm].update(calls=len(rows),visual_tokens=sum(a['visual_tokens'] for a in answers),
                            language_tokens=sum(a['language_tokens'] for a in answers),
                            forward=answers[0]['batch_forward_seconds'],wall=perf_counter()-t0)
                        spend[arm]['peak_bytes'] = max(spend[arm]['peak_bytes'],answers[0]['allocated_peak_bytes'])
                    records.extend(motion)
                assert len(records)==len(case['rows']) and not guard
                file = root/'answers.json'
                write(file,records)
                completed.append((root,len(records),spend))
                print('FORWARDED',key,len(records),records[0]['answers']['SCENE']['visual'],'visual tokens per answer',flush=True)
        finally:
            handle.remove()
        frozen = teacher.backend.seal_frozen()
        frozen.update(teacher.close())
        assert not guard and not frozen['cache_hits'] and frozen['backend_unmodified']
        for root,n,spend in completed:
            write(root/'sealed.json',dict(plan=sha(planfile),answers=sha(root/'answers.json'),rows=n,spend=spend,
                  teacher=frozen,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                  worker_wall=perf_counter()-start,GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    t0 = perf_counter()
    path = OUT/'plan.json'
    master = read(path)
    assert sha(PROTOCOL)==master['protocol'] and not master['GT_open_attempts']
    existing = [k for k,v in master['cases'].items() if v['rows'] and (OUT/'units'/k/'sealed.json').exists()]
    pending = [k for k,v in master['cases'].items() if v['rows'] and k not in existing]
    devices,snapshot = gaze.admit()
    assert devices
    pending.sort(key=lambda k:-len(master['cases'][k]['rows']))
    loads = {gpu:[] for gpu in devices[:len(pending)]}
    for k in pending:
        gpu = min(loads,key=lambda g:sum(len(master['cases'][s]['rows']) for s in loads[g]))
        loads[gpu].append(k)
    write(OUT/'admission.json',dict(assignments=loads,snapshot=snapshot,plan=sha(path)))
    def run(item):
        gpu,cases = item
        with (OUT/f'worker_{gpu}.log').open('a') as log:
            subprocess.run([sys.executable,'-u','-m',MOD,'worker',*cases],
                 env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)
    if loads:
        with ThreadPoolExecutor(len(loads)) as pool:
            list(pool.map(run,loads.items()))
    units = {}
    for key,case in master['cases'].items():
        if not case['rows']:
            continue
        f = OUT/'units'/key/'sealed.json'
        r = read(f)
        assert not r['GT_open_attempts'] and r['plan']==sha(path) and r['rows']==len(case['rows'])
        assert r['answers']==sha(f.with_name('answers.json'))
        units[key] = sha(f)
    assert not guard
    write(OUT/'before_GT.json',dict(plan=sha(path),units=units,wall=perf_counter()-t0,
         presealed=existing,GT_open_attempts=0))


def f1(k, labels):
    n = int(labels.sum())+k
    return float(2*labels[:k].sum()/n) if n else 1.


def measure(estimate,prob,truth,n,ordinals):
    return [abs(estimate-truth),int(estimate==truth),int(not truth and bool(estimate)),
            int(bool(truth) and not estimate),
            float((prob[0]-float(truth==0))**2),
            float(np.square(np.cumsum(prob)[:-1]-(np.arange(n)>=truth)).mean()),
            *[f1(estimate,p) for p in ordinals]]


def offline(key,case,r):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_token_attention_report import load_eval_gt
    from scripts.a800_face_proxy_risk import truth

    target,v = key.split('/')
    md = gaze.subset_metadata(target,v)
    obs = md['videos'][v]['observations']
    ids = {tuple(k):i for i,k in enumerate(obs)}
    qids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    y = truth(md,target,v)
    native = {}
    margins = {}
    ds = TARGETS[target]
    for d in ds:
        pin = case['references'][d]
        f = Path(pin['task']['folder'])
        assert sha(f/'predictions_seal.json')==pin['sha']
        native[d] = gaze.mask_from_seal(f,md)
        original = gaze.margin_bank(target,gaze.PAIRS[d][0])
        margins[d] = np.stack([original[q['start']:q['stop']] for q in gaze.metadata(target)['episodes'] if q['video_id']==v])
        assert margins[d].shape==native[d].shape
    gts = {}
    raw = []
    for e in r:
        q = e['query']
        if q not in gts:
            gts[q] = load_eval_gt(gt_root(target),v,q)
        f,tr = e['frame'],e['tracks']
        idx = [ids[f,k] for k in tr]
        qi = qids[q]
        truth_match = y[qi,idx]
        k = int(truth_match.sum())
        g = len(gts[q].get(f+(target=='KITTI-V2'),()))
        assert k<=g
        n = len(tr)
        ranks = [np.lexsort((tr,-margins[d][qi,idx],~native[d][qi,idx])) for d in ds]
        ordinals = [truth_match[o] for o in ranks]
        methods = {}
        predicted = {}
        for arm,x in e['answers'].items():
            p = np.asarray(x['probability'])
            assert np.asarray(p).shape==(n+1,) and abs(p.sum()-1)<1e-10
            predicted[arm] = int(np.searchsorted(np.cumsum(p),.5))
            methods[arm] = measure(predicted[arm],p,k,n,ordinals)
        original = {d:int(native[d][qi,idx].sum()) for d in ds}
        for d,count in original.items():
            p = np.eye(n+1)[count]
            methods[d] = measure(count,p,k,n,ordinals)
        raw.append(dict(target=target,video=v,group=recording(target,v),family=e['family'],frame=f,query=q,
                       candidates=n,matched_count=k,official_count=g,has_history=len(e['history']),
                       measured=predicted,original=original,metrics=methods))
    return raw


def uncertainty(rows,arm,b):
    n = len(set(r['group'] for r in rows))
    if rows[0]['target']=='KITTI-V2':
        return None
    groups, ix = np.unique([r['group'] for r in rows], return_inverse=True)
    raw = np.asarray([np.array(r['metrics'][arm])-r['metrics'][b] for r in rows])
    values = np.zeros((len(groups),raw.shape[1]))
    np.add.at(values,ix,raw)
    sizes = np.bincount(ix)
    draw = np.random.RandomState(0).randint(n,size=(2000,n))
    return np.quantile(values[draw].sum(1)/sizes[draw].sum(1)[:,None],[.025,.975],axis=0).T.tolist()


def assess():
    started = perf_counter()
    master = read(OUT/'plan.json')
    p = OUT/'before_GT.json'
    src = read(p)
    assert src['plan']==sha(OUT/'plan.json') and not src['GT_open_attempts']
    raw,costs = [],{}
    for key,h in sorted(src['units'].items()):
        f = OUT/'units'/key/'sealed.json'
        assert sha(f)==h
        r = read(f)
        assert r['answers']==sha(f.with_name('answers.json')) and not r['GT_open_attempts']
        raw.extend(offline(key,master['cases'][key],read(f.with_name('answers.json'))))
        costs[key] = dict(cost=r['spend'],gpu=r['physical_gpu'],worker_wall=r['worker_wall'])
    totals,gate,scores,comparisons = {},{},{},[]
    for target,ds in TARGETS.items():
        rows = [r for r in raw if r['target']==target]
        assert rows
        scores[target] = {arm:np.mean([r['metrics'][arm] for r in rows],axis=0).tolist() for arm in (*ARMS,*ds)}
        totals[target] = [len(rows),sum(r['official_count']>r['matched_count'] for r in rows),
                          sum(r['has_history'] for r in rows),sum(r['candidates'] for r in rows)]
        s = scores[target]
        gate[target] = {}
        for arm in ARMS[1:]:
            refs = ('SCENE',*ds) if arm=='FOVEA_NOW' else ('SCENE','FOVEA_NOW',*ds)
            passed = True
            for b in refs:
                delta = np.array(s[arm])-s[b]
                bands = uncertainty(rows,arm,b)
                comparisons.append(dict(target=target,arm=arm,control=b,delta=delta.tolist(),ci95=bands))
                passed &= bool(delta[0]<=-.20 and all(delta[j]>=0 for j in (6,7)))
            gate[target][arm] = passed
    r = dict(source=sha(p),costs=costs,summary=scores,totals=totals,gates=gate,comparisons=comparisons,
             lists=raw,time=perf_counter()-started,generation_GT_open_attempts=0)
    write(REPORT.with_suffix('.json'),r)
    tab = [[t,a,*x] for t,group in scores.items() for a,x in group.items()]
    diffs = [[c['target'],c['arm'],c['control'],c['delta'][0],ci(c['ci95'][0] if c['ci95'] else None),
              *c['delta'][-2:]] for c in comparisons]
    gpu = sorted({v['gpu'] for v in costs.values()})
    waves = Counter()
    for v in costs.values():
        for arm,w in v['cost'].items():
            for k in ('calls','visual_tokens','language_tokens','forward','wall'):
                waves[arm,k] += w[k]
    sections = ['# 冻结 Qwen 的标记候选计数',
        f'晋级 {gate}。所有名单的三臂均真实推理，使用完全相同视觉 token。GT 只在封存后独立读取。'
        '本轮是候选列表数量诊断，未生成完整跟踪输出。',
        table(['域','方法','人数 MAE','人数全对率','零目标误报占全部','非零漏报占全部','零值 Brier','数量 RPS',
               '第一方向固定排序 F1','第二方向固定排序 F1'],tab),
        table(['域','方法','控制','MAE 差','MAE 95% 区间','第一方向 F1 差','第二方向 F1 差'],diffs),
        table(['域','名单数','有额外未匹配 GT 的名单','有连续历史候选数','候选总数'],[[t,*x] for t,x in totals.items()]),
        table(['方法','实际前向样本','视觉 token','语言 token','GPU 前向累加秒','调用累加墙钟秒'],
              [[a,*[waves[a,k] for k in ('calls','visual_tokens','language_tokens','forward','wall')]] for a in ARMS]),
        f'A800 使用 {gpu}，已封存的烟测单元为 {src.get("presealed",[])}，其余并行封存墙钟 {src["wall"]:.2f} 秒。'
        '教师固定权重、零缓存、生成 GT、未来帧均已审计。'
        f'批次上限 4，固定参考为 {TARGETS}。成本不等同于完整系统的端到端速度。',
        f'[预登记]({PROTOCOL.name}) · [机器表及名单]({REPORT.name}.json)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(sections)+'\n',encoding='utf-8')
    print(gate,[[t,a,round(s[0],4)] for t,m in scores.items() for a,s in m.items()],flush=True)


def diagnose():
    p = OUT/'before_GT.json'
    receipt = read(p)
    file = REPORT.with_suffix('.json')
    result = read(file)
    assert result['source']==sha(p) and not receipt['GT_open_attempts']
    paid = {}
    for key,pin in receipt['units'].items():
        folder = OUT/'units'/key
        assert sha(folder/'sealed.json')==pin
        proof = read(folder/'sealed.json')
        f = folder/'answers.json'
        assert sha(f)==proof['answers'] and not proof['GT_open_attempts']
        paid.update({(key,e['frame'],e['query']):e for e in read(f)})
    assert len(paid)==len(result['lists'])
    distribution_rows, oracle_rows = [],[]
    for target,ds in TARGETS.items():
        rows = [r for r in result['lists'] if r['target']==target]
        cases = [paid[target+'/'+r['video'],r['frame'],r['query']] for r in rows]
        matched = np.array([r['matched_count'] for r in rows])
        for arm in ARMS:
            estimates = np.array([r['measured'][arm] for r in rows])
            answer = [e['answers'][arm] for e in cases]
            high = np.mean([a['top_token'] in MARKS[:len(e['choices'])] for a,e in zip(answer,cases,strict=True)])
            mass = np.mean([a['legal_mass'] for a in answer])
            error = estimates-matched
            positives = int((matched>0).sum())
            empty = len(matched)-positives
            distribution_rows.append([target,arm,len(rows),float(error.mean()),int((error>0).sum()),
                int((error<0).sum()),int(((error>0)&(matched==0)).sum()),empty,high,mass])
        for d in ds:
            orig = np.array([r['original'][d] for r in rows])
            old_error = np.abs(orig-matched)
            new_error = np.abs(np.array([r['measured']['FOVEA_NOW'] for r in rows])-matched)
            oracle_rows.append([target,d,float(old_error.mean()),float(new_error.mean()),
                float(np.minimum(old_error,new_error).mean()),int((new_error<old_error).sum()),
                int((new_error>old_error).sum())])
    result['diagnosis'] = dict(signed_error=distribution_rows,oracle_choose_lists=oracle_rows)
    write(file,result)
    report = REPORT.with_suffix('.md')
    title = '## 计数偏差、答案质量与错误互补'
    report.write_text(report.read_text().split(title)[0]+'\n'+title+'\n\n'+
        table(['域','方法','名单','有符号人数误差','多数名单','少数名单','空名单误报','空名单总数',
               '最高 token 为合法字母','合法选项总概率'],distribution_rows)+'\n\n'+
        '【ORACLE，仅诊断】每个名单在原人数和 FOVEA_NOW 之间事后任选。此为现有两个实际人数在这批名单上的 MAE 下限。\n\n'+
        table(['域','原人数方向','原 MAE','FOVEA_NOW MAE','任选 MAE 下限','FOVEA_NOW 更准次数','FOVEA_NOW 更差次数'],oracle_rows)+'\n',
        encoding='utf-8')
    print(distribution_rows,oracle_rows,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','plan','worker','launch','assess','diagnose'))
    parser.add_argument('cases',nargs='*')
    args = parser.parse_args()
    worker(args.cases) if args.stage=='worker' else globals()[args.stage]()
