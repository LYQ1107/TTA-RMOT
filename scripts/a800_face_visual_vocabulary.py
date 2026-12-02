"""Read frozen visual token vocabulary before the model receives referring text."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
from scipy.special import logsumexp
from scipy.stats import rankdata
import torch
from torch.nn import functional as F

from flex_uda.active.foveated_closed_form_core import _V4_COLOR_MAP, _V4_TOP_W, _V4_BOT_W, _V4_VEH_W
from flex_uda.teacher.structure_prompts import chat_inputs
from scripts.a800_face_gaze_head import synthetic
from scripts.a800_face_region_guidance import (
    EXPECTED_WEIGHT_SHA, INPUT, PUBLIC, ROOT, PeripheralFovealTeacher, admit, configure_worker,
    file_sha, generation_guard, read, resize, runtime, sync,
)
from scripts.a800_face_track_allocation import PAIRS, atomic_json

NAME = 'face_visual_vocabulary_20261202'
OUT = INPUT.parent / NAME
COLOR_NAMES = ('white','black','gray','red','blue','green','yellow','brown','purple')
SHAPE_NAMES = ('circle','square','triangle','diamond')
NAMES = COLOR_NAMES + SHAPE_NAMES
SYNONYMS = [(x,) for x in NAMES]
SYNONYMS[2] = ('gray','grey','silver')
REGIONS = ('WHOLE','UPPER','LOWER')
INTERVALS = ((0.,1.),(.16,.55),(.50,.89))
ARMS = ('SRC','VISUAL','CROP','SCENE','RGB','SHAM','TEACHER')
PROTOTYPES = np.array([[231,231,231],[34,34,34],[132,132,132],[195,41,52],
                       [43,84,188],[49,151,75],[217,181,47],[114,74,43],[119,62,156]], dtype=np.uint8)


def atoms(text):
    """Return visible color conditions and abstain on negation or alternatives."""
    words = re.findall('[a-z]+',text.lower().replace('t-shirt','tshirt'))
    if set(words) & {'not','without','except','or'}:
        return []
    car = bool(set(words) & _V4_VEH_W)
    all_over = 'all' in words and not car
    found = []
    for j,word in enumerate(words):
        if word not in _V4_COLOR_MAP:
            continue
        c = _V4_COLOR_MAP[word]
        if all_over:
            found += [(1,c),(2,c)]
            continue
        if car:
            found.append((0,c))
            continue
        after = words[j+1:j+4]
        if after and after[0] in ('and','with','in'):
            # Do not assign a color to the next garment across a new clause.
            after = []
        kind = next((1 if x in _V4_TOP_W else 2 for x in after
                     if x in (_V4_TOP_W|_V4_BOT_W)),0)
        found.append((kind,c))
    return list(dict.fromkeys(found))


def schema(tok):
    groups = []
    for versions in SYNONYMS:
        ids = []
        for word in versions:
            tokens = tok.encode(' '+word,add_special_tokens=False)
            if len(tokens)==1:
                ids.extend(tokens)
        assert ids, versions
        groups.append(ids)
    indices = sorted({i for group in groups for i in group})
    assert sum(map(len,groups))==len(indices)
    return indices, [[indices.index(i) for i in xs] for xs in groups]


def normalized_alias(logits, groups):
    return np.stack([logsumexp(logits[:,a],axis=1)-math.log(len(a)) for a in groups],axis=1)


def family_relative(a):
    result = a.copy()
    for j,k in ((0,len(COLOR_NAMES)),(len(COLOR_NAMES),len(NAMES))):
        block = result[:,j:k]
        block -= logsumexp(block,axis=1,keepdims=True)
    return result


@torch.inference_mode()
def visual(b, images, ids, aliases, suffix='Observe the image.'):
    """Obtain vocab likelihood at every visual token without any referring prompt."""
    proc = chat_inputs(b,images,[suffix]*len(images))
    model = b.model
    body = model.model(**proc,use_cache=False).last_hidden_state
    vis = proc['input_ids']==model.config.image_token_id
    weight = model.lm_head.weight
    context = body[vis]
    idx = torch.as_tensor(ids,device=b.device)
    parts = []
    for block in context.split(128):
        full = F.linear(block,weight).float()
        parts.append((full.index_select(1,idx)-torch.logsumexp(full,dim=1,keepdim=True)).cpu().numpy())
    result = normalized_alias(np.concatenate(parts),aliases)
    merge = b.processor.image_processor.merge_size
    grids = [(int(h)//merge,int(w)//merge) for t,h,w in proc['image_grid_thw'].tolist()]
    assert len(grids)==len(images) and sum(h*w for h,w in grids)==len(result)
    return list(zip(grids,np.split(result,np.cumsum([h*w for h,w in grids])[:-1]),strict=True))


def region_masks(shape, boxes):
    """Select patch centers in each region, falling back to the closest patch."""
    rows,cols = shape
    y,x = np.indices(shape).reshape(2,-1)
    x,y = (x+.5)/cols,(y+.5)/rows
    masks = []
    for x0,y0,x1,y1 in boxes:
        current = []
        for lo,hi in INTERVALS:
            a,b = y0+(y1-y0)*lo,y0+(y1-y0)*hi
            inside = np.flatnonzero((x>=x0)&(x<=x1)&(y>=a)&(y<=b))
            if not len(inside):
                inside = np.array([np.argmin((x-(x0+x1)/2)**2+(y-(a+b)/2)**2)])
            current.append(inside)
        masks.append(current)
    return masks


def pool(array, boxes):
    shape, logp = array
    rel = family_relative(logp)
    masks = region_masks(shape,boxes)
    return np.asarray([[logp[j].max(0) for j in u] for u in masks]), np.asarray([
        [rel[j].max(0) for j in u] for u in masks]), [[len(i) for i in u] for u in masks]


def rgb(images):
    result = []
    palette = cv2.cvtColor(PROTOTYPES[None],cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    for im in images:
        pixels = cv2.cvtColor(np.array(im.resize((48,48),Image.Resampling.BOX)),
                              cv2.COLOR_RGB2LAB).astype(np.float32)
        delta = ((pixels[:,:,None,:]-palette)**2).sum(-1)
        # Continuous nearest-color score prevents ties on very small boxes.
        affinity = np.exp(-delta/1800)
        result.append([affinity[round(a*48):round(b*48)].mean((0,1)) for a,b in INTERVALS])
    return np.asarray(result)


def patches(backend, image, boxes):
    b = np.clip(boxes,0,1)*[image.width,image.height,image.width,image.height]
    size = b[:,2:]-b[:,:2]
    assert (size>0).all()
    return [backend.upstream['crop_with_margin'](image,[*xy,*wh],.20,None,8).resize(
        (320,320), Image.Resampling.BICUBIC) for xy,wh in zip(b[:,:2],size,strict=True)]


def fit_probe(q):
    if not q:
        return None
    return np.asarray(q,dtype=int).T


def evidence(v, predicates):
    region,word = predicates
    # Rank each atom across the current candidates, then take the weakest requirement.
    x = v[:,region,word]
    return rankdata(x,method='average',axis=0).min(1) / max(1,len(v))


def fused(m, decisions):
    n = len(m)
    return rankdata(m,method='average')/n + decisions


def contract():
    assert atoms('white shirt and black pants')==[(1,0),(2,1)]
    assert atoms('silver cars on the left')==[(0,2)]
    assert atoms('dancing person dressed all in black')==[(1,1),(2,1)]
    assert atoms('not wearing red')==[] and atoms('player in blue or yellow')==[]
    assert atoms('the person on the right')==[]
    assert region_masks((2,2),[[0,0,1,1]])[0][0].tolist()==[0,1,2,3]
    assert all(len(i)==1 for i in region_masks((2,2),[[.45,.45,.49,.49]])[0])
    x = np.array([[-1.,-2.,-3.]])
    a = normalized_alias(x,[[0],[1,2]])
    np.testing.assert_allclose(a, [[-1, logsumexp(x[0,1:])-math.log(2)]])
    v = np.arange(26).reshape(2,1,13)
    np.testing.assert_allclose(evidence(v,fit_probe([(0,0),(0,1)])), [.5,1.])
    print('pass: atom grammar, lexical pooling, tiny ROI fallback, and deterministic predicate fusion')


def plan():
    guard = generation_guard()
    path = INPUT/'inputs.json'
    digest = file_sha(path)
    assert read(INPUT/'input_seal.json')['inputs']==digest
    frames = read(path)
    assert len(frames)==198 and sum(len(f['track_ids']) for f in frames)==1904
    counts = Counter()
    for f in frames:
        for q in f['queries']:
            q['atoms'] = atoms(q['text'])
            counts[f['target'],bool(q['atoms'])] += 1
    OUT.mkdir(exist_ok=True,parents=True)
    assert not guard
    atomic_json(OUT/'plan.json',dict(frames=frames,input_sha=digest,GT_open_attempts=len(guard),
                coverage={'/'.join((t,str(ok))):n for (t,ok),n in counts.items()}))
    print(dict(counts),flush=True)


def teacher(tag):
    configure_worker()
    guard = generation_guard()
    client = PeripheralFovealTeacher(ROOT,[],OUT/(tag+'.sqlite'),pf_mode='FACE_V6')
    b = client.backend
    assert b.weight_sha==EXPECTED_WEIGHT_SHA
    ids,aliases = schema(b.processor.tokenizer)
    return guard,client,b,ids,aliases


@torch.inference_mode()
def synthetic_probe(b,ids,aliases):
    hits = np.zeros((2,2),int)
    total = np.zeros(2,int)
    drift = None
    elapsed = sync(b)
    for j,(scene,montage,names) in enumerate(synthetic(118,24)):
        cols = [name.split()[0] for name in names]
        forms = [name.split()[1] for name in names]
        source = [montage.crop((x,0,x+160,320)) for x in (0,160)]
        context = visual(b,[montage,*source],ids,aliases)
        if j==0:
            alt = visual(b,[montage,*source],ids,aliases,'Describe this scene in a single line afterward.')
            drift = max(float(np.abs(a[1]-z[1]).max()) for a,z in zip(context,alt,strict=True))
            assert drift<=.25, drift
        whole = [(0.,0.,.5,1.),(.5,0.,1.,1.)]
        scene_a = pool(context[0],whole)[1][:,0]
        crop_a = np.vstack([pool(x,[(0.,0.,1.,1.)])[1][0,0] for x in context[1:]])
        for mode,probe in enumerate((crop_a,scene_a)):
            for family,p in enumerate((cols,forms)):
                opts,n = (COLOR_NAMES,0) if family==0 else (SHAPE_NAMES,len(COLOR_NAMES))
                correct = np.array([opts.index(w)+n for w in p])
                vals = probe[:,correct]
                hits[mode,family] += int((np.diag(vals)>vals[[1,0],[0,1]]).sum())
        total += 2
    return dict(hits=hits.tolist(),total=total.tolist(),suffix_drift=drift,seconds=sync(b)-elapsed)


def worker(shard):
    guard,client,b,ids,aliases = teacher(f'worker_{shard}')
    receipt_path = OUT/'plan.json'
    rows = []
    start = perf_counter()
    syn = synthetic_probe(b,ids,aliases) if shard==0 else None
    for j,f in enumerate(read(receipt_path)['frames']):
        if j%4!=shard:
            continue
        s = sync(b)
        file = Path(f['image'])
        assert file_sha(file)==f['image_sha'] and int(file.stem)==f['t']
        with Image.open(file) as opened:
            image = opened.convert('RGB')
        boxes = np.clip(np.asarray(f['boxes']),0,1)
        crops = patches(b,image,boxes)
        sheet = resize(image,448)
        view = visual(b,[sheet],ids,aliases)[0]
        scenes_raw, scenes, counts = pool(view,boxes)
        c_raw = []
        c_rel = []
        tokens = np.prod(view[0])
        for k in range(0,len(crops),4):
            for item in visual(b,crops[k:k+4],ids,aliases):
                raw,rel,_ = pool(item,[(0.,0.,1.,1.)])
                c_raw.append(raw[0]); c_rel.append(rel[0]); tokens += np.prod(item[0])
        values = dict(raw=c_raw, relative=c_rel, scene_raw=scenes_raw, scene=scenes, rgb=rgb(crops))
        assert all(np.isfinite(v).all() for v in values.values())
        rows.append(dict(key=j,image=f['image_sha'],t=f['t'],ids=f['track_ids'],
                         methods={k:np.asarray(v).tolist() for k,v in values.items()},
                         scene_regions=counts, visual_tokens=int(tokens),seconds=sync(b)-s))
    assert not guard and rows
    end = b.seal_frozen()
    client.close()
    atomic_json(OUT/f'replies_{shard}.json',dict(rows=rows,plan=file_sha(receipt_path),synthetic=syn,
        lexical_ids=ids,lexical_aliases=aliases,weight=end,GT_open_attempts=len(guard),GPU=os.environ['CUDA_VISIBLE_DEVICES'],
        worker_seconds=perf_counter()-start,peak_bytes=torch.cuda.max_memory_allocated(),cache_hits=0))
    print(shard,len(rows),len([i for x in rows for i in x['ids']]),flush=True)


def run():
    cards,snapshot = admit()
    assert len(cards)>=4
    atomic_json(OUT/'admission.json',dict(cards=cards[:4],snapshot=snapshot,cap=.16))
    def sub(item):
        i,card = item
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_visual_vocabulary','worker',str(i)],
                stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),check=True)
    todo = [(i,c) for i,c in enumerate(cards[:4]) if not (OUT/f'replies_{i}.json').exists()]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(sub,todo))
    plan_sha = file_sha(OUT/'plan.json')
    frames = read(OUT/'plan.json')['frames']
    paths = [OUT/f'replies_{i}.json' for i in range(4)]
    result = []
    for p in paths:
        m = read(p)
        assert not m['GT_open_attempts'] and m['plan']==plan_sha
        result.extend(m['rows'])
    assert len(frames)==len(result) and len({x['key'] for x in result})==len(result)==198
    for row in result:
        f = frames[row['key']]
        assert (row['image'],row['t'],row['ids'])==(f['image_sha'],f['t'],f['track_ids'])
    atomic_json(OUT/'before_GT.json',dict(files={str(p):file_sha(p) for p in [*paths,OUT/'plan.json']},
        frames=len(result),crops=sum(len(x['ids']) for x in result),GT_open_attempts=0))


def top_count(values, ids, k):
    result = np.zeros(len(ids),dtype=bool)
    result[np.lexsort((ids,-values))[:k]] = True
    return result


def compare(table):
    """Primary matched-cardinality contrast, bootstrapped by physical video."""
    targets = sorted({t for p,t in PAIRS.values()})
    draws = {}
    for t in targets:
        vids = sorted(v for u,v in table if u==t)
        rng = np.random.RandomState(0)
        draws[t] = vids,rng.randint(0,len(vids), (2000,len(vids)))
    stats, boot = {},{}
    for j,(direction,(_,t)) in enumerate(PAIRS.items()):
        vids,sub = draws[t]
        xs = np.stack([table[t,v][j] for v in vids])
        vals = xs.sum(0)
        def show(a):
            sel,tp,positive,recover,lost,good,pairs,lists,ceiling,competitive = a
            return dict(selected=int(sel),tp=int(tp),positive=int(positive),recovered=int(recover),
                        lost=int(lost),pairs=int(pairs),lists=int(lists),
                        competitive_lists=int(competitive),oracle_max_TP_same_count=int(ceiling),
                        precision=tp/sel if sel else None,
                        recall=tp/positive if positive else None,auc=good/pairs if pairs else None)
        scores = {m:show(vals[i]) for i,m in enumerate(ARMS)}
        bst = xs[sub].sum(1)
        with np.errstate(divide='ignore',invalid='ignore'):
            bp = bst[:,:,1]/bst[:,:,0]
            # Compare only runs with the same selected row count at every list.
            contrast = {m:bp[:,ARMS.index('CROP')]-bp[:,ARMS.index(m)]
                        for m in ('SRC','RGB','SHAM','TEACHER')}
        boot[direction] = contrast
        cmp = {}
        for m,bs in contrast.items():
            valid = bs[np.isfinite(bs)]
            a,b = scores['CROP']['precision'], scores[m]['precision']
            cmp[m] = dict(delta=a-b if a is not None and b is not None else None,
                          ci=np.quantile(valid,[.025,.975]).tolist() if len(vids)>4 and len(valid) else None)
        stats[direction] = dict(metrics=scores,contrasts=cmp,videos=len(vids))
    macro = {}
    for control in ('SRC','RGB','SHAM','TEACHER'):
        runs = np.stack([boot[d][control] for d in PAIRS])
        avg = runs.mean(0)
        delta = [stats[d]['contrasts'][control]['delta'] for d in PAIRS]
        macro[control] = dict(delta=float(np.mean(delta)) if None not in delta else None,
                              ci=np.quantile(avg[np.isfinite(avg)],[.025,.975]).tolist()
                              if np.isfinite(avg).any() else None)
    return dict(directions=stats,macro=macro)


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs
    sealed = OUT/'before_GT.json'
    pin = read(sealed)
    assert not pin['GT_open_attempts'] and pin['frames']==198 and pin['crops']==1904
    for path,h in pin['files'].items():
        assert file_sha(Path(path))==h
    registry = {x['list_id']:x for x in runtime()}
    plan_ = read(OUT/'plan.json')
    frames = plan_['frames']
    n_method = len(ARMS)
    def array():
        return np.zeros((len(PAIRS),n_method,10))
    stats = {p:defaultdict(array) for p in ('SUPPORTED','ALL','ORACLE_MATCHED_COUNT')}
    cost = Counter()
    annotations, workers = {},[]
    syn = None
    for shard in range(4):
        response = read(OUT/f'replies_{shard}.json')
        workers.append({k:v for k,v in response.items() if k!='rows'})
        if response['synthetic']:
            syn = response['synthetic']
        for r in response['rows']:
            frame = frames[r['key']]
            target,video = frame['target'],frame['video']
            ids = np.asarray(r['ids'])
            region = np.asarray(r['scene_regions'])
            cost.update(crops=len(ids),seconds=r['seconds'],visual_tokens=r['visual_tokens'],
                        single_scene_token=int((region[:,0]==1).sum()))
            data = {m:np.asarray(d) for m,d in r['methods'].items()}
            for q in frame['queries']:
                raw = registry[q['id']]
                assert raw['track_ids']==r['ids'] and raw['frame']==frame['frame']
                key = target,video,q['query']
                if key not in annotations:
                    annotations[key] = load_eval_gt(gt_root(target),video,q['query'])
                mot = np.asarray(raw['boxes'],float)
                mot[:,2:] += mot[:,:2]
                expected = annotations[key].get(raw['frame'],[])
                matching = matched_pairs(overlaps(mot,[b for _,b in expected]),list(range(len(mot))))
                y = np.isin(np.arange(len(ids)),list(matching))
                eligible = fit_probe(q['atoms'])
                yes = np.asarray(raw['probabilities']['TEACHER_CROP'],float)
                mix = y.sum()*((~y).sum())
                for j,(direction,(model,t)) in enumerate(PAIRS.items()):
                    if t!=target:
                        continue
                    src = np.asarray(raw['margins'][model],float)
                    n = len(src)
                    k = int((src>0).sum())
                    ref = src>0
                    scores = {a:src for a in ARMS}
                    if eligible is not None:
                        evidence_crop = evidence(data['relative'],eligible)
                        shifted = np.empty_like(evidence_crop)
                        sorted_ids = np.argsort(ids)
                        shifted[sorted_ids] = np.roll(evidence_crop[sorted_ids],1)
                        # Fusion ranks are unaffected by class-specific constants.
                        scores.update(VISUAL=evidence(data['raw'],eligible),
                            CROP=fused(src,evidence_crop), SCENE=fused(src,evidence(data['scene'],eligible)),
                            RGB=fused(src,evidence(data['rgb'],eligible)), SHAM=fused(src,shifted),
                            TEACHER=fused(src,rankdata(yes)/n))
                    oracle_count = int(y.sum())
                    oracle_src = top_count(src,ids,oracle_count) if eligible is not None else None
                    for m,index in zip(ARMS,range(n_method),strict=True):
                        val = scores[m]
                        if k==0 or k==n:
                            keep = ref.copy()
                        else:
                            keep = top_count(val,ids,k)
                        assert keep.sum()==k and (m!='SRC' or (keep==ref).all())
                        d = val[y,None]-val[None,~y]
                        good = (d>0).sum()+.5*(d==0).sum()
                        s = np.asarray([k,(keep&y).sum(),y.sum(),(keep&y&~ref).sum(),
                                     (ref&y&~keep).sum(),good,mix,1,min(k,y.sum()),int(0<k<n)])
                        stats['ALL'][target,video][j,index] += s
                        if eligible is not None:
                            stats['SUPPORTED'][target,video][j,index] += s
                            diagnostic = top_count(val,ids,oracle_count)
                            assert diagnostic.sum()==oracle_count
                            stats['ORACLE_MATCHED_COUNT'][target,video][j,index] += [
                                oracle_count,(diagnostic&y).sum(),oracle_count,(diagnostic&y&~oracle_src).sum(),
                                (oracle_src&y&~diagnostic).sum(),good,mix,1,oracle_count,int(0<oracle_count<n)]

    metrics = {scope:compare(group) for scope,group in stats.items()}
    focus = metrics['SUPPORTED']
    c = focus['macro']
    winning = sum(all(stat['contrasts'][m]['delta']>0 for m in ('SRC','RGB','SHAM'))
                  for stat in focus['directions'].values())
    syn_pass = min(syn['hits'][0])>=34
    real_pass = winning>=4 and c['SRC']['delta']>=.03 and all(
        c[m]['ci'] is not None and c[m]['ci'][0]>0 for m in ('SRC','RGB','SHAM'))
    output = dict(metrics=metrics,promotion=bool(syn_pass and real_pass),synthetic=syn,
        synthetic_pass=bool(syn_pass),real_pass=bool(real_pass),winning_directions=int(winning),
        workers=workers,cost=cost,seal=pin,seal_sha=file_sha(sealed),plan_counts=plan_['coverage'],
        generation_GT_open_attempts=0)
    atomic_json(PUBLIC/(NAME+'.json'),output)
    print(json.dumps(dict(synthetic=syn,passes=[bool(syn_pass),bool(real_pass)],winning=winning,macro=c),indent=2))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('command',choices=['contract','plan','run','worker','evaluate'])
    parser.add_argument('shard',type=int,nargs='?')
    args = parser.parse_args()
    if args.command=='worker':
        worker(args.shard)
    else:
        globals()[args.command]()
