"""Counterfactual selection of frozen Qwen heads for paired identity evidence."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.special import expit
import torch

from flex_uda.teacher.visual_prefix import readout, token_sha
from scripts import a800_face_region_guidance as previous

OUT = previous.OUT.parent/'face_gaze_head_20261202'
PUBLIC = previous.PUBLIC
NAME = OUT.name
ARMS = ('BASE', 'FOCUS', 'WRONG', 'SHAM')
SHAPES = ('circle', 'square', 'triangle', 'diamond')
COLORS = {'red': (220, 49, 44), 'green': (58, 199, 81), 'blue': (45, 115, 231), 'yellow': (241, 218, 41)}
STRENGTH = 3.


def canvas(left, right):
    result = Image.new('RGB', (320,320), (106,106,106))
    for i, im in enumerate((left, right)):
        p = ImageOps.contain(im, (156, 312), Image.Resampling.BICUBIC)
        result.paste(p, (i*160+(160-p.width)//2, (320-p.height)//2))
    return result


def grid_panels(rows, cols):
    raster = np.arange(rows*cols).reshape(rows, cols)
    # Discard the central column for an odd number of columns.
    return np.stack([raster[:, :cols//2].ravel(), raster[:, cols-cols//2:].ravel()])


def allowed_mask(valid):
    seq = valid.shape[1]
    order = torch.arange(seq, device=valid.device)
    good = valid[:, None, None, :] & (order[None,:,None] >= order[None,None,:])[:,None]
    return torch.where(good, 0., torch.finfo(torch.bfloat16).min).to(torch.bfloat16)


def head_mask(base, panels, head_ids, count, destination, strength):
    """Change post-image text queries only, preserving padding and causal keys."""
    n, _, length, _ = base.shape
    if not head_ids:
        return base
    result = base.expand(n,count,length,length).clone()
    i = torch.arange(n,device=base.device)
    h = torch.tensor(head_ids,device=base.device)
    winner = panels[i,destination]
    loser = panels[i,1-destination]
    queries = torch.arange(length,device=base.device)[None,:] > panels.amax((1,2))[:,None]
    for keys, value in ((winner,strength),(loser,-strength)):
        limits = base[i[:,None,None], 0, torch.arange(length,device=base.device)[None,:,None], keys[:,None,:]]
        updates = torch.where(queries[:,:,None], value, limits)
        result[i[:,None,None,None], h[None,:,None,None], torch.arange(length,device=base.device)[None,None,:,None],
               keys[:,None,None,:]] = updates[:,None]
    return result


def contract():
    a = allowed_mask(torch.tensor([[False,True,True,True,True,True,True]]*2))
    panels = torch.tensor([[[1,2],[3,4]]]*2)
    b = head_mask(a,panels,[1],3,torch.tensor([0,1]),STRENGTH)
    assert grid_panels(2,5).tolist()==[[0,1,5,6],[3,4,8,9]]
    assert b[:,1,5,1:5].tolist()==[[3,3,-3,-3],[-3,-3,3,3]]
    assert (b[:,:,4,5]<-1e30).all()
    assert torch.equal(b[:,0],a[:,0]) and torch.equal(b[:,:, :5],a.expand_as(b)[:,:, :5])
    assert torch.equal(b[:,:,:,0],a.expand_as(b)[:,:,:,0])
    assert torch.equal(head_mask(a,panels,[1],3,torch.tensor([0,1]),0),a.expand_as(b))
    print('Equal panel sizes, directional swap, per-head isolation, causality and zero intervention passed')


def build(backend, scene, panels, prompts):
    scene_v = previous.encode(backend, scene)
    montage_v = previous.encode(backend, panels)
    emb, visual, valid, pos, deep, tokens = previous.pack(
        backend, scene_v, [montage_v]*len(prompts), prompts)
    slots = torch.stack([x.nonzero().flatten()[len(scene_v.tokens):] for x in visual])
    _, h, w = montage_v.grid[0].tolist()
    merge = backend.processor.image_processor.merge_size
    ids = torch.tensor(grid_panels(h//merge,w//merge),device=slots.device)
    return dict(emb=emb,visual=visual,valid=valid,pos=pos,deep=deep,tokens=tokens,panels=slots[:,ids],
                encoder_tokens=len(scene_v.tokens)+len(montage_v.tokens),
                context_tokens=int(visual.sum()), questions=len(prompts),base=allowed_mask(valid))


def language(backend, p):
    x = backend.model.model.language_model(inputs_embeds=p['emb'], position_ids=p['pos'],
        attention_mask=p['valid'], visual_pos_masks=p['visual'], deepstack_visual_embeds=p['deep'], use_cache=False)
    return readout(backend,x.last_hidden_state[:,-1])


def by_layer(heads):
    values = defaultdict(list)
    for layer, head in heads:
        values[layer].append(head)
    return values


@contextmanager
def intervene(backend, p, heads, sides, layers):
    model = backend.model.model.language_model
    handles = []
    selected = by_layer(heads)
    for idx in layers:
        module = model.layers[idx].self_attn
        bias = head_mask(p['base'],p['panels'],selected[idx],model.config.num_attention_heads,sides,STRENGTH)
        if not selected[idx]:
            # Match the explicit per-head SDPA shape for controls.
            bias = bias.expand(-1,model.config.num_attention_heads,-1,-1).contiguous()
        def edit(_module,args,kwargs,mask=bias):
            kwargs['attention_mask'] = mask
            return args,kwargs
        handles.append(module.register_forward_pre_hook(edit,with_kwargs=True))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def result(backend,p,heads,sides,layers):
    start = previous.sync(backend)
    sides = torch.tensor(sides,device=backend.device)
    with intervene(backend,p,heads,sides,layers):
        answer = language(backend,p)
    return answer,previous.sync(backend)-start


def discover_attention(backend, p, targets):
    """Rank heads by queried-panel attention minus the other panel, including text in softmax."""
    model = backend.model.model.language_model
    handles, current, values = [],{},{}
    def save(key):
        def record(_module,_args,out):
            current[key] = out
        return record
    def attention(module,_args,kwargs,_out):
        cos,sin = kwargs['position_embeddings']
        def rotate(x,cos,sin):
            a,b = x.chunk(2,dim=-1)
            return x*cos[:,:,None,:]+torch.cat((-b,a),dim=-1)*sin[:,:,None,:]
        q = rotate(current.pop('q')[:,-1:],cos[:,-1:],sin[:,-1:]).transpose(1,2)
        k = rotate(current.pop('k'),cos,sin).transpose(1,2)
        k = k.repeat_interleave(q.shape[1]//k.shape[1],1)
        logits = (q.float() @ k.float().transpose(-1,-2)).squeeze(2)*module.scaling
        probs = logits.masked_fill(~p['valid'][:,None],-torch.inf).softmax(-1)
        panels = p['panels']
        mass = torch.stack([probs.gather(2,panels[:,k,None,:].expand(-1,probs.shape[1],-1)).sum(-1)
                            for k in (0,1)],dim=-1)
        values[module.layer_idx] = ((mass[:,:,0]-mass[:,:,1])*targets[:,None]).mean(0)
    for layer in model.layers:
        mod = layer.self_attn
        handles.extend([mod.q_norm.register_forward_hook(save('q')),mod.k_norm.register_forward_hook(save('k')),
                        mod.register_forward_hook(attention,with_kwargs=True)])
    try:
        language(backend,p)
    finally:
        for h in handles:
            h.remove()
    return torch.stack([values[i] for i in range(len(model.layers))]).cpu().numpy()


def synthetic(seed, n):
    rng = np.random.RandomState(seed)
    for _ in range(n):
        raw = Image.new('RGB',(448,252),(106,106,106))
        patches, names = [],[]
        # Two different colors and shapes per scene, with independent left/right positions.
        for j,(color,shape) in enumerate(zip(rng.choice(list(COLORS),2,replace=False),
                                            rng.choice(SHAPES,2,replace=False),strict=True)):
            x,y = 100+248*j+int(rng.randint(-30,31)),125+int(rng.randint(-30,31))
            r = int(rng.randint(26,44))
            d = ImageDraw.Draw(raw)
            box = (x-r,y-r,x+r,y+r)
            if shape=='circle':
                d.ellipse(box,fill=COLORS[color])
            elif shape=='square':
                d.rectangle(box,fill=COLORS[color])
            elif shape=='triangle':
                d.polygon([(x,y-r),(x-r,y+r),(x+r,y+r)],fill=COLORS[color])
            else:
                d.polygon([(x,y-r),(x-r,y),(x,y+r),(x+r,y)],fill=COLORS[color])
            patches.append(raw.crop((x-r-12,y-r-12,x+r+12,y+r+12)))
            names.append(f'{color} {shape}')
        yield raw,canvas(*patches),names


def margin(rows):
    return np.array([r['yes']-r['no'] for r in rows])


def prompt_for(names):
    return [f'Image 1 is the scene. Image 2 holds two close-ups. Does the specified close-up contain a {q}? Answer Yes or No.'
            for q in names]


def load_teacher(label):
    previous.configure_worker()
    guard = previous.generation_guard()
    with torch.inference_mode(False):
        teacher = previous.PeripheralFovealTeacher(previous.ROOT,[],OUT/f'{label}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==previous.EXPECTED_WEIGHT_SHA
    assert teacher.backend.model.model.language_model.config._attn_implementation=='sdpa'
    return teacher,guard


@torch.inference_mode()
def calibration():
    teacher,guard = load_teacher('synthetic')
    b = teacher.backend
    start = perf_counter()
    head_count = b.model.model.language_model.config.num_attention_heads
    a, screening = [],[]
    for scene,pair,names in synthetic(51,24):
        q = [f'Image 1 is the scene. Image 2 has two close-ups. Does the {side} close-up contain a {name}? Answer Yes or No.'
             for name,side in zip(names,('left','right'),strict=True)]
        pp = build(b,scene,pair,q)
        a.append(discover_attention(b,pp,torch.tensor([1,-1],device=b.device)))
    causal_scenes = [build(b,s,p,prompt_for(n)) for s,p,n in synthetic(72,8)]
    ranked = np.argsort(-np.mean(a,axis=0).ravel(),kind='stable')[:24]
    for k in ranked:
        l,h = divmod(int(k),head_count)
        evidence = []
        for pp in causal_scenes:
            correct,_ = result(b,pp,[(l,h)],[0,1],[l])
            swapped,_ = result(b,pp,[(l,h)],[1,0],[l])
            evidence.extend((margin(correct)-margin(swapped)).tolist())
        screening.append(dict(layer=l,head=h,delta=evidence))
    screening.sort(key=lambda x:-np.mean(x['delta']))
    heads = [(x['layer'],x['head']) for x in screening[:10]]
    rng = np.random.RandomState(0)
    sham = [(l,int(h)) for l,hh in by_layer(heads).items() for h in rng.choice(
        [i for i in range(head_count) if i not in hh],len(hh),replace=False)]
    layers = sorted(by_layer(heads))
    assert list(sorted(by_layer(sham))) == layers
    valid = []
    for scene,pair,names in synthetic(83,24):
        pp = build(b,scene,pair,prompt_for(names))
        all_runs = [result(b,pp,hh,ss,layers)[0] for hh,ss in
                    (([],[0,1]),(heads,[0,1]),(heads,[1,0]),(sham,[0,1]),(sham,[1,0]))]
        valid.append(np.stack([margin(x) for x in all_runs]).tolist())
    x = np.asarray(valid)
    gap = x[:,1]-x[:,2]
    sham_gap = x[:,3]-x[:,4]
    signals = dict(selected_mean=float(gap.mean()), selected_positive=float((gap>0).mean()),
        sham_mean=float(sham_gap.mean()),sham_positive=float((sham_gap>0).mean()),
        selected_forced_correct=float(np.mean((x[:,1]>0)&(x[:,2]<0))))
    assert not guard
    sealed = teacher.backend.seal_frozen()
    teacher.close()
    previous.atomic_json(OUT/'calibration.json',dict(heads=heads,sham=sham,screening=screening,signals=signals,
          discovery_head_scores=np.mean(a,axis=0).tolist(),holdout_margins=valid,GT_open_attempts=0,
          weight=sealed,elapsed=perf_counter()-start,peak=torch.cuda.max_memory_allocated(),
          screening_batches=384,discovery_batches=24,holdout_batches=120))
    print(signals,flush=True)


def plan():
    guard = previous.generation_guard()
    old = previous.read(previous.OUT/'before_GT.json')
    assert old['plan']==previous.file_sha(previous.OUT/'plan.json') and not old['GT_open_attempts']
    frames = previous.read(previous.OUT/'plan.json')['frames']
    new = previous.read(previous.INPUT/'inputs.json')
    assert previous.file_sha(previous.INPUT/'inputs.json')==previous.read(previous.INPUT/'input_seal.json')['inputs']
    lookup = {x['list_id']:x for x in previous.runtime()}
    used = {q['id'] for f in frames for q in f['queries']}
    # Keep the prior 192 comparisons, then add one high-confidence but closely contested list per frame.
    extra = []
    for f in new:
        if len(f['track_ids'])<2:
            continue
        choices = []
        mm = previous.MODELS[f['target']][f['frame'] % 2]
        for q in f['queries']:
            if q['id'] in used:
                continue
            m = np.asarray(lookup[q['id']]['margins'][mm])
            ix = np.lexsort((f['track_ids'],-m))[:2]
            # High confidence on both candidate identities and small separation.
            score = m[ix[1]]-abs(m[ix[0]]-m[ix[1]])
            choices.append((-score,q['id'],dict(q,indices=ix.tolist(),model=mm)))
        if choices:
            picked = min(choices)[2]
            extra.append(dict(f,queries=[dict(picked,cohort='HARD')]))
    locked = [dict(f,queries=[dict(q,cohort='PAIRED') for q in f['queries']]) for f in frames]
    assert not guard and len(locked)==96 and len(extra)>=150
    OUT.mkdir(exist_ok=True,parents=True)
    previous.atomic_json(OUT/'plan.json',dict(frames=locked+extra, old_seal=previous.file_sha(previous.OUT/'before_GT.json'),
        input=previous.file_sha(previous.INPUT/'inputs.json'),GT_open_attempts=0))
    print(Counter((f['target'],q['cohort']) for f in locked+extra for q in f['queries']),flush=True)


@torch.inference_mode()
def collect(shard):
    teacher,guard = load_teacher(str(shard))
    b = teacher.backend
    plan_path = OUT/'plan.json'
    cal_path = OUT/'calibration.json'
    cal = previous.read(cal_path)
    assert not cal['GT_open_attempts']
    heads,sham = cal['heads'],cal['sham']
    layers = sorted(by_layer(heads))
    rows = []
    start = perf_counter()
    for j,f in enumerate(previous.read(plan_path)['frames']):
        if j%2 != shard:
            continue
        path = Path(f['image'])
        assert previous.file_sha(path)==f['image_sha'] and int(path.stem)==f['t']
        with Image.open(path) as im:
            rgb = im.convert('RGB')
        for q in f['queries']:
            x = previous.sync(b)
            sc,crops,boxes = previous.inputs_for(b,rgb,np.asarray(f['boxes'])[q['indices']])
            # Counterbalance physical identity assignment to left/right without any GT.
            flip = int(sha256(q['id'].encode()).hexdigest(),16)%2
            if flip:
                crops = crops[::-1]
            panel_img = canvas(*crops)
            sides = [flip,1-flip]
            prompts = [(f'Image 1 shows the scene. Image 2 has two close-ups. The object of interest is in the '
                        f'{"left" if not side else "right"} close-up and at center ({cx:.3f}, {cy:.3f}) in the scene. '
                        f'Does that object match {json.dumps(q["text"],ensure_ascii=False)}? Answer Yes or No.')
                       for side,(cx,cy) in zip(sides,(boxes[:,:2]+boxes[:,2:])*.5,strict=True)]
            pp = build(b,sc,panel_img,prompts)
            prep = previous.sync(b)-x
            args = dict(BASE=([],sides),FOCUS=(heads,sides),WRONG=(heads,sides[::-1]),SHAM=(sham,sides))
            cycle = len(rows)%4
            outputs = {m:result(b,pp,*args[m],layers) for m in ARMS[cycle:]+ARMS[:cycle]}
            rows.append(dict(id=q['id'],cohort=q['cohort'],indices=q['indices'],image=f['image_sha'],frame=f['t'],
                         cost=dict(prep=prep, encoder_tokens=pp['encoder_tokens'],context_tokens=pp['context_tokens']),
                         regions=int(pp['panels'].shape[-1]), token_sha=[token_sha(s) for s in pp['tokens']],outputs=outputs))
    assert not guard
    final = b.seal_frozen()
    teacher.close()
    previous.atomic_json(OUT/f'replies_{shard}.json',dict(rows=rows, plan=previous.file_sha(plan_path),
        calibration=previous.file_sha(cal_path),GPU=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0,
        elapsed=perf_counter()-start, peak=torch.cuda.max_memory_allocated(),weight=final,cache_hits=0))
    print(shard,len(rows),flush=True)


def run():
    cards,snapshot = previous.admit()
    assert len(cards)>=2
    previous.atomic_json(OUT/'admission.json',dict(cards=cards[:2],snapshot=snapshot,cap=.16))
    def sub(cmd,card):
        with (OUT/('_'.join(cmd)+'.log')).open('a') as report:
            subprocess.run([sys.executable,'-m','scripts.a800_face_gaze_head',*cmd], stdout=report,
                stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=card),check=True)
    if not (OUT/'calibration.json').exists():
        sub(['calibration'],cards[0])
    from concurrent.futures import ThreadPoolExecutor
    todo = [(i,card) for i,card in enumerate(cards[:2]) if not (OUT/f'replies_{i}.json').exists()]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda z:sub(['collect',str(z[0])],z[1]),todo))
    plan_path,cal_path = OUT/'plan.json',OUT/'calibration.json'
    expected = {q['id']:(f['image_sha'],f['t'],q['indices']) for f in previous.read(plan_path)['frames'] for q in f['queries']}
    paths = [OUT/f'replies_{i}.json' for i in range(2)]
    rr = [previous.read(p) for p in paths]
    assert all(not u['GT_open_attempts'] and u['plan']==previous.file_sha(plan_path) and
             u['calibration']==previous.file_sha(cal_path) for u in rr)
    actual = {r['id']:(r['image'],r['frame'],r['indices']) for r in [*rr[0]['rows'],*rr[1]['rows']]}
    assert actual==expected and len(actual)==sum(len(u['rows']) for u in rr)
    previous.atomic_json(OUT/'before_GT.json',dict(files={str(p):previous.file_sha(p) for p in [*paths,plan_path,cal_path]},
                                                 pairs=len(actual),GT_open_attempts=0))


def aggregate(rows, videos, p):
    """Return operating-point and ranking statistics with paired video resamples."""
    def stats(s):
        n, fp, fn, pos, neg, brier, mixed, correct, seconds = np.moveaxis(s, -1, 0)
        with np.errstate(divide='ignore',invalid='ignore'):
            return dict(recall=1-fn/pos, fpr=fp/neg, brier=brier/n, rank=correct/mixed,
                        seconds=seconds, positives=pos, negatives=neg, mixed=mixed)
    xs = np.stack([rows[v] for v in videos])
    ms = stats(xs.sum(0))
    result = {a:{k:float(v[i]) if np.isfinite(v[i]) else None for k,v in ms.items()}
              for i,a in enumerate(ARMS)}
    groups = [[j for j,v in enumerate(videos) if v[0]==t] for t in previous.MODELS]
    rng = np.random.RandomState(0)
    indices = np.concatenate([rng.choice(g,size=(2000,len(g))) for g in groups if g],axis=1)
    bs = stats(xs[indices].sum(1))
    comp = {}
    for c in ARMS:
        if c=='FOCUS':
            continue
        j = ARMS.index(c)
        comp[c] = {}
        for k in ('recall','fpr','brier','rank'):
            draw = bs[k][:,1]-bs[k][:,j]
            ok = draw[np.isfinite(draw)]
            a,b = result['FOCUS'][k],result[c][k]
            comp[c][k] = dict(delta=a-b if a is not None and b is not None else None,
                ci=np.quantile(ok,[.025,.975]).tolist() if len(ok) and p else None, valid=len(ok))
    return dict(metrics=result, compared_to=comp, videos=len(videos))


def count_matched_hard(rows):
    """Offline diagnostic: match BASE/SHAM counts within each video; rankings supply membership."""
    diagnostics = {}
    for anchor in ('BASE','SHAM'):
        replay = {}
        anchor_index = ARMS.index(anchor)
        for key, samples in rows.items():
            ordered = sorted(samples,key=lambda r:r[0])
            y = np.concatenate([r[1] for r in ordered])
            z = np.concatenate([r[2] for r in ordered],axis=1)
            k = int((z[anchor_index]>0).sum())
            ranked = np.argsort(-z,axis=1,kind='stable')[:,:k]
            keep = np.zeros(z.shape,dtype=bool)
            np.put_along_axis(keep,ranked,True,axis=1)
            np.testing.assert_array_equal(keep.sum(1),k)
            np.testing.assert_array_equal(keep[anchor_index],z[anchor_index]>0)
            null = np.zeros(len(z))
            full = np.ones(len(z))
            replay[key] = np.stack([full*len(y),(keep&~y).sum(1),(~keep&y).sum(1),
                full*y.sum(),full*(~y).sum(),null,null,null,null],axis=1)
        payload = aggregate(replay,sorted(replay),True)
        diagnostics[anchor] = {
            m:{q:round(stat[q],8) for q in ('recall','fpr')}
            for m,stat in payload['metrics'].items()}
    return diagnostics


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps
    seal_path = OUT/'before_GT.json'
    seal = previous.read(seal_path)
    assert not seal['GT_open_attempts']
    for p,h in seal['files'].items():
        assert previous.file_sha(Path(p))==h
    gt, matching = {}, {}
    ref = {r['list_id']:r for r in previous.runtime()}
    by = defaultdict(lambda:defaultdict(lambda:np.zeros((len(ARMS),9))))
    workers = []
    changes = Counter()
    costs = Counter()
    prior_results = {}
    prior = previous.read(previous.OUT/'before_GT.json')
    for path,h in prior['files'].items():
        assert previous.file_sha(Path(path))==h
        prior_results.update({r['list_id']:r['result']['BASE']['values'] for r in previous.read(Path(path))['rows']})
    old_base = defaultdict(lambda:np.zeros(8))
    hard_lists = defaultdict(list)
    for i in range(2):
        raw = previous.read(OUT/f'replies_{i}.json')
        workers.append({k:v for k,v in raw.items() if k!='rows'})
        for x in raw['rows']:
            r = ref[x['id']]
            target,video,q,frame = (r[k] for k in ('target','video','query','frame'))
            key = target,video,q
            if key not in gt:
                gt[key] = load_eval_gt(gt_root(target),video,q)
            if x['id'] not in matching:
                boxes = np.array(r['boxes'],float)
                boxes[:,2:]+=boxes[:,:2]
                expected = gt[key].get(frame,[])
                matching[x['id']] = matched_pairs(overlaps(boxes,[b for _,b in expected]),list(range(len(boxes))))
            y = np.isin(x['indices'],list(matching[x['id']]))
            mixed = int(y.sum()==1)
            if x['cohort']=='HARD':
                hard_lists[target,video].append((x['id'],y,np.stack([margin(x['outputs'][arm][0]) for arm in ARMS])))
            for j,arm in enumerate(ARMS):
                a,sec = x['outputs'][arm]
                z = margin(a)
                hard = z>0
                order = .5+.5*np.sign(z[y][0]-z[~y][0]) if mixed else 0.
                values = [len(y),(hard&~y).sum(),(~hard&y).sum(),y.sum(),(~y).sum(),
                          ((expit(z)-y)**2).sum(),mixed,order,sec]
                for group in ('ALL',x['cohort']):
                    for domain in ('ALL',target):
                        by[group,domain][target,video][j] += values
            if x['cohort']=='PAIRED':
                z = margin(prior_results[x['id']])
                hard = z>0
                old_base[target] += [2,(hard&~y).sum(),(~hard&y).sum(),y.sum(),(~y).sum(),
                                     ((expit(z)-y)**2).sum(),mixed,
                                     .5+.5*np.sign(z[y][0]-z[~y][0]) if mixed else 0.]
            focused = margin(x['outputs']['FOCUS'][0])
            for arm in ('BASE','WRONG','SHAM'):
                control = margin(x['outputs'][arm][0])
                for flip,lab in ((control>0,False),(control<=0,True)):
                    delta = (focused<=0 if not lab else focused>0)&flip
                    for state in (False,True):
                        changes[x['cohort'],target,arm,str(lab),str(state)] += int((delta&(y==state)).sum())
            costs.update(x['cost'])
            costs['panel_keys']+=x['regions']
    tables = {}
    for (cohort,domain),rows in by.items():
        tables.setdefault(cohort,{})[domain] = aggregate(rows,sorted(rows),domain!='KITTI-V2')
    cal = previous.read(OUT/'calibration.json')
    s = cal['signals']
    synthetic_pass = s['selected_positive']>=.75 and s['selected_mean']-s['sham_mean']>=.5
    hard = tables['HARD']['ALL']['compared_to']
    passed = synthetic_pass and hard['BASE']['fpr']['delta']<=-.05 and hard['BASE']['fpr']['ci'][1]<0 and (
             hard['BASE']['recall']['delta']>=-.02) and all(hard[c]['fpr']['delta']<0 for c in ('WRONG','SHAM'))
    record = dict(tables=tables, synthetic=s, synthetic_pass=synthetic_pass, promotion=passed,
        original_distinct_crop_base={k:list(v) for k,v in old_base.items()},
        changes={'/'.join(k):v for k,v in changes.items()},cost=costs,
        calibration={k:v for k,v in cal.items() if k not in ('discovery_head_scores','screening','holdout_margins')},
        seal=seal,seal_sha=previous.file_sha(seal_path),workers=workers,
        offline_video_count_matched_hard=count_matched_hard(hard_lists))
    previous.atomic_json(PUBLIC/(NAME+'.json'),record)
    print(json.dumps(dict(pass_=passed,synthetic_pass=synthetic_pass,s=s,hard=tables['HARD']['ALL']),indent=2))


if __name__=='__main__':
    ap = ArgumentParser()
    ap.add_argument('command',choices=['contract','plan','run','calibration','collect','evaluate'])
    ap.add_argument('shard',type=int,nargs='?')
    args = ap.parse_args()
    if args.command=='collect':
        collect(args.shard)
    else:
        globals()[args.command]()
