"""Measure whether one foveated observation can support two tracking expressions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.special import expit
from scipy.spatial.distance import jensenshannon

from scripts import a800_face_reverse_caption as ref
from scripts.a800_face_chromatic import FPS

NAME = 'face_joint_answers_20261202'
OUT = ref.OUT.parent/NAME
MODES = ('INDEPENDENT', 'CHAIN', 'SWAPPED', 'PACKED')
CONTEXT = (ref.QUESTION.split('Does the boxed object')[0] +
           'A cyan line, if present, shows only earlier positions of the same tracked object. ')
CHOICES = 'ABCD'


def product(probs):
    p, q = probs
    return np.array([(1-p)*(1-q), (1-p)*q, p*(1-q), p*q])


def chain(probs, conditional):
    p = float(probs)
    no, yes = conditional
    return np.array([(1-p)*(1-no), (1-p)*no, p*(1-yes), p*yes])


def marginal(joint):
    return np.array([joint[2]+joint[3], joint[1]+joint[3]])


def contract():
    p = product((.25, .8))
    np.testing.assert_allclose(p, chain(.25, [.8,.8]))
    joint = chain(.6, [.1,.9])
    np.testing.assert_allclose(joint, [.36,.04,.06,.54])
    np.testing.assert_allclose(marginal(joint), [.6,.58])
    np.testing.assert_allclose(marginal(joint[[0,2,1,3]]), [.58,.6])
    assert joint.sum() == 1
    print('PASS independent factorization, four valid truth assignments, exact label swap', flush=True)


def video_plan(job):
    guard = ref.generation_guard()
    result = ref.plan_video(job)
    target, video = result[0]['target'], result[0]['video']
    meta = ref.subset_metadata(target,video)['videos'][video]
    tracks = defaultdict(list)
    for (frame,tid), line in zip(meta['observations'],meta['lines'],strict=True):
        x,y,w,h = map(float,line.split(',')[2:6])
        tracks[tid].append((frame,x+w/2,y+h/2))
    for row in result:
        end = row['frame']
        row['history'] = [[p for p in tracks[tid] if end-6<=p[0]<=end][-5:] for tid in row['track_ids']]
        assert all(points and points[-1][0]<=end for points in row['history'])
    assert not guard
    return result


def plan():
    guard = ref.generation_guard()
    adopted = ref.adopted()
    excluded, sources = set(), {}
    for path in (ref.PRIOR, ref.OUT):
        p = path/'plan.json'
        s = ref.read(path/'before_GT.json')
        assert ref.file_sha(p) == s['plan'] and not s['GT_open_attempts']
        sources[str(p)] = s['plan']
        for r in ref.read(p)['rows']:
            t, v, f = (r[k] for k in ('target','video','frame'))
            span = FPS[t]//2
            excluded.update((t,v,x) for x in range(f-span,f+span+1))
    by = defaultdict(list)
    for c in ref.cohort('full'):
        by[c['target'],c['evaluated_video']].append(c)
    jobs = [(cs, {a['pair']: adopted[a['pair'],a['evaluated_video']] for a in cs}, excluded)
            for k,cs in sorted(by.items())]
    with ProcessPoolExecutor(12) as pool:
        items = [r for frames in pool.map(video_plan,jobs) for r in frames]
    assert len(by)==74 and {(d,r['video']) for r in items for d in r['directions']}==set(adopted)
    for i,r in enumerate(items):
        r['i'] = i
        q = len(r['queries'])
        r['groups'] = [list(range(j,min(j+2,q))) for j in range(0,q-1,2)]
        assert r['groups'] and all(len(g)==2 for g in r['groups'])
    assert not guard
    OUT.mkdir(exist_ok=True,parents=True)
    ref.atomic_json(OUT/'plan.json',dict(rows=items,GT_open_attempts=0,excluded=sources))
    print(len(items),'physical frames',sum(len(r['track_ids'])*len(r['groups']) for r in items),
          'candidate–query pairs of questions',flush=True)


def exact_tokens(tok):
    words = {w:tok.encode(w,add_special_tokens=False) for w in ('Yes','No',' Yes',' No',*CHOICES)}
    assert all(len(v)==1 for v in words.values())
    branches = [tok.encode(w+',',add_special_tokens=False) for w in ('No','Yes')]
    for w,b in zip(('No','Yes'),branches,strict=True):
        for follow in (' No',' Yes'):
            assert tok.encode(w+','+follow,add_special_tokens=False)==b+words[follow]
    assert len(branches[0]) == len(branches[1])
    return {k:v[0] for k,v in words.items()}, branches


def encode_views(backend, images, prompts):
    proc = backend.processor
    tags = [ref.chat(proc,images,p) for p in prompts]
    data = proc(text=[tags[0]],images=images,return_tensors='pt').to(backend.device)
    merge = proc.image_processor.merge_size
    lengths = [int(v)//merge**2 for v in data['image_grid_thw'].prod(1).cpu()]
    visual = sum(lengths)
    all_ids = []
    for tag in tags:
        parts = tag.split(proc.image_token)
        assert len(parts)==len(lengths)+1
        full = parts[0]+''.join(proc.image_token*n+s for n,s in zip(lengths,parts[1:],strict=True))
        all_ids.append(proc.tokenizer.encode(full,add_special_tokens=False))
    assert all_ids[0] == data['input_ids'][0].tolist()

    def bind(ids):
        x = data['input_ids'].new_tensor(ids)[None,:]
        bound = dict(data,input_ids=x,attention_mask=torch.ones_like(x))
        if 'mm_token_type_ids' in bound:
            bound['mm_token_type_ids'] = (x==backend.model.config.image_token_id).to(bound['mm_token_type_ids'].dtype)
        return bound
    return visual, all_ids, bind


def posterior(logits, ids):
    scores = logits.float()
    local = scores[...,ids]
    return local.softmax(-1), (local.logsumexp(-1)-scores.logsumexp(-1)).exp()


def second_logits(backend, prompt, paths):
    model = backend.model
    root = model(**prompt,use_cache=True,logits_to_keep=1)
    p = prompt['input_ids'].shape[1]
    z = prompt['input_ids'].new_tensor(paths)
    root.past_key_values.batch_repeat_interleave(len(paths))
    out = model(input_ids=z,attention_mask=z.new_ones((len(paths),p+z.shape[1])),
                cache_position=torch.arange(p,p+z.shape[1],device=z.device),
                past_key_values=root.past_key_values,use_cache=True,logits_to_keep=1)
    return root.logits[0,-1], out.logits[:,-1]


@torch.inference_mode()
def score(backend, images, queries, invert, order, checks, lexicon):
    labels, variants = lexicon
    queries = [json.dumps(t,ensure_ascii=False) for t in queries]
    inline = [CONTEXT+f'Does the boxed object match {q}? Answer Yes or No.' for q in queries]
    prefix = 'For the boxed target, judge each description independently. '
    terms = lambda q: f'Description 1: {q[0]}. Description 2: {q[1]}. '
    suffix = 'Reply with exactly two words in order, separated by a comma and a space. Each word is Yes or No.'
    packed = ('Use exactly one letter. A: neither description matches. B: only description 2 matches. '
              'C: only description 1 matches. D: both descriptions match.')
    ordered = queries[::-1] if invert else queries
    prompts = inline + [CONTEXT+prefix+terms(seq)+suffix for seq in (ordered,ordered[::-1])]
    prompts.append(CONTEXT+prefix+terms(ordered)+packed)
    visual, ids, bind = encode_views(backend,images,prompts)
    cover = ref.common(ids[:2])
    assert ids[0][:cover].count(backend.model.config.image_token_id) == visual
    joint, cost, mass, lang = {}, {}, {}, {}
    for arm in order:
        torch.cuda.synchronize(backend.device)
        started = perf_counter()
        if arm=='INDEPENDENT':
            row = ref.binary(backend,bind(ids[0][:cover]),[x[cover:] for x in ids[:2]])
            law = product(expit(row))
            lang[arm] = cover-visual + sum(len(x)-cover for x in ids[:2])
        elif arm=='PACKED':
            x = backend.model(**bind(ids[4]),use_cache=False,logits_to_keep=1).logits[0,-1]
            p, support = posterior(x,[labels[x] for x in CHOICES])
            law = p.cpu().numpy()
            mass[arm] = [float(support)]
            if invert:
                law = law[[0,2,1,3]]
            lang[arm] = len(ids[4])-visual
        else:
            i = 2 if arm=='CHAIN' else 3
            a,b = second_logits(backend,bind(ids[i]),variants)
            pp, m1 = posterior(a,[labels['No'],labels['Yes']])
            pp2, m2 = posterior(b,[labels[' No'],labels[' Yes']])
            law = chain(float(pp[1]),pp2[:,1].cpu().tolist())
            mass[arm] = [float(m1),*m2.cpu().tolist()]
            if invert ^ (arm=='SWAPPED'):
                law = law[[0,2,1,3]]
            lang[arm] = len(ids[i])-visual+sum(map(len,variants))
        torch.cuda.synchronize(backend.device)
        cost[arm] = perf_counter()-started
        assert np.isfinite(law).all() and np.isclose(law.sum(),1.)
        joint[arm] = law.tolist()
    if checks:
        for i in range(2):
            single = backend.model(**bind(ids[i]),use_cache=False,logits_to_keep=1).logits[0,-1]
            p = float(posterior(single,[backend.no_id,backend.yes_id])[0][1])
            assert abs(p-marginal(joint['INDEPENDENT'])[i]) <= .075
        _, cond = second_logits(backend,bind(ids[2]),variants)
        for v, state in enumerate(variants):
            scores = backend.model(**bind(ids[2]+state),use_cache=False,logits_to_keep=1).logits[0,-1]
            index = [labels[' No'],labels[' Yes']]
            assert float((posterior(scores,index)[0]-posterior(cond[v],index)[0]).abs().max()) <= .075
    backend.check_versions()
    return dict(joint=joint, seconds=cost, visual_tokens=visual, language_tokens=lang, supported_mass=mass)


def render(rgb, row, crop):
    original = ref.render_frame(rgb,row['boxes'],crop)
    for images, points in zip(original,row['history'],strict=True):
        scene = images[0]
        sx,sy = scene.width/rgb.width,scene.height/rgb.height
        if len(points)>1:
            trace = [(x*sx,y*sy) for _,x,y in points]
            ImageDraw.Draw(scene).line(trace,fill='#00c5dc',width=2)
        yield images


def worker(shard):
    ref.configure_worker()
    opened = ref.generation_guard()
    a = OUT/'admission.json'
    p = OUT/'plan.json'
    adm = ref.read(a)
    assert adm['plan'] == ref.file_sha(p)
    rows = ref.read(p)['rows']
    teacher = ref.PeripheralFovealTeacher(ref.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    backend = teacher.backend
    lexicon = exact_tokens(backend.processor.tokenizer)
    assert lexicon[0]['Yes']==backend.yes_id and lexicon[0]['No']==backend.no_id
    backend.pre_hook.remove()
    backend.post_hook.remove()
    refs = {}
    checked = False
    started = perf_counter()
    for i in adm['shards'][shard]:
        row = rows[i]
        output = OUT/'answers'/f'{i:03}.json'
        if output.exists():
            state = ref.read(output)
            assert state['plan']==adm['plan'] and not state['GT_open_attempts']
            refs[str(output)] = ref.file_sha(output)
            continue
        img = Path(row['image'])
        assert ref.file_sha(img)==row['image_sha']
        with Image.open(img) as source:
            rgb = source.convert('RGB')
        measurements = []
        for j, pictures in enumerate(render(rgb,row,backend.upstream['crop_with_margin'])):
            values = []
            for g, ids in enumerate(row['groups']):
                ord_idx = (g+j+i)%len(MODES)
                order = MODES[ord_idx:]+MODES[:ord_idx]
                values.append(score(backend,pictures,[row['queries'][q]['text'] for q in ids],
                                    bool((i+j+g)%2),order,not checked,lexicon))
                checked = True
            measurements.append(values)
        assert not opened
        ref.atomic_json(output,dict(plan=adm['plan'],rows=measurements,
            peak=torch.cuda.max_memory_allocated(backend.device),GT_open_attempts=0))
        refs[str(output)] = ref.file_sha(output)
    frozen = backend.seal_frozen()
    assert frozen['frozen_parameters_unchanged'] and frozen['final_parameter_sha256']==ref.EXPECTED_WEIGHT_SHA and not opened
    teacher.close()
    ref.atomic_json(OUT/f'worker_{shard}.json',dict(proof=frozen,admission=ref.file_sha(a),files=refs,
                   gpu=os.environ['CUDA_VISIBLE_DEVICES'], seconds=perf_counter()-started,
                   GT_open_attempts=0, cache_hits=0))
    print(shard,len(refs),'frames completed',flush=True)


def launch(out=OUT, module='scripts.a800_face_joint_answers'):
    start = perf_counter()
    guard = ref.generation_guard()
    source = out/'plan.json'
    p = out/'admission.json'
    plan = ref.read(source)
    assert not plan['GT_open_attempts']
    cards,audit = ref.admit()
    if not p.exists():
        assert cards
        shards = [[] for _ in cards]
        loads = [0 for _ in cards]
        work = sorted(plan['rows'],key=lambda r: -len(r['track_ids'])*len(r['groups']))
        for item in work:
            idx = min(range(len(shards)),key=lambda i: loads[i])
            shards[idx].append(item['i'])
            loads[idx] += len(item['track_ids'])*len(item['groups'])
        ref.atomic_json(p,dict(shards=shards, cards=cards, audit=audit, loads=loads, plan=ref.file_sha(source)))
    a = ref.read(p)
    assert a['plan']==ref.file_sha(source)
    todo = [i for i in range(len(a['shards'])) if not (out/f'worker_{i}.json').is_file()]
    assert len(cards)>=len(todo)

    def run(item):
        i,gpu = item
        cmd = [sys.executable,'-m',module,'worker',str(i)]
        with (out/f'worker_{i}.log').open('a') as f:
            subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)

    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,zip(todo,cards)))
    valid, times = {}, {}
    for i,s in enumerate(a['shards']):
        r = ref.read(out/f'worker_{i}.json')
        assert r['admission']==ref.file_sha(p) and not r['GT_open_attempts'] and not r['cache_hits']
        assert r['proof']['final_parameter_sha256']==ref.EXPECTED_WEIGHT_SHA
        assert set(r['files'])=={str(out/'answers'/f'{idx:03}.json') for idx in s}
        for f,h in r['files'].items():
            assert ref.file_sha(Path(f))==h
        valid.update(r['files'])
        times[r['gpu']] = r['seconds']
    assert len(valid)==len(plan['rows']) and not guard
    ref.atomic_json(out/'before_GT.json',dict(plan=a['plan'], files=valid, wall=perf_counter()-start,
                   GT_open_attempts=0, GPU_seconds=times))
    print(len(valid),'frames sealed',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    src = OUT/'before_GT.json'
    design = OUT/'plan.json'
    seal = ref.read(src)
    assert not seal['GT_open_attempts'] and seal['plan']==ref.file_sha(design)
    cached, joint_quality, cost = {}, defaultdict(Counter), defaultdict(Counter)
    by_dir, by_family, sample = defaultdict(Counter), defaultdict(Counter), []
    clusters = defaultdict(lambda: defaultdict(Counter))
    for r in ref.read(design)['rows']:
        name = OUT/'answers'/f"{r['i']:03}.json"
        assert ref.file_sha(name)==seal['files'][str(name)]
        data = ref.read(name)
        t,v = r['target'],r['video']
        if (t,v) not in cached:
            md = ref.subset_metadata(t,v)
            cached[t,v] = ({q['expression_id']:i for i,q in enumerate(md['episodes'])},truth(md,t,v))
        addresses, labels = cached[t,v]
        video_group = v.rsplit('_c',1)[0] if t=='SportsMOT' else v
        for j, ids in enumerate(r['groups']):
            y = np.stack([labels[addresses[r['queries'][q]['q']],r['candidate_rows']] for q in ids],axis=1)
            exact = y.astype(int)@[2,1]
            measures = [a[j] for a in data['rows']]
            scores = {m:np.stack([marginal(s['joint'][m]) for s in measures]) for m in MODES}
            for m in MODES:
                law = np.stack([s['joint'][m] for s in measures])
                n = len(exact)
                prob = law[np.arange(n),exact]
                jt = joint_quality[t,m]
                false = ~y
                hard = scores[m] >= .5
                jt.update(n=n, joint_correct=int((law.argmax(1)==exact).sum()), joint_nll=float(-np.log(np.maximum(prob,1e-12)).sum()),
                          joint_brier=float(np.square(law-np.eye(4)[exact]).sum()), joint_multi_hit=int(((law.argmax(1)==3)&(exact==3)).sum()),
                          both_yes=int((exact==3).sum()), neither=int((exact==0).sum()),
                          marginal_positive=int(y.sum()), marginal_false=int(false.sum()),
                          true_accept=int((hard&y).sum()), false_accept=int((hard&false).sum()))
                if m=='CHAIN':
                    swapped = np.stack([s['joint']['SWAPPED'] for s in measures])
                    jt.update(swap_JS2=float(np.square(jensenshannon(law,swapped,axis=1)).sum()),
                              swap_marginal_flip=int(((scores[m]>=.5)!=(scores['SWAPPED']>=.5)).sum()))
                k = cost[t,m]
                k.update(candidate_groups=n, model_seconds=sum(s['seconds'][m] for s in measures),
                         visual=sum(s['visual_tokens'] for s in measures),
                         language=sum(s['language_tokens'][m] for s in measures))
                k['peak']=max(k['peak'],data['peak'])
                masses = [x for s in measures for x in s['supported_mass'].get(m,[])]
                k.update(mass_count=len(masses), mass_sum=sum(masses), top_mass_half=sum(z>=.5 for z in masses))
            for qpos, qid in enumerate(ids):
                q = r['queries'][qid]
                positive = y[:,qpos]
                for d in r['directions']:
                    k = len(q['parent'][d])
                    hits = {}
                    mixed = 0<k<len(y)
                    for m in ('PARENT',*MODES):
                        after = q['parent'][d] if m=='PARENT' else ref.indices(scores[m][:,qpos],r['track_ids'],k)
                        hit = int(positive[after].sum())
                        f1 = 2*hit/(k+int(positive.sum())) if mixed else 0
                        fields = dict(lists=1,mixed=int(mixed),tp=hit,f1=f1,rows=k,positives=int(positive.sum()))
                        by_dir[d,m].update(fields)
                        by_family[d,q['family'],m].update(fields)
                        clusters[d][video_group,m].update(fields)
                        hits[m] = hit
                    sample.append(dict(direction=d, video=v, frame=r['frame'], q=q['q'], count=k, gt=int(positive.sum()), hits=hits))
    def rows(kw):
        return [dict(keys=idx,**c,macro_f1=c['f1']/c['mixed'] if c['mixed'] else None) for idx,c in sorted(kw.items())]
    res, boot = {}, defaultdict(list)
    for d,target in sorted((d,s[1]) for d,s in ref.PAIRS.items()):
        res[d] = {}
        keys = sorted({key for key,_ in clusters[d]})
        n = len(keys)
        draw = np.random.RandomState(0).randint(n,size=(2000,n))
        for m in MODES[1:]:
            x = by_dir[d,m]
            b = by_dir[d,'INDEPENDENT']
            dlt = x['f1']/x['mixed']-b['f1']/b['mixed']
            values = np.array([[clusters[d][k,m]['f1']-clusters[d][k,'INDEPENDENT']['f1'],
                                clusters[d][k,m]['mixed']] for k in keys])
            v = values[draw].sum(1)
            diff = np.divide(v[:,0],v[:,1],out=np.full(len(v),np.nan),where=v[:,1]>0)
            boot[m].append(diff)
            res[d][m] = dict(delta=dlt,CI=np.nanquantile(diff,[.025,.975]).tolist() if target!='KITTI-V2' else None)
    macro = {m:dict(delta=float(np.mean([r[m]['delta'] for r in res.values()])),
                    CI=np.nanquantile(np.mean(boot[m],axis=0),[.025,.975]).tolist()) for m in MODES[1:]}
    ratio = lambda m: sum(c['model_seconds'] for (t,k),c in cost.items() if k==m)/sum(
        c['model_seconds'] for (t,k),c in cost.items() if k=='INDEPENDENT')
    thresholds = {}
    for m in MODES[1:]:
        checks = dict(macro=macro[m]['delta']>=.02,interval=macro[m]['CI'][0]>0,
                      directions=sum(r[m]['delta']>0 for r in res.values())>=4,
                      kitti=all(res[d][m]['delta']>0 for d in ('C2','C5')),
                      cost=ratio(m)<=.9)
        thresholds[m] = dict(checks=checks,time_ratio=ratio(m),passed=all(checks.values()))
    ref.atomic_json(ref.PUBLIC/(NAME+'.json'),dict(seal=ref.file_sha(src),stage=seal,frames=len(seal['files']),
         rows=rows(by_dir),families=rows(by_family),costs=[dict(keys=k,**c) for k,c in sorted(cost.items())],
         exact=[dict(keys=k,**c) for k,c in sorted(joint_quality.items())],delta=res,macro=macro,gates=thresholds))
    ref.atomic_json(OUT/'offline_lists.json',sample)
    print(macro,thresholds,flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('step',choices=('contract','plan','launch','worker','evaluate'))
    p.add_argument('shard',nargs='?',type=int)
    a = p.parse_args()
    if a.step=='worker':
        worker(a.shard)
    else:
        globals()[a.step]()
