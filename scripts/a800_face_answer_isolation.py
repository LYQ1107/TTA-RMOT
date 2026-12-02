"""Test direct cross-stem interference after a single shared visual prefill."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np
from PIL import Image
import torch

from scripts import a800_face_joint_answers as joint

ref = joint.ref
NAME = 'face_answer_isolation_20261202'
OUT = joint.OUT.parent/NAME
ARMS = ('OPEN','BLOCK','SHAM')
MODULE = 'scripts.a800_face_answer_isolation'


def mask(length, plen, spans, dtype, device='cpu'):
    keys = torch.arange(plen+length,device=device)
    rows = torch.arange(plen,plen+length,device=device)
    causal = (keys[None,:]<=rows[:,None]).expand(3,1,-1,-1).clone()
    for b, banned in enumerate(spans):
        causal[b,:,:,banned] = False
    return torch.where(causal,0.,torch.finfo(dtype).min).to(dtype)


def contract():
    m = mask(3,8,[[4,5],[2,3],[2,3]],torch.bfloat16)
    assert m.shape==(3,1,3,11)
    assert (m[0,:,:,4:6] < -1e20).all() and (m[1:,:,:,2:4] < -1e20).all()
    assert (m[0,0,0,8]==0) and (m[:,:,:,0]==0).all()
    assert m[0,0,0,9]<-1e20 and (m[:,:,-1,-1]==0).all()
    print('PASS causal cached decode, exact other-stem blocking, preserved visual keys',flush=True)


def plan():
    guard = ref.generation_guard()
    src = joint.OUT/'plan.json'
    seal = joint.OUT/'before_GT.json'
    receipt = ref.read(seal)
    assert not receipt['GT_open_attempts'] and receipt['plan']==ref.file_sha(src)
    original = ref.read(src)
    assert len(original['rows'])==86
    p = OUT/'plan.json'
    OUT.mkdir(exist_ok=True,parents=True)
    ref.atomic_json(p,dict(original,anchor=ref.file_sha(seal)))
    assert not guard


def encode(backend, images, descriptions):
    tok = backend.processor.tokenizer
    a,b = (json.dumps(t,ensure_ascii=False) for t in descriptions)
    prefix = joint.CONTEXT+'For the boxed target, judge each description independently. '
    prelude = 'Description 1: '
    separator = '. Description 2: '
    prompt = prefix+prelude+a+separator+b+('. Reply with exactly two words in order, separated by a comma '
                                           'and a space. Each word is Yes or No.')
    tag = ref.chat(backend.processor,images,prompt)
    visual, ids, bind = joint.encode_views(backend,images,[prompt])
    full = bind(ids[0])
    pads = full['image_grid_thw'].prod(1).cpu().tolist()
    processor = backend.processor
    parts = tag.split(processor.image_token)
    expanded = parts[0]+''.join(processor.image_token*(n//processor.image_processor.merge_size**2)+s
                                  for n,s in zip(pads,parts[1:],strict=True))
    chat = expanded.rindex('<|im_start|>assistant')
    start = expanded.index(prefix)
    x = start + len(prefix+prelude)
    y = x + len(a+separator)
    tokens = tok(expanded,add_special_tokens=False,return_offsets_mapping=True)
    assert tokens['input_ids']==ids[0]
    off = tokens['offset_mapping']

    def span(start,end):
        return [i for i,(lo,hi) in enumerate(off) if lo<end and hi>start]

    first,second = span(x,x+len(a)),span(y,y+len(b))
    head = span(chat,len(expanded))
    content = span(start,start+len(prefix))
    cut = min(head)
    prefix_ids, suffix = ids[0][:cut], ids[0][cut:]
    assert prefix_ids.count(backend.model.config.image_token_id)==visual
    assert first and second and max(second)<cut and max(first)<min(second)
    # Same cardinality, same text segment across every candidate in a query pair.
    assert max(len(first),len(second))<=len(content)
    treatment = [second,first,first]
    control = [content[-len(second):],content[-len(first):],content[-len(first):]]
    return visual, bind(prefix_ids), suffix, dict(OPEN=[[],[],[]], BLOCK=treatment, SHAM=control)


def forward(backend, prefix, suffix, variants, banned, lexicon):
    model = backend.model
    p = prefix['input_ids'].shape[1]
    initial = model(**prefix,use_cache=True,logits_to_keep=1)
    tokens = prefix['input_ids'].new_tensor([suffix+variants[0],suffix+variants[0],suffix+variants[1]])
    length = tokens.shape[-1]
    initial.past_key_values.batch_repeat_interleave(3)
    m = mask(length,p,banned,model.dtype,tokens.device)
    o = model(input_ids=tokens,attention_mask=m,past_key_values=initial.past_key_values,
              cache_position=torch.arange(p,p+length,device=tokens.device),use_cache=True).logits
    a = joint.posterior(o[0,len(suffix)-1],[lexicon['No'],lexicon['Yes']])[0][1]
    b = joint.posterior(o[1:,-1],[lexicon[' No'],lexicon[' Yes']])[0][:,1]
    return joint.chain(float(a),b.cpu().tolist())


@torch.inference_mode()
def score(backend, images, queries, invert, order, lexicon):
    names, variants = lexicon
    visual,prefix,suffix,blocked = encode(backend,images,queries[::-1] if invert else queries)
    laws, costs = {}, {}
    for arm in order:
        torch.cuda.synchronize(backend.device)
        start = perf_counter()
        law = forward(backend,prefix,suffix,variants,blocked[arm],names)
        torch.cuda.synchronize(backend.device)
        costs[arm] = perf_counter()-start
        laws[arm] = law[[0,2,1,3]].tolist() if invert else law.tolist()
    backend.check_versions()
    return dict(joint=laws,seconds=costs,visual=visual,block_lengths=list(map(len,blocked['BLOCK'])))


def worker(shard):
    ref.configure_worker()
    guard = ref.generation_guard()
    a = OUT/'admission.json'
    alloc = ref.read(a)
    p = OUT/'plan.json'
    assert alloc['plan']==ref.file_sha(p)
    plan = ref.read(p)
    marker = joint.OUT/'before_GT.json'
    assert plan['anchor']==ref.file_sha(marker)
    prior = ref.read(marker)
    start = perf_counter()
    t = ref.PeripheralFovealTeacher(ref.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    b = t.backend
    tokens = joint.exact_tokens(b.processor.tokenizer)
    b.pre_hook.remove()
    b.post_hook.remove()
    data = {}
    for i in alloc['shards'][shard]:
        row = plan['rows'][i]
        dest = OUT/'answers'/f'{i:03}.json'
        if dest.exists():
            saved = ref.read(dest)
            assert not saved['GT_open_attempts'] and saved['plan']==alloc['plan']
            data[str(dest)] = ref.file_sha(dest)
            continue
        image = Path(row['image'])
        old = joint.OUT/'answers'/f'{i:03}.json'
        assert ref.file_sha(image)==row['image_sha'] and ref.file_sha(old)==prior['files'][str(old)]
        past = ref.read(old)['rows']
        with Image.open(image) as source:
            rgb = source.convert('RGB')
        results, verify = [], []
        for j, view in enumerate(joint.render(rgb,row,b.upstream['crop_with_margin'])):
            current = []
            for g, q in enumerate(row['groups']):
                k = (i+j+g)%len(ARMS)
                w = score(b,view,[row['queries'][n]['text'] for n in q],bool((i+j+g)%2),ARMS[k:]+ARMS[:k],tokens)
                assert w['visual']==past[j][g]['visual_tokens']
                verify.extend(np.abs(np.array(w['joint']['OPEN'])-past[j][g]['joint']['CHAIN']).tolist())
                current.append(w)
            results.append(current)
        assert not guard
        ref.atomic_json(dest,dict(rows=results,plan=alloc['plan'],parity=verify,GT_open_attempts=0,
                        peak=torch.cuda.max_memory_allocated(b.device)))
        data[str(dest)] = ref.file_sha(dest)
    proof=b.seal_frozen()
    t.close()
    assert not guard
    ref.atomic_json(OUT/f'worker_{shard}.json',dict(files=data,admission=ref.file_sha(a),proof=proof,
                    GT_open_attempts=0,cache_hits=0,gpu=os.environ['CUDA_VISIBLE_DEVICES'],seconds=perf_counter()-start))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    src = OUT/'before_GT.json'
    seal = ref.read(src)
    p = OUT/'plan.json'
    assert seal['plan']==ref.file_sha(p) and not seal['GT_open_attempts']
    fit,gpu,gt,eps,rules = defaultdict(Counter),defaultdict(Counter),{},{},defaultdict(lambda:defaultdict(Counter))
    parity, max_vram = [], 0
    for row in ref.read(p)['rows']:
        pth = OUT/'answers'/f"{row['i']:03}.json"
        assert ref.file_sha(pth)==seal['files'][str(pth)]
        state = ref.read(pth)
        parity.extend(state['parity'])
        max_vram = max(max_vram,state['peak'])
        t,v = row['target'],row['video']
        if (t,v) not in gt:
            md = ref.subset_metadata(t,v)
            gt[t,v] = truth(md,t,v)
            eps[t,v] = {a['expression_id']:i for i,a in enumerate(md['episodes'])}
        cluster = v.rsplit('_c',1)[0] if t=='SportsMOT' else v
        for g, ix in enumerate(row['groups']):
            raw = [o[g] for o in state['rows']]
            labels = np.stack([gt[t,v][eps[t,v][row['queries'][q]['q']],row['candidate_rows']] for q in ix],axis=1)
            for m in ARMS:
                dist = np.array([r['joint'][m] for r in raw])
                score = np.stack([joint.marginal(a) for a in dist])
                actual = labels.astype(int)@[2,1]
                n = len(actual)
                u=fit[t,m]
                u.update(joint_brier=np.square(dist-np.eye(4)[actual]).sum(),num=n,
                         yes=int((labels & (score>=.5)).sum()), positives=int(labels.sum()),
                         falsely_yes=int((~labels & (score>=.5)).sum()),negatives=int((~labels).sum()))
                gpu[t,m].update(rows=n,seconds=sum(r['seconds'][m] for r in raw),tokens=sum(r['visual'] for r in raw))
                for j,q in enumerate(ix):
                    val = row['queries'][q]
                    for d in row['directions']:
                        k = len(val['parent'][d])
                        if 0<k<n:
                            chosen = ref.indices(score[:,j],row['track_ids'],k)
                            h = labels[chosen,j].sum()
                            rules[d][cluster,m].update(n=1,hits=int(h),f1=float(2*h/(k+labels[:,j].sum())))
    parity = np.array(parity)
    assert np.quantile(parity,.99)<=.075 and parity.mean()<=.015
    per, reps = {}, defaultdict(list)
    for d,m in rules.items():
        keys=sorted({c for c,_ in m})
        rng=np.random.RandomState(0)
        draws=rng.randint(len(keys),size=(2000,len(keys)))
        pooled={a:sum((m[c,a]['f1'] for c in keys))/sum((m[c,a]['n'] for c in keys)) for a in ARMS}
        changes={}
        for arm in ARMS[1:]:
            z=np.array([[m[c,arm]['f1']-m[c,'OPEN']['f1'],m[c,arm]['n']] for c in keys])
            p,z=z[draws].sum(1).T
            valid=np.divide(p,z,where=z>0,out=np.full(p.shape,np.nan))
            reps[arm].append(valid)
            changes[arm]=None if d in ('C2','C5') else np.nanquantile(valid,[.025,.975]).tolist()
        per[d]=dict(f1=pooled,intervals=changes,lists=sum(m[c,'OPEN']['n'] for c in keys))
    macro={m:dict(delta=float(np.mean([x['f1'][m]-x['f1']['OPEN'] for x in per.values()])),
                  ci=np.nanquantile(np.mean(r,axis=0),[.025,.975]).tolist()) for m,r in reps.items()}
    contrast=np.mean(np.asarray(reps['BLOCK'])-np.asarray(reps['SHAM']),axis=0)
    macro['BLOCK_MINUS_SHAM']=dict(delta=macro['BLOCK']['delta']-macro['SHAM']['delta'],
                                  ci=np.nanquantile(contrast,[.025,.975]).tolist())
    ref.atomic_json(ref.PUBLIC/(NAME+'.json'),dict(seal=ref.file_sha(src),directions=per,macro=macro,
                    sensor=[dict(keys=k,**v) for k,v in sorted(fit.items())],
                    cost=[dict(keys=k,**v) for k,v in sorted(gpu.items())],runtime=seal,
                    parity=dict(mean=parity.mean(),p99=np.quantile(parity,.99),max=parity.max()),max_vram=max_vram))
    print(macro,flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('contract','plan','worker','launch','evaluate'))
    ap.add_argument('shard',nargs='?',type=int)
    args=ap.parse_args()
    if args.stage=='worker':
        worker(args.shard)
    elif args.stage=='launch':
        joint.launch(OUT,MODULE)
    else:
        globals()[args.stage]()
