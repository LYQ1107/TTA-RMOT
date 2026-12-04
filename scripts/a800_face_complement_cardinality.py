"""Use one frozen visual prefix to check a count against its complement."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import logsumexp, softmax
import torch

from scripts import a800_face_marked_cardinality as marked

import a800_face_conjunction_budget as current

ROOT=Path('/dev/shm/face_complement_cardinality_20261204')
NATIVE_ROWS=os.environ.get('FACE_COUNT_IMPLEMENTATION')=='native_rows'
OUT=ROOT/'native_rows' if NATIVE_ROWS else ROOT
read,write,pin,verify,sha=current.read,current.write,current.pin,current.verify,current.sha
gaze,native,official=current.gaze,current.native,current.official
LEAVES=('MATCH','MATCH_CONTROL','NONMATCH')
ARMS=('MATCH','MATCH_CONTROL','REFLECTED','POS','COMPLEMENT')


def prompts(r):
    pos=marked.question(r,'FOVEA_NOW')
    n=len(r['choices'])
    rng=np.random.RandomState(int(marked.fingerprint(r['frame'],r['query'],'complement')[:8],16))
    second=rng.permutation(n).tolist()
    positive=marked.question({**r,'choices':second},'FOVEA_NOW')
    claim='that match the referring phrase:'
    assert positive.count(claim)==1
    negative=positive.replace(claim,'that do NOT match the referring phrase:').replace(
        'Count only matches, so zero is possible.','Count only clear non-matches, so zero is possible.')
    assert negative!=positive
    return [pos,positive,negative],[r['choices'],second,second]


def normal(logits,permutation):
    out=np.zeros(len(permutation),float)
    out[permutation]=np.asarray(logits)-logsumexp(logits)
    return out


def combine(logprobs):
    x,y,z=logprobs
    complement=z[::-1]
    return {name:softmax(v) for name,v in zip(ARMS,(x,y,complement,.5*(x+y),.5*(x+complement)),strict=True)}


def decision(x):
    return min(len(x)-1,int(np.searchsorted(np.cumsum(x),.5,side='left')))


def contract():
    native.contract()
    x=np.array([-.1,-3.,-4.,-5.])
    reverse=x[::-1]
    both=combine([x,x,reverse])
    np.testing.assert_allclose(both['POS'],both['COMPLEMENT'])
    assert decision(both['COMPLEMENT'])==0
    assert decision(np.array([0.2,0.3,0.5]))==1
    desc=dict(frame=3,tracks=[3,7],query='q',text='white cars',choices=[2,0,1])
    p,m=prompts(desc)
    assert 'do NOT match' in p[-1] and m[1]==m[2]
    print('PASS complement reflection and degree-preserving option controls',flush=True)


def prepare():
    guard=gaze.generation_guard()
    contract()
    old_plan=marked.OUT/'plan.json'
    old_master=marked.OUT/'before_GT.json'
    b=read(old_master)
    assert not b['GT_open_attempts'] and b['plan']==sha(old_plan)
    offsets=read(old_plan)['cases']
    old={}
    for k,h in b['units'].items():
        f=marked.OUT/'units'/k/'sealed.json'
        assert sha(f)==h
        a=read(f)
        score=f.with_name('answers.json')
        assert sha(score)==a['answers'] and not a['GT_open_attempts']
        old[k]=dict(seal=pin(f),scores=pin(score),expected=len(offsets[k]['rows']))
    assert len(old)==16 and sum(a['expected'] for a in old.values())==354 and not guard
    write(OUT/'plan.json',dict(previous=old,inputs=dict(map(pin,(old_plan,old_master,OUT/'PROTOCOL.md'))),
              GT_open_attempts=0))
    print('SEALED SAME-VIEW COMPLEMENT PLAN',sum(a['expected'] for a in old.values()),flush=True)


@torch.inference_mode()
def forward(backend,groups,letters):
    # Same Qwen trie attention used by the shared-root teacher. Read numeric-label logits at each leaf.
    model=backend.model
    end,leaf=native.spectrum(groups)
    records=[s[0] for s in groups]
    feed={k:torch.cat([r[k] for r in records],dim=-1)
          for k in ('input_ids','position_ids','mm_token_type_ids') if k in records[0]}
    for k in ('pixel_values','image_grid_thw'):
        feed[k]=torch.cat([r[k] for r in records],dim=0)
    raw=feed['input_ids']
    idx=torch.arange(len(end),device=raw.device)
    allowed=(idx[None,:]<=idx[:,None])&(idx[None,:]<raw.new_tensor(end)[None,:])
    feed['attention_mask']=torch.zeros_like(allowed,dtype=model.dtype).masked_fill(~allowed,
                                    torch.finfo(model.dtype).min)[None,None]
    ot=model.model(**feed,use_cache=False).last_hidden_state[0,raw.new_tensor(leaf)]
    weight=model.lm_head.weight.index_select(0,raw.new_tensor(letters)).float()
    logits=torch.nn.functional.linear(ot.float(),weight).cpu().numpy()
    nt=sum(s[3] for s in groups)
    return logits,dict(vision=nt,language=int(raw.numel()-nt))


def share_prepare(backend, image, questions):
    n,ids,bind=native.joint.encode_views(backend,[image],questions)
    return bind(ids[0]),ids,n


@torch.inference_mode()
def native_rows(backend, groups, letters):
    model=backend.model
    core=model.model
    records=[x[0] for x in groups]
    pixels=torch.cat([r['pixel_values'] for r in records],dim=0)
    grid=torch.cat([r['image_grid_thw'] for r in records],dim=0)
    image,deep=core.get_image_features(pixels,grid)
    counts=[x[2] for x in groups]
    paths=[row for s in groups for row in s[1]]
    copies=[len(g[1]) for g in groups]
    assert all(n>0 for n in copies)
    tokenizer=backend.processor.tokenizer
    tokenizer.padding_side='left'
    padded=tokenizer.pad(dict(input_ids=paths),padding=True,return_tensors='pt').to(backend.device)
    ids,attention=padded['input_ids'],padded['attention_mask']
    grid_for_rows=grid.repeat_interleave(grid.new_tensor(copies),dim=0)
    pos,_=core.get_rope_index(ids,image_grid_thw=grid_for_rows,attention_mask=attention)
    embedding=core.get_input_embeddings()(ids)
    image_embeddings=torch.cat([a for a,n in zip(image,copies,strict=True) for _ in range(n)],dim=0).to(embedding)
    visual_mask,_=core.get_placeholder_mask(ids,embedding,image_features=image_embeddings)
    embedding=embedding.masked_scatter(visual_mask,image_embeddings)
    auxiliary=[]
    for layer in deep:
        pieces=layer.split(counts,dim=0)
        auxiliary.append(torch.cat([a for a,n in zip(pieces,copies,strict=True) for _ in range(n)],dim=0))
    result=core.language_model(input_ids=None,position_ids=pos,attention_mask=attention,
               inputs_embeds=embedding,visual_pos_masks=visual_mask[...,0],deepstack_visual_embeds=auxiliary,
               use_cache=False)
    logits=model.lm_head(result.last_hidden_state[:,-1,:])[:,letters].float().cpu().numpy()
    dispatched=sum(n*m for n,m in zip(counts,copies,strict=True))
    spend=dict(vision=sum(counts),language=sum(map(len,paths))-dispatched,decoder_image_tokens=dispatched)
    return logits,spend


@torch.inference_mode()
def check_one(backend,image,questions,letters,mappings,trial,cost):
    handle=marked.observe(backend)
    begin=perf_counter()
    try:
        stock=backend.forward([[image]]*3,questions)
    finally:
        handle.remove()
    n=len(mappings[0])
    before=[np.exp(normal(r['label_logits'][:n],m)) for r,m in zip(stock,mappings,strict=True)]
    after=[np.exp(normal(z[:n],m)) for z,m in zip(trial,mappings,strict=True)]
    cost.update(audit_vision=sum(r['visual_tokens'] for r in stock),audit_calls=len(stock),
                audit_wall=perf_counter()-begin)
    return [np.abs(x-y).tolist() for x,y in zip(before,after,strict=True)]


def acquire(key, spec, teacher, guard, letters):
    from flex_uda.teacher.decompose_inputs import images_sha
    f=OUT/'answers'/key/'seal.json'
    if f.exists():
        a=read(f)
        assert a['old']==spec['seal'] and not a['GT_open_attempts']
        verify(a['answers'])
        return pin(f)
    begin=perf_counter()
    target,vid=key.split('/')
    md=gaze.subset_metadata(target,vid)
    bank=md['videos'][vid]
    old=verify(spec['scores'])
    assert len(old)==spec['expected']
    case=read(marked.OUT/'plan.json')['cases'][key]
    assert case['tracker_sha']==marked.fingerprint(*bank['lines'])
    images=Path(bank['image_root'])
    ext='.jpg' if target=='SportsMOT' else '.png'
    boxes={tuple(x):tuple(map(float,r.split(',')[2:6])) for x,r in zip(bank['observations'],bank['lines'],strict=True)}
    cost=Counter()
    output=[]
    live_audit=[]
    for at in range(0,len(old),4):
        chunk=old[at:at+4]
        board=[]
        all_q,perms=[],[]
        t0=perf_counter()
        for row in chunk:
            assert max(row['causal_frames'])==row['frame']
            with Image.open(images/f"{row['frame']:06d}{ext}") as pic:
                frame=pic.convert('RGB')
            pix=marked.render('FOVEA_NOW',row,frame,None,boxes)
            info=row['answers']['FOVEA_NOW']
            assert images_sha([pix])==info['pixel_sha']
            board.append(pix)
            questions,maps=prompts(row)
            assert marked.fingerprint(questions[0])==info['prompt_sha']
            all_q.append(questions)
            perms.append(maps)
        cost['render']+=perf_counter()-t0
        t0=perf_counter()
        packs=([share_prepare(teacher.backend,pix,q) for pix,q in zip(board,all_q,strict=True)] if NATIVE_ROWS
               else [native.branch_data(teacher.backend,[pix],q) for pix,q in zip(board,all_q,strict=True)])
        torch.cuda.synchronize()
        cost['prepare']+=perf_counter()-t0
        assert all(a[2 if NATIVE_ROWS else 3]==192 for a in packs)
        t0=perf_counter()
        values,used=(native_rows if NATIVE_ROWS else forward)(teacher.backend,packs,letters)
        torch.cuda.synchronize()
        cost['forward']+=perf_counter()-t0
        cost.update(used)
        cost.update(batches=1,panels=len(chunk),leaves=3*len(chunk))
        assert len(values)==3*len(chunk)
        if NATIVE_ROWS and at==0:
            live_audit=check_one(teacher.backend,board[0],all_q[0],letters,perms[0],values[:3],cost)
        for i,row in enumerate(chunk):
            n=len(row['choices'])
            logits=values[3*i:3*i+3,:n]
            l=[normal(a,b) for a,b in zip(logits,perms[i],strict=True)]
            d=combine(l)
            r=row['answers']['FOVEA_NOW']
            output.append(dict(frame=row['frame'],query=row['query'],tracks=row['tracks'],
                      prior=r['probability'],pixel=r['pixel_sha'],logits=logits.tolist(),permutations=perms[i],
                      method={a:v.tolist() for a,v in d.items()},prompts=[marked.fingerprint(s) for s in all_q[i]]))
        teacher.backend.check_versions()
    assert not guard and len(output)==spec['expected']
    score=f.with_name('answers.json')
    write(score,output)
    write(f,dict(key=key,old=spec['seal'],answers=pin(score),cost=cost,wall=perf_counter()-begin,
                 peak=torch.cuda.max_memory_allocated(),live_audit=live_audit,GT_open_attempts=0))
    return pin(f)


def worker(g):
    from scripts.a800_face_causal_pareto_kd import configure
    guard=gaze.generation_guard()
    configure()
    plans=read(OUT/'plan.json')
    admission=read(OUT/'resources.json')
    assert admission['plan']==sha(OUT/'plan.json')
    teacher=native.native.IncrementalTeacher(native.native.cold.kd.ROOT,[],
                    OUT/f'worker_{g}.sqlite',pf_mode='FACE_V6')
    tokens=[teacher.backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in marked.MARKS]
    assert all(len(a)==1 for a in tokens)
    letters=[a[0] for a in tokens]
    assert len(set(letters))==len(tokens)
    outputs={q:acquire(q,plans['previous'][q],teacher,guard,letters) for q in admission['jobs'][g]}
    f=teacher.close()
    assert f['backend_unmodified'] and not f['cache_hits'] and f['teacher_weight_sha256']==native.EXPECTED_WEIGHT_SHA
    assert not guard
    write(OUT/f'worker_{g}.json',dict(units=outputs,model=f,GT_open_attempts=0))


def launch():
    p=OUT/'plan.json'
    plan=read(p)
    assert not plan['GT_open_attempts'] and all(sha(Path(f))==h for f,h in plan['inputs'].items())
    start=perf_counter()
    state=native.native.cold.snapshot()
    devices=[g for g,r in sorted(state.items(),key=lambda z:(len(z[1]['jobs']),-int(z[1]['memory.free'])))
              if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    assert devices
    s=plan['previous']
    todo={g:[] for g in devices}
    balance=Counter()
    for k,c in sorted(s.items(),key=lambda q:-q[1]['expected']):
        g=min(devices,key=balance.__getitem__)
        todo[g].append(k)
        balance[g]+=c['expected']
    write(OUT/'resources.json',dict(jobs=todo,resources=state,plan=sha(p)))
    print('ADMITTED COMPLEMENT COUNT A800',dict(balance),flush=True)
    def run(g):
        with (OUT/f'gpu_{g}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u',__file__,'worker',g],stdout=fd,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),check=True)
    with ThreadPoolExecutor(len(devices)) as pool:
        list(pool.map(run,devices))
    workers=[pin(OUT/f'worker_{g}.json') for g in devices]
    outputs={k:s for a in workers for k,s in verify(a)['units'].items()}
    assert set(outputs)==set(s)
    costs=sum((Counter(verify(r)['cost']) for r in outputs.values()),Counter())
    assert costs['panels']==354 and costs['vision']==354*192 and costs['leaves']==1062
    write(OUT/'before_GT.json',dict(units=outputs,workers=workers,costs=costs,wall=perf_counter()-start,
              inputs=dict(map(pin,(p,OUT/'resources.json',OUT/'PROTOCOL.md'))),GT_open_attempts=0))
    print('SEALED ALL COMPLEMENT COUNTS',costs,flush=True)


def assess_unit(job):
    from scripts.a800_face_proxy_risk import truth
    a,spec,refs=job
    evidence=verify(a)
    target,v=evidence['key'].split('/')
    md=gaze.subset_metadata(target,v)
    obs=md['videos'][v]['observations']
    y=truth(md,target,v)
    map_cols={tuple(k):i for i,k in enumerate(obs)}
    queries={q['expression_id']:i for i,q in enumerate(md['episodes'])}
    values={}
    for d,ref in refs.items():
        e=verify(ref)
        p=verify(verify(e['audit']['source'])['parent'])
        _,obs_src,_,raw,*_=current.parent.old.inputs(p['before'],p['evidence'])
        np.testing.assert_array_equal(obs,obs_src)
        brief=e['tasks']['MIXED_RSI']
        keep=official.fair.source_mask(brief,e['pins']['MIXED_RSI'],md)
        values[d]=(raw,keep)
    statistics=defaultdict(lambda:defaultdict(Counter))
    old=verify(spec['scores'])
    responses=verify(evidence['answers'])
    assert len(old)==len(responses)
    discrepancy=[]
    median_flip=0
    for x,row in zip(old,responses,strict=True):
        assert (x['frame'],x['query'],x['tracks'])==(row['frame'],row['query'],row['tracks'])
        q=queries[row['query']]
        js=[map_cols[row['frame'],k] for k in row['tracks']]
        labels=y[q,js]
        g=int(labels.sum())
        ids=np.array(row['tracks'])
        scores={name:np.array(r) for name,r in row['method'].items()}
        scores['BEFORE']=np.array(row['prior'])
        discrepancy.extend(abs(scores['MATCH']-scores['BEFORE']).tolist())
        median_flip+=int(decision(scores['MATCH'])!=decision(scores['BEFORE']))
        nums={k:decision(p) for k,p in scores.items()}
        for d,(raw,keep) in values.items():
            priority=keep[q,js]
            rank=np.lexsort((ids,-raw[q,js],~priority))
            n=int(priority.sum())
            sure=np.zeros(len(js)+1)
            sure[n]=1.
            for k,dist in {**scores,'CURRENT':sure}.items():
                guess=nums.get(k,n)
                tp=int(labels[rank[:guess]].sum())
                f1=(1. if g==guess==0 else 2*tp/(g+guess))
                error=abs(g-guess)
                rps=np.mean((np.cumsum(dist)[:-1]-(np.arange(len(dist)-1)>=g))**2)
                statistics[d][k].update(lists=1,exact=int(g==guess),mae=error,matched=tp,
                        empty_false=int(g==0 and guess>0),presence_miss=int(g>0 and guess==0),rps=float(rps),
                        f1=f1,empty_lists=int(g==0),predicted=guess,gold=g)
    return evidence['key'],dict(statistics),discrepancy,median_flip


def evaluate():
    t=perf_counter()
    f=OUT/'before_GT.json'
    e=read(f)
    assert not e['GT_open_attempts'] and all(sha(Path(p))==h for p,h in e['inputs'].items())
    source_qa=[]
    stock_qa=[]
    for ptr in e['units'].values():
        q=verify(ptr)
        for a in verify(q['answers']):
            source_qa.extend(np.abs(np.asarray(a['method']['MATCH'])-a['prior']).tolist())
        stock_qa.extend(z for row in q.get('live_audit',[]) for z in row)
    source_p99=float(np.quantile(source_qa,.99))
    stock_p99=float(np.quantile(stock_qa,.99)) if stock_qa else None
    ok=(stock_p99 is not None and stock_p99<=.06 and source_p99<=.10)
    if NATIVE_ROWS:
        write(OUT/'PARITY.json',dict(source_p99=source_p99,live_stock_p99=stock_p99,passes=ok,
                                     source=pin(f),GT_open_attempts=0))
        if not ok:
            print('PARITY FAILED',stock_p99,source_p99,flush=True)
            return
    original=current.OUT/'tracking'/'before_GT.json'
    refs={verify(x)['key']:x for x in read(original)['units'].items()}
    plan=read(OUT/'plan.json')
    jobs=[]
    for k,v in e['units'].items():
        target,vid=k.split('/')
        jobs.append((v,plan['previous'][k],{d:refs[d+'/'+vid] for d in marked.TARGETS[target]}))
    with ProcessPoolExecutor(12) as pool:
        results=list(pool.map(assess_unit,jobs))
    grouped=defaultdict(lambda:defaultdict(Counter))
    strata=defaultdict(dict)
    diff=[]
    flips=0
    for k,x,delta,flip in results:
        diff.extend(delta)
        flips+=flip
        for d,y in x.items():
            strata[d][k]=y
            for a,b in y.items():
                grouped[d][a].update(b)

    def normalize(x):
        return {k:dict(v,MAE=v['mae']/v['lists'],F1=v['f1']/v['lists'],RPS=v['rps']/v['lists'],
                       accuracy=v['exact']/v['lists']) for k,v in x.items()}
    direction={d:normalize(z) for d,z in grouped.items()}
    rng=np.random.RandomState(0)
    bands={}
    for d,r in strata.items():
        if d in ('C2','C5'):
            continue
        l=list(r.values())
        k=len(l)
        picks=rng.randint(0,k,size=(2000,k))
        mass=np.array([c['COMPLEMENT']['lists'] for c in l])
        out={}
        for key in ('POS','CURRENT'):
            ci={}
            for metric in ('mae','f1'):
                values=np.array([c['COMPLEMENT'][metric]-c[key][metric] for c in l])
                ci[metric]=np.quantile(values[picks].sum(1)/mass[picks].sum(1),[.025,.975]).tolist()
            out[key]=ci
        bands[d]=out
    gates={}
    for d,r in direction.items():
        c=r['COMPLEMENT']
        controls=[r[m] for m in ('CURRENT','POS')]
        gates[d]=(min(x['MAE'] for x in controls)-c['MAE']>=.1
                  and c['F1']>=max(x['F1'] for x in controls))
    domains={k:all(gates[d] for d in ds) for k,ds in marked.TARGETS.items()}
    checks=[x for s in e['units'].values() for arr in verify(s).get('live_audit',[]) for x in arr]
    audit=float(np.quantile(checks,.99)) if checks else None
    archives=float(np.quantile(diff,.99))
    parity=(audit is not None and audit<=.06 and archives<=.10)
    records=dict(metrics=direction,by_video={d:{k:normalize(x) for k,x in r.items()} for d,r in strata.items()},
                 interval=bands,gates=gates,targets=domains,cost=e['costs'],wall=e['wall'],workers=len(e['workers']),
                 peak=max(verify(s)['peak'] for s in e['units'].values()),source=dict(map(pin,(f,original))),
                 old_pack_p99=archives,median_changes=flips,live_stock_p99=audit,parity=parity,
                 implementation='native_rows' if NATIVE_ROWS else 'ancestor_trie',eval_wall=perf_counter()-t)
    write(OUT/'RESULT.json',records)
    print('FROZEN COMPLEMENT COUNTS',domains,
          {d:{a:(r['MAE'],r['F1']) for a,r in x.items() if a in ('CURRENT','BEFORE','POS','COMPLEMENT')}
           for d,x in direction.items()},flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('phase',choices=('prepare','launch','worker','evaluate'))
    args.add_argument('gpu',nargs='?')
    a=args.parse_args()
    if a.phase=='worker':
        worker(a.gpu)
    else:
        dict(prepare=prepare,launch=launch,evaluate=evaluate)[a.phase]()
