"""Measure packed outfit and direct question branches on exactly the archived Dance clock."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
from hashlib import sha256 as digest
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import os
import string
import subprocess
import sys

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax

from scripts import a800_face_dance_dual_readout as legacy
from scripts import a800_face_visual_dividend as shared

MODULE='scripts.a800_face_dance_fused_head'
OUT=Path('/dev/shm/face_observation_router_20261204')/'dance'
PROTOCOL=OUT.parent/'PROTOCOL.md'
read,write,sha,pin,verify=shared.read,shared.write,shared.sha,shared.pin,shared.verify
gaze,run=shared.gaze,shared.run
MODES=('TEXT','FIXED_ANY','RSI_ANY')


def request_rows(notebook, plan):
    index={r['key']:r for r in notebook}
    batches={i['frame']:[index[k] for k in i['keys']] for i in plan}
    assert sum(len(x) for x in batches.values())==len(notebook)
    assert len(index)==len(notebook)
    assert all(all(r['frame_id']==t and r['causal_frames']==[t] and not r['cache_hit'] for r in rs)
               for t,rs in batches.items())
    return batches


def register():
    contract()
    guard=gaze.generation_guard()
    cases=legacy.live.harness()[0]
    src=legacy.OUT/'before_GT.json'
    z=read(src)
    assert len(cases)==50 and len(z['units'])==100 and not z['GT_open_attempts']
    initial={}
    texts=None
    for cell in cases:
        c=cell['case']
        d,v=c['pair'],c['evaluated_video']
        f=legacy.OUT/d/v/'dual_sealed.json'
        old=verify((str(f),z['units'][str(f)]))
        raw=legacy.OUT/d/v/'TEXT'/'sealed.json'
        text_ref=(str(raw),z['units'][str(raw)])
        old_root=verify(text_ref)
        assert not old['GT_open_attempts'] and not old_root['GT_open_attempts']
        assert old['exact']['replies'] and old['exact']['output']
        q=gaze.subset_metadata('Dance',v)['episodes']
        qset={e['query_text'] for e in q}
        assert len(qset)==17 and (texts is None or texts==qset)
        texts=qset
        initial[d+'/'+v]=dict(source=pin(f),text=text_ref,case=cell,
           calls=old['calls'],count=old['cost'].get('side_calls',0))
    assert not guard
    write(OUT/'plan.json',dict(units=initial,history=pin(src),protocol=pin(PROTOCOL),
                              queries=850,GT_open_attempts=0))
    print('FROZEN DANCE 50 VIDEO DIRECTION UNITS',sum(u['calls'] for u in initial.values()),flush=True)


def commands(teacher,spec,requests,ids,menu):
    teacher.set_videos([spec])
    t=requests[0]['frame_id']
    v=spec['video_id']
    frames=[]
    chosen=set()
    for r in requests:
        key,images,prompt,info=teacher.prepare(r)
        assert info['clip']['causal_frames']==[t] and info['clip']['route']=='FOVEAL_CLEAN'
        q=ids[r['query_id']]
        row=dict(key=key,img=images,prompt=prompt,order=None,state=None)
        text=r['query_text']
        kind=legacy.parts.description(text)
        track=r['track_id']
        if kind is not None:
            s=digest(f'{v}:{t}:{q}:{track}:0'.encode()).digest()
            order=np.random.RandomState(int.from_bytes(s[:4],'big')).permutation(4)
            (x1,y1,x2,y2)=info['input']['bbox']
            image=teacher.views.frame(('Dance',v),t)[0]
            center=f'{(x1+x2)/2/image.width:.3f} {(y1+y2)/2/image.height:.3f}'
            effective=dict(box=(x1,y1,x2-x1,y2-y1),parts=kind,permutation=order,text=text)
            whole,readout=legacy.parts.prompts(effective,image.width,image.height,
                                  teacher.prompts['official_single'],center=center)
            assert whole==info['input']['prompt']
            row.update(prompt=readout,key=digest(f'{key}\n{readout}'.encode()).hexdigest(),order=order)
            if track not in chosen:
                chosen.add(track)
                seed=int(digest(f'{v}/{t}/{track}/{q}/state'.encode()).hexdigest()[:8],16)
                side_order=np.random.RandomState(seed).permutation(len(menu))
                codes=' '.join(f'{a}: {menu[k]}.' for a,k in zip(string.ascii_uppercase,side_order))
                side=('Look only at the central person. Which one outfit describes this person? '
                      +codes+' Answer with one letter only.')
                row['state']=(side,side_order)
        assert row['key']==r['key']
        frames.append(row)
    return frames


@torch.inference_mode()
def forest_hidden(backend,parts):
    ends,leaves=shared.spectrum(parts)
    packs=[x[0] for x in parts]
    batch={k:torch.cat([x[k] for x in packs],dim=-1)
           for k in ('input_ids','position_ids','mm_token_type_ids') if k in packs[0]}
    batch.update({k:torch.cat([x[k] for x in packs]) for k in ('pixel_values','image_grid_thw')})
    dev=batch['input_ids']
    i=torch.arange(len(ends),device=dev.device)
    visible=(i[None,:]<=i[:,None])&(i[:,None]<dev.new_tensor(ends)[None,:])
    batch['attention_mask']=torch.zeros_like(visible,dtype=backend.model.dtype).masked_fill(
           ~visible,torch.finfo(backend.model.dtype).min)[None,None]
    output=backend.model.model(**batch,use_cache=False).last_hidden_state[0,dev.new_tensor(leaves)]
    visual=sum(x[3] for x in parts)
    return output,visual,int(dev.numel()-visual)


def token_map(backend,count):
    tok=backend.processor.tokenizer
    letters={s:tok.encode(s,add_special_tokens=False) for s in set(legacy.parts.CHOICES)|set(string.ascii_uppercase[:count])}
    assert all(len(v)==1 for v in letters.values())
    return [letters[l][0] for l in string.ascii_uppercase[:count]], [letters[l][0] for l in legacy.parts.CHOICES]


def packed_call(backend, rows, letter, style, matrix):
    start=perf_counter()
    ordering={}
    for j,r in enumerate(rows):
        sig=shared.images_sha(r['img'])
        atom=ordering.setdefault(sig,dict(picture=r['img'],text=[],dest=[]))
        atom['text'].append(r['prompt'])
        atom['dest'].append((j,False))
        if r['state'] is not None:
            atom['text'].append(r['state'][0])
            atom['dest'].append((j,True))
    groups=[shared.branch_data(backend,g['picture'],g['text']) for g in ordering.values()]
    dest=[idx for group in ordering.values() for idx in group['dest']]
    torch.cuda.synchronize()
    prep=perf_counter()-start
    start=perf_counter()
    h,visual,language=forest_hidden(backend,groups)
    wanted=list(dict.fromkeys([backend.yes_id,backend.no_id,*letter,*style]))
    take={x:i for i,x in enumerate(wanted)}
    raw=torch.nn.functional.linear(h,backend.model.lm_head.weight[wanted]).float().cpu().numpy()
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    reply=[dict() for _ in rows]
    for v,(idx,is_state) in zip(raw,dest,strict=True):
        r=rows[idx]
        if is_state:
            scores=v[[take[k] for k in letter]]
            canonical,p=legacy.sensor.report_probabilities(scores,r['state'][1],matrix)
            reply[idx].update(state=p.tolist(),state_logits=canonical.tolist())
        elif r['order'] is None:
            reply[idx]['root']=float(softmax(v[[take[backend.yes_id],take[backend.no_id]]])[0])
        else:
            head=v[[take[k] for k in style]][np.argsort(r['order'])]
            reply[idx]['root']=float(softmax(head)[3])
    assert len(reply)==len(rows)
    return reply,dict(prepare=prep,seconds=elapsed,visual=visual,language=language,
                      groups=len(ordering),forward=1)


def ordinary_call(backend, rows, token_ids):
    start=perf_counter()
    keys=[]
    def sink(_,args,kw,out):
        keys.extend(out.logits[:,-1,token_ids].detach().float().cpu().numpy())
    handle=backend.model.register_forward_hook(sink,with_kwargs=True)
    try:
        result=backend.forward([x['img'] for x in rows],[x['prompt'] for x in rows])
    finally:
        handle.remove()
    torch.cuda.synchronize()
    elapsed=perf_counter()-start
    answers=[]
    for item,k,r in zip(result,keys,rows,strict=True):
        p=item['yes_probability'] if r['order'] is None else float(softmax(k[np.argsort(r['order'])])[3])
        answers.append(p)
    return answers,dict(seconds=elapsed,language=sum(x['language_tokens'] for x in result),
                        visual=sum(x['visual_tokens'] for x in result),forward=1)


def replay_gpu(key,entry,teacher,guard):
    folder=OUT/'raw'/key
    path=folder/'sealed.json'
    if path.exists():
        s=read(path)
        assert s['original']==entry['source'] and not s['GT_open_attempts']
        verify(s['data'])
        return pin(path)
    d,v=key.split('/')
    old=verify(entry['source'])
    root=Path(entry['source'][0]).parent
    notebook=verify((str(root/'dual_actions.json'),old['files']['dual_actions.json']))
    ledger=verify((str(root/'dual_batches.json'),old['files']['dual_batches.json']))
    previous={a['frame']:a for a in ledger}
    order=request_rows(notebook,ledger)
    md=gaze.subset_metadata('Dance',v)
    video=md['videos'][v]
    obs=np.asarray(video['observations'])
    boxes=np.asarray([x.split(',')[2:6] for x in video['lines']],float)
    queries=md['episodes']
    ids={q['expression_id']:k for k,q in enumerate(queries)}
    matrix,menu=legacy.sensor.descriptions([q['query_text'] for q in queries])
    letters,style=token_map(teacher.backend,len(menu))
    history=[]
    spec=dict(target='Dance',video_id=v,image_root=video['image_root'],image_offset=0,
              extension='.png',delta=2,observations=history)
    rng=list(order)
    result=[]
    costs=Counter()
    start=perf_counter()
    for t,at in gaze.by_frame(obs).items():
        if t>rng[-1]:
            break
        for j in at:
            history.append(dict(frame_id=t,track_id=int(obs[j,1]),bbox_xywh=boxes[j].tolist()))
        if t not in order:
            continue
        begin=perf_counter()
        rows=commands(teacher,spec,order[t],ids,menu)
        scope=perf_counter()-begin
        if len(result)%2:
            plain,charge=ordinary_call(teacher.backend,rows,style)
            packed,spent=packed_call(teacher.backend,rows,letters,style,matrix)
        else:
            packed,spent=packed_call(teacher.backend,rows,letters,style,matrix)
            plain,charge=ordinary_call(teacher.backend,rows,style)
        before=previous[t]['answers']
        assert len(packed)==len(plain)==len(before)
        errors=[]
        difference=[]
        sequence=[]
        for p,base,legacy_answer in zip(packed,plain,before,strict=True):
            errors.append([abs(base-legacy_answer['yes_probability']),abs(p['root']-base)])
            state=p.get('state')
            old_probability=legacy_answer.get('side_probability')
            if state is not None:
                assert old_probability is not None
                difference.append(float(np.max(np.abs(np.asarray(state)-np.asarray(old_probability)))))
                sequence.append(dict(legacy_answer,side_probability=state,side_logits=p['state_logits']))
            else:
                assert old_probability is None
                sequence.append(legacy_answer)
        assert spent['visual']<=charge['visual']==100*len(rows)
        teacher.backend.check_versions()
        result.append(dict(frame=t,answers=sequence,err=errors,side_error=difference,
                           stock=charge,packed=spent,render=scope))
        costs.update(size=len(rows),side=len(difference),render=scope)
        costs.update({'stock_'+k:v for k,v in charge.items()})
        costs.update({'packed_'+k:v for k,v in spent.items()})
    assert costs['size']==entry['calls'] and costs['side']==entry['count'] and not guard
    f=folder/'states.json'
    write(f,result)
    write(path,dict(original=entry['source'],data=pin(f),cost=costs,key=key,elapsed=perf_counter()-start,
                    peak=torch.cuda.max_memory_allocated(),GT_open_attempts=0))
    return pin(path)


def worker(gpu):
    from scripts.a800_face_causal_pareto_kd import configure

    guard=gaze.generation_guard()
    configure()
    p=OUT/'plan.json'
    a=read(OUT/'admission.json')
    z=read(p)
    assert sha(p)==a['plan']
    teacher=shared.native.IncrementalTeacher(shared.native.cold.kd.ROOT,[],OUT/f'{gpu}.sqlite',pf_mode='FACE_V6')
    done={k:replay_gpu(k,z['units'][k],teacher,guard) for k in a['groups'][gpu]}
    proof=teacher.close()
    assert proof['teacher_weight_sha256']==shared.EXPECTED_WEIGHT_SHA and proof['backend_unmodified']
    assert not proof['cache_hits'] and not guard
    write(OUT/f'worker_{gpu}.json',dict(units=done,teacher=proof,GT_open_attempts=0))


def launch():
    guard=gaze.generation_guard()
    p=OUT/'plan.json'
    z=read(p)
    assert not z['GT_open_attempts'] and z['protocol']==list(pin(PROTOCOL))
    audit=shared.native.cold.snapshot()
    free=[g for g,r in sorted(audit.items(),key=lambda x:(len(x[1]['jobs']),-int(x[1]['memory.free'])))
          if 'A800' in r['name'] and int(r['memory.free'])>=20480]
    groups={g:[] for g in free}
    loads=Counter()
    for key,u in sorted(z['units'].items(),key=lambda x:-(x[1]['calls']+x[1]['count'])):
        g=min(free,key=loads.__getitem__)
        loads[g]+=u['calls']+u['count']
        groups[g].append(key)
    write(OUT/'admission.json',dict(audit=audit,plan=sha(p),groups=groups))
    st=perf_counter()
    def one(g):
        with (OUT/f'{g}.log').open('a') as f:
            subprocess.run([sys.executable,'-u','-m',MODULE,'worker',g],env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),
                           stdout=f,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(free)) as pool:
        list(pool.map(one,free))
    units={}
    workers={g:pin(OUT/f'worker_{g}.json') for g in free}
    counter=Counter()
    err=defaultdict(list)
    for ptr in workers.values():
        s=verify(ptr)
        assert not s['GT_open_attempts']
        units.update(s['units'])
    for ptr in units.values():
        s=verify(ptr)
        counter.update(s['cost'])
        for r in verify(s['data']):
            err['stock_vs_history'].extend(v[0] for v in r['err'])
            err['root'].extend(v[1] for v in r['err'])
            err['outfit'].extend(r['side_error'])
    parity={k:dict(n=len(v),p99=float(np.quantile(v,.99)),max=max(v)) for k,v in err.items()}
    assert len(units)==50 and counter['size']==1766 and counter['side']==831 and not guard
    assert counter['stock_forward']==counter['packed_forward'] and counter['packed_visual']<=counter['stock_visual']
    gate=parity['root']['p99']<=.075 and parity['outfit']['p99']<=.10
    write(OUT/'evidence.json',dict(plan=pin(p),units=units,workers=workers,cost=counter,parity=parity,
                                  gate=gate,elapsed=perf_counter()-st,GT_open_attempts=0))
    print('PACKED DANCE REPLIES SEALED',dict(counter),parity,gate,flush=True)


def contract():
    legacy.sensor.contract()
    shared.contract()
    assert request_rows([dict(key='a',frame_id=1,causal_frames=[1],cache_hit=False)],
                        [dict(frame=1,keys=['a'])])[1][0]['key']=='a'


def predict_unit(info):
    key,ptr,plan,anchor=info
    guard=gaze.generation_guard()
    torch.set_num_threads(1)
    d,v=key.split('/')
    seal=verify(ptr)
    old=verify(plan['source'])
    official=verify(anchor)
    frozen=verify(plan['text'])
    assert seal['original']==plan['source'] and not any(z['GT_open_attempts'] for z in (seal,old,frozen,official))
    root=Path(plan['source'][0]).parent
    notebook=verify((str(root/'dual_actions.json'),old['files']['dual_actions.json']))
    data=verify(seal['data'])
    case=plan['case']['case']
    md=gaze.subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    dest=OUT/'tracking'/'masks'/key
    dest.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    base,arm,*tail=legacy.consume(case,dest,None,md,journal=notebook,batches=data)
    text=frozen['task']
    tb=Path(text['folder'])/'predictions_seal.json'
    assert sha(tb)==frozen['files']['predictions/predictions_seal.json']
    ground=run.official.fair.source_mask(text,sha(tb),md)
    np.testing.assert_array_equal(base,ground)
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    short,preview,*_=legacy.consume(case,dest,None,md,journal=notebook,batches=data,cutoff=cut)
    small=obs[:,0]<=cut
    np.testing.assert_array_equal(base[:,small],short)
    reference=official['tasks']['BASE']
    card=dict(unit=dict(case=case),baseline_sha=official['pins']['BASE'])
    masks={
        'BASE':reference,
        'TEXT':text,
        **{'OLD_'+r['method']:r for r in old['tasks'] if r['method'] in ('RSI_ANY','FIXED_ANY')},
    }
    for label in ('FIXED_ANY','RSI_ANY'):
        m=arm[label]
        np.testing.assert_array_equal(m[:,small],preview[label])
        assert np.all(m>=base)
        tag='PACKED_'+label
        masks[tag]=run.official.compact.save_mask(dest/tag,md,m.ravel(),card,tag,reference)
    assert not guard
    return run.official.seal(dest,dict(key=key,tasks=masks,audit=dict(cost=seal['cost'],old_cost=old['cost'],
                                     fresh_raw=ptr,prefix=True,seconds=perf_counter()-start,fit=tail[-1])))


def generate():
    guard=gaze.generation_guard()
    tick=perf_counter()
    evidence,p=OUT/'evidence.json',OUT/'plan.json'
    e=read(evidence)
    z=verify(e['plan'])
    pin_id=verify(read(shared.OUT/'plan.json')['formal'])
    paths={verify(r)['key']:r for r in pin_id['units'].items()}
    assert len(z['units'])==len(e['units'])==50 and not e['GT_open_attempts']
    with ProcessPoolExecutor(16) as pool:
        out=dict(pool.map(predict_unit,((k,a,z['units'][k],paths[k]) for k,a in e['units'].items())))
    assert not guard and len(out)==50
    write(OUT/'tracking'/'before_GT.json',dict(units=out,sources=dict(map(pin,(p,evidence,PROTOCOL))),
          seconds=perf_counter()-tick,totals=dict(videos=50,queries=850),GT_open_attempts=0))
    print('PACKED DANCE PREDICTIONS SEALED',perf_counter()-tick,flush=True)


def evaluate():
    path=OUT/'tracking'
    labels=('TEXT','OLD_FIXED_ANY','OLD_RSI_ANY','PACKED_FIXED_ANY','PACKED_RSI_ANY')
    comparisons=[(a,'BASE') for a in labels]+[(a,'TEXT') for a in labels[1:]]
    comparisons.extend([('PACKED_RSI_ANY','OLD_RSI_ANY'),('PACKED_FIXED_ANY','OLD_FIXED_ANY'),
                        ('PACKED_RSI_ANY','PACKED_FIXED_ANY')])
    order=[verify(p)['key'] for p in read(shared.formal.previous.OUT/'before_GT.json')['units'].items()
           if verify(p)['key'].startswith(('C1/','C6/'))]
    o=run.official.evaluate(path,methods=labels,expected_units=50,unit_order=order,comparisons=comparisons,
                           aggregate_existing=(path/'official_receipts.json').exists())
    r=o['metrics']['native']
    old=read(Path('docs/a100_six_direction_20261122/face_dance_dual_readout_20261203.json'))['scores']
    for d,a in r.items():
        for x,y in (('TEXT','TEXT'),('OLD_FIXED_ANY','FIXED_ANY'),('OLD_RSI_ANY','RSI_ANY'),('BASE','WHOLE')):
            assert abs(a[x]['HOTA']-old[d][y]['HOTA'])<1e-10
    costs={}
    for d in r:
        raw=Counter()
        legacy_actual=Counter()
        for k,s in o['audits'].items():
            if k.startswith(f'native/{d}/'):
                raw.update(s['cost'])
                legacy_actual.update(s['old_cost'])
        costs[d]=dict(current=raw,direct_side_legacy=legacy_actual)
    new=read(OUT/'evidence.json')
    write(OUT/'DANCE.json',dict(score=o,resources=costs,gpu=pin(OUT/'evidence.json'),
                                numeric_gate=new['gate']))
    print('DANCE PAIRED TRACKING',{d:{a:s['HOTA'] for a,s in r.items()} for d,r in r.items()},flush=True)


if __name__=='__main__':
    parse=ArgumentParser()
    parse.add_argument('mode')
    parse.add_argument('gpu',nargs='?')
    opt=parse.parse_args()
    if opt.mode=='worker':
        worker(opt.gpu)
    else:
        globals()[opt.mode]()
