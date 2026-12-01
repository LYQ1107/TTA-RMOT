"""Reuse frozen visual and language computation without altering foveal pixels."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import copy
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from scripts import a800_face_shared_region as shared
from scripts.a800_face_tile_density import OUT as TILE
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME='face_true_crop_cache_20261202'
OUT=shared.OUT.parent/NAME
ARMS=('REF','PACK','CACHE')


def image_segments(sequence, end_token):
    stops=[i+1 for i,v in enumerate(sequence) if v==end_token]
    assert len(stops)==2 and stops[0]<stops[1]<len(sequence)
    return tuple(stops)


def contract():
    seq=[12,1,5,5,2,6,1,5,2,7,13]
    i,j=image_segments(seq,2)
    assert (i,j)==(5,9)
    assert seq[:i]+seq[i:j]+seq[j:]==seq
    assert seq[:i].count(5)==2 and seq[i:j].count(5)==1 and seq[j:].count(5)==0
    print('verified two complete visual prefixes and independent text suffix',flush=True)


def encode_many(backend, images):
    data=backend.processor.image_processor(images=images,return_tensors='pt').to(backend.device)
    grids=data['image_grid_thw']
    features,raw=backend.model.model.get_image_features(data['pixel_values'],grids)
    sizes=[len(x) for x in features]
    depths=zip(*(torch.split(l,sizes) for l in raw),strict=True)
    return [shared.Visual(g[None],a,b) for g,a,b in zip(grids,features,depths,strict=True)]


def before_answers(backend, views, prompts):
    proc=backend.processor
    tok=proc.tokenizer
    a,b=[len(x.tokens) for x in views]
    seq=[]
    for p in prompts:
        u,v,w=p.split(proc.image_token)
        seq.append(tok.encode(u+proc.image_token*a+v+proc.image_token*b+w,add_special_tokens=False))
    first_local,tail=image_segments(seq[0],backend.model.config.vision_end_token_id)
    assert all(x[:tail]==seq[0][:tail] for x in seq)
    assert seq[0][:first_local].count(backend.model.config.image_token_id)==a
    assert seq[0][first_local:tail].count(backend.model.config.image_token_id)==b
    assert all(backend.model.config.image_token_id not in x[tail:] for x in seq)
    n=max(map(len,seq))
    ids=views[0].grid.new_tensor([x+[tok.pad_token_id]*(n-len(x)) for x in seq])
    mask=views[0].grid.new_tensor([[1]*len(s)+[0]*(n-len(s)) for s in seq])
    grids=torch.cat([x.grid for x in views],dim=0).repeat(len(prompts),1)
    pos,_=backend.model.model.get_rope_index(ids,grids,attention_mask=mask)
    last=ids.new_tensor([len(x)-tail-1 for x in seq])
    return ids,mask,pos,first_local,tail,last


def feature_prefill(backend, view, ids, pos, mask, past):
    model=backend.model.model
    footprint=ids==backend.model.config.image_token_id
    inputs=model.get_input_embeddings()(ids)
    inputs=inputs.masked_scatter(footprint[...,None].expand_as(inputs),view.tokens.to(inputs))
    return model.language_model(inputs_embeds=inputs,position_ids=pos,attention_mask=mask,
                                 use_cache=True,past_key_values=past,visual_pos_masks=footprint,
                                 deepstack_visual_embeds=list(view.deep)).past_key_values


def cached_answer(backend,first,second,prompts,prior):
    ids,mask,coords,loc,tail,last=before_answers(backend,[first,second],prompts)
    prefix=ids[0,:loc]
    starts=coords[:,0,:loc]
    prefix_work=0
    if prior is None:
        root=feature_prefill(backend,first,prefix[None],starts[:,None],mask[:1,:loc],None)
        prior=(root,prefix,starts)
        prefix_work=loc
    root,known,positions=prior
    assert torch.equal(prefix,known) and torch.equal(positions,starts) and root.get_seq_length()==loc
    # Dynamic layer updates allocate a replacement concatenation. Branches borrow immutable prefix tensors.
    branch=copy(root)
    branch.layers=[copy(layer) for layer in root.layers]
    second_cache=feature_prefill(backend,second,ids[:1,loc:tail],coords[:,:1,loc:tail],mask[:1,:tail],branch)
    assert second_cache.get_seq_length()==tail and root.get_seq_length()==loc
    second_cache.batch_repeat_interleave(len(prompts))
    report=backend.model.model.language_model(input_ids=ids[:,tail:],position_ids=coords[:,:,tail:],
          attention_mask=mask,past_key_values=second_cache,use_cache=True).last_hidden_state
    chosen=report[torch.arange(len(prompts),device=ids.device),last]
    z=backend.model.lm_head(chosen)[:,[backend.yes_id,backend.no_id]].float()
    work=prefix_work+tail-loc+int(mask[:,tail:].sum())
    visual_work=len(second.tokens)+(len(first.tokens) if prefix_work else 0)
    return (z[:,0]-z[:,1]).tolist(),prior,visual_work,work-visual_work


@torch.inference_mode()
def measure(teacher,row,old):
    b=teacher.backend
    sync=lambda:shared.synchronize(b)
    src=Path(row['image'])
    assert shared.file_sha(src)==row['image_sha']
    with Image.open(src) as f:
        frame=f.convert('RGB')
    bounds=shared.clip_xyxy(row['boxes'],*frame.size)/np.asarray(frame.size*2)
    loc=(bounds[:,:2]+bounds[:,2:])*.5
    words=[q['text'] for q in row['queries']]
    shift=row['i']%len(ARMS)
    arms={}
    for arm in ARMS[shift:]+ARMS[:shift]:
        t=sync()
        low=shared.encode(b,shared.resize(frame,448))
        tower_calls=1
        slots=[]
        keys=[shared.prompts_for(b,words,pt) for pt in loc]
        crops=[b.upstream['crop_with_margin'](frame,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
               for box in row['boxes']]
        step=1 if arm=='REF' else 4
        for start in range(0,len(crops),step):
            block=crops[start:start+step]
            slots.extend(encode_many(b,block))
            tower_calls+=1
        prep=sync()-t
        begin=sync()
        margins=[]
        seen=None
        a=c=0
        for view,q in zip(slots,keys,strict=True):
            if arm=='CACHE':
                x,seen,v,ll=cached_answer(b,low,view,q,seen)
            else:
                x,v,ll=shared.embed_and_answer(b,low,view,q)
            margins.append(x)
            a+=v
            c+=ll
        language=sync()-begin
        assert np.isfinite(margins).all()
        arms[arm]=dict(margins=margins,tower_calls=tower_calls,images=len(crops)+1,
                       encoder_tokens=len(low.tokens)+sum(len(v.tokens) for v in slots),visual_work=a,text_work=c,
                       prep=prep,decode=language,seconds=prep+language)
    expected=np.array(old['views']['PIXEL']['margins'])
    drift=float(np.abs(expected-arms['REF']['margins']).max())
    assert drift<=.35,drift
    return arms,drift


def worker(shard):
    shared.configure_worker()
    guard=shared.generation_guard()
    p,src,rows=shared.inputs()
    old=TILE/'before_GT.json'
    provider=shared.read(old)
    assert not provider['GT_open_attempts'] and provider['plan']==shared.file_sha(p)
    admission=OUT/'admission.json'
    schedule=shared.read(admission)
    assert schedule['plan']==shared.file_sha(p) and schedule['prior']==shared.file_sha(src)
    teacher=shared.PeripheralFovealTeacher(shared.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    b.pre_hook.remove()
    b.post_hook.remove()
    done={}
    for i in schedule['shards'][shard]:
        r=rows[i]
        t=TILE/'answers'/f'{i:03}.json'
        digest=shared.file_sha(t)
        assert provider['files'][str(t)]==digest
        f=OUT/'answers'/f'{i:03}.json'
        if f.exists():
            z=shared.read(f)
            assert z['provider']==digest and z['i']==i and not z['GT_open_attempts']
            done[str(f)]=shared.file_sha(f)
            continue
        old_answer=shared.read(t)
        assert not old_answer['GT_open_attempts'] and old_answer['i']==i
        data,drift=measure(teacher,r,old_answer)
        bank={m:np.array(z['margins']) for m,z in data.items()}
        readouts={}
        for d in r['directions']:
            readouts[d]=[]
            for j,q in enumerate(r['queries']):
                k=len(q['parent'][d])
                x={m:shared.indices(arr[:,j],r['track_ids'],k) for m,arr in bank.items()}
                assert all(len(w)==k for w in x.values())
                readouts[d].append(x)
        assert not guard
        shared.atomic_json(f,dict(i=i,arms=data,provider=digest,drift=drift,readouts=readouts,
                                  peak=torch.cuda.max_memory_allocated(b.device),weight=b.weight_sha,GT_open_attempts=0))
        done[str(f)]=shared.file_sha(f)
        print(i,r['target'],r['video'],round(data['REF']['seconds']/data['CACHE']['seconds'],3),drift,flush=True)
    proof=b.seal_frozen()
    teacher.close()
    assert not guard
    shared.atomic_json(OUT/f'worker_{shard}.json',dict(proof=proof,admission=shared.file_sha(admission),files=done,
                                                       GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p,src,rows=shared.inputs()
    f=OUT/'before_GT.json'
    seal=shared.read(f)
    assert not seal['GT_open_attempts'] and seal['src']==shared.file_sha(src) and seal['plan']==shared.file_sha(p)
    truth_bank={}
    cost,errors,metrics=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    unit=[]
    providers=[]
    for r in rows:
        source=OUT/'answers'/f"{r['i']:03}.json"
        assert seal['files'][str(source)]==shared.file_sha(source)
        answer=shared.read(source)
        assert answer['weight']==shared.EXPECTED_WEIGHT_SHA and not answer['GT_open_attempts']
        providers.append(answer['drift'])
        t,v=r['target'],r['video']
        if (t,v) not in truth_bank:
            meta=shared.subset_metadata(t,v)
            truth_bank[t,v]=({e['expression_id']:j for j,e in enumerate(meta['episodes'])},truth(meta,t,v))
        codes,y=truth_bank[t,v]
        ref=np.asarray(answer['arms']['REF']['margins'])
        for m,res in answer['arms'].items():
            c=cost[t,m]
            c.update({a:b for a,b in res.items() if a!='margins'})
            c['peak']=max(c['peak'],answer['peak']/2**30)
            values=np.array(res['margins'])
            err=errors[t,m]
            err.update(n=ref.size,abs=float(np.abs(expit(ref)-expit(values)).sum()),flips=int(((ref>0)!=(values>0)).sum()))
            err['max']=max(err['max'],float(np.abs(ref-values).max()))
        for d,quests in answer['readouts'].items():
            for j,q in enumerate(r['queries']):
                k=len(q['parent'][d])
                target=y[codes[q['q']],r['candidate_rows']]
                n=int(target.sum())
                active=0<k<len(target)
                hits={}
                for m,idx in quests[j].items():
                    h=int(target[idx].sum())
                    hits[m]=h
                    z=metrics[d,m]
                    z.update(list=1,active=int(active),hits=h,hits_active=h if active else 0,
                             changed=int(idx!=quests[j]['REF']),F1=2*h/(n+k) if active else 0)
                unit.append(dict(i=r['i'],d=d,q=q['q'],active=active,n=n,k=k,hits=hits))
    reduction={}
    for m in ARMS[1:]:
        sides={d:metrics[d,m]['F1']/metrics[d,m]['active']-metrics[d,'REF']['F1']/metrics[d,'REF']['active']
               for d in shared.PAIRS}
        t=sum(c['seconds'] for (_,a),c in cost.items() if a=='REF')/sum(
            c['seconds'] for (_,a),c in cost.items() if a==m)
        counts=[errors[target,m] for target in ('Dance','KITTI-V2','SportsMOT')]
        n=sum(z['n'] for z in counts)
        abs=sum(z['abs'] for z in counts)/n
        flop=sum(z['flips'] for z in counts)/n
        reduction[m]=dict(deltas=sides,speed=t,MAE=abs,flip_rate=flop,
                          passed=t>=1.50 and min(sides.values())>=-.005 and abs<=.005 and flop<=.01)
    times=('tower_calls','images','encoder_tokens','visual_work','text_work','prep','decode','seconds','peak')
    by_cost=[[t,m,*[z[n] for n in times]] for (t,m),z in sorted(cost.items())]
    by_error=[[t,m,z['n'],z['abs']/z['n'],z['flips'],z['flips']/z['n'],z['max']] for (t,m),z in sorted(errors.items())]
    fields=('list','active','hits','hits_active','changed')
    by_direction=[[d,m,*[z[k] for k in fields],z['F1']/z['active']] for (d,m),z in sorted(metrics.items())]
    shared.atomic_json(PUBLIC/(NAME+'.json'),dict(cost=by_cost,errors=by_error,metrics=by_direction,reduction=reduction,
         details=unit,wall=seal['wall'],reference_max_delta=max(providers),seal=shared.file_sha(f),GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 真裁剪的计算复用',
        f'单帧教师子路径的 CACHE 准入{"通过" if reduction["CACHE"]["passed"] else "未通过"}。'
        f'新顺序 REF 与已封存 PIXEL 的最大 logit 差 {max(providers):.4f}。'
        '所有变体保留同一对像素，在冻结视觉塔中按图切断注意力。',
        table(['模式','同步倍率','概率 MAE','符号翻转率','最差方向 F1 Δ','六向等权 F1 Δ'],
              [[m,q['speed'],q['MAE'],q['flip_rate'],min(q['deltas'].values()),mean(q['deltas'].values())]
                for m,q in reduction.items()]),
        table(['方向','模式','列表','可换名单','全命中','可换名单命中','变名单','可换F1'],by_direction),
        table(['预测域','模式','样本','概率 MAE','翻转数','翻转率','最大logit误差'],by_error),
        table(['预测域','模式','视觉塔调用','图像数','塔token','实算语言视觉token','实算语言文本token',
               '预处理和视觉秒','语言秒','子路径秒','工作器峰值GiB'],by_cost),
        f'系统分配到封存用 {seal["wall"]:.2f} 秒，包含三臂及加载。内容与成本来自 86 个 DEV 帧，'
        '固定人数预测先封存再离线评测。只有当前帧、生成零 GT，无跨帧复用和已加载答案。'
        '复用后的子路径秒不能作为完整视频冷启动端到端秒。',
        '[登记](face_true_crop_cache_protocol_20261202.md) · [机器明细](face_true_crop_cache_20261202.json)',
    ])+'\n')
    print(reduction,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.phase=='launch':
        shared.launch(OUT,'scripts.a800_face_true_crop_cache')
    elif a.phase=='worker':
        worker(a.index)
    else:
        globals()[a.phase]()
