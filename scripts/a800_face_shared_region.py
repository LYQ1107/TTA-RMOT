"""Verify multiple trajectories from a shared panorama and explicit ROI grids."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import NamedTuple
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
import torch

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_reverse_caption import (
    OUT as SOURCE, ROOT, admit, chat, clip_xyxy, configure_worker, indices,
)
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME = 'face_shared_region_20261202'
OUT = SOURCE.parent / NAME
ARMS = ('PIXEL','ROI','SWAP')
PROMPT = ('The first image is the current full scene. The second image shows the region of the object at '
          'normalized center ({x:.3f}, {y:.3f}) in the first image. In the scene and the local region, does the '
          'object at that location match {query}? Answer Yes or No.')


class Visual(NamedTuple):
    grid: torch.Tensor
    tokens: torch.Tensor
    deep: tuple


def region_bounds(box, rows, cols):
    start, stop = np.asarray(box).reshape(2, 2)
    extra = .20 * (stop - start)
    extent = np.array([cols, rows])
    lo = np.clip(np.floor((start-extra)*extent).astype(int), 0, extent-1)
    hi = np.maximum(lo+1, np.minimum(extent,np.ceil((stop+extra)*extent).astype(int)))
    return int(lo[1]),int(hi[1]),int(lo[0]),int(hi[0])


def nearby_rectangle(rect, center, rows, cols):
    a,b,c,d = rect
    h,w = b-a,d-c
    x,y = center
    r0 = int(np.clip(np.floor(y*rows-h*.5+.5),0,rows-h))
    c0 = int(np.clip(np.floor(x*cols-w*.5+.5),0,cols-w))
    return r0,r0+h,c0,c0+w


def select_region(visual, rect, merge):
    _,h,w=map(int,visual.grid[0])
    a,b,c,d=rect
    rows,cols=h//merge,w//merge
    selectors=torch.arange(rows*cols,device=visual.tokens.device).reshape(rows,cols)[a:b,c:d].flatten()
    g=visual.grid.new_tensor([[1,(b-a)*merge,(d-c)*merge]])
    return Visual(g,visual.tokens[selectors],tuple(x[selectors] for x in visual.deep))


def nomination(roi, pixel, ids, k):
    if k==0 or k==len(ids):
        return list(range(k)), []
    candidates=indices(roi,ids,min(len(ids),k+2))
    local=indices(np.asarray(pixel)[candidates],np.asarray(ids)[candidates],k)
    return sorted(candidates[i] for i in local), candidates


def contract():
    x=torch.arange(48).reshape(12,4)
    v=Visual(torch.tensor([[1,6,8]]),x,(x+100,x+200))
    rect=region_bounds([.25,.20,.50,.45],3,4)
    assert rect==(0,2,0,3)
    y=select_region(v,rect,2)
    assert y.grid.tolist()==[[1,4,6]]
    assert torch.equal(y.tokens,x[[0,1,2,4,5,6]])
    assert torch.equal(y.deep[1],y.tokens+200)
    assert nearby_rectangle(rect,[1,1],3,4)==(1,3,1,4)
    assert region_bounds([.99,.98,1.,1.],3,4)==(2,3,3,4)
    assert nomination([4,3,2,1],[1,2,3,4],[0,1,2,3],1)==([2],[0,1,2])
    assert nomination([4,3,2,1],[1,2,3,4],[0,1,2,3],4)==([0,1,2,3],[])
    print('verified spatial subsets, matched wrong-region shape, DeepStack ordering and shortlist',flush=True)


def resize(frame, limit):
    x=frame.copy()
    x.thumbnail((limit,limit),Image.Resampling.BICUBIC)
    return x


def encode(backend, frame):
    data=backend.processor.image_processor(images=[frame],return_tensors='pt').to(backend.device)
    model=backend.model.model
    features, deep=model.get_image_features(data['pixel_values'],data['image_grid_thw'])
    return Visual(data['image_grid_thw'],features[0],tuple(deep))


def prompts_for(backend, expressions, center):
    placeholder=Image.new('RGB',(1,1))
    return [chat(backend.processor,[placeholder,placeholder],PROMPT.format(
        x=center[0],y=center[1],query=json.dumps(t,ensure_ascii=False))) for t in expressions]


def embed_and_answer(backend, first, second, prompts):
    proc=backend.processor
    tok=proc.tokenizer
    model=backend.model.model
    a,b=first.tokens.shape[0],second.tokens.shape[0]
    seq=[]
    for p in prompts:
        fragments=p.split(proc.image_token)
        assert len(fragments)==3
        message=fragments[0]+proc.image_token*a+fragments[1]+proc.image_token*b+fragments[2]
        seq.append(tok.encode(message,add_special_tokens=False))
    n=len(seq)
    longest=max(map(len,seq))
    ids=first.grid.new_tensor([[tok.pad_token_id]*(longest-len(s))+s for s in seq])
    mask=first.grid.new_tensor([[0]*(longest-len(s))+[1]*len(s) for s in seq])
    grids=torch.cat((first.grid,second.grid),dim=0).repeat(n,1)
    visual=torch.cat((first.tokens,second.tokens),dim=0).repeat(n,1)
    stack=[torch.cat((l,r),dim=0).repeat(n,1) for l,r in zip(first.deep,second.deep,strict=True)]
    emb=model.get_input_embeddings()(ids)
    image_mask,_=model.get_placeholder_mask(ids,emb,image_features=visual)
    emb=emb.masked_scatter(image_mask,visual.to(emb))
    coords,_=model.get_rope_index(ids,grids,attention_mask=mask)
    hidden=model.language_model(inputs_embeds=emb,position_ids=coords,attention_mask=mask,use_cache=False,
                                visual_pos_masks=image_mask[...,0],deepstack_visual_embeds=stack).last_hidden_state
    logits=backend.model.lm_head(hidden[:,-1,:])[:,[backend.yes_id,backend.no_id]].float()
    margin=logits[:,0]-logits[:,1]
    return margin.tolist(), (a+b)*n, sum(map(len,seq))-(a+b)*n


def synchronize(backend):
    torch.cuda.synchronize(backend.device)
    return perf_counter()


def verify_pixel(backend, low, patch, clue, expected):
    d=backend.processor(text=[clue],images=[low,patch],return_tensors='pt').to(backend.device)
    z=backend.model(**d,use_cache=False,logits_to_keep=1).logits[0,0].float()
    direct=float(z[backend.yes_id]-z[backend.no_id])
    err=abs(direct-expected)
    assert err<=.35, (direct,expected,err)
    return dict(logit_error=err, direct=direct, explicit=expected)


@torch.inference_mode()
def measure(teacher, row, check):
    b=teacher.backend
    source=Path(row['image'])
    assert file_sha(source)==row['image_sha']
    with Image.open(source) as im:
        frame=im.convert('RGB')
    result={}
    texts=[q['text'] for q in row['queries']]
    bounds=clip_xyxy(row['boxes'],*frame.size)/np.array(frame.size*2)
    centers=(bounds[:,:2]+bounds[:,2:])*.5
    low_t=synchronize(b)
    low=resize(frame,448)
    whole=encode(b,low)
    low_time=synchronize(b)-low_t
    t=synchronize(b)
    clues=[prompts_for(b,texts,loc) for loc in centers]
    prompt_time=synchronize(b)-t
    merge=b.processor.image_processor.merge_size
    order=ARMS if row['i']%2==0 else ('ROI','SWAP','PIXEL')
    high=None
    rects=[]
    moved=[]
    relation_verified=None
    for arm in order:
        encoding=whole.tokens.shape[0]
        image_calls=1
        started=synchronize(b)
        scores=[]
        model_visual=model_lang=0
        if arm=='ROI':
            high=encode(b,resize(frame,1120))
            image_calls+=1
            encoding+=high.tokens.shape[0]
            _,h,w=map(int,high.grid[0])
            rows,cols=h//merge,w//merge
            rects=[region_bounds(box,rows,cols) for box in bounds]
            ids=np.argsort(row['track_ids'],kind='stable')
            alt=np.empty_like(ids)
            alt[ids]=np.roll(ids,-1)
            other=[nearby_rectangle(rect,centers[alt[j]],rows,cols) for j,rect in enumerate(rects)]
            moved=[a!=v for a,v in zip(rects,other,strict=True)]
        if arm=='SWAP':
            encoding=0
            image_calls=0
        first_patch=None
        for j,clue in enumerate(clues):
            if arm=='PIXEL':
                image=b.upstream['crop_with_margin'](frame,row['boxes'][j],.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
                patch=encode(b,image)
                encoding+=patch.tokens.shape[0]
                image_calls+=1
                if j==0 and check:
                    first_patch=image
            else:
                patch=select_region(high,(rects if arm=='ROI' else other)[j],merge)
            value,a,c=embed_and_answer(b,whole,patch,clue)
            scores.append(value)
            model_visual+=a
            model_lang+=c
        seconds=synchronize(b)-started
        if arm!='SWAP':
            seconds+=low_time+prompt_time
        result[arm]=dict(margins=scores,visual_encode_tokens=encoding,image_calls=image_calls,
                         language_visual_tokens=model_visual,language_text_tokens=model_lang,seconds=seconds)
        assert np.isfinite(scores).all()
        if first_patch is not None:
            relation_verified=verify_pixel(b,low,first_patch,clues[0][0],scores[0][0])
    return dict(results=result,roi_cells=[(b-a)*(d-c) for a,b,c,d in rects],roi_rects=rects,
                swap_rects=other,moved=moved,verify=relation_verified)


def inputs():
    p=SOURCE/'plan.json'
    s=SOURCE/'before_GT.json'
    seal=read(s)
    assert seal['plan']==file_sha(p) and not seal['GT_open_attempts']
    return p,s,read(p)['rows']


def worker(shard):
    configure_worker()
    guard=generation_guard()
    p,prior,rows=inputs()
    admission=OUT/'admission.json'
    job=read(admission)
    assert job['plan']==file_sha(p) and job['prior']==file_sha(prior)
    teacher=PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    b.pre_hook.remove()
    b.post_hook.remove()
    files={}
    check=True
    first=read(prior)['answers']
    for i in job['shards'][shard]:
        row=rows[i]
        assert row['i']==i
        f=OUT/'answers'/f'{i:03}.json'
        if f.exists():
            z=read(f)
            assert z['i']==i and z['plan']==job['plan'] and not z['GT_open_attempts']
            files[str(f)]=file_sha(f)
            continue
        prior_answer=SOURCE/'answers'/f'{i:03}.json'
        h=file_sha(prior_answer)
        assert first[str(prior_answer)]==h and not read(prior_answer)['GT_open_attempts']
        known=read(prior_answer)['selected']
        y=measure(teacher,row,check)
        check=False
        margins={m:np.asarray(a['margins']) for m,a in y['results'].items()}
        outputs={}
        shortlist={}
        union={}
        ids=row['track_ids']
        for d in row['directions']:
            outputs[d]=[]
            shortlist[d]=[]
            actual={a:set() for a in ('ROI','SWAP')}
            for qx,q in enumerate(row['queries']):
                k=len(q['parent'][d])
                chosen={a:indices(m[:,qx],ids,k) for a,m in margins.items()}
                saved={}
                for a in actual:
                    chosen['SHORT_'+a],saved[a]=nomination(margins[a][:,qx],margins['PIXEL'][:,qx],ids,k)
                    actual[a].update(saved[a])
                chosen.update(PARENT=q['parent'][d],MARKED=known[d][qx]['YESNO'])
                assert all(len(z)==k for z in chosen.values())
                outputs[d].append(chosen)
                shortlist[d].append(saved)
            use=any(0<len(q['parent'][d])<len(ids) for q in row['queries'])
            union[d]=dict(full=len(ids) if use else 0,**{a:len(z) for a,z in actual.items()})
        assert not guard
        atomic_json(f,dict(i=i,**y,outputs=outputs,shortlist=shortlist,union=union,weight=b.weight_sha,source=h,
                           plan=job['plan'],peak=torch.cuda.max_memory_allocated(b.device),GT_open_attempts=0))
        files[str(f)]=file_sha(f)
        print(i,row['target'],row['video'],len(ids),flush=True)
    proof=b.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(proof=proof,admission=file_sha(admission),files=files,GT_open_attempts=0))


def launch(destination=OUT, worker_module='scripts.a800_face_shared_region'):
    guard=generation_guard()
    p,prior,rows=inputs()
    a=destination/'admission.json'
    if not a.exists():
        cards,audit=admit()
        assert cards
        pool=[[] for _ in cards]
        for i,r in sorted(enumerate(rows),key=lambda x:(-len(x[1]['track_ids']),x[0])):
            j=min(range(len(cards)),key=lambda j:sum(len(rows[k]['track_ids'])+4 for k in pool[j]))
            pool[j].append(i)
        atomic_json(a,dict(cards=cards,audit=audit,shards=pool,plan=file_sha(p),prior=file_sha(prior)))
    job=read(a)
    assert job['plan']==file_sha(p) and job['prior']==file_sha(prior)
    needed=[(i,g) for i,g in enumerate(job['cards']) if not (destination/f'worker_{i}.json').exists()]
    if needed:
        current,_=admit()
        assert all(g in current for _,g in needed)
        def go(x):
            i,g=x
            with (destination/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m',worker_module,'worker',str(i)],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(needed)) as ex:
            list(ex.map(go,needed))
    receipts=[destination/f'worker_{i}.json' for i in range(len(job['cards']))]
    found={}
    for r in receipts:
        z=read(r)
        assert not z['GT_open_attempts'] and z['admission']==file_sha(a) and z['proof']['frozen_parameters_unchanged']
        found.update(z['files'])
    assert not guard and len(found)==len(rows)
    atomic_json(destination/'before_GT.json',dict(src=file_sha(prior),plan=file_sha(p),admission=file_sha(a),files=found,
                wall=max(x.stat().st_mtime for x in receipts)-a.stat().st_mtime,GT_open_attempts=0))
    print('sealed',len(found),'frames',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p,src,rows=inputs()
    f=OUT/'before_GT.json'
    seal=read(f)
    assert not seal['GT_open_attempts'] and seal['plan']==file_sha(p) and seal['src']==file_sha(src)
    target_bank={}
    metrics=defaultdict(Counter)
    by_family=defaultdict(Counter)
    costs=defaultdict(Counter)
    shortlist=defaultdict(Counter)
    footprints=defaultdict(Counter)
    unions=defaultdict(Counter)
    checks=[]
    detail=[]
    for row in rows:
        a=OUT/'answers'/f"{row['i']:03}.json"
        assert file_sha(a)==seal['files'][str(a)]
        z=read(a)
        assert not z['GT_open_attempts'] and z['weight']==EXPECTED_WEIGHT_SHA
        t,v=row['target'],row['video']
        if (t,v) not in target_bank:
            md=subset_metadata(t,v)
            target_bank[t,v]=({q['expression_id']:j for j,q in enumerate(md['episodes'])},truth(md,t,v))
        qid, labels=target_bank[t,v]
        if z['verify']:
            checks.append(z['verify'])
        for m,a in z['results'].items():
            c=costs[t,m]
            c.update({k:v for k,v in a.items() if k!='margins'})
            c['peak']=max(c['peak'],z['peak']/2**30)
        small=np.asarray(z['roi_cells'])<=4
        for j,c in enumerate(small):
            footprints[t,'≤4' if c else '>4'].update(candidates=1,moved=int(z['moved'][j]))
        for d,sel in z['outputs'].items():
            unions[d].update(z['union'][d])
            for i,q in enumerate(row['queries']):
                y=labels[qid[q['q']],row['candidate_rows']]
                k=len(q['parent'][d])
                n=int(y.sum())
                mutable=0<k<len(y)
                hits={}
                for m,ix in sel[i].items():
                    h=int(y[ix].sum())
                    calc=dict(all=1,mutable=int(mutable),tp=h,active_tp=h if mutable else 0,
                              selected=k,F1=(2*h/(n+k)) if mutable else 0)
                    metrics[d,m].update(calc)
                    by_family[d,q['family'],m].update(calc)
                    hits[m]=h
                if mutable:
                    for method,ix in z['shortlist'][d][i].items():
                        keep=np.zeros(len(y),bool)
                        keep[ix]=True
                        pixel=np.zeros(len(y),bool)
                        pixel[sel[i]['PIXEL']]=True
                        for name,plane in (('≤4',small),('>4',~small)):
                            shortlist[d,method,name].update(
                                eligible=int((plane&y).sum()), kept=int((plane&y&keep).sum()),
                                pixel=int((plane&y&pixel).sum()), pixel_kept=int((plane&y&pixel&keep).sum()))
                detail.append(dict(frame=row['i'],direction=d,query=q['q'],family=q['family'],n=len(y),k=k,truth=n,hit=hits))
    m=metrics
    f1=lambda d,a:m[d,a]['F1']/m[d,a]['mutable']
    comparisons={}
    for method,sham in (('ROI','SWAP'),('SHORT_ROI','SHORT_SWAP')):
        by={d:[f1(d,method)-f1(d,'PIXEL'),f1(d,method)-f1(d,sham)] for d in PAIRS}
        comparisons[method]=dict(by=by,mean=[mean(a[i] for a in by.values()) for i in range(2)])
    total=Counter()
    for v in unions.values():
        total.update(v)
    savings=1-total['ROI']/total['full']
    speed=sum(c['seconds'] for (t,a),c in costs.items() if a=='PIXEL')/sum(
        c['seconds'] for (t,a),c in costs.items() if a=='ROI')
    roi,short=comparisons.values()
    roi['passed']=min(roi['by']['C2'][0],roi['by']['C5'][0],roi['mean'][0])>=-.01 and roi['mean'][1]>=.02 and speed>=1.5
    short['passed']=min(short['by']['C2'][0],short['by']['C5'][0],short['mean'][0])>=-.005 and short['mean'][1]>=.01 and savings>=.25
    def packed(data):
        return [[*k,v['all'],v['mutable'],v['tp'],v['active_tp'],v['selected'],v['F1']/v['mutable'] if v['mutable'] else None]
                for k,v in sorted(data.items())]
    counts=packed(metrics)
    families=packed(by_family)
    capacity=[[d,a,s,c['eligible'],c['kept'],c['pixel'],c['pixel_kept']] for (d,a,s),c in sorted(shortlist.items())]
    footprint=[[t,s,c['candidates'],c['moved']] for (t,s),c in sorted(footprints.items())]
    budget=[[d,c['full'],c['ROI'],c['SWAP']] for d,c in sorted(unions.items())]
    cost_keys=('image_calls','visual_encode_tokens','language_visual_tokens','language_text_tokens','seconds','peak')
    consumed=[[t,a,*[c[k] for k in cost_keys]] for (t,a),c in sorted(costs.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(f),metrics=counts,by_family=families,capacity=capacity,
        footprint=footprint,budget=budget,cost=consumed,savings=savings,speed=speed,checks=checks,details=detail,
        comparison=comparisons,wall=seal['wall'],GT_open_attempts=0))
    labels=['列表','可换列表','全部真命中','可换真命中','输出行','可换 F1']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 共享全景视觉网格能否代替重复中央凹',
        f'在 {len(detail)} 个 DEV 帧–表达上，纯 ROI 门槛{"通过" if roi["passed"] else "未通过"}，'
        f'两阶段回放门槛{"通过" if short["passed"] else "未通过"}。'
        f'同人数纯 ROI 相对 PIXEL 六向 F1 {roi["mean"][0]:+.5f}，实测视觉至语言子路径倍率 {speed:.3f}。'
        f'合并同帧多句的高分辨率中央凹回放可少 {savings:.1%} 个裁剪。',
        table(['方向','方法',*labels],counts),
        table(['方向','句子族','方法',*labels],families),
        table(['办法','方向','ΔF1 vs PIXEL','ΔF1 vs 同费用错位'],[
            [method,d,*diff] for method,v in comparisons.items() for d,diff in v['by'].items()]),
        table(['预测域','ROI 单元','候选','错位实际移到其它区域'],footprint),
        table(['方向','提名来源','ROI 单元','有标签匹配候选','入选','PIXEL 真命中','其中入选'],capacity),
        table(['方向','需排序帧全部裁剪','ROI 并集','错位并集'],budget),
        table(['预测域','方法','编码图数','视觉塔 token','语言视觉 token','语言文字 token','累计子路径秒','峰值GiB'],consumed),
        f'GPU 调度到完整封存 {seal["wall"]:.2f} 秒。PIXEL 与 ROI 都计入共同全景成本。'
        'SWAP 借前两张已编码全景，表中仅计它自身额外语言判断。短名单用已封存 PIXEL 回放。'
        '实际光学裁剪的节省只代表计数，尚未包含 ROI 额外编码或端到端跟踪。',
        'Qwen 权重与基线 SHA 相同。输入只使用当前帧。生成 GT 打开 0，独立评价在 SHA 封存之后。',
        '[登记](face_shared_region_protocol_20261202.md) · [机器数据](face_shared_region_20261202.json)',
    ])+'\n')
    print('ROI',roi,'shortlist',short,'speed',speed,'crop savings',savings,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
