"""Test candidate-local vision attention at the same panorama pixels and positions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from scripts import a800_face_shared_region as shared
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_region_isolation_20261202'
OUT = shared.OUT.parent / NAME
ARMS = ('GLOBAL','ISOLATED')


def patch_indices(grid, fusion, rects):
    _,h,w=map(int,grid[0])
    n=fusion**2
    table=torch.arange(h*w,device=grid.device).reshape(h//fusion,w//fusion,n)
    return [table[a:b,c:d,:].reshape(-1) for a,b,c,d in rects]


def contract():
    g=torch.tensor([[1,6,8]])
    a,b,c=patch_indices(g,2,[(0,3,0,4),(0,2,0,2),(1,3,1,3)])
    assert a.tolist()==list(range(48))
    assert b.tolist()==list(range(8))+list(range(16,24))
    assert c.tolist()==list(range(20,28))+list(range(36,44))
    assert len(set(b.tolist())&set(c.tolist()))==4
    print('verified Qwen patch grouping, full-grid identity and overlapping ROI repetitions',flush=True)


def isolated(visual, data, rects, fusion):
    grid=data['image_grid_thw']
    _,h,w=map(int,grid[0])
    assert grid.shape==(1,3) and len(data['pixel_values'])==h*w
    blocks=patch_indices(grid,fusion,rects)
    self_positions=torch.cat(blocks)
    n=[int(len(item)) for item in blocks]
    # The patch projection and positional embeddings remain those of the original high-resolution image.
    base=visual.patch_embed(data['pixel_values'].to(visual.dtype))+visual.fast_pos_embed_interpolate(grid)
    rotary=visual.rot_pos_emb(grid)
    x=base[self_positions]
    angle=rotary[self_positions]
    phase=torch.cat((angle,angle),dim=-1)
    pos=(phase.cos(),phase.sin())
    boundaries=F.pad(grid.new_tensor(n).cumsum(dim=0,dtype=torch.int32),(1,0))
    deep=[]
    for layer,block in enumerate(visual.blocks):
        x=block(x,cu_seqlens=boundaries,position_embeddings=pos)
        if layer in visual.deepstack_visual_indexes:
            k=visual.deepstack_visual_indexes.index(layer)
            deep.append(visual.deepstack_merger_list[k](x))
    merged=visual.merger(x)
    sizes=[k//fusion**2 for k in n]
    pieces=torch.split(merged,sizes)
    by_depth=list(zip(*(torch.split(k,sizes) for k in deep),strict=True))
    return [shared.Visual(grid.new_tensor([[1,(b-a)*fusion,(d-c)*fusion]]),values,layers)
            for (a,b,c,d),values,layers in zip(rects,pieces,by_depth,strict=True)]


def global_vision(visual,data):
    last,deep=visual(data['pixel_values'].to(visual.dtype),grid_thw=data['image_grid_thw'])
    return shared.Visual(data['image_grid_thw'],last,tuple(deep))


def correspondence(a,b):
    return [float((x.float()-y.float()).abs().max()) for x,y in zip(
        (a.tokens,*a.deep),(b.tokens,*b.deep),strict=True)]


@torch.inference_mode()
def run_frame(backend,row,known,check):
    sync=lambda:shared.synchronize(backend)
    total_started=sync()
    source=Path(row['image'])
    assert shared.file_sha(source)==row['image_sha']
    with Image.open(source) as original:
        frame=original.convert('RGB')
    low=shared.encode(backend,shared.resize(frame,448))
    high=backend.processor.image_processor(images=[shared.resize(frame,1120)],return_tensors='pt').to(backend.device)
    _,h,w=map(int,high['image_grid_thw'][0])
    m=backend.processor.image_processor.merge_size
    rects=[tuple(r) for r in known['roi_rects']]
    boxes=shared.clip_xyxy(row['boxes'],*frame.size)/np.asarray(frame.size*2)
    texts=[q['text'] for q in row['queries']]
    clues=[shared.prompts_for(backend,texts,(box[:2]+box[2:])*.5) for box in boxes]
    assert rects==[shared.region_bounds(box,h//m,w//m) for box in boxes]
    common=sync()-total_started
    answers={}
    saved={}
    visual=backend.model.model.visual
    order=ARMS if row['i']%2==0 else ARMS[::-1]
    for a in order:
        start=sync()
        if a=='GLOBAL':
            top=global_vision(visual,high)
            rois=[shared.select_region(top,r,m) for r in rects]
            pixel_patches=h*w
        else:
            rois=isolated(visual,high,rects,m)
            pixel_patches=sum((b-a)*(d-c)*m*m for a,b,c,d in rects)
        vision_elapsed=sync()-start
        result=[shared.embed_and_answer(backend,low,roi,q) for roi,q in zip(rois,clues,strict=True)]
        saved[a]=(rois[0],result[0][0][0])
        results,tokens,text=zip(*result,strict=True)
        answers[a]=dict(margins=results,language_visual=sum(tokens),language_text=sum(text),
                        full_seconds=sync()-start+common,vision_seconds=vision_elapsed,patches=pixel_patches)
        assert np.isfinite(results).all()
    assert answers['GLOBAL']['language_visual']==answers['ISOLATED']['language_visual']
    assert answers['GLOBAL']['language_text']==answers['ISOLATED']['language_text']
    a=np.array(answers['GLOBAL']['margins'])
    earlier=np.array(known['results']['ROI']['margins'])
    prior_error=float(np.max(np.abs(a-earlier)))
    assert prior_error<=.35,prior_error
    verification={}
    if check:
        full=isolated(visual,high,[(0,h//m,0,w//m)],m)[0]
        full_diff=correspondence(full,top)
        assert max(full_diff)<=.02,full_diff
        alone=isolated(visual,high,rects[:1],m)[0]
        only,orig=saved['ISOLATED']
        exact=shared.embed_and_answer(backend,low,alone,clues[0])[0][0]
        last_delta=abs(exact-orig)
        assert last_delta<=.35,last_delta
        verification=dict(full_grid_max_at_each_layer=full_diff,packed_single_max_at_each_layer=correspondence(only,alone),
                          packed_single_logit_gap=last_delta)
    return answers,verification,prior_error


def worker(shard):
    shared.configure_worker()
    guard=shared.generation_guard()
    p,src,rows=shared.inputs()
    prev=shared.OUT/'before_GT.json'
    previous=shared.read(prev)
    assert previous['plan']==shared.file_sha(p) and not previous['GT_open_attempts']
    admission=OUT/'admission.json'
    a=shared.read(admission)
    assert a['plan']==shared.file_sha(p) and a['prior']==shared.file_sha(src)
    teacher=shared.PeripheralFovealTeacher(shared.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    b=teacher.backend
    b.pre_hook.remove()
    b.post_hook.remove()
    done={}
    check=True
    for i in a['shards'][shard]:
        r=rows[i]
        f=OUT/'answers'/f'{i:03}.json'
        parent=shared.OUT/'answers'/f'{i:03}.json'
        h=shared.file_sha(parent)
        assert h==previous['files'][str(parent)]
        if f.exists():
            z=shared.read(f)
            assert not z['GT_open_attempts'] and z['parent']==h and z['i']==i
            done[str(f)]=shared.file_sha(f)
            continue
        known=shared.read(parent)
        assert known['i']==i and not known['GT_open_attempts']
        answers,verification,error=run_frame(b,r,known,check)
        check=False
        a0,b0=(np.asarray(answers[k]['margins']) for k in ARMS)
        choices={}
        for d in r['directions']:
            pred=[]
            for j,q in enumerate(r['queries']):
                k=len(q['parent'][d])
                pred.append(dict(GLOBAL=shared.indices(a0[:,j],r['track_ids'],k),
                    ISOLATED=shared.indices(b0[:,j],r['track_ids'],k),PIXEL=known['outputs'][d][j]['PIXEL']))
                assert all(len(x)==k for x in pred[-1].values())
            choices[d]=pred
        assert not guard
        shared.atomic_json(f,dict(i=i,weight=b.weight_sha,previous=shared.file_sha(prev),parent=h,
                                 predictions=choices,answers=answers,checks=verification,prior_error=error,
                                 peak=torch.cuda.max_memory_allocated(b.device),GT_open_attempts=0))
        done[str(f)]=shared.file_sha(f)
        print(i,r['target'],r['video'],error,flush=True)
    proof=b.seal_frozen()
    teacher.close()
    assert not guard
    shared.atomic_json(OUT/f'worker_{shard}.json',dict(proof=proof,files=done,admission=shared.file_sha(admission),
                                                      GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p,src,rows=shared.inputs()
    f=OUT/'before_GT.json'
    out=shared.read(f)
    assert not out['GT_open_attempts'] and out['plan']==shared.file_sha(p) and out['src']==shared.file_sha(src)
    bank={}
    metrics,groups,costs=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    checks,details,errors=[],[],[]
    for r in rows:
        pf=OUT/'answers'/f"{r['i']:03}.json"
        assert out['files'][str(pf)]==shared.file_sha(pf)
        record=shared.read(pf)
        assert not record['GT_open_attempts'] and record['weight']==shared.EXPECTED_WEIGHT_SHA
        t,v=r['target'],r['video']
        if (t,v) not in bank:
            md=shared.subset_metadata(t,v)
            bank[t,v]=({e['expression_id']:i for i,e in enumerate(md['episodes'])},truth(md,t,v))
        qids,labels=bank[t,v]
        errors.append(record['prior_error'])
        if record['checks']:
            checks.append(record['checks'])
        for arm,entry in record['answers'].items():
            c=costs[t,arm]
            c.update({k:v for k,v in entry.items() if k!='margins'})
            c['peak']=max(c['peak'],record['peak']/2**30)
        for d,choices in record['predictions'].items():
            for i,q in enumerate(r['queries']):
                k=len(q['parent'][d])
                y=labels[qids[q['q']],r['candidate_rows']]
                ready=0<k<len(y)
                n=int(y.sum())
                hits={}
                for arm,sel in choices[i].items():
                    assert len(sel)==k
                    h=int(y[sel].sum())
                    delta=dict(all=1,active=int(ready),hit=h,active_hit=h if ready else 0,
                               F1=2*h/(n+k) if ready else 0)
                    metrics[d,arm].update(delta)
                    groups[d,q['family'],arm].update(delta)
                    hits[arm]=h
                details.append(dict(frame=r['i'],direction=d,query=q['q'],critical=ready,true=n,selected=k,hit=hits))
    f1=lambda d,a:metrics[d,a]['F1']/metrics[d,a]['active']
    effects={d:[f1(d,'ISOLATED')-f1(d,'GLOBAL'),f1(d,'ISOLATED')-f1(d,'PIXEL')] for d in shared.PAIRS}
    sports=all(effects[d][0]>=.05 and effects[d][1]>=-.03 for d in ('C3','C4'))
    kitti=all(effects[d][0]<=-.02 for d in ('C2','C5'))
    def rows_data(m):
        return [[*k,c['all'],c['active'],c['hit'],c['active_hit'],c['F1']/c['active'] if c['active'] else None]
                for k,c in sorted(m.items())]
    data=rows_data(metrics)
    by=rows_data(groups)
    summary=[[d,*v] for d,v in effects.items()]
    summary.append(['六向均值',*[mean(a[i] for a in effects.values()) for i in range(2)]])
    fields=('patches','language_visual','language_text','vision_seconds','full_seconds','peak')
    used=[[t,a,*[c[k] for k in fields]] for (t,a),c in sorted(costs.items())]
    shared.atomic_json(PUBLIC/(NAME+'.json'),dict(seal=shared.file_sha(f),data=data,families=by,effects=effects,
        sports=sports,kitti=kitti,checks=checks,prior_error=max(errors),cost=used,details=details,wall=out['wall'],
        GT_open_attempts=0))
    fields=['列表','可换列表','全部命中','可换名单命中','F1']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 候选区域的视觉塔全场上下文对照',
        f'同像素和同位置的全场上下文试验，Sports 救回机制{"成立" if sports else "未成立"}，'
        f'KITTI 全场依赖机制{"成立" if kitti else "未成立"}。'
        f'GLOBAL 与先前标准 ROI 的最大 logit 误差 {max(errors):.4f}。',
        table(['方向','读出',*fields],data),
        table(['方向','表达族','读出',*fields],by),
        table(['方向','ISOLATED − GLOBAL','ISOLATED − PIXEL'],summary),
        table(['目标','途径','高分辨率影像 patch 总数','语言视觉 token','语言文字 token','视觉秒','带同步总秒','工作器峰值 GiB'],used),
        f'{len(checks)} 张真实图做全矩形核对和独立单块核对，额外诊断不计入子路径秒。'
        f'从分配到封存 {out["wall"]:.2f} 秒。生成只用当前帧，零 GT 打开，权重 SHA 已验证。'
        '固定人数、同提示和同位置的 DEV 机制诊断，不产生新 HOTA。',
        '[约定](face_region_isolation_protocol_20261202.md) · [机器明细](face_region_isolation_20261202.json)',
    ])+'\n')
    print('sports',sports,'kitti',kitti,'effects',effects,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    args=p.parse_args()
    if args.phase=='launch':
        shared.launch(OUT,'scripts.a800_face_region_isolation')
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
