"""Measure grouped foveation while separating sampling density from native detail."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import math

import numpy as np
from PIL import Image
import torch

from scripts import a800_face_shared_region as shared
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_region_isolation import OUT as ISOLATION

NAME='face_tile_density_20261202'
OUT=shared.OUT.parent/NAME
ARMS=('PIXEL','TILE_LOW','TILE_UP','TILE_NATIVE')
TILED=ARMS[1:]


def group_tiles(boxes, track_ids, size):
    size=np.asarray(size)
    span=boxes[:,2:]-boxes[:,:2]
    lower=np.maximum(np.floor(boxes[:,:2]-.20*span).astype(int),0)
    upper=np.minimum(np.ceil(boxes[:,2:]+.20*span).astype(int),size)
    assert (upper>lower).all()
    center=(lower+upper)*.5
    width=np.minimum(np.maximum(upper-lower,math.ceil(max(size)/2)),size)
    start=np.clip(np.floor(center-width*.5).astype(int),0,size-width)
    membership=((lower[None,:,:]>=start[:,None,:]) &
                (upper[None,:,:] <= (start+width)[:,None,:])).all(axis=2)
    assert np.diag(membership).all()
    remaining=np.ones(len(boxes),dtype=bool)
    result=[]
    while remaining.any():
        options=[]
        for i,covered in enumerate(membership):
            ix=np.flatnonzero(covered&remaining)
            if not len(ix):
                continue
            low=lower[ix].min(axis=0)
            high=upper[ix].max(axis=0)
            bounds=tuple(np.r_[low,high].tolist())
            options.append((-len(ix),int(np.prod(high-low)),track_ids[i],bounds,ix.tolist()))
        _,_,_,b,ix=min(options)
        result.append((b,ix))
        remaining[ix]=False
    assert sorted(i for _,part in result for i in part)==list(range(len(boxes)))
    return result


def target_shapes(span, image_size):
    scene=max(image_size)
    r0=min(1.,1120/scene)
    r1=min(2240/scene,1120/max(span))
    predict=lambda r:tuple(max(1,int(x*r+.5)) for x in span)
    return predict(r0),predict(r1)


def tile_image(raw,lo,hi,arm):
    if arm=='TILE_NATIVE':
        return raw.resize(hi,Image.Resampling.BICUBIC)
    base=raw.resize(lo,Image.Resampling.BOX)
    return base if arm=='TILE_LOW' else base.resize(hi,Image.Resampling.BICUBIC)


def contract():
    boxes=np.array([[1.,5.,12.,35.],[14.,8.,24.,36.],[166.,40.,195.,75.],[165.,42.,192.,68.]])
    chunks=group_tiles(boxes,[4,2,5,3],(200,100))
    assert sorted(sorted(i) for _,i in chunks)==[[0,1],[2,3]]
    assert target_shapes((400,200),(1280,720))==((350,175),(700,350))
    im=Image.fromarray(np.arange(4*8,dtype=np.uint8).reshape(4,8))
    assert tile_image(im,(8,4),(16,8),'TILE_UP').tobytes()==tile_image(im,(8,4),(16,8),'TILE_NATIVE').tobytes()
    assert tile_image(im,(4,2),(16,8),'TILE_UP').size==tile_image(im,(4,2),(16,8),'TILE_NATIVE').size
    print('verified deterministic coverage, physical extent, matched dense shapes and no-detail control',flush=True)


@torch.inference_mode()
def measure(teacher,row,known,check):
    b=teacher.backend
    sync=lambda:shared.synchronize(b)
    source=Path(row['image'])
    assert shared.file_sha(source)==row['image_sha']
    with Image.open(source) as x:
        im=x.convert('RGB')
    started=sync()
    whole=shared.encode(b,shared.resize(im,448))
    global_time=sync()-started
    stage=sync()
    ids=row['track_ids']
    boxes=shared.clip_xyxy(row['boxes'],*im.size)
    normalized=boxes/np.array(im.size*2)
    texts=[q['text'] for q in row['queries']]
    clues=[shared.prompts_for(b,texts,(v[:2]+v[2:])*.5) for v in normalized]
    prompt_time=sync()-stage
    stage=sync()
    chunks=group_tiles(boxes,ids,im.size)
    split_time=sync()-stage
    visits={}
    dense_geometry={}
    proof={}
    shift=row['i']%len(ARMS)

    for arm in ARMS[shift:]+ARMS[:shift]:
        start=sync()
        if arm=='PIXEL':
            regions=[]
            for raw in row['boxes']:
                img=b.upstream['crop_with_margin'](im,raw,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
                if not regions and check:
                    first=img
                regions.append(shared.encode(b,img))
            visual_encode=sum(len(q.tokens) for q in regions)
            image_calls=len(regions)
            shapes=[len(q.tokens) for q in regions]
        else:
            regions=[None]*len(ids)
            visual_encode=0
            image_calls=len(chunks)
            shapes=[]
            geom=[]
            for bounds,ix in chunks:
                raw=im.crop(bounds)
                lo,hi=target_shapes(raw.size,im.size)
                view=tile_image(raw,lo,hi,arm)
                vision=shared.encode(b,view)
                merge=b.processor.image_processor.merge_size
                _,h,w=map(int,vision.grid[0])
                rel=(boxes[ix]-np.array(bounds[:2]*2))/np.array(raw.size*2)
                rects=[shared.region_bounds(p,h//merge,w//merge) for p in rel]
                for j,r in zip(ix,rects,strict=True):
                    regions[j]=shared.select_region(vision,r,merge)
                visual_encode+=len(vision.tokens)
                shapes.append(dict(bounds=bounds,indices=ix,native=raw.size,lo=lo,hi=hi,grid=vision.grid[0].tolist(),
                                   rects=rects,exact_no_source_downsample=lo==raw.size))
                geom.append((view.size,vision.grid[0].tolist(),rects))
            dense_geometry[arm]=geom
        raw=[shared.embed_and_answer(b,whole,v,p) for v,p in zip(regions,clues,strict=True)]
        margins,vision,words=zip(*raw,strict=True)
        elapsed=sync()-start+global_time+prompt_time+(0 if arm=='PIXEL' else split_time)
        assert np.isfinite(margins).all()
        visits[arm]=dict(margins=margins,encode_tokens=int(visual_encode+len(whole.tokens)),
                         language_visual=sum(vision),language_text=sum(words),seconds=elapsed,image_calls=image_calls+1,
                         cells=[len(r.tokens) for r in regions],tiles=shapes)
        if arm=='PIXEL' and check:
            proof=shared.verify_pixel(b,shared.resize(im,448),first,clues[0][0],margins[0][0])
    assert dense_geometry['TILE_UP']==dense_geometry['TILE_NATIVE']
    for key in ('encode_tokens','language_visual','language_text','image_calls','cells','tiles'):
        assert visits['TILE_UP'][key]==visits['TILE_NATIVE'][key]
    for j,sh in enumerate(visits['TILE_UP']['tiles']):
        if sh['exact_no_source_downsample']:
            a,u=visits['TILE_UP']['margins'],visits['TILE_NATIVE']['margins']
            assert max(abs(a[i][q]-u[i][q]) for i in sh['indices'] for q in range(len(texts)))<=.35
    error=float(np.abs(np.array(visits['PIXEL']['margins'])-known['results']['PIXEL']['margins']).max())
    assert error<=.35,error
    return visits,proof,error


def prior():
    paths=[x/'before_GT.json' for x in (shared.OUT,ISOLATION)]
    desc={p:shared.read(p) for p in paths}
    assert all(not v['GT_open_attempts'] for v in desc.values())
    return desc


def worker(shard):
    shared.configure_worker()
    guard=shared.generation_guard()
    p,src,rows=shared.inputs()
    info=prior()
    assert all(v['plan']==shared.file_sha(p) for v in info.values())
    admission=OUT/'admission.json'
    ad=shared.read(admission)
    assert ad['prior']==shared.file_sha(src) and ad['plan']==shared.file_sha(p)
    teacher=shared.PeripheralFovealTeacher(shared.ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    done={}
    check=True
    for i in ad['shards'][shard]:
        row=rows[i]
        f=OUT/'answers'/f'{i:03}.json'
        cache={}
        hashes={}
        for k,meta in info.items():
            t=k.parent/'answers'/f'{i:03}.json'
            h=shared.file_sha(t)
            assert h==meta['files'][str(t)]
            cache[k.parent]=shared.read(t)
            assert cache[k.parent]['i']==i and not cache[k.parent]['GT_open_attempts']
            hashes[str(t)]=h
        if f.exists():
            z=shared.read(f)
            assert z['sources']==hashes and z['i']==i and not z['GT_open_attempts']
            done[str(f)]=shared.file_sha(f)
            continue
        data,proof,error=measure(teacher,row,cache[shared.OUT],check)
        check=False
        rank={a:np.asarray(r['margins']) for a,r in data.items()}
        selected={}
        for d in row['directions']:
            selected[d]=[]
            for j,q in enumerate(row['queries']):
                k=len(q['parent'][d])
                mats={a:shared.indices(s[:,j],row['track_ids'],k) for a,s in rank.items()}
                mats.update(GLOBAL=cache[shared.OUT]['outputs'][d][j]['ROI'],
                            ISOLATED=cache[ISOLATION]['predictions'][d][j]['ISOLATED'],
                            PARENT=q['parent'][d])
                assert len({len(a) for a in mats.values()})==1
                selected[d].append(mats)
        assert not guard
        shared.atomic_json(f,dict(i=i,views=data,proof=proof,sources=hashes,roundtrip_error=error,selected=selected,
                                 weight=backend.weight_sha,peak=torch.cuda.max_memory_allocated(backend.device),
                                 GT_open_attempts=0))
        done[str(f)]=shared.file_sha(f)
        print(i,row['target'],row['video'],data['TILE_NATIVE']['image_calls'],error,flush=True)
    weight=backend.seal_frozen()
    teacher.close()
    assert not guard
    shared.atomic_json(OUT/f'worker_{shard}.json',dict(proof=weight,admission=shared.file_sha(admission),files=done,
                                                       GT_open_attempts=0))


def paired_intervals(rows, details):
    columns=(('TILE_UP','TILE_LOW'),('TILE_NATIVE','TILE_UP'),('TILE_NATIVE','PIXEL'),('TILE_NATIVE','GLOBAL'))
    by_id={r['i']:r for r in rows}
    effects=defaultdict(lambda:np.zeros(len(columns)+1))
    for z in details:
        if not z['active'] or z['direction'] in ('C2','C5'):
            continue
        r=by_id[z['i']]
        video=r['video'].rsplit('_c',1)[0] if r['target']=='SportsMOT' else r['video']
        record=effects[z['direction'],video]
        record[0]+=1
        record[1:]+=[2*(z['hit'][a]-z['hit'][b])/(z['true']+z['count']) for a,b in columns]
    intervals={}
    for d in ('C1','C3','C4','C6'):
        x=np.stack([n for (direction,_),n in sorted(effects.items()) if direction==d])
        pick=np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
        boot=x[pick].sum(axis=1)
        ci=np.quantile(boot[:,1:]/boot[:,:1],[.025,.975],axis=0).T.tolist()
        intervals[d]=dict(clusters=len(x),ci=ci)
    return intervals


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p,src,rows=shared.inputs()
    f=OUT/'before_GT.json'
    seal=shared.read(f)
    assert not seal['GT_open_attempts'] and seal['plan']==shared.file_sha(p) and seal['src']==shared.file_sha(src)
    bank={}
    counts,groups,timers=defaultdict(Counter),defaultdict(Counter),defaultdict(Counter)
    cell_counts=defaultdict(list)
    tile_stats=defaultdict(Counter)
    details,checks,prior_error=[],[],[]
    for r in rows:
        t,v=r['target'],r['video']
        if (t,v) not in bank:
            md=shared.subset_metadata(t,v)
            bank[t,v]=({q['expression_id']:j for j,q in enumerate(md['episodes'])},truth(md,t,v))
        ids,labels=bank[t,v]
        fp=OUT/'answers'/f"{r['i']:03}.json"
        assert seal['files'][str(fp)]==shared.file_sha(fp)
        z=shared.read(fp)
        assert not z['GT_open_attempts'] and z['weight']==shared.EXPECTED_WEIGHT_SHA
        prior_error.append(z['roundtrip_error'])
        if z['proof']:
            checks.append(z['proof'])
        for a,x in z['views'].items():
            timers[t,a].update({k:value for k,value in x.items() if k not in ('margins','tiles','cells')})
            timers[t,a]['peak']=max(timers[t,a]['peak'],z['peak']/2**30)
            cell_counts[t,a].extend(x['cells'])
        for g in z['views']['TILE_NATIVE']['tiles']:
            tile_stats[t].update(tiles=1,shared=int(len(g['indices'])>1),
                                 no_source_downsample=int(g['exact_no_source_downsample']),
                                 candidates=len(g['indices']))
        for d,sets in z['selected'].items():
            for j,q in enumerate(r['queries']):
                source=labels[ids[q['q']],r['candidate_rows']]
                n=int(source.sum())
                k=len(q['parent'][d])
                active=0<k<len(source)
                hits={}
                for m,ix in sets[j].items():
                    assert len(ix)==k
                    h=int(source[ix].sum())
                    delta=dict(n=1,active=int(active),tp=h,active_tp=h if active else 0,F1=2*h/(n+k) if active else 0)
                    counts[d,m].update(delta)
                    groups[d,q['family'],m].update(delta)
                    hits[m]=h
                details.append(dict(i=r['i'],direction=d,query=q['q'],family=q['family'],hit=hits,active=active,
                                    true=n,count=k))
    def packed(tab):
        return [[*key,z['n'],z['active'],z['tp'],z['active_tp'],z['F1']/z['active'] if z['active'] else None]
                for key,z in sorted(tab.items())]
    scores=lambda d,a:counts[d,a]['F1']/counts[d,a]['active']
    effects={d:[scores(d,'TILE_UP')-scores(d,'TILE_LOW'),scores(d,'TILE_NATIVE')-scores(d,'TILE_UP'),
                scores(d,'TILE_NATIVE')-scores(d,'PIXEL'),scores(d,'TILE_NATIVE')-scores(d,'GLOBAL')]
             for d in shared.PAIRS}
    macro=[mean(x[i] for x in effects.values()) for i in range(4)]
    grid=all(effects[d][0]>=.04 for d in ('C3','C4'))
    detail=all(effects[d][1]>=.02 for d in ('C3','C4'))
    speed=sum(x['seconds'] for (_,a),x in timers.items() if a=='PIXEL')/sum(
        x['seconds'] for (_,a),x in timers.items() if a=='TILE_NATIVE')
    advance=(all(effects[d][3]>=.05 for d in ('C3','C4')) and min(
        macro[2],*[effects[d][2] for d in ('C2','C5','C3','C4')])>=-.01 and speed>=1.5)
    cost_fields=('image_calls','encode_tokens','language_visual','language_text','seconds','peak')
    cost=[[t,a,*[x[k] for k in cost_fields]] for (t,a),x in sorted(timers.items())]
    cells=[[t,a,*np.percentile(x,[10,50,90]).tolist()] for (t,a),x in sorted(cell_counts.items())]
    tiles=[[t,c['tiles'],c['shared'],c['no_source_downsample'],c['candidates']] for t,c in sorted(tile_stats.items())]
    ci=paired_intervals(rows,details)
    raw=packed(counts)
    sliced=packed(groups)
    shared.atomic_json(PUBLIC/(NAME+'.json'),dict(rows=raw,slices=sliced,effects=effects,macro=macro,grid=grid,
        detail=detail,advance=advance,speed=speed,cost=cost,cells=cells,tiles=tiles,checks=checks,bootstrap=ci,
        wall=seal['wall'],comparison_with_old_pixel_max_error=max(prior_error),details=details,
        seal=shared.file_sha(f),GT_open_attempts=0))
    fields=['列表','可换名单','全部命中','可换名单命中','可换 F1']
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 成组放大保留了什么细节',
        f'网格密度机制{"达标" if grid else "未达标"}，真实像素机制{"达标" if detail else "未达标"}，'
        f'独立录像推进门槛{"通过" if advance else "未通过"}。'
        f'实测 PIXEL / TILE_NATIVE 教师子路径时间比 {speed:.3f}，旧 PIXEL 最大 logit 误差 {max(prior_error):.4f}。',
        table(['方向','读出',*fields],raw),
        table(['方向','表达族','读出',*fields],sliced),
        table(['方向','UP − LOW','NATIVE − UP','NATIVE − PIXEL','NATIVE − GLOBAL'],
              [[d,*v] for d,v in effects.items()]+[['六向等权',*macro]]),
        '附加的不确定性报告按这些 DEV 中有可换名单的原录像聚类，配对 bootstrap 2000 次，seed 0。KITTI 只给点估计。',
        table(['方向','原录像','UP − LOW','NATIVE − UP','NATIVE − PIXEL','NATIVE − GLOBAL'],
              [[d,x['clusters'],*[f'[{lo:+.4f}, {hi:+.4f}]' for lo,hi in x['ci']]] for d,x in ci.items()]),
        table(['预测域','组窗','多人组','无需源下采样','候选'],tiles),
        table(['预测域','读出','局部token p10','p50','p90'],cells),
        table(['预测域','读出','视觉编码图数','塔合并token','语言视觉token','语言文本token','子路径秒','工作器峰值GiB'],cost),
        f'86 帧、{len(details)} 个 DEV 列表，GPU 调度至封存 {seal["wall"]:.2f} 秒。'
        '两高密度臂相同局部形状、坐标及视觉与文本 token，基线两视野与上轮一致。'
        '只看当前帧，Qwen 权重 SHA 相同，生成零 GT。独立评测使用封存预测，不产生全量 HOTA。',
        '[预登记](face_tile_density_protocol_20261202.md) · [机器明细](face_tile_density_20261202.json)',
    ])+'\n')
    print('grid',grid,'native details',detail,'advance',advance,'speed',speed,'effects',effects,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    if a.phase=='launch':
        shared.launch(OUT,'scripts.a800_face_tile_density')
    elif a.phase=='worker':
        worker(a.index)
    else:
        globals()[a.phase]()
