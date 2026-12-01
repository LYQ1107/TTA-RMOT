"""Read candidate positions with matched static, historical, and ego-aligned views."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_coordinate_likelihood import OUT as PREV, point_grid, points_to_ranking, score
from scripts.a800_face_count_visual_factorial import OUT as INDEPENDENT
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker, family
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import OUT as STATIC_OLD, clip_xyxy, digest
from scripts.a800_face_road_motion import reference
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_track_allocation import PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_temporal_coordinate_20261202'
OUT=PREV.parent/NAME
ARMS=('STATIC','HISTORY','WRONG','WARP')
KITTI=('moving','still','direction')
PROMPT=('Point inside one object matching {query} in the first (current) image. The second image is a contact sheet. '
        'Its top panel shows the earlier scene with one candidate in an orange outline. The bottom-left crop shows '
        'that candidate earlier and the bottom-right crop shows it now. Use both images to interpret appearance and '
        'motion. Give an integer x,y point within 0 to 1000 relative to the first image, as JSON using point_2d.')


def stable(a):
    return digest('0/'+str(a))


def mismatch(boxes,tokens,types,main):
    areas=boxes[:,2]*boxes[:,3]
    a=areas[main]
    legal=np.flatnonzero((tokens!=tokens[main])&(types==types[main]))
    if not len(legal):
        return None
    order=np.lexsort((tokens[legal],np.abs(np.log(np.maximum(areas[legal],1)/max(1,a)))))
    return int(legal[order[0]])


def groups(obs):
    out=defaultdict(list)
    for j,(f,_) in enumerate(obs):
        out[int(f)].append(j)
    return {f:np.asarray(x,dtype=int) for f,x in sorted(out.items())}


def histories(obs,boxes,typ,collections,lag):
    data={}
    for f,here in collections.items():
        then=collections.get(f-lag)
        if then is None or len(here)<3:
            continue
        lookup={obs[j,1]:k for k,j in enumerate(then)}
        pairs={}
        for i in here:
            key=obs[i,1]
            if key not in lookup:
                continue
            main=lookup[key]
            alt=mismatch(boxes[then],obs[then,1],typ[then],main)
            if alt is not None:
                pairs[int(i)]=(int(then[main]),int(then[alt]))
        if pairs:
            data[f]=pairs
    return data


def plan_unit(args):
    guard=generation_guard()
    case,parent,excluded=args
    d,t,v=(case[k] for k in ('pair','target','evaluated_video'))
    p=Path(case['temporal_queries'])
    assert file_sha(p)==case['temporal_queries_sha256']
    queries=read(p)['queries']
    known=KITTI if t=='KITTI-V2' else ('goalkeeper','libero') if t=='SportsMOT' else ('clothing',)
    wanted={q['query_id']:(q['query_text'],family(t,q['query_text'])) for q in queries if family(t,q['query_text']) in known}
    if not wanted:
        assert not guard
        return []
    md=subset_metadata(t,v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'],dtype=int)
    typ=typed_candidates(bank)[0] if t=='KITTI-V2' else np.ones(len(obs),int)
    boxes=np.array([row.split(',')[2:6] for row in bank['lines']],float)
    assert np.isfinite(boxes).all()
    cols=groups(obs)
    times=list(cols)
    lag=round(.6*FPS[t])
    history=histories(obs,boxes,typ,cols,lag)
    if not history:
        return []
    masks=mask_from_seal(Path(parent['folder']),md)
    frameset={f:i for i,f in enumerate(times)}
    prefix=np.cumsum([0]+[len(x) for x in cols.values()])[:-1]
    index=np.concatenate(list(cols.values()))
    counts=np.add.reduceat(masks[:,index],prefix,axis=1)
    sizes=np.array([len(x) for x in cols.values()])
    model=PAIRS[d][0]
    shared=margin_bank(t,model)
    seq=[q for q in metadata(t)['episodes'] if q['video_id']==v]
    assert [q['expression_id'] for q in seq]==[q['expression_id'] for q in md['episodes']]
    manifest=Path(parent['folder'])/'predictions_seal.json'
    seal=file_sha(manifest)
    rows=[]
    for e,q in enumerate(seq):
        key=q['expression_id']
        if key not in wanted:
            continue
        prompt,tag=wanted[key]
        rank=shared[q['start']:q['stop']]
        eligibility=[f for f in history if 0<counts[e,frameset[f]]<sizes[frameset[f]] and (t,v,f,key) not in excluded]
        for frame in sorted(eligibility,key=lambda f:stable((d,v,key,f))):
            now=cols[frame]
            ordering=np.lexsort((obs[now,1],-rank[now],~masks[e,now]))
            ids=now[ordering]
            chosen=[int(i) for i in ids if masks[e,i] and i in history[frame]]
            if not chosen:
                continue
            anchor=chosen[0]
            old,wrong=history[frame][anchor]
            before=frame-lag
            suffix='.jpg' if t=='SportsMOT' else '.png'
            files=[Path(bank['image_root'])/(f'{f:06}'+suffix) for f in (before,frame)]
            assert before<frame and obs[anchor,1]==obs[old,1] and obs[wrong,1]!=obs[old,1]
            rows.append(dict(direction=d,target=t,video=v,frame=frame,previous=before,query=key,text=prompt,group=tag,
                sides=[str(p) for p in files],ids=obs[ids,1].tolist(),rows=ids.tolist(),boxes=boxes[ids].tolist(),
                parent=seal,count=int(counts[e,frameset[frame]]),anchor_id=int(obs[anchor,1]),wrong_id=int(obs[wrong,1]),
                prior_bbox=boxes[old].tolist(),wrong_bbox=boxes[wrong].tolist(),now_bbox=boxes[anchor].tolist(),
                prior_boxes=boxes[cols[before]].tolist()))
            break
    totals=defaultdict(list)
    if t=='KITTI-V2':
        for r in rows:
            totals[r['group']].append(r)
        rows=[r for tag,rs in sorted(totals.items()) for r in sorted(rs,key=lambda a:stable((d,v,tag,a['query'])))[:6]]
    assert not guard
    return rows


def plan():
    guard=generation_guard()
    parent=adopted()
    cutoff=set()
    pins={}
    for root in (STATIC_OLD,INDEPENDENT):
        p=root/'plan.json'
        f=root/'before_GT.json'
        assert read(f)['plan']==file_sha(p) and not read(f)['GT_open_attempts']
        for r in read(p)['rows']:
            cutoff.add(tuple(r[k] for k in ('target','video','frame','query')))
        pins[str(p)]=file_sha(p)
    cases=cohort('full')
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(plan_unit,[(c,parent[c['pair'],c['evaluated_video']],cutoff) for c in cases]))
    by=defaultdict(list)
    for sub in data:
        for row in sub:
            by[row['direction'],row['group']].append(row)
    objects=[]
    for (d,tag),rows in sorted(by.items()):
        n=16 if tag=='clothing' else 12 if tag in ('libero','goalkeeper') else len(rows)
        objects.extend(sorted(rows,key=lambda a:stable((d,a['video'],a['query'],a['frame'])))[:n])
    objects.sort(key=lambda r:(r['direction'],r['video'],r['frame'],r['query']))
    for i,row in enumerate(objects):
        row.update(index=i,image_sha=[file_sha(Path(x)) for x in row['sides']])
    assert not guard and {r['direction'] for r in objects}==set(PAIRS)
    assert len({(r['direction'],r['video'],r['query']) for r in objects})==len(objects)
    atomic_json(OUT/'plan.json',dict(excluded=pins,rows=objects,GT_open_attempts=0))
    print('sealed plan',dict(Counter(r['direction'] for r in objects)),
          dict(Counter(r['group'] for r in objects)),flush=True)


def collage(scene,mark,left,right):
    canvas=Image.new('RGB',(320,320),'#303030')
    w,h=scene.size
    # Draw after scaling so a small but visible outline remains in the mosaic.
    small=ImageOps.contain(scene,(320,140),Image.Resampling.BICUBIC)
    a,b=small.size
    x,y,z,v=np.asarray(mark)*np.array([a/w,b/h,a/w,b/h])
    overlay=small.copy()
    ImageDraw.Draw(overlay).rectangle((x,y,max(x,z),max(y,v)),outline='#ffa043',width=2)
    canvas.paste(overlay,((320-a)//2,(140-b)//2))
    for pos,img in enumerate((left,right)):
        tile=ImageOps.contain(img,(157,174),Image.Resampling.BICUBIC)
        canvas.paste(tile,(pos*160+(160-tile.width)//2,144+(174-tile.height)//2))
    return canvas


def warp_scene(past,now,old,new,mark,road):
    hw=(now.width,now.height)
    def small(image):
        return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    H,error=reference(small(past),small(now),old*.5,new*.5,road)
    if H is None:
        return past,mark,None if not np.isfinite(error) else error,False,1.
    S=np.diag([.5,.5,1.])
    A=np.diag([2.,2.,1.])@H@S
    x,y,w,h=mark
    points=np.array([[[x,y],[w,y],[x,h],[w,h]]],float)
    z=cv2.perspectiveTransform(points,A)[0]
    if not np.isfinite(z).all():
        return past,mark,error,False,1.
    z=np.r_[z.min(axis=0),z.max(axis=0)].clip(0,[hw[0],hw[1],hw[0],hw[1]])
    if min(z[2:]-z[:2])<=0:
        return past,mark,error,False,1.
    validity=cv2.warpPerspective(np.ones((past.height,past.width),np.uint8),A,hw,flags=cv2.INTER_NEAREST)
    ch=cv2.warpPerspective(np.asarray(past),A,hw,borderMode=cv2.BORDER_CONSTANT,borderValue=(48,48,48))
    return Image.fromarray(ch),z.tolist(),error,True,float(validity.mean())


def prepare_views(row,backend):
    photos=[]
    for path,h in zip(row['sides'],row['image_sha'],strict=True):
        f=Path(path)
        assert file_sha(f)==h
        with Image.open(f) as img:
            photos.append(img.convert('RGB'))
    past,now=photos
    assert past.size==now.size
    recent=now.copy()
    recent.thumbnail((672,672),Image.Resampling.BICUBIC)
    crop=backend.upstream['crop_with_margin']
    images=[crop(img,row[k],.20,None,8) for img,k in ((now,'now_bbox'),(past,'prior_bbox'),(past,'wrong_bbox'))]
    cnow,cold,cwrong=images
    w,h=now.size
    at=clip_xyxy([row['now_bbox']],w,h)[0]
    before,wrong=clip_xyxy([row['prior_bbox'],row['wrong_bbox']],w,h)
    corrected,z,error,ok,valid=warp_scene(past,now,clip_xyxy(row['prior_boxes'],w,h),clip_xyxy(row['boxes'],w,h),
                                         before,row['target']=='KITTI-V2')
    return now.size,dict(
        STATIC=[recent,collage(now,at,cnow,cnow)],HISTORY=[recent,collage(past,before,cold,cnow)],
        WRONG=[recent,collage(past,wrong,cwrong,cnow)],WARP=[recent,collage(corrected,z,cold,cnow)]),dict(
        ok=ok,residual=error,valid_fraction=valid)


def contract():
    boxes=np.array([[5,5,10,20],[2,6,12,20],[59,17,10,20],[59,17,8,20]],float)
    assert mismatch(boxes,np.array([5,7,1,3]),np.array([1,1,2,1]),0)==1
    a=Image.new('RGB',(128,64),'black')
    assert collage(a,[0,0,30,20],a,a).size==(320,320)
    _,_,_,ok,_=warp_scene(a,a,np.empty((0,4)),np.empty((0,4)),[0,0,14,19],True)
    assert not ok
    print('verified same-type wrong binding, fixed-size collage and textureless warp fallback',flush=True)


def worker(shard):
    configure_worker()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    guard=generation_guard()
    g=OUT/'gpu.json'
    p=OUT/'plan.json'
    job,plan=read(g),read(p)
    assert job['plan']==file_sha(p) and not plan['GT_open_attempts']
    teacher=PeripheralFovealTeacher(ROOT,[],OUT/f'worker_{shard}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    refs={}
    equiv=True
    for i in job['jobs'][shard]:
        item=plan['rows'][i]
        assert item['index']==i and item['previous']<item['frame']
        out=OUT/'answers'/f'{i:03}.json'
        if out.exists():
            u=read(out)
            assert u['i']==i and not u['GT_open_attempts'] and u['plan_is']==file_sha(p)
            refs[str(out)]=file_sha(out)
            continue
        start=perf_counter()
        shape,images,warp=prepare_views(item,backend)
        prep=perf_counter()-start
        keys={m:images_sha(images[m]) for m in ARMS}
        assert len({im[0].tobytes() for im in images.values()})==1
        if not warp['ok']:
            assert keys['HISTORY']==keys['WARP']
        points,index=point_grid(item['boxes'],shape)
        prompt=PROMPT.format(query=json.dumps(item['text']))
        results={}
        rotation=(shard+i)%len(ARMS)
        for arm in ARMS[rotation:]+ARMS[:rotation]:
            # Measure even the identity warp fallback at equal inference count and visual tokens.
            x=score(backend,images[arm],prompt,points,equiv)
            equiv=False
            chosen,ranking=points_to_ranking(x['scores'],index,item['count'])
            x.update(chosen=chosen,ranking=ranking,sha=keys[arm],
                     frames=[item['frame']] if arm=='STATIC' else [item['previous'],item['frame']])
            results[arm]=x
        assert len({v['visual_tokens'] for v in results.values()})==1 and not guard
        atomic_json(out,dict(i=i,plan_is=file_sha(p),warp=warp,prepare=prep,results=results,
            prompt=digest(prompt),weight=backend.weight_sha,GT_open_attempts=0))
        refs[str(out)]=file_sha(out)
        print(i,item['direction'],item['group'],warp['ok'],flush=True)
    state=backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{shard}.json',dict(files=refs,gpu=file_sha(g),proof=state,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    p=OUT/'plan.json'
    plan=read(p)
    assert not plan['GT_open_attempts']
    g=OUT/'gpu.json'
    n=len(plan['rows'])
    if not g.exists():
        quiet,audit=admit()
        if not quiet:
            raise RuntimeError('no A800 GPU meets memory threshold')
        quiet=quiet[:4]
        atomic_json(g,dict(cards=quiet,jobs=[list(range(i,n,len(quiet))) for i in range(len(quiet))],
                          plan=file_sha(p),audit=audit,limit=.16))
    admission=read(g)
    assert admission['plan']==file_sha(p) and sorted(sum(admission['jobs'],[]))==list(range(n))
    pending=[(i,x) for i,x in enumerate(admission['cards']) if not (OUT/f'worker_{i}.json').exists()]
    if pending:
        current,_=admit()
        assert all(x in current for _,x in pending)

        def run(t):
            i,gpu=t
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_temporal_coordinate','worker',str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    all_outputs={}
    receipts=[OUT/f'worker_{i}.json' for i in range(len(admission['cards']))]
    for rec in receipts:
        data=read(rec)
        assert data['proof']['frozen_parameters_unchanged'] and not data['GT_open_attempts'] and data['gpu']==file_sha(g)
        all_outputs.update(data['files'])
    assert len(all_outputs)==n and not guard
    atomic_json(OUT/'before_GT.json',dict(plan=file_sha(p),gpu=file_sha(g),answers=all_outputs,
                 GT_open_attempts=0,wall=max(x.stat().st_mtime for x in receipts)-g.stat().st_mtime))
    print(n,'sealed 4-view address units',flush=True)


def auc(y,s):
    a=np.asarray(s)[y,None]
    b=np.asarray(s)[None,~y]
    return float(np.mean((a>b)+.5*(a==b)))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'plan.json'
    f=OUT/'before_GT.json'
    seal=read(f)
    assert not seal['GT_open_attempts'] and seal['plan']==file_sha(p)
    maps={}
    result=defaultdict(Counter)
    by_family=defaultdict(Counter)
    costs=defaultdict(Counter)
    warp=defaultdict(Counter)
    binding=defaultdict(Counter)
    agreements=defaultdict(Counter)
    equivalence=[]
    details=[]
    for r in read(p)['rows']:
        i,d,v,t=(r[k] for k in ('index','direction','video','target'))
        ans=OUT/'answers'/f'{i:03}.json'
        assert seal['answers'][str(ans)]==file_sha(ans)
        z=read(ans)
        assert z['weight']==EXPECTED_WEIGHT_SHA and not z['GT_open_attempts'] and z['i']==i
        if (t,v) not in maps:
            md=subset_metadata(t,v)
            maps[t,v]=({q['expression_id']:k for k,q in enumerate(md['episodes'])},truth(md,t,v))
        mapping,labels=maps[t,v]
        y=labels[mapping[r['query']],r['rows']]
        n=int(y.sum()); k=r['count']
        current=warp[d]
        current.update(n=1,valid=int(z['warp']['ok']),prepare=z['prepare'],fraction=z['warp']['valid_fraction'])
        views={m:a['chosen'] for m,a in z['results'].items()}
        views['PARENT']=list(range(k))
        assert len({v['visual_tokens'] for v in z['results'].values()}) == 1
        agreements[d].update({m: int(set(views[m]) == set(views['HISTORY'])) for m in ('STATIC','WRONG','WARP')})
        equivalence.extend(a['equivalence'] for a in z['results'].values() if a['equivalence'] is not None)
        anchor=r['ids'].index(r['anchor_id'])
        wrong=r['ids'].index(r['wrong_id']) if r['wrong_id'] in r['ids'] else None
        reference=set(views['STATIC'])
        static_hit=int(y[views['STATIC']].sum())
        outcomes={}
        for m,selected in views.items():
            assert len(selected)==k
            hit=int(y[selected].sum())
            mixed=0<n<len(y)
            if m in ARMS:
                a=z['results'][m]
                max_frame=max(a['frames'])
                assert max_frame==r['frame'] and all(f0 in (r['frame'],r['previous']) for f0 in a['frames'])
                rank=a['ranking']
                tally=costs[d,m]
                tally.update(queries=1,time=a['seconds'],visual=a['visual_tokens'],branches=a['kvs'],digits=a['digits'])
                tally['peak']=max(tally['peak'],a['peak_bytes']/2**30)
            else:
                rank=-np.arange(len(y))
            delta=dict(lists=1,mixed=int(mixed),auc=auc(y,rank) if mixed else 0.,F1=2*hit/(n+k),tp=hit,
                       true=n,k=k,has_true=int(n>0),present_f1=2*hit/(n+k) if n else 0.)
            result[d,m].update(delta)
            by_family[d,r['group'],m].update(delta)
            picked=set(selected)
            binding[d,m].update(
                lists=1, changed=int(picked!=reference), anchor_gt=int(y[anchor]),
                anchor_selected=int(anchor in picked),
                untrue_anchor_selected=int(anchor in picked and not y[anchor]),
                wrong_available=int(wrong is not None), wrong_selected=int(wrong in picked),
                valid_warp=int(z['warp']['ok']),
                tp_delta_on_valid_warp=(hit-static_hit) if z['warp']['ok'] else 0,
            )
            outcomes[m]=hit
        details.append(dict(i=i,direction=d,gate=r['group'],target=n,k=k,warp=z['warp']['ok'],hits=outcomes))
    def rows_map(tables):
        return [[*q,n['lists'],n['tp'],n['true'],n['k'],n['F1']/n['lists'],n['present_f1']/max(1,n['has_true']),
                  n['mixed'],n['auc']/max(1,n['mixed'])] for q,n in sorted(tables.items())]
    all_results=rows_map(result)
    slices=rows_map(by_family)
    cost=[[d,m,*[z[k] for k in ('queries','time','visual','branches','digits','peak')]] for (d,m),z in sorted(costs.items())]
    eligibility={}
    for arm in ('HISTORY','WARP'):
        diff={d:[result[d,arm]['F1']/result[d,arm]['lists']-result[d,c]['F1']/result[d,c]['lists'] for c in ('STATIC','WRONG')]
              for d in PAIRS}
        macro=mean(q[0] for q in diff.values())
        kit=[mean(diff[d][c] for d in ('C2','C5')) for c in (0,1)]
        r=sum(costs[d,arm]['time'] for d in PAIRS)/sum(costs[d,'STATIC']['time'] for d in PAIRS)
        passed=all(min(diff[d])>0 for d in ('C2','C5')) and min(kit)>=.03 and macro>0 and r<=1.20
        eligibility[arm]=dict(deltas=diff,macro=macro,kitti=kit,ratio=r,passed=passed)
    alignment=[[d,z['n'],z['valid'],z['prepare'],z['fraction']/z['n']] for d,z in sorted(warp.items())]
    fields=['列表','命中','可匹配真行','输出','F1','有目标F1','可算AUC列表','宏 AUC']
    columns=('lists','changed','anchor_gt','anchor_selected','untrue_anchor_selected',
             'wrong_available','wrong_selected','valid_warp','tp_delta_on_valid_warp')
    bindings=[[d,m,*[z[k] for k in columns]] for (d,m),z in sorted(binding.items())]
    macro=mean(r[6] for r in all_results if r[1]=='STATIC')
    same=[[d,*[z[m] for m in ('STATIC','WRONG','WARP')]] for d,z in sorted(agreements.items())]
    verdict='，'.join(f'{m} {"通过" if outcome["passed"] else "未通过"}' for m,outcome in eligibility.items())
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=all_results,slices=slices,eligibility=eligibility,warp=alignment,
            cost=cost,details=details,GT_open_attempts=0,seal=file_sha(f),wall=seal['wall'],
            binding_columns=columns,binding=bindings,agreements_with_history=same,
            likelihood_equivalence=equivalence))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 固定视觉预算的真实历史与身份错配实验',
        f'晋升门槛结果为 {verdict}。六向等权 F1 为重复静帧 {macro:.5f}、'
        f'真实历史 {macro+eligibility["HISTORY"]["macro"]:.5f}、背景对齐 {macro+eligibility["WARP"]["macro"]:.5f}。'
        f'KITTI 仅 {sum(r[2] for r in alignment if r[0] in ("C2","C5"))}/'
        f'{sum(r[1] for r in alignment if r[0] in ("C2","C5"))} 个列表通过背景对齐。',
        f'本轮 {len(details)} 个不同于前两轮的开发地址，{len(details)*4} 次等 token 冻结模型查询。'
        '统一使用原跟踪器候选、原名单数量及共享前缀近似位置似然。',
        table(['方向','候选读出',*fields],all_results),
        table(['方向','句子族','候选读出',*fields],slices),
        table(['阶段','六向等权 ΔF1 vs 重复','KITTI ΔF1 vs 重复','KITTI ΔF1 vs 错配','时长比','推进'],
              [[m,q['macro'],*q['kitti'],q['ratio'],str(q['passed'])] for m,q in eligibility.items()]),
        table(['方向','样本','有效背景对齐','四臂共用渲染秒','均值有效像素占比'],alignment),
        '附加身份绑定诊断在模型输出封存后计算，不参与晋升。',
        table(['方向','读出','列表','较静态名单变动','初提名为真','选中初提名','选中错误初提名',
               '错配身份在当前候选','选中错配身份','有效对齐','有效对齐子集净命中 vs 静态'],bindings),
        table(['方向','真实历史与静态名单相同','真实历史与错配名单相同','真实历史与对齐名单相同'],same),
        table(['方向','读出','请求','累计模型秒','视觉 token','KV 分支','数字 token','峰值 GiB'],cost),
        f'从审计调度至全部封存 {seal["wall"]:.2f} 秒。GT 只在生成以后读取，时间只使用现在及固定早 0.6 秒。'
        '打乱绑定是预先固定的错配控制。背景对齐失败时复用真实历史图。'
        '全部为 DEV 选定名单，指标不替代全量跟踪。',
        '[登记](face_temporal_coordinate_protocol_20261202.md) · [机器明细](face_temporal_coordinate_20261202.json)',
    ])+'\n')
    print(eligibility,alignment,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','plan','launch','worker','evaluate'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
