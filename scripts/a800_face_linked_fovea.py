"""Buy matched visual evidence from a linked, second-ranked, or current fovea."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_correspondence import crop_hist, joint_geometry
from scripts.a800_face_earlier_witness import (
    EDGE, FONT, FPS, OUT as OLD, ROOT, admit, configure_worker, family, select_cases,
)
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_linked_fovea_20261202'
OUT=OLD.parent/NAME
ARMS=('CURRENT','LINKED','SECOND')
PROMPT=('Image 1 shows the current scene above, with a red box on the candidate. Its lower left panel '
        'shows the scene 0.6 seconds ago. Its lower right panel shows a local reference and states when '
        'it was captured. Image 2 is the current candidate close-up. Check the description for the current '
        'candidate using the visual evidence. Does the current candidate match "{expression}"? Answer Yes or No.')


def paths(root,target):
    suffix='.jpg' if target=='SportsMOT' else '.png'

    @lru_cache(maxsize=6)
    def get(frame):
        with Image.open(Path(root)/f'{frame:06d}{suffix}') as image:
            return image.convert('RGB')
    return get


def rank_boxes(current, past, q, options):
    now=crop_hist(current,q)
    if now is None:
        return []
    ranked=[]
    for track,box in options:
        feat=crop_hist(past,box)
        if feat is not None:
            appearance=float(np.clip(now@feat,0.,1.))
            geometry=joint_geometry(q,box)
            ranked.append((.5*(appearance+geometry),track,box))
    return sorted(ranked,key=lambda x:(-x[0],x[1]))


def selection(obs,boxes,types,actions,queries,case,banned,get,cut=None):
    tgt=case['target']
    lag=round(.6*FPS[tgt])
    frames=defaultdict(dict)
    for i,(t,track) in enumerate(obs):
        if cut is None or t<=cut:
            frames[int(t)][int(track)]=i
    lookup={q['query_id']:i for i,q in enumerate(queries)}
    records=[]
    last=-lag
    for event in actions:
        t,track,q=event['frame_id'],event['track_id'],event['query_id']
        if cut is not None and t>cut:
            break
        if t-last<lag or (t,track,q) in banned:
            continue
        qi=lookup[q]
        words=queries[qi]['query_text']
        tag=family(tgt,words)
        if tag not in case['families']:
            continue
        past=t-lag
        i=frames[t][track]
        options=[(tr,boxes[j].tolist()) for tr,j in frames.get(past,{}).items()
                 if types[i]==types[j] and min(boxes[j,2:])>=8]
        if len(options)<2:
            continue
        choice=rank_boxes(np.asarray(get(t)),np.asarray(get(past)),boxes[i],options)
        if len(choice)<2:
            continue
        first,second=choice[:2]
        records.append(dict(frame=t,earlier=past,track=track,query=q,q=qi,text=words,family=tag,
                            curr=boxes[i].tolist(),first=first,second=second,legal=len(choice),
                            previous_track_available=any(x[1]==track for x in choice)))
        last=t
        if len(records)==36:
            break
    return records


def register(params):
    guard=generation_guard()
    case,banned=params
    d,v,tgt=(case[k] for k in ('pair','evaluated_video','target'))
    queries=Path(case['temporal_queries'])
    assert file_sha(queries)==case['temporal_queries_sha256']
    md=subset_metadata(tgt,v)
    bank=md['videos'][v]
    qs=read(queries)['queries']
    assert [q['query_id'] for q in qs]==[e['expression_id'] for e in md['episodes']]
    obs=np.asarray(bank['observations'],int)
    boxes=np.array([line.split(',')[2:6] for line in bank['lines']],float)
    types=typed_candidates(bank)[0] if tgt=='KITTI-V2' else np.zeros(len(obs),int)
    source=EDGE/'RSI'/d/v
    arch=source/'actions.json'
    prior=read(source/'sealed.json')
    assert read(EDGE/'full_before_eval.json')['units'][str(source)]==file_sha(source/'sealed.json')
    assert not prior['GT_open_attempts'] and prior['files']['actions.json']==file_sha(arch)
    actions=read(arch)
    assert all(max(a['causal_frames'])<=a['frame_id'] for a in actions)
    get=paths(bank['image_root'],tgt)
    rows=selection(obs,boxes,types,actions,qs,case,banned,get)
    cut=(int(obs[:,0].min())+int(obs[:,0].max()))//2
    assert selection(obs,boxes,types,actions,qs,case,banned,get,cut)==[r for r in rows if r['frame']<=cut]
    assert not guard
    path=OUT/'schedule'/d/(v+'.json')
    atomic_json(path,dict(pair=d,video=v,target=tgt,questions=rows,source=str(arch),source_sha=file_sha(arch),
                           GT_open_attempts=0, prefix=cut))
    return str(path),file_sha(path),len(rows)


def prepare():
    guard=generation_guard()
    contract()
    previous=OLD/'registry.json'
    old=read(previous)
    assert read(OLD/'before_GT.json')['registry']==file_sha(previous)
    forbidden=defaultdict(set)
    for p,h in old['units'].items():
        assert file_sha(Path(p))==h
        item=read(Path(p))
        forbidden[item['target'],item['video']].update((q['frame'],q['track'],q['query']) for q in item['schedule'])
    cases=select_cases()
    with ProcessPoolExecutor(8) as pool:
        units=list(pool.map(register,[(c,forbidden[c['target'],c['evaluated_video']]) for c in cases]))
    assert not guard
    counts={Path(p).parent.name+'/'+Path(p).stem:n for p,_,n in units}
    atomic_json(OUT/'registry.json',dict(units={p:h for p,h,_ in units},counts=counts,questions=sum(counts.values()),
                                       prior=file_sha(previous),GT_open_attempts=0))
    print(counts,flush=True)


def plate(current,earlier,box):
    canvas=Image.new('RGB',(672,448),(18,23,29))
    im=ImageOps.contain(current,(656,205),Image.Resampling.LANCZOS)
    x=(672-im.width)//2
    canvas.paste(im,(x,23))
    dx,dy=im.width/current.width,im.height/current.height
    a,b,w,h=box
    ctx=ImageDraw.Draw(canvas)
    ctx.rectangle((x+dx*a,23+dy*b,x+dx*(a+w),23+dy*(b+h)),outline=(255,58,49),width=2)
    left=ImageOps.contain(earlier,(414,165),Image.Resampling.LANCZOS)
    canvas.paste(left,((416-left.width)//2,264))
    font=ImageFont.truetype(FONT,15)
    ctx.text((10,4),'NOW',font=font,fill='white')
    ctx.text((10,243),'SCENE 0.6 s BEFORE NOW',font=font,fill='white')
    return canvas


def fovea(plate,patch,arm):
    canvas=plate.copy()
    right=ImageOps.contain(patch,(226,165),Image.Resampling.LANCZOS)
    canvas.paste(right,(438+(226-right.width)//2,264))
    note='LOCAL REFERENCE NOW' if arm=='CURRENT' else 'LOCAL REFERENCE 0.6 s AGO'
    ImageDraw.Draw(canvas).text((438,243),note,font=ImageFont.truetype(FONT,12),fill='white')
    return canvas


def contract():
    scene=Image.new('RGB',(240,130),'navy')
    frames=[Image.new('RGB',(90,120),x) for x in ('lime','orange','gray')]
    canvas=plate(scene,scene,[0,0,50,100])
    panels=[np.asarray(fovea(canvas,f,arm)) for f,arm in zip(frames,ARMS,strict=True)]
    assert all(im.shape==(448,672,3) for im in panels)
    for im in panels[1:]:
        np.testing.assert_array_equal(im[:,:438],panels[0][:,:438])
        np.testing.assert_array_equal(im[:243],panels[0][:243])
        assert np.any(im!=panels[0])
    obs=np.asarray(scene).copy()
    obs[:,:90,:]=[0,255,0]
    b=[20,40,50,50]
    candidates=[(32,[100,40,50,50]),(61,b)]
    assert [x[1] for x in rank_boxes(obs,obs,b,candidates)]==[61,32]
    print('CPU layout and ID-independent matching contract passed',flush=True)


def collect(path,weight,work):
    guard=generation_guard()
    doc=read(path)
    d,v,tgt=(doc[k] for k in ('pair','video','target'))
    root=OUT/'answers'/d/v
    pin=root/'sealed.json'
    if pin.exists():
        old=read(pin)
        assert old['schedule']==file_sha(path) and old['sha']==file_sha(root/'answers.json')
        return str(root),file_sha(pin),weight
    bank=subset_metadata(tgt,v)['videos'][v]
    # Absolute frame numbers are validated by the registration. Only these two times are opened.
    get=paths(bank['image_root'],tgt)
    questions=doc['questions']
    if questions and weight is None:
        weight=PeripheralFovealTeacher(ROOT,[],work/'unused.sqlite',pf_mode='FACE_V6')
    started=perf_counter()
    rows=[]
    totals={m:Counter() for m in ARMS}
    for i,q in enumerate(questions):
        t,past=q['frame'],q['earlier']
        assert past<t and t-past==round(.6*FPS[tgt])
        current,history=get(t),get(past)
        crop=weight.backend.upstream['crop_with_margin']
        raw_cur=crop(current,q['curr'],.20,None,8)
        focal=raw_cur.resize((320,320),Image.Resampling.BICUBIC)
        base=plate(current,history,q['curr'])
        patches=dict(CURRENT=raw_cur,LINKED=crop(history,q['first'][2],.20,None,8),
                     SECOND=crop(history,q['second'][2],.20,None,8))
        prompt=PROMPT.format(expression=q['text'])
        measure={}
        for m in ARMS[i%3:]+ARMS[:i%3]:
            images=[fovea(base,patches[m],m),focal]
            (result,)=weight.backend.forward([images],[prompt])
            assert result['batch_size']==1 and result['images']==2 and result['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
            measure[m]=dict(result,visual_sha=images_sha(images))
            k=totals[m]
            k.update(calls=1,tokens=result['visual_tokens'],seconds=result['batch_forward_seconds'])
            k['peak']=max(k['peak'],result['allocated_peak_bytes'])
        assert len({s['visual_tokens'] for s in measure.values()})==1
        rows.append(dict(frame=t,earlier=past,track=q['track'],q=q['q'],responses=measure))
    assert not guard
    atomic_json(root/'answers.json',rows)
    atomic_json(pin,dict(schedule=file_sha(path),sha=file_sha(root/'answers.json'),costs=totals,
                         seconds=perf_counter()-started, count=len(rows), GT_open_attempts=0,cache_hits=0))
    print(d,v,len(rows),flush=True)
    return str(root),file_sha(pin),weight


def worker(index):
    configure_worker()
    guard=generation_guard()
    work=OUT/f'worker_{index}'
    work.mkdir(parents=True,exist_ok=True)
    plan=read(OUT/'gpu_plan.json')
    assert plan['registry']==file_sha(OUT/'registry.json')
    receipts={}
    model=None
    for p,h in plan['groups'][index]:
        assert file_sha(Path(p))==h
        z,seal,model=collect(Path(p),model,work)
        receipts[z]=seal
    weights=model.backend.seal_frozen() if model else None
    if model:
        model.close()
    assert not guard
    atomic_json(work/'receipt.json',dict(units=receipts,weights=weights,GT_open_attempts=0))


def launch():
    guard=generation_guard()
    registry=OUT/'registry.json'
    reg=read(registry)
    devices,_=admit()
    assert devices
    pin=OUT/'gpu_plan.json'
    if not pin.exists():
        ordered=sorted(reg['units'].items(),key=lambda x:-reg['counts'][Path(x[0]).parent.name+'/'+Path(x[0]).stem])
        groups=[ordered[i::len(devices)] for i in range(len(devices))]
        atomic_json(pin,dict(devices=devices,groups=groups,registry=file_sha(registry)))
    plan=read(pin)
    assert plan['registry']==file_sha(registry)
    todo=[(i,gpu) for i,gpu in enumerate(plan['devices']) if not (OUT/f'worker_{i}'/'receipt.json').exists()]
    assert all(gpu in devices for _,gpu in todo)

    def run(item):
        i,gpu=item
        with (OUT/f'worker_{i}.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_linked_fovea','worker','--index',str(i)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT,check=True)

    start=perf_counter()
    if todo:
        with ThreadPoolExecutor(len(todo)) as pool:
            list(pool.map(run,todo))
    records=[read(OUT/f'worker_{i}'/'receipt.json') for i in range(len(plan['devices']))]
    units={d:h for z in records for d,h in z['units'].items()}
    assert len(units)==len(reg['units']) and not guard
    assert all(z['weights'] is None or z['weights']['frozen_parameters_unchanged'] for z in records)
    atomic_json(OUT/'before_GT.json',dict(units=units,registry=file_sha(registry),
                                         workers=records,GT_open_attempts=0,wall=perf_counter()-start))
    print('sealed',len(units),reg['questions'],flush=True)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','prepare','launch','worker'))
    cli.add_argument('--index',type=int)
    a=cli.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
