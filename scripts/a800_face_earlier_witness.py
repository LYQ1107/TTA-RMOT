"""Ask a frozen visual teacher whether a marked previous observation helps."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_generic_reassign import EDGE, admit, configure_worker
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_prefix_pilot import ROOT
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_sports_role_history import ROLES
from scripts.a800_face_track_allocation import (
    OUT as BASE, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_earlier_witness_20261202'
OUT = BASE.parent / NAME
BOX_NAME = 'face_earlier_witness_box_20261202'
BOX_OUT = OUT.parent / BOX_NAME
ID_ARMS = ('ID_TRUE', 'ID_WRONG')
ARMS = ('TRUE', 'WRONG', 'BLIND')
TITLES = dict(TRUE='Earlier identity marker: {true}', WRONG='Earlier identity marker: {wrong}',
              BLIND='Earlier identity marker: unknown')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
PROMPT = ('Image 1 shows the scene now above, and the earlier scene below. The red box above marks the current '
          'candidate. Image 2 is a close-up of the current candidate. In the lower panel, A and B mark two '
          'possible objects. The note specifies a proposed correspondence to the current candidate if available. '
          'Use the visual evidence to check the description for the current candidate. '
          'Does the current candidate match "{expression}"? Answer Yes or No.')

BOX_PROMPT = ('Image 1 shows the scene now above, and the earlier scene below. The red box above marks the current '
              'candidate. Image 2 is a close-up of the current candidate. A red box in the lower panel, if present, '
              'marks a proposed earlier appearance. Use the visual evidence to check the description for the '
              'current candidate. Does the current candidate match "{expression}"? Answer Yes or No.')
ID_PROMPT = ('The upper scene is now and the lower scene is 0.6 seconds earlier. Image 2 is a close-up of the '
             'object in the upper red box. Do the upper and the lower red boxes indicate the same physical '
             'object at two times? Answer Yes or No.')


def select_cases():
    cases = cohort('full')
    work = {(c['pair'], c['evaluated_video']):dict(c, families=['moving','still','direction'])
            for c in cases if c['pair'] in ('C2','C5')}
    assert len(work)==8
    dancing = sorted((c for c in cases if c['pair']=='C1'),key=lambda c:c['evaluated_video'])
    for c in (next(c for c in dancing if c['evaluated_video']=='dancetrack0004'),
              next(c for c in dancing if c['evaluated_video']!='dancetrack0004')):
        work['C1',c['evaluated_video']] = dict(c, families=['clothing'])
    sports = sorted((c for c in cases if c['pair']=='C3'),key=lambda c:c['evaluated_video'])
    for role in ('goalkeeper','libero'):
        found = set()
        for c in sports:
            video = c['evaluated_video']
            origin = video.rsplit('_c',1)[0]
            if origin in found:
                continue
            path=Path(c['temporal_queries'])
            assert file_sha(path)==c['temporal_queries_sha256']
            if not any(ROLES.get(q['query_text'],(None,0))[0]==role for q in read(path)['queries']):
                continue
            found.add(origin)
            work.setdefault(('C3',video),dict(c,families=[]))['families'].append(role)
            if len(found)==3:
                break
        assert len(found)==3
    return list(work.values())


def family(target,text):
    if target=='KITTI-V2':
        return query_group(text)[0]
    if target=='SportsMOT':
        return ROLES.get(text,(None,0))[0]
    return 'clothing'


def candidates(obs,boxes,types,actions,queries,target,lag,families,cut=None):
    frames = defaultdict(dict)
    for i,(t,k) in enumerate(obs):
        if cut is None or t<=cut:
            frames[int(t)][int(k)] = i
    qindex = {q['query_id']:i for i,q in enumerate(queries)}
    last = -lag
    selected = []
    for row in actions:
        now, track = row['frame_id'],row['track_id']
        if cut is not None and now>cut:
            break
        if now-last<lag:
            continue
        q=queries[qindex[row['query_id']]]
        tag=family(target,q['query_text'])
        if tag not in families:
            continue
        earlier=frames.get(now-lag,{})
        current=frames[now]
        if track not in earlier:
            continue
        target_old=earlier[track]
        target_now=current[track]
        ax,ay,aw,ah=boxes[target_old]
        if min(aw,ah)<8:
            continue
        options=[]
        for tr in earlier.keys() & current.keys():
            if tr==track:
                continue
            b=earlier[tr]
            bx,by,bw,bh=boxes[b]
            if min(bw,bh)<8 or not (ax+aw<bx or bx+bw<ax or ay+ah<by or by+bh<ay):
                continue
            cost=(types[current[tr]]!=types[target_now],abs(np.log(bw*bh/(aw*ah))),
                  ((bx+.5*bw)-(ax+.5*aw))**2+((by+.5*bh)-(ay+.5*ah))**2,tr)
            options.append(cost)
        if not options:
            continue
        other=int(min(options)[-1])
        selected.append(dict(frame=now, earlier=now-lag, q=qindex[row['query_id']], query=row['query_id'],
                            text=q['query_text'], track=track, other=other, family=tag,
                            now_box=boxes[target_now].tolist(), history_boxes=[boxes[earlier[t]].tolist()
                                                                              for t in sorted((track,other))],
                            true='A' if track<other else 'B'))
        last=now
        if len(selected)==32:
            break
    return selected


def register(case):
    guard=generation_guard()
    d,v,tgt=case['pair'],case['evaluated_video'],case['target']
    qfile=Path(case['temporal_queries'])
    assert file_sha(qfile)==case['temporal_queries_sha256']
    queries=read(qfile)['queries']
    md=subset_metadata(tgt,v)
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'],dtype=int)
    boxes=np.array([r.split(',')[2:6] for r in bank['lines']],float)
    types=typed_candidates(bank)[0] if tgt=='KITTI-V2' else np.zeros(len(obs),int)
    old=EDGE/'RSI'/d/v
    prior=read(old/'sealed.json')
    history=old/'actions.json'
    assert read(EDGE/'full_before_eval.json')['units'][str(old)]==file_sha(old/'sealed.json')
    assert not prior['GT_open_attempts'] and file_sha(history)==prior['files']['actions.json']
    records=read(history)
    assert all(a['frame_id']<=b['frame_id'] for a,b in zip(records,records[1:]))
    lag=round(.6*FPS[tgt])
    schedule=candidates(obs,boxes,types,records,queries,tgt,lag,case['families'])
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    truncated=candidates(obs,boxes,types,records,queries,tgt,lag,case['families'],cut)
    assert truncated==[a for a in schedule if a['frame']<=cut]
    assert not guard
    path=OUT/'schedule'/d/(v+'.json')
    atomic_json(path,dict(direction=d,video=v,target=tgt,source=file_sha(history),queries=file_sha(qfile),
                         prefix_through=cut,lag=lag,schedule=schedule, GT_open_attempts=0))
    return str(path),file_sha(path),len(schedule)


def render_base(current, previous, item, selection='labels'):
    canvas=Image.new('RGB',(672,448),(18,23,29))
    font=ImageFont.truetype(FONT,17)
    small=ImageFont.truetype(FONT,14)

    def panel(image, width, height, y, boxes, labels):
        scaled=ImageOps.contain(image,(width,height),Image.Resampling.LANCZOS)
        x=(672-scaled.width)//2
        canvas.paste(scaled,(x,y))
        sx,sy=scaled.width/image.width,scaled.height/image.height
        ctx=ImageDraw.Draw(canvas)
        for box,label in zip(boxes,labels,strict=True):
            a,b,w,h=box
            rect=(x+a*sx,y+b*sy,x+(a+w)*sx,y+(b+h)*sy)
            color=(255,58,49) if not label else (246,216,60)
            ctx.rectangle(rect,outline=color,width=2)
            if label:
                xx,yy=rect[0]+2,rect[1]+2
                ctx.rectangle((xx,yy,xx+14,yy+16),fill=(15,17,19))
                ctx.text((xx+1,yy),label,font=small,fill=color)

    panel(current,662,231,23,[item['now_box']],[''])
    if selection == 'labels':
        panel(previous,662,134,277,item['history_boxes'],['A','B'])
    else:
        marked=[] if selection == 'none' else [item['history_boxes']['AB'.index(selection)]]
        panel(previous,662,134,277,marked,['']*len(marked))
    text=ImageDraw.Draw(canvas)
    text.text((12,3),'NOW',font=small,fill='white')
    text.text((12,257),'0.6 s BEFORE NOW',font=small,fill='white')
    key=ImageDraw.Draw(canvas)
    key.line((10,416,662,416),fill=(120,129,138),width=1)
    return canvas,font


def render_caption(canvas,font,arm,true):
    im=canvas.copy()
    text=TITLES[arm].format(true=true,wrong='B' if true=='A' else 'A')
    ImageDraw.Draw(im).text((12,425),text,font=font,fill='white')
    return im


def contract():
    x=Image.new('RGB',(96,64),(90,102,113))
    item=dict(now_box=[4,7,18,22],history_boxes=[[11,12,14,24],[39,11,13,25]],true='B')
    c,font=render_base(x,x,item)
    images=[np.asarray(render_caption(c,font,k,item['true'])) for k in ARMS]
    assert all(z.shape==(448,672,3) for z in images)
    for i in range(1,len(images)):
        np.testing.assert_array_equal(images[0][:417],images[i][:417])
        assert np.any(images[0][417:]!=images[i][417:])
    a,b,c=[np.asarray(render_base(x,x,item,k)[0]) for k in ('A','B','none')]
    for z in (a,b):
        np.testing.assert_array_equal(z[:277],c[:277])
        np.testing.assert_array_equal(z[411:],c[411:])
        assert np.any(z[277:411]!=c[277:411])
    assert np.any(a!=b)
    config=dict(query_id='q',query_text='people wearing red')
    obs=np.array([[4,1],[4,2],[7,1],[10,1],[10,2],[10,3]])
    boxes=np.array([[2,2,20,20],[35,45,20,19],[2,2,20,20],[2,2,20,20],
                    [35,45,20,19],[55,45,20,19]],float)
    rows=[dict(frame_id=10,track_id=1,query_id='q')]
    a,=candidates(obs,boxes,np.zeros(len(obs),int),rows,[config],'Dance',6,['clothing'])
    assert (a['earlier'],a['track'],a['other'],a['true'])==(4,1,2,'A')
    assert not candidates(obs,boxes,np.zeros(len(obs),int),rows,[config],'Dance',6,['clothing'],9)
    print('CPU contract passed: matched pixels, legend isolation, legal alternative and prefix timing',flush=True)


def prepare():
    guard=generation_guard()
    contract()
    cases=select_cases()
    with ProcessPoolExecutor(8) as pool:
        paths=list(pool.map(register,cases))
    counts={Path(p).parent.name+'/'+Path(p).stem:n for p,_,n in paths}
    assert not guard
    assert all(any(k.startswith(d+'/') and n>0 for k,n in counts.items()) for d in ('C1','C2','C3','C5'))
    atomic_json(OUT/'registry.json',dict(units={p:h for p,h,_ in paths},counts=counts,
                       questions=sum(counts.values()),GT_open_attempts=0))
    print(counts,flush=True)


def prepare_box():
    guard=generation_guard()
    contract()
    src=OUT/'registry.json'
    prior=read(src)
    assert not prior['GT_open_attempts']
    assert read(OUT/'before_GT.json')['registry']==file_sha(src)
    units={}
    for p,seal in prior['units'].items():
        source=Path(p)
        assert file_sha(source)==seal
        dest=BOX_OUT/'schedule'/source.parent.name/source.name
        atomic_json(dest,read(source))
        assert file_sha(dest)==seal
        units[str(dest)]=seal
    assert not guard
    atomic_json(BOX_OUT/'registry.json',dict(prior,units=units,parent=file_sha(src)))


def collect(path,weight,worker_dir,direct=False):
    guard=generation_guard()
    docket=read(path)
    d,v,tgt=(docket[k] for k in ('direction','video','target'))
    work=OUT/'answers'/d/v
    pin=work/'sealed.json'
    if pin.exists():
        rec=read(pin)
        assert rec['plan']==file_sha(path) and file_sha(work/'answers.json')==rec['answers']
        return str(work),file_sha(pin),weight
    work.mkdir(parents=True,exist_ok=True)
    bank=subset_metadata(tgt,v)['videos'][v]
    observations=[]
    frames={f for a in docket['schedule'] for f in (a['frame'],a['earlier'])}
    for (t,k),row in zip(bank['observations'],bank['lines'],strict=True):
        if t in frames:
            observations.append(dict(frame_id=t,track_id=k,bbox_xywh=list(map(float,row.split(',')[2:6]))))
    spec=dict(target=tgt,video_id=v,image_root=bank['image_root'],observations=observations,
              image_offset=0,extension='.jpg' if tgt=='SportsMOT' else '.png',
              delta={'Dance':2,'KITTI-V2':1,'SportsMOT':3}[tgt])
    if weight is None:
        weight=PeripheralFovealTeacher(ROOT,[spec],worker_dir/'unused_answers.sqlite',pf_mode='FACE_V6')
    else:
        weight.set_videos([spec])
    key=(tgt,v)
    rows=[]
    arms=ARMS+ID_ARMS if direct else ARMS
    cost={k:Counter() for k in arms}
    start=perf_counter()
    for i,a in enumerate(docket['schedule']):
        t,past=a['frame'],a['earlier']
        assert past<t and t-past==docket['lag']
        current=weight.views.frame(key,t)[0]
        prior=weight.views.frame(key,past)[0]
        patch=weight.views.patch(key,weight.views.observations[key,t,a['track']])
        if direct:
            choices=dict(TRUE=a['true'],WRONG='B' if a['true']=='A' else 'A',BLIND='none')
            frames={m:render_base(current,prior,a,k)[0] for m,k in choices.items()}
            prompts={m:BOX_PROMPT.format(expression=a['text']) for m in ARMS}
            for m in ID_ARMS:
                frames[m]=frames[m[3:]]
                prompts[m]=ID_PROMPT
        else:
            canvas,font=render_base(current,prior,a)
            frames={m:render_caption(canvas,font,m,a['true']) for m in ARMS}
            prompts={m:PROMPT.format(expression=a['text']) for m in ARMS}
        received={}
        for m in arms[i%len(arms):]+arms[:i%len(arms)]:
            images=[frames[m],patch]
            (result,)=weight.backend.forward([images],[prompts[m]])
            assert result['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA and result['batch_size']==1
            assert result['images']==2
            received[m]=dict(result,visual_sha=images_sha(images),
                             prompt_sha=sha256(prompts[m].encode()).hexdigest())
            cost[m].update(calls=1,tokens=result['visual_tokens'],seconds=result['batch_forward_seconds'])
            cost[m]['peak']=max(cost[m]['peak'],result['allocated_peak_bytes'])
        assert len({x['visual_tokens'] for x in received.values()})==1
        assert len({x['visual_sha'] for x in received.values()})==3
        if direct:
            assert all(received[m]['visual_sha']==received[m[3:]]['visual_sha'] for m in ID_ARMS)
        rows.append(dict(frame=t,earlier=past,track=a['track'],q=a['q'],family=a['family'],
                         clip_sha=images_sha([current,prior]),fovea_sha=images_sha([patch]),
                         prompt_sha=received['TRUE']['prompt_sha'],responses=received))
    assert not guard
    atomic_json(work/'answers.json',rows)
    atomic_json(pin,dict(plan=file_sha(path),answers=file_sha(work/'answers.json'),count=len(rows), costs=cost,
                         GT_open_attempts=0,cache_hits=0,wall=perf_counter()-start))
    print(d,v,len(rows),round(perf_counter()-start,2),flush=True)
    return str(work),file_sha(pin),weight


def worker(index,direct=False):
    configure_worker()
    guard=generation_guard()
    registry=OUT/'registry.json'
    shards=read(OUT/'gpu_plan.json')
    assert shards['registry']==file_sha(registry)
    root=OUT/f'worker_{index}'
    root.mkdir(parents=True,exist_ok=True)
    weight=None
    receipts={}
    for p,h in shards['groups'][index]:
        assert file_sha(Path(p))==h
        path,seal,weight=collect(Path(p),weight,root,direct)
        receipts[path]=seal
    freeze=weight.backend.seal_frozen() if weight else None
    if weight:
        weight.close()
    assert not guard
    atomic_json(root/'receipt.json',dict(assigned=shards['groups'][index],units=receipts,
                       weights=freeze,GT_open_attempts=0))


def launch(direct=False):
    guard=generation_guard()
    registry=OUT/'registry.json'
    pins=read(registry)
    gpus,_=admit()
    assert gpus
    result=OUT/'gpu_plan.json'
    if not result.exists():
        work=sorted(pins['units'].items(),key=lambda x:-pins['counts'][Path(x[0]).parent.name+'/'+Path(x[0]).stem])
        groups=[work[i::len(gpus)] for i in range(len(gpus))]
        atomic_json(result,dict(gpus=gpus,groups=groups,registry=file_sha(registry)))
    plan=read(result)
    assert plan['registry']==file_sha(registry)
    active=[(i,g) for i,g in enumerate(plan['gpus']) if not (OUT/f'worker_{i}'/'receipt.json').exists()]
    assert all(g in gpus for _,g in active)
    def execute(item):
        i,g=item
        with (OUT/f'worker_{i}.log').open('a') as f:
            cmd=[sys.executable,'-m','scripts.a800_face_earlier_witness','worker','--index',str(i)]
            if direct:
                cmd.append('--direct')
            subprocess.run(cmd,env=dict(os.environ,CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
    start=perf_counter()
    if active:
        with ThreadPoolExecutor(len(active)) as pool:
            list(pool.map(execute,active))
    data=[read(OUT/f'worker_{i}'/'receipt.json') for i in range(len(plan['gpus']))]
    units={p:h for item in data for p,h in item['units'].items()}
    assert len(units)==len(pins['units']) and not guard
    assert all(x['weights'] is None or x['weights']['frozen_parameters_unchanged'] for x in data)
    atomic_json(OUT/'before_GT.json',dict(units=units,registry=file_sha(registry),GT_open_attempts=0,
                                         wall=perf_counter()-start,workers=data))
    print('Sealed answers',len(units),pins['questions'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','prepare','prepare_box','launch','worker'))
    parser.add_argument('--index',type=int)
    parser.add_argument('--direct',action='store_true')
    a=parser.parse_args()
    if a.direct:
        OUT=BOX_OUT
    if a.phase=='worker':
        worker(a.index,a.direct)
    elif a.phase=='launch':
        launch(a.direct)
    else:
        globals()[a.phase]()
