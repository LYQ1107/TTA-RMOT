"""Run a full KITTI fixed-address sensor comparison through official tracking."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_shared_region as v
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_disagreement_gaze import typed_output
from scripts.a800_face_first_identity_tracking import result
from scripts.a800_face_foveal_fused_batch import complete_batch
from scripts.a800_face_generic_reassign import INPUT, Reader, stream, student_features
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_kitti_type_transfer import LockedType, address, intent, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_spatial_count import adopted
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, seal_mask, verify_predictions

NAME='face_kitti_scene_roi_stream_20261202'
OUT=CLOCK.parent/NAME
TARGET='KITTI-V2'
DIRECTIONS=('C2','C5')
SENSORS=('PIXEL','ROI')
MODES=('PARENT','ORIGINAL',*SENSORS)
MATCH_NAME='face_kitti_roi_countmatched_20261202'
MATCH=OUT/MATCH_NAME
COUNT_CONTROLS={'ROI_AT_ORIGINAL':('ROI','ORIGINAL'), 'ORIGINAL_AT_ROI':('ORIGINAL','ROI')}


def frames(actions):
    x=defaultdict(list)
    previous=-1
    for q in actions:
        t=q['frame_id']
        assert t>=previous and max(q['causal_frames'])<=t
        x[t].append(q)
        previous=t
    assert all(1<=len(w)<=4 and len(set(map(address,w)))==len(w) for w in x.values())
    return x


def contract():
    def action(f,t):
        return dict(target=TARGET,video_id='v',query_id='q',query_text='white car',frame_id=f,
                    track_id=t,view='CROP',causal_frames=[f-1,f])
    r=[action(2,1),action(2,2),action(4,1)]
    assert list(frames(r))==[2,4]
    assert [x['track_id'] for x in frames(r)[2]]==[1,2]
    try:
        frames([r[2],r[0]])
    except AssertionError:
        pass
    else:
        raise AssertionError('a reversed clock was accepted')
    print('verified request atomicity and forward-only paid frame order',flush=True)


def plan():
    guard=generation_guard()
    p=CLOCK/'before_GT.json'
    m=read(p)
    assert not m['GT_open_attempts']
    prior=adopted()
    sources={}
    for name,h in m['units'].items():
        f=Path(name)
        assert file_sha(f)==h
        r=read(f)
        key=(r['direction'],r['video'])
        if key[0] in DIRECTIONS:
            assert prior[key]==r['parent'] and not r['GT_open_attempts']
            j=Path(r['journal'])
            assert file_sha(j)==r['journal_sha']
            sources[key]=dict(journal=str(j),sha=r['journal_sha'],parent=prior[key],parent_sha=r['parent_sha'],
                              calls=r['calls'],frames=len(frames(read(j))))
    cases=[]
    for c in cohort('full'):
        d,w=c['pair'],c['evaluated_video']
        if d in DIRECTIONS:
            item=sources[d,w]
            assert file_sha(Path(item['parent']['folder'])/'predictions_seal.json')==item['parent_sha']
            cases.append(dict(i=len(cases),case=c,**item))
    assert len(cases)==8 and sum(x['calls'] for x in cases)==10456 and not guard
    atomic_json(OUT/'plan.json',dict(cases=cases,clock=file_sha(p),GT_open_attempts=0))
    print('registered all KITTI directions',[(x['case']['pair'],x['case']['evaluated_video'],x['calls']) for x in cases],flush=True)


@torch.inference_mode()
def sense(backend,root,t,group,boxes,verify=False):
    sync=lambda:v.synchronize(backend)
    start=sync()
    f=root/f'{t:06}.png'
    image_digest=file_sha(f)
    with Image.open(f) as im:
        full=im.convert('RGB')
    scene=full.copy()
    scene.thumbnail((448,448),Image.Resampling.BICUBIC)
    low=v.encode(backend,scene)
    target={a['track_id']:boxes[t,a['track_id']] for a in group}
    norm=v.clip_xyxy(list(target.values()),*full.size)/np.asarray(full.size*2)
    coord=dict(zip(target,norm,strict=True))
    prompts=[v.prompts_for(backend,[a['query_text']],(coord[a['track_id']][:2]+coord[a['track_id']][2:])*.5) for a in group]
    common=sync()-start
    results={}
    proof=None
    order=SENSORS if t%2==0 else SENSORS[::-1]
    for mode in order:
        mark=sync()
        if mode=='PIXEL':
            pix={tr:backend.upstream['crop_with_margin'](full,box,.20,None,8).resize(
                 (320,320),Image.Resampling.BICUBIC) for tr,box in target.items()}
            private={tr:v.encode(backend,p) for tr,p in pix.items()}
            enc=sum(len(x.tokens) for x in private.values())
            images=len(private)+1
        else:
            panorama=v.encode(backend,v.resize(full,1120))
            m=backend.processor.image_processor.merge_size
            _,r,c=map(int,panorama.grid[0])
            private={tr:v.select_region(panorama,v.region_bounds(box,r//m,c//m),m) for tr,box in coord.items()}
            enc=len(panorama.tokens)
            images=2
        regions=[private[a['track_id']] for a in group]
        out,meter=complete_batch(backend,low,regions,prompts)
        end=sync()
        assert all(len(x)==1 for x in out) and np.isfinite(out).all()
        results[mode]=dict(margins=[x[0] for x in out],cost=dict(seconds=end-mark+common,images=images,
            encoder_tokens=enc+len(low.tokens),queries=len(group),frames=1,**meter))
        if verify and mode=='PIXEL':
            tr=group[0]['track_id']
            # Native model on a single cropped request, allowing BF16 batch shape drift.
            proof=v.verify_pixel(backend,scene,pix[tr],prompts[0][0],out[0][0])
    return dict(image_sha=image_digest,modes=results,check=proof,visual_frames=[t],GT_open_attempts=0)


def collect(item,teacher):
    guard=generation_guard()
    c=item['case']
    d,w=c['pair'],c['evaluated_video']
    dest=OUT/d/w
    f=Path(item['journal'])
    assert file_sha(f)==item['sha']
    actions=frames(read(f))
    md=v.subset_metadata(TARGET,w)
    bank=md['videos'][w]
    b={tuple(x):[float(n) for n in s.split(',')[2:6]] for x,s in zip(bank['observations'],bank['lines'],strict=True)}
    path=Path(bank['image_root'])
    costs=defaultdict(Counter)
    files={}
    checks=[]
    answers={m:[] for m in SENSORS}
    start=perf_counter()
    for offset,(frame,group) in enumerate(actions.items()):
        out=dest/'answers'/f'{frame:06}.json'
        if out.exists():
            z=read(out)
            assert z['journal']==item['sha'] and z['address']==[list(address(x)) for x in group]
        else:
            z=sense(teacher.backend,path,frame,group,b,verify=offset==0)
            z.update(journal=item['sha'],address=[list(address(x)) for x in group])
            assert not guard
            atomic_json(out,z)
        assert not z['GT_open_attempts'] and z['visual_frames']==[frame]
        files[str(out)]=file_sha(out)
        if z['check']:
            checks.append(z['check'])
        for m,u in z['modes'].items():
            costs[m].update(u['cost'])
            for q,p in zip(group,u['margins'],strict=True):
                key=sha256(json.dumps([z['image_sha'],m,address(q)],ensure_ascii=False).encode()).hexdigest()
                answers[m].append(dict(q,probability=float(expit(p)),cache_hit=False,causal_frames=[frame],
                                       key=key))
        if offset%120==0:
            print(d,w,'frame',frame,offset,'/',len(actions),flush=True)
    assert all(len(u)==item['calls'] for u in answers.values())
    journals={}
    for k,j in answers.items():
        f=dest/f'{k}.json'
        atomic_json(f,j)
        journals[k]=file_sha(f)
    assert not guard
    provider=dest/'sensor.json'
    atomic_json(provider,dict(clock=item['sha'],files=files,journals=journals,cost=costs,proof=checks,
                     wall=perf_counter()-start,calls=item['calls'],GT_open_attempts=0))
    return str(dest),file_sha(provider)


def worker(i):
    v.configure_worker()
    guard=generation_guard()
    a=OUT/'admission.json'
    job=read(a)
    p=OUT/'plan.json'
    assert job['plan']==file_sha(p) and not read(p)['GT_open_attempts']
    teacher=v.PeripheralFovealTeacher(v.ROOT,[],OUT/f'teacher_{i}.sqlite',pf_mode='FACE_V6')
    teacher.backend.pre_hook.remove()
    teacher.backend.post_hook.remove()
    assigned=[read(p)['cases'][j] for j in job['shards'][i]]
    outputs=dict(collect(item,teacher) for item in assigned)
    proof=teacher.backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{i}.json',dict(units=outputs,proof=proof,admission=file_sha(a),GT_open_attempts=0))


def acquire():
    guard=generation_guard()
    p=OUT/'plan.json'
    jobs=read(p)
    assert not jobs['GT_open_attempts']
    ad=OUT/'admission.json'
    if not ad.exists():
        cards,audit=v.admit()
        assert cards
        shards=[[] for _ in cards]
        load=[0]*len(cards)
        for case in sorted(jobs['cases'],key=lambda x:-x['calls']):
            i=min(range(len(cards)),key=lambda j:(load[j],j))
            shards[i].append(case['i'])
            load[i]+=case['calls']
        atomic_json(ad,dict(gpus=cards,shards=shards,audit=audit,plan=file_sha(p)))
    a=read(ad)
    assert a['plan']==file_sha(p)
    spots=[i for i,s in enumerate(a['shards']) if s]
    needed=[i for i in spots if not (OUT/f'worker_{i}.json').exists()]
    if needed:
        cards,_=v.admit()
        assert all(a['gpus'][i] in cards for i in needed)
        def dispatch(i):
            with (OUT/f'worker_{i}.log').open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_kitti_scene_roi_stream','worker',str(i)],
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a['gpus'][i]),stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(needed)) as pool:
            list(pool.map(dispatch,needed))
    receipts=[OUT/f'worker_{i}.json' for i in spots]
    units={}
    for p in receipts:
        z=read(p)
        assert z['proof']['frozen_parameters_unchanged'] and z['admission']==file_sha(ad) and not z['GT_open_attempts']
        units.update(z['units'])
    assert not guard and len(units)==8
    atomic_json(OUT/'sensor_seal.json',dict(units=units,plan=a['plan'],admission=file_sha(ad),
                 wall=max(f.stat().st_mtime for f in receipts)-ad.stat().st_mtime,GT_open_attempts=0))
    print('all eight fresh teacher streams sealed',flush=True)


def unit(item):
    guard=generation_guard()
    c=item['case']
    d,w=c['pair'],c['evaluated_video']
    dest=OUT/d/w
    stamp=dest/'sealed.json'
    ref=OUT/'sensor_seal.json'
    source=read(ref)
    provider=dest/'sensor.json'
    assert source['units'][str(dest)]==file_sha(provider) and not source['GT_open_attempts']
    observed=read(provider)
    assert not observed['GT_open_attempts']
    if stamp.exists():
        z=read(stamp)
        assert z['source']==file_sha(provider) and not z['gt']
        for x in z['tasks']:
            verify_predictions(Path(x['folder']))
        return str(dest),file_sha(stamp),z['tasks']
    student_features(c)
    _,_,meta,lookup,obs,base,_,_=load_unit(d,w,item['parent'])
    ids=list(lookup)
    assert list(lookup.values())==list(range(len(ids)))
    bank=meta['videos'][w]
    with Image.open(Path(bank['image_root'])/f'{obs[:,0].min():06d}.png') as im:
        bank['width']=im.width
    texts=[x['query_text'] for x in read(Path(c['temporal_queries']))['queries']]
    types,_=typed_candidates(bank)
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    tasks=[]
    costs={}
    for mode in MODES:
        path=dest/mode
        if mode=='PARENT':
            matrix=base
        else:
            path.mkdir(exist_ok=True)
            j=Path(item['journal']) if mode=='ORIGINAL' else dest/f'{mode}.json'
            expected=item['sha'] if mode=='ORIGINAL' else observed['journals'][mode]
            assert file_sha(j)==expected
            journal=read(j)
            def decode(at=None):
                ref=[]
                def create(*args):
                    m=LockedType(*args,reader=Reader(c),dest=path,video=w,ids=ids,answers=journal,drop=set())
                    ref.append(m)
                    return m
                aux={}
                _,_,stats=stream(c,None,path,journal=journal,cutoff=at,ranker_class=create,
                                 feature_root=INPUT/'student'/d,external_budget=False,extra_readouts=aux)
                assert stats['actual_calls']==sum(at is None or f['frame_id']<=at for f in journal)
                return typed_output(c,meta,obs,types,texts,ref[-1],aux['LEARNED'],at)
            start=perf_counter()
            matrix=decode()
            costs[mode]=perf_counter()-start
            np.testing.assert_array_equal(matrix[:,obs[:,0]<=cut],decode(cut))
        seal_mask(path,meta,matrix.ravel(),target=TARGET,model=v.PAIRS[d][0],method=mode,GT_open_attempts=len(guard))
        verify_predictions(path)
        tasks.append(dict(pair=d,video=w,method=mode,folder=str(path)))
    assert not guard
    atomic_json(stamp,dict(gt=0,source=file_sha(provider),tasks=tasks,fit=costs,cutoff=cut,
                          masks={x['method']:file_sha(Path(x['folder'])/'predictions_seal.json') for x in tasks}))
    return str(dest),file_sha(stamp),tasks


def decode():
    guard=generation_guard()
    begin=perf_counter()
    with ProcessPoolExecutor(8) as ex:
        units=list(ex.map(unit,read(OUT/'plan.json')['cases']))
    assert not guard and len(units)==8
    atomic_json(OUT/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in units},
                tasks=[x for _,_,ts in units for x in ts],cpu_wall=perf_counter()-begin))
    print('32 full official-verifier predictions sealed with causal prefixes',flush=True)


def qualifiers(texts):
    labels=defaultdict(list)
    for i,(text,p) in enumerate(zip(texts,parse_v4_query_semantics(texts),strict=True)):
        labels['全量'].append(i)
        cls,_=intent(text)
        if cls in (1,2):
            labels['车' if cls==1 else '行人'].append(i)
        if p['side']!=0:
            labels['方位'].append(i)
        if p['mot']!=0 or p['hdir']!=0:
            labels['动静与朝向'].append(i)
    return labels


def offline(item):
    from scripts.a800_face_proxy_risk import truth

    d,w=item['case']['pair'],item['case']['evaluated_video']
    dest=OUT/d/w
    ref=OUT/'before_GT.json'
    stamp=dest/'sealed.json'
    assert read(ref)['units'][str(dest)]==file_sha(stamp)
    saved=read(stamp)
    _,_,md,ids,obs,_,_,_=load_unit(d,w,item['parent'])
    real=truth(md,TARGET,w)
    parent=mask_from_seal(dest/'PARENT',md)
    b=read(Path(item['journal']))
    assert item['sha']==file_sha(Path(item['journal']))
    first={}
    for event in b:
        key=(ids[event['query_id']],event['track_id'])
        first[key]=min(event['frame_id'],first.get(key,event['frame_id']))
    needs=real&~parent
    counts=Counter()
    for track in np.unique(obs[:,1]):
        ix=np.flatnonzero(obs[:,1]==track)
        sub=needs[:,ix]
        track_never=~parent[:,ix].any(axis=1)
        a=np.array([first.get((q,int(track)),np.inf) for q in range(len(ids))])
        paid=obs[ix,0][None,:]>=a[:,None]
        counts.update(misses=int(sub.sum()),already=int((sub&paid).sum()),
                     later=int((sub&~paid&np.isfinite(a[:,None])).sum()),
                     never=int((sub&~np.isfinite(a[:,None])).sum()),
                     unselected_id=int((sub&track_never[:,None]).sum()))
    assert counts['misses']==counts['already']+counts['later']+counts['never']
    case=item['case']
    texts=[x['query_text'] for x in read(Path(case['temporal_queries']))['queries']]
    labels=qualifiers(texts)
    slots={(int(f),int(tr)):i for i,(f,tr) in enumerate(obs)}
    labels_rows=np.array([real[ids[x['query_id']],slots[x['frame_id'],x['track_id']]] for x in b])
    signals={}
    yes={}
    contributions=[]
    for m in MODES:
        assert file_sha(dest/m/'predictions_seal.json')==saved['masks'][m]
        current=mask_from_seal(dest/m,md)
        for key,ix in labels.items():
            q0,y,a=current[ix],real[ix],parent[ix]
            contributions.append([d,w,m,key,len(ix),int((q0&y).sum()),
                                  int((q0&y&~a).sum()),int((a&y&~q0).sum()),
                                  int((q0&~y&~a).sum()),int((a&~y&~q0).sum())])
        if m!='PARENT':
            src=b if m=='ORIGINAL' else read(dest/f'{m}.json')
            assert [address(e) for e in src]==[address(e) for e in b]
            p=np.array([x['probability'] for x in src])
            yes[m]=p>.5
            signals[m]=dict(n=len(p),hits=int(((p>.5)&labels_rows).sum()),false=int(((p>.5)&~labels_rows).sum()),
                            sum_brier=float(np.square(p-labels_rows).sum()))
    first_reply=np.array([first[ids[x['query_id']],x['track_id']]==x['frame_id'] for x in b])
    flips=yes['PIXEL']!=yes['ROI']
    signals['paired']=dict(first=int(first_reply.sum()),repeated=int((~first_reply).sum()),
                           first_flip=int((first_reply&flips).sum()),repeated_flip=int((~first_reply&flips).sum()))
    return d,w,dict(counts),contributions,signals


def report():
    pin=OUT/'before_GT.json'
    g=read(pin)
    r=official_part(pin,OUT/'official.json')
    assert not g['gt'] and r['seal']==file_sha(pin)
    with ProcessPoolExecutor(8) as pool:
        diagnosis=list(pool.map(offline,read(OUT/'plan.json')['cases']))
    cuts=[row for _,_,_,a,_ in diagnosis for row in a]
    missing=[[d,w,*[c[k] for k in ('misses','already','later','never','unselected_id')]] for d,w,c,_,_ in diagnosis]
    output={}
    scores=[]
    per=[]
    expenses=[]
    sides={}
    slot_quality=[]
    paired=[]
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','TP50','FP50','FN50')
    for d in DIRECTIONS:
        output[d]={}
        agreement=Counter()
        for dd,_,_,_,s in diagnosis:
            if dd==d:
                agreement.update(s['paired'])
        paired.append([d,*[agreement[k] for k in ('first','first_flip','repeated','repeated_flip')]])
        fields=('queries','images','encoder_tokens','visual_tokens','total_tokens','seconds')
        for m in MODES:
            ts=[t for t in g['tasks'] if t['pair']==d and t['method']==m]
            assert len(ts)==4
            tracker=result(ts)
            output[d][m]=tracker
            scores.append([d,m,*[tracker[x] for x in metrics]])
            for t in ts:
                per.append([d,t['video'],m,*[result([t])[x] for x in ('HOTA','DetA','AssA')]])
            if m in SENSORS:
                c=Counter()
                for t in ts:
                    c.update(read(OUT/d/t['video']/'sensor.json')['cost'][m])
                expenses.append([d,m,*[c[x] for x in fields]])
            if m!='PARENT':
                n=Counter()
                for dd,_,_,_,s in diagnosis:
                    if dd==d:
                        n.update(s[m])
                slot_quality.append([d,m,n['n'],n['hits'],n['false'],n['sum_brier']/n['n']])
        x={m:output[d]['ROI']['HOTA']-output[d][m]['HOTA'] for m in ('PIXEL','ORIGINAL','PARENT')}
        cost={row[1]:row[-1] for row in expenses if row[0]==d}
        sides[d]=dict(delta=x,speed=cost['PIXEL']/cost['ROI'],
                      gate=min(x[k] for k in ('PIXEL','ORIGINAL'))>=.5 and cost['ROI']<cost['PIXEL'])
    passed=all(z['gate'] for z in sides.values())
    grouped=defaultdict(lambda:np.zeros(6,int))
    for d,w,m,group,*arr in cuts:
        grouped[d,m,group]+=arr
    slices=[[*k,*x.tolist()] for k,x in sorted(grouped.items())]
    acquisition=OUT/'sensor_seal.json'
    report_data=dict(scores=output,effects=sides,passed=passed,paid_cost=expenses,paid_quality=slot_quality,
                 missing=missing,slices=slices,by_video=per,paired_threshold_flips=paired,gt=0,seal=file_sha(pin),
                 proofs={str(p):file_sha(p) for p in (OUT/'plan.json',acquisition,pin,OUT/'official.json')},
                 predictions={str(Path(t['folder'])/'predictions_seal.json'):
                              file_sha(Path(t['folder'])/'predictions_seal.json') for t in g['tasks']},
                 sensor_wall=read(acquisition)['wall'],fit_wall=g['cpu_wall'])
    atomic_json(PUBLIC/(NAME+'.json'),report_data)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 全 KITTI 付费地址的全景候选观察',
        f'C2、C5 各用同四个完整视频，共八个方向–视频单元。两臂各 10,456 笔新问，ROI 晋升{"通过" if passed else "未通过"}。'
        f'双臂并行采集和封存墙钟 {report_data["sensor_wall"]:.2f} 秒，预测回放 {report_data["fit_wall"]:.2f} 秒。'
        '聚合 HOTA 逐项通过两条独立复算路径。',
        table(['方向','办法',*metrics],scores),
        table(['方向','ROI − PIXEL','ROI − ORIGINAL','ROI − PARENT','教师倍率'],
              [[d,*x['delta'].values(),x['speed']] for d,x in sides.items()]),
        table(['方向','视频','办法','HOTA','DetA','AssA'],per),
        table(['方向','办法','样本','肯定真','肯定假','Brier'],slot_quality),
        table(['方向','句–轨迹初问','初问答案变化','后续复核','复核答案变化'],paired),
        table(['方向','办法','新问','编码图数','视觉塔token','语言视觉token','语言非填充token','同步教师秒'],expenses),
        table(['方向','视频','PARENT 可匹配漏选','已问','之后才问','全程未问','该句名单从未选中过该轨迹'],missing),
        '已问含当前帧在提交预测前取得的答案。可匹配漏选使用固定候选的一对一标签，'
        '官方 TP50 则随输出重新匹配。之后才问、全程未问均为离线回溯。',
        table(['方向','办法','文本子组','表达','真命中','新增真选','损失真选','新增误选','去掉误选'],slices),
        'GT 仅在所有预测封存后用于官方评测和独立成员诊断。原跟踪框、物理 ID 与请求时序未改。'
        '两个新教师仅读当前帧，按同地址使用同样句子和最多四个请求。'
        '地址来自既有方法的旧回复时钟。表中的教师倍率仅比较两臂累计同步用时。'
        '六方向整体、重新主动选题和整视频冷启动须另行验证。',
        '[预登记](face_kitti_scene_roi_stream_protocol_20261202.md) · [完整机器表](face_kitti_scene_roi_stream_20261202.json)',
    ])+'\n')
    print('KITTI official effects',sides,'pass',passed,flush=True)


def match_unit(item):
    guard=generation_guard()
    case=item['case']
    direction,video=case['pair'],case['evaluated_video']
    source=OUT/direction/video
    source_seal=source/'sealed.json'
    master=read(OUT/'before_GT.json')
    assert not master['gt'] and master['units'][str(source)]==file_sha(source_seal)
    pin=read(source_seal)
    model,_,meta,_,obs,_,_,_=load_unit(direction,video,item['parent'])
    # The sealed binary lists determine the primary rank. Use the same frozen
    # continuous margin only within the selected or unselected group.
    native=native_scores(direction,video,meta)
    assert np.isfinite(native).all()
    tie_score=np.empty(native.shape,dtype=np.int32)
    for frame in np.unique(obs[:,0]):
        local=np.flatnonzero(obs[:,0]==frame)
        order=np.argsort(-native[:,local],axis=1,kind='stable')
        rank=np.empty_like(order)
        np.put_along_axis(rank,order,-np.arange(len(local))[None,:],axis=1)
        tie_score[:,local]=rank
    ranks={}
    masks={}
    for arm in ('ORIGINAL','ROI'):
        folder=source/arm
        assert file_sha(folder/'predictions_seal.json')==pin['masks'][arm]
        masks[arm]=mask_from_seal(folder,meta)
        ranks[arm]=(len(obs)+1)*masks[arm]+tie_score
        np.testing.assert_array_equal(project_framewise(ranks[arm],masks[arm],obs),masks[arm])
    dest=MATCH/direction/video
    cut=obs[:,0]<=pin['cutoff']
    tasks=[]
    for method,(rank,count) in COUNT_CONTROLS.items():
        output=project_framewise(ranks[rank],masks[count],obs)
        prefix=project_framewise(ranks[rank][:,cut],masks[count][:,cut],obs[cut])
        np.testing.assert_array_equal(output[:,cut],prefix)
        folder=dest/method
        seal_mask(folder,meta,output.ravel(),target=TARGET,model=model,method=method,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=direction,video=video,method=method,folder=str(folder)))
    assert not guard
    receipt=dest/'sealed.json'
    atomic_json(receipt,dict(gt=0,source=file_sha(source_seal),tasks=tasks))
    return str(dest),file_sha(receipt),tasks


def match():
    begin=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(match_unit,read(OUT/'plan.json')['cases']))
    assert len(rows)==8
    atomic_json(MATCH/'before_GT.json',dict(gt=0,units={p:h for p,h,_ in rows},
                tasks=[t for _,_,ts in rows for t in ts],cpu_wall=perf_counter()-begin))


def match_report():
    manifest=MATCH/'before_GT.json'
    prediction=read(manifest)
    assert not prediction['gt'] and len(prediction['tasks'])==16
    official=official_part(manifest,MATCH/'official.json')
    assert official['seal']==file_sha(manifest)
    rows=[]
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50','FN50')
    source=read(OUT/'before_GT.json')
    for d in DIRECTIONS:
        for method,(_,count) in COUNT_CONTROLS.items():
            selected=[t for t in prediction['tasks'] if t['pair']==d and t['method']==method]
            control=[t for t in source['tasks'] if t['pair']==d and t['method']==count]
            first,second=result(selected),result(control)
            assert len(selected)==len(control)==4 and first['rows']==second['rows']
            rows.append([d,method,*[first[k] for k in metrics],first['HOTA']-second['HOTA'],first['TP50']-second['TP50']])
    columns=['方向','模式',*metrics,'相对同人数参照 ΔHOTA','相对同人数参照 ΔTP50']
    atomic_json(PUBLIC/(MATCH_NAME+'.json'),dict(columns=columns,rows=rows,receipt=str(manifest),
                seal=file_sha(manifest),gt=0,teacher_calls=0,gpu_calls=0,wall=prediction['cpu_wall']))
    (PUBLIC/(MATCH_NAME+'.md')).write_text('\n\n'.join([
        '# 固定人数时全景名单能否恢复排序',
        '四个 KITTI 开发视频在两个方向上的封存名单。名单内外分别按冻结源分数排序。两条自复现与独立前缀校验通过。'
        '两种交叉后处理均逐帧逐句保持提供方原人数。这是事后名单诊断。',
        table(columns,rows),
        'ROI_AT_ORIGINAL 对照 ORIGINAL，ORIGINAL_AT_ROI 对照 ROI。新增教师和 GPU 调用均为 0，生成 GT 打开次数为 0。'
        '所有 16 份交叉预测封存后由官方 TrackEval 评测。',
        '[诊断登记](face_kitti_roi_countmatched_protocol_20261202.md) · [完整机器表](face_kitti_roi_countmatched_20261202.json)',
    ])+'\n')
    print('matched roster',rows,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','plan','worker','acquire','decode','report','match','match_report'))
    p.add_argument('shard',type=int,nargs='?')
    a=p.parse_args()
    worker(a.shard) if a.phase=='worker' else globals()[a.phase]()
