"""Compare two KITTI teacher prompts with identical causal visual inputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import sys

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_disagreement_gaze import absolute_side, address
from scripts.a800_face_generic_reassign import EDGE, admit, configure_worker
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_prefix_pilot import ROOT
from scripts.a800_face_road_motion import query_group
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_kitti_conjunction_20261202'
OUT=EDGE.parent/NAME
ARMS=('BASE','CONJUNCTION')
DIRECTIONS=('C2','C5')
INSTRUCTION=('Judge only the designated object. Verify each explicit condition in the description separately, '
             'including position or motion when specified. Answer Yes only when every explicit condition '
             'matches that object. Otherwise answer No.')


def sha_text(text):
    return sha256(text.encode()).hexdigest()


def scope(text):
    if query_group(text)[0] in ('moving','still','direction'):
        return 'motion'
    if absolute_side(text):
        return 'side'
    return None


def prompts(original):
    return original,original+'\n'+INSTRUCTION


def prepare():
    g=generation_guard()
    assert scope('cars driving in the opposite direction')=='motion'
    assert scope('cars on our right')=='side'
    assert scope('cars on the left of the cyclist') is None
    assert prompts('test')[1].startswith(prompts('test')[0]+'\n')
    cases=[c for c in cohort('full') if c['pair'] in DIRECTIONS]
    assert len(cases)==8
    units={}
    total=0
    for c in cases:
        d,v=c['pair'],c['evaluated_video']
        catalog=Path(c['temporal_queries'])
        assert c['temporal_queries_sha256']==file_sha(catalog)
        queries={x['query_id']:x['query_text'] for x in read(catalog)['queries']}
        p=EDGE/'RSI'/d/v/'actions.json'
        seal=read(p.with_name('sealed.json'))
        assert not seal['GT_open_attempts'] and seal['files']['actions.json']==file_sha(p)
        options=defaultdict(dict)
        for a in read(p):
            field=scope(a['query_text'])
            assert a['query_text']==queries[a['query_id']] and max(a['causal_frames'])<=a['frame_id']
            if field:
                identity=sha_text(repr(address(a)))
                options[field][identity]=dict(a,group=field,sample=identity)
        samples=sorted([a for u in options.values() for k,a in sorted(u.items())[:24]],
                       key=lambda a:(a['frame_id'],a['sample']))
        assert len(samples)==len({a['sample'] for a in samples}) and samples
        dest=OUT/'plan'/d/(v+'.json')
        atomic_json(dest,dict(pair=d,video=v,rows=samples,source=file_sha(p),gt=0))
        total+=len(samples)
        units[str(dest)]=file_sha(dest)
    assert not g
    atomic_json(OUT/'plan.json',dict(units=units,n=total,gt=0))
    print('KITTI paired visual inputs',total,flush=True)


def ask_video(client, video, items):
    md=subset_metadata('KITTI-V2',video)
    bank=md['videos'][video]
    timeline=defaultdict(list)
    for (f,t),line in zip(bank['observations'],bank['lines'],strict=True):
        timeline[int(f)].append(dict(frame_id=int(f),track_id=int(t),bbox_xywh=list(map(float,line.split(',')[2:6]))))
    events=defaultdict(list)
    for row in items:
        events[row['frame_id']].append(row)
    history=[]
    spec=dict(target='KITTI-V2',video_id=video,image_root=bank['image_root'],
              observations=history,image_offset=0,extension='.png',delta=1)
    result=[]
    for f,now in sorted(timeline.items()):
        history.extend(now)
        if f not in events:
            continue
        client.set_videos([spec])
        batch=events[f]
        assert 1<=len(batch)<=4
        keys,visual,raw,metadata=zip(*(client.prepare(a) for a in batch),strict=True)
        for z in metadata:
            assert max(z['clip']['causal_frames'])<=f
        text=list(zip(*(prompts(old) for old in raw),strict=True))
        measured={}
        for j in range(2):
            k=(len(result)+j)%2
            answers=client.backend.forward(list(visual),list(text[k]))
            assert len(answers)==len(batch)
            measured[ARMS[k]]=answers
        for i,row in enumerate(batch):
            raw_inputs={arm:measured[arm][i] for arm in ARMS}
            assert raw_inputs['BASE']['visual_tokens']==raw_inputs['CONJUNCTION']['visual_tokens']
            assert all(x['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for x in raw_inputs.values())
            result.append(dict(item=row,original_key=keys[i],visual_sha=metadata[i]['input']['visual'],
                               causal_frames=metadata[i]['clip']['causal_frames'],answers=raw_inputs,
                               prompts={k:sha_text(t[i]) for k,t in zip(ARMS,text,strict=True)},batch_first=i==0))
    assert [a['item']['sample'] for a in result]==[a['sample'] for a in items]
    return result


def run():
    configure_worker()
    g=generation_guard()
    p=OUT/'plan.json'
    plan=read(p)
    assert not plan['gt']
    client=PeripheralFovealTeacher(ROOT,[],OUT/'teacher.sqlite',pf_mode='FACE_V6')
    paths={}
    for f,h in sorted(plan['units'].items()):
        plan_unit=Path(f)
        assert file_sha(plan_unit)==h
        src=read(plan_unit)
        dest=OUT/'results'/src['pair']/(src['video']+'.json')
        if not dest.exists():
            began=perf_counter()
            answers=ask_video(client,src['video'],src['rows'])
            assert not g
            atomic_json(dest,dict(source=h,rows=answers,gt=0,elapsed=perf_counter()-began))
        z=read(dest)
        assert z['source']==h and len(z['rows'])==len(src['rows']) and not z['gt']
        paths[str(dest)]=file_sha(dest)
    proof=client.backend.seal_frozen()
    client.close()
    assert proof['frozen_parameters_unchanged'] and not g
    atomic_json(OUT/'before_GT.json',dict(source=file_sha(p),units=paths,calls=2*plan['n'],gt=0,proof=proof))
    print('KITTI prompt probe sealed',plan['n'],flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.analyze_pf_full_offline import auroc

    p=OUT/'before_GT.json'
    master=read(p)
    assert not master['gt'] and master['source']==file_sha(OUT/'plan.json')
    by=defaultdict(list)
    costs=defaultdict(Counter)
    geometry={}
    for fn,h in master['units'].items():
        f=Path(fn)
        assert file_sha(f)==h
        v=f.stem
        d=f.parent.name
        z=read(f)
        if v not in geometry:
            md=subset_metadata('KITTI-V2',v)
            bank=md['videos'][v]
            geometry[v]=(truth(md,'KITTI-V2',v),{tuple(x):i for i,x in enumerate(bank['observations'])},
                         {x['expression_id']:i for i,x in enumerate(md['episodes'])})
        y,cols,queries=geometry[v]
        for r in z['rows']:
            a=r['item']
            label=bool(y[queries[a['query_id']],cols[a['frame_id'],a['track_id']]])
            results=[r['answers'][arm] for arm in ARMS]
            assert len({z['visual_tokens'] for z in results})==1
            assert max(r['causal_frames'])<=a['frame_id']
            numbers=[label,*[x['yes_probability'] for x in results]]
            for group in ('all',a['group'],v):
                by[d,group].append(numbers)
            for arm,out in zip(ARMS,results,strict=True):
                costs[d,arm].update(n=1,visual=out['visual_tokens'],language=out['language_tokens'],
                     seconds=out['batch_forward_seconds']*r['batch_first'],keys_matched=int(r['original_key']==a['key']))
                costs[d,arm]['peak']=max(costs[d,arm]['peak'],out['allocated_peak_bytes'])
    passes={}
    stats,flips,measured=[],[],[]
    for (d,kind),records in sorted(by.items()):
        a=np.asarray(records)
        y=a[:,0].astype(bool)
        both=[]
        for arm,s in zip(ARMS,a[:,1:].T,strict=True):
            got=s>.5
            tp=int((got&y).sum())
            fp=int((got&~y).sum())
            both.append(dict(brier=float(np.mean((s-y)**2)),fpr=fp/(~y).sum() if (~y).any() else None,
                             recall=tp/y.sum() if y.any() else None))
            stats.append([d,kind,arm,len(a),int(y.sum()),tp,fp,*both[-1].values(),
                          2*tp/(int(got.sum())+int(y.sum())) if int(got.sum()+y.sum()) else None,auroc(s,y)])
        l,r=a[:,1:].T>.5
        flips.append([d,kind,int((l&~r&~y).sum()),int((r&~l&~y).sum()),int((l&~r&y).sum()),int((r&~l&y).sum())])
        if kind=='all':
            b,c=both
            passes[d]=bool(c['brier']<b['brier'] and c['fpr']<b['fpr'] and c['recall']>=b['recall']-.03)
    for (d,arm),s in sorted(costs.items()):
        measured.append([d,arm,*[s[k] for k in ('n','visual','language','seconds')],s['peak']/2**30,s['keys_matched']])
    assert sum(x['n'] for x in costs.values())==master['calls']
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(p),stats=stats,flips=flips,gate=passes,physical=measured))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# KITTI 固定视觉证据时核对全部描述条件',
        'C2/C5 各四个 DEV 视频的封存候选探针。固定当前图像周边视图、中央凹裁剪和历史尾迹。'
        '两臂逐样本使用同一图像，新增只在提示里要求逐项核对。生成阶段零 GT、零未来、零缓存。'
        '输出是候选指代精度，仍没有轨迹 HOTA 的因果结论。',
        f'进入完整 KITTI 跟踪实验的门槛{"通过" if all(passes.values()) else "未通过"}。',
        table(['方向','范围','策略','总数','标注正例','真 Yes','假 Yes','Brier','FPR','召回','F1','AUROC'],stats),
        table(['方向','范围','消除假 Yes','增加假 Yes','丢失正例','恢复正例'],flips),
        table(['方向','策略','实际调用','视觉 token','语言 token','前向秒','峰值 GiB','原键完全相同'],measured),
        '[预登记](face_kitti_conjunction_protocol_20261202.md)',
    ))+'\n')
    print('KITTI conjunction',passes,[x for x in stats if x[1]=='all'],flush=True)


def launch():
    gpus,snapshot=admit()
    assert gpus
    gpu=gpus[0]
    atomic_json(OUT/'admission.json',dict(gpu=gpu,devices=snapshot,max_fraction=.16))
    os.environ['CUDA_VISIBLE_DEVICES']=gpu
    os.execv(sys.executable,[sys.executable,'-m','scripts.a800_face_kitti_conjunction','run'])


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('prepare','launch','run','evaluate'))
    globals()[p.parse_args().phase]()
