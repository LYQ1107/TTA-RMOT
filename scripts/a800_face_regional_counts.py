"""Measure a short regional count readout against a matched whole-scene count."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from time import perf_counter
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import OUT as PARENT, decode, digest, parse
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_regional_counts_20261202'
OUT=PARENT.parent/NAME
PAID=('COUNT','REGIONS')
MODES=('COUNT','REGION_JOINT','REGION_FIXED','SWAPPED_FIXED','PRIOR_UNMARKED')
PROMPTS={
    'COUNT':('Count all objects matching {query} in the first image. The green line divides the scene into A and B. '
             'Count each object once, across both regions. The second image is a close-up for reference only. '
             'Return only one integer. Return 0 if none.'),
    'REGIONS':('Count the objects matching {query} in each region of the first image. A is the left of the green line; '
               'B is the right. Assign an object to the region containing its center and count it once. '
               'The second image is a close-up for reference only. Return only [count_A,count_B], '
               'replacing count_A and count_B with integers. Return [0,0] if none.'),
}


def partition(boxes,width):
    centers=np.clip(np.asarray(boxes)[:,0]+.5*np.asarray(boxes)[:,2],0.,width)
    x=np.sort(centers)
    distinct=np.flatnonzero(x[:-1]<x[1:])
    cut=min(distinct,key=lambda i:(abs(i+1-len(x)/2),i)) if len(distinct) else None
    boundary=(x[cut]+x[cut+1])/2 if cut is not None else float(x[0])
    return float(boundary), (centers>boundary).astype(int).tolist()


def parse_regions(raw):
    text=raw.strip()
    if text.startswith('```'):
        lines=text.splitlines()
        if len(lines)>=3 and lines[0] in ('```','```json') and lines[-1]=='```':
            text='\n'.join(lines[1:-1])
    result=json.loads(text)
    if not isinstance(result,list) or len(result)!=2 or any(type(c) is not int or c<0 for c in result):
        raise ValueError('two nonnegative integers required')
    return result


def allocation(result,regions,total,swap=False):
    if result is None or not sum(result):
        return list(range(total))
    local=[[j for j,x in enumerate(regions) if x==r] for r in range(2)]
    score=result[::-1] if swap else result
    weighted=[total*score[r]/sum(score) for r in range(2)]
    splits=range(max(0,total-len(local[1])),min(total,len(local[0]))+1)
    best=None
    for n in splits:
        k=total-n
        chosen=sorted(local[0][:n]+local[1][:k])
        candidate=((n-weighted[0])**2+(k-weighted[1])**2,sum(chosen),chosen)
        if best is None or candidate<best:
            best=candidate
    assert best is not None and len(best[2])==total
    return best[2]


def contract():
    t=[[0,0,4,5],[1,0,2,4],[8,0,2,4],[10,0,2,4]]
    boundary,side=partition(t,16)
    assert side==[0,0,1,1] and boundary==5.5
    assert allocation([0,8],side,3)==[0,2,3]
    assert allocation([0,8],side,3,swap=True)==[0,1,2]
    assert allocation([0,0],side,3)==[0,1,2]
    assert allocation([0,8],[0,0,0,0],3)==[0,1,2]
    assert parse_regions('```json\n[1,0]\n```')==[1,0]
    try:
        parse_regions('[false,3]')
    except ValueError:
        pass
    else:
        raise AssertionError('bool is not a count')
    print('verified distinct-center partition, exact feasible quotas and strict response format',flush=True)


@lru_cache(maxsize=1)
def font():
    return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)


def visual_pair(frame, row, backend):
    scene=frame.copy()
    scene.thumbnail((672,672),Image.Resampling.BICUBIC)
    source_boundary,side=partition(row['boxes'],frame.width)
    x=min(scene.width-1,max(0,round(source_boundary/frame.width*scene.width)))
    w,h=scene.size
    annotate=ImageDraw.Draw(scene)
    annotate.line((x,0,x,h),fill='#73f29a',width=2)
    for letter,j in [('A',x//2),('B',(x+w)//2)]:
        annotate.text((j,10),letter,anchor='mt',font=font(),fill='#73f29a',stroke_width=2,stroke_fill='#141414')
    box=row['boxes'][row['tracks'].index(row['track'])]
    crop=backend.upstream['crop_with_margin'](frame,box,.20,None,8).resize((320,320),Image.Resampling.BICUBIC)
    return [scene,crop],side,source_boundary,scene.size


def physical_worker():
    configure_worker()
    guard=generation_guard()
    layout=read(OUT/'gpu.json')
    plan=PARENT/'plan.json'
    base=PARENT/'before_GT.json'
    assert layout['input']==file_sha(base) and layout['plan']==file_sha(plan)
    ancestor=read(base)
    assert ancestor['plan']==file_sha(plan) and not ancestor['GT_open_attempts']
    model=PeripheralFovealTeacher(ROOT,[],OUT/'unused.sqlite',pf_mode='FACE_V6')
    backend=model.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    results={}
    for row in read(plan)['rows']:
        i=row['index']
        path=OUT/'answers'/f'{i:03}.json'
        prior=PARENT/'answers'/path.name
        assert file_sha(prior)==ancestor['answers'][str(prior)] and backend.weight_sha==EXPECTED_WEIGHT_SHA
        picture=Path(row['image'])
        assert file_sha(picture)==row['image_sha']
        with Image.open(picture) as img:
            frame=img.convert('RGB')
        images,side,boundary,shape=visual_pair(frame,row,backend)
        key=images_sha(images)
        saved=read(path)['results'] if path.exists() else {}
        for arm in PAID[i%2:]+PAID[:i%2]:
            text=PROMPTS[arm].format(query=json.dumps(row['text']))
            prompt=digest(text)
            if arm in saved:
                assert saved[arm]['image_sha']==key and saved[arm]['prompt_sha']==prompt
                continue
            r=decode(backend,images,text,12)
            try:
                value=parse_regions(r['raw']) if arm=='REGIONS' else parse(r['raw'],'COUNT_DUAL',len(side))
                error=None
            except ValueError as exc:
                value=None
                error=str(exc)
            r.update(image_sha=key,prompt_sha=prompt,frame=row['frame'],weight=backend.weight_sha,
                     value=value,error=error)
            saved[arm]=r
            atomic_json(path,dict(index=i,side=side,boundary=boundary,shape=shape,results=saved,
                                  previous=file_sha(prior),GT_open_attempts=len(guard)))
        assert not guard and len({r['visual_tokens'] for r in saved.values()})==1
        results[str(path)]=file_sha(path)
        if (i+1)%16==0:
            print(i+1,len(saved),flush=True)
    proof=backend.seal_frozen()
    model.close()
    assert not guard
    atomic_json(OUT/'acquisition.json',dict(files=results,proof=proof,layout=file_sha(OUT/'gpu.json'),GT_open_attempts=0))


def launch():
    guard=generation_guard()
    plan=PARENT/'plan.json'
    base=PARENT/'before_GT.json'
    a=OUT/'gpu.json'
    if not a.exists():
        admitted,snap=admit()
        if not admitted:
            raise RuntimeError('A800 admission has no card with 25 GB free')
        atomic_json(a,dict(device=admitted[0],admission=snap,limit=.16,input=file_sha(base),plan=file_sha(plan)))
    layout=read(a)
    assert layout['input']==file_sha(base) and layout['plan']==file_sha(plan)
    p=OUT/'acquisition.json'
    if not p.exists():
        safe,_=admit()
        assert layout['device'] in safe
        with (OUT/'worker.log').open('a') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_regional_counts','worker'],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=layout['device']),stdout=log,stderr=subprocess.STDOUT,check=True)
    data=read(p)
    assert not guard and not data['GT_open_attempts'] and data['layout']==file_sha(a)
    assert data['proof']['frozen_parameters_unchanged']
    result=[]
    for row in read(plan)['rows']:
        path=OUT/'answers'/f"{row['index']:03}.json"
        assert file_sha(path)==data['files'][str(path)]
        z=read(path)
        prior=PARENT/'answers'/path.name
        assert z['previous']==file_sha(prior) and not z['GT_open_attempts']
        c,s=[z['results'][q]['value'] for q in PAID]
        k=c if c is not None else row['source_count']
        h=z['side']
        capacities=np.bincount(h,minlength=2)
        predictions={'COUNT':list(range(k)), 'REGION_FIXED':allocation(s,h,k),
                     'SWAPPED_FIXED':allocation(s,h,k,True),
                     'PRIOR_UNMARKED':read(prior)['results']['COUNT_DUAL']['selected']}
        predictions['REGION_JOINT']=(sorted(j for r in range(2) for j in
            [i for i,v in enumerate(h) if v==r][:s[r]]) if s is not None else list(range(row['source_count'])))
        assert len({len(predictions[m]) for m in ('COUNT','REGION_FIXED','SWAPPED_FIXED')})==1
        sums=dict(k=k,overflow=int(sum(max(0,s[r]-capacities[r]) for r in range(2))) if s is not None else 0,
                  answers={q:z['results'][q] for q in PAID})
        result.append(dict(i=row['index'],masks=predictions,side=h,data=sums))
    assert len(result)==88 and not guard
    atomic_json(OUT/'before_GT.json',dict(plan=file_sha(plan),answers=file_sha(p),rows=result,
                                         wall=p.stat().st_mtime-a.stat().st_mtime,GT_open_attempts=0))
    print('sealed 88 regional readouts and two matched-count controls',flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    plan=PARENT/'plan.json'
    p=OUT/'before_GT.json'
    a=read(p)
    assert a['plan']==file_sha(plan) and a['answers']==file_sha(OUT/'acquisition.json') and not a['GT_open_attempts']
    stats=defaultdict(Counter)
    cost=defaultdict(Counter)
    detail=[]
    diagnostic=defaultdict(Counter)
    cache={}
    for row,z in zip(read(plan)['rows'],a['rows'],strict=True):
        assert row['index']==z['i']
        d,v,t=row['direction'],row['video'],row['target']
        if (t,v) not in cache:
            md=subset_metadata(t,v)
            cache[t,v]=({e['expression_id']:i for i,e in enumerate(md['episodes'])},truth(md,t,v))
        q,gt=cache[t,v]
        y=gt[q[row['query']],row['rows']]
        n=int(y.sum())
        local=Counter()
        for arm,indices in z['masks'].items():
            k=len(indices)
            hits=int(y[indices].sum())
            f1=2*hits/(n+k) if n+k else 1.
            stats[d,arm].update(lists=1,truth=n,pred=k,hit=hits,f1=f1,mae=abs(n-k),false_nonempty=int(n==0 and k>0),
                                present=int(n>0),present_f1=f1 if n else 0.)
            local[arm]=f1
        h=z['side']
        region_truth=[sum(bool(x) for x,vv in zip(y,h,strict=True) if vv==k) for k in range(2)]
        forecast=z['data']['answers']['REGIONS']['value']
        k=z['data']['k']
        ideal=allocation(region_truth,h,k)
        ideal_f1=2*int(y[ideal].sum())/(n+k) if n+k else 1.
        diag=diagnostic[d]
        diag.update(lists=1, oracle_fixed_f1=ideal_f1, real_fixed_f1=local['REGION_FIXED'], count_f1=local['COUNT'],
                    count_missed_present=int(n>0 and k==0), count_in_empty=int(n==0 and k>0))
        if forecast is not None:
            diag.update(format_valid=1, exact_regions=int(forecast==region_truth),
                        abs_region_error=sum(abs(u-v) for u,v in zip(forecast,region_truth,strict=True)))
        detail.append(dict(direction=d,video=v,i=z['i'],truth=region_truth,predicted=forecast,metrics=local))
        for arm,r in z['data']['answers'].items():
            assert r['frame']==row['frame'] and r['weight']==EXPECTED_WEIGHT_SHA
            value=cost[d,arm]
            value.update(valid=int(r['value'] is not None),calls=1,visual=r['visual_tokens'],in_lang=r['input_language_tokens'],
                         out=r['output_tokens'],seconds=r['seconds'],overflow=z['data']['overflow'] if arm=='REGIONS' else 0)
            value['peak']=max(value['peak'],r['allocated_peak_bytes']/2**30)
    result=[]
    ds=defaultdict(dict)
    for (d,m),x in sorted(stats.items()):
        ds[d][m]=x['f1']/x['lists']
        result.append([d,m,x['lists'],x['hit'],x['truth'],x['pred'],ds[d][m],
                       x['present_f1']/max(1,x['present']),x['mae']/x['lists'],x['false_nonempty']])
    delta={d:[r['REGION_FIXED']-r['COUNT'],r['REGION_FIXED']-r['SWAPPED_FIXED'],r['REGION_JOINT']-r['COUNT']]
           for d,r in ds.items()}
    macro=[mean(row[i] for row in delta.values()) for i in range(3)]
    yes=sum(c['valid'] for (d,m),c in cost.items() if m=='REGIONS')/88
    sums={m:sum(c['seconds'] for (d,k),c in cost.items() if k==m) for m in PAID}
    ratio=sums['REGIONS']/sums['COUNT']
    passed=macro[0]>=.03 and macro[1]>=.02 and macro[2]>=0 and yes>=.95 and ratio<=2 and all(min(delta[d][:2])>0 for d in ('C2','C5'))
    cols=['方向','臂','列表','命中','可匹配真行','预测行','F1','有目标F1','人数MAE','空列表误报']
    spend=['有效格式','调用','视觉 token','输入语言 token','输出 token','模型秒','峰值GiB','候选溢出数']
    costs=[[d,m,*[v[k] for k in ('valid','calls','visual','in_lang','out','seconds','peak','overflow')]] for (d,m),v in sorted(cost.items())]
    attr=[[d,x['format_valid'],x['exact_regions'],x['abs_region_error']/max(1,x['format_valid']),
           x['count_missed_present'],x['count_in_empty'],
           (x['oracle_fixed_f1']-x['count_f1'])/x['lists'],
           (x['real_fixed_f1']-x['count_f1'])/x['lists']] for d,x in sorted(diagnostic.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(columns=cols,rows=result,delta=delta,macro_delta=macro,parse_rate=yes,passed=passed,
                        attribution=attr,
                        seconds_ratio=ratio,costs=costs,detail=detail,GT_open_attempts=0,seal=file_sha(p),wall=a['wall']))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 冻结教师的短区域人数读出',
        f'全部 88 个开发列表。固定人数时空间读出比全局计数高 {macro[0]:+.4f} F1，较左右调换 {macro[1]:+.4f}。'
        f'单问区域人数和全局计数相差 {macro[2]:+.4f}。独立晋升门槛{"通过" if passed else "未通过"}。',
        table(cols,result),
        table(['方向','同人数−全局','同人数−交换','单问−全局'],[[d,*r] for d,r in sorted(delta.items())]),
        '同人数两臂共用两个真实答复。A/B 调换在 CPU 完成。只有 REGION_JOINT 是一次区域调用的独立输出。'
        '两个实际模型臂逐像素相同。PRIOR_UNMARKED 为上一轮未加线单计数。',
        '## 区域测量误差和理想区域人数的归因',
        '在独立评估进程中用真实区域匹配人数替代测量值，总人数仍是模型预测，目标缺失时不会新增输出。'
        '此离线 ORACLE 只用于诊断，不计入晋升判定。',
        table(['方向','有效输出','双区人数均对','两区绝对误差和均值','有目标却数成零','无目标却给正数',
               '理想区域人数对全局 F1 差','实际区域人数对全局 F1 差'],attr),
        table(['方向','臂',*spend],costs),
        f'区域格式有效率 {yes:.2%}，区域/整图单问模型秒比 {ratio:.2f}，GPU 计划到封存历时 {a["wall"]:.2f} 秒。'
        '输入只含当前帧，生成 GT 打开为 0。全是 DEV 候选列表，未估计官评 HOTA 或端到端追踪成本。',
        '[登记](face_regional_counts_protocol_20261202.md) · [机器表](face_regional_counts_20261202.json)',
    ])+'\n')
    print(macro,delta,yes,ratio,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','launch','worker','evaluate'))
    stage=p.parse_args().phase
    physical_worker() if stage=='worker' else globals()[stage]()
