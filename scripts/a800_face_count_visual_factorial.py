"""Isolate a candidate-independent visual counting scaffold from prompt wording."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
import json
import os
import re
import subprocess
import sys

import numpy as np
from PIL import Image

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
from scripts.a800_face_earlier_witness import ROOT, admit, configure_worker, family
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import COUNT_PROMPT, OUT as INITIAL, decode, digest, parse
from scripts.a800_face_novel_live import OUT as PRIOR
from scripts.a800_face_regional_counts import visual_pair
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata

NAME='face_count_visual_factorial_20261202'
OUT=PRIOR.parent/NAME
ARMS=('PLAIN_SHORT','MARKED_SHORT','PLAIN_EXPLICIT','MARKED_EXPLICIT')
EXPLICIT=(' Count each object only once in the entire first image, even when it crosses a region '
          'boundary. Do not count objects from the second image.')
EFFECTS=('MARK','WORDING','INTERACTION','MARKED_SHORT','PLAIN_EXPLICIT','MARKED_EXPLICIT')


def units_key(a):
    return a['target'],a['video'],a['frame'],a['query']


def stable_sample(rows,limit):
    return sorted(rows,key=lambda a:digest('0/'+str((a['direction'],*units_key(a)))))[:limit]


def contrasts(f):
    a,b,c,d=(f[m] for m in ARMS)
    return [(b+d-a-c)*.5,(c+d-a-b)*.5,d-c-b+a,b-a,c-a,d-a]


def contract():
    a=dict(zip(ARMS,(.25,.375,.5,.625),strict=True))
    assert contrasts(a)==[.125,.25,0.,.125,.25,.375]
    assert contrasts(dict(zip(ARMS,(1.,1.,1.,0.),strict=True)))[2]==-1.
    assert COUNT_PROMPT.format(query='"object"') in COUNT_PROMPT.format(query='"object"')+EXPLICIT
    assert parse('2','COUNT_DUAL',3)==2
    print('verified factorial contrasts, unchanged count parser and fixed prompt composition',flush=True)


def plan():
    guard=generation_guard()
    old=INITIAL/'plan.json'
    old_receipt=read(INITIAL/'before_GT.json')
    assert old_receipt['plan']==file_sha(old) and not old_receipt['GT_open_attempts']
    used={units_key(x) for x in read(old)['rows']}
    prior=PRIOR/'before_GT.json'
    full=read(prior)
    assert full['episodes']==3506 and not full['gt'] and len(full['units'])==148
    cases={(x['pair'],x['evaluated_video']):x for x in cohort('full')}
    collection=defaultdict(list)
    for name,h in sorted(full['units'].items()):
        source=Path(name)/'sealed.json'
        assert file_sha(source)==h
        unit=read(source)
        assert not unit['GT_open_attempts']
        if not unit['changes']:
            continue
        d,v=source.parts[-3:-1]
        m,t=PAIRS[d]
        data=metadata(t)
        bank=data['videos'][v]
        frames=defaultdict(list)
        for j,(f,_) in enumerate(bank['observations']):
            frames[f].append(j)
        sections={q['expression_id']:q['start'] for q in data['episodes'] if q['video_id']==v}
        scores=margin_bank(t,m)
        qfile=Path(cases[d,v]['temporal_queries'])
        assert file_sha(qfile)==cases[d,v]['temporal_queries_sha256']
        texts={a['query_id']:a['query_text'] for a in read(qfile)['queries']}
        phase={}
        for r in sorted(unit['changes']['TARGETED_LOCAL']['actions'],key=lambda x:x['slot']):
            f,q,track=(r['frame'],r['query'],r['track'])
            cols=np.asarray(frames[f],dtype=int)
            key=(t,v,f,q)
            if key in used or key in phase or len(cols)<2:
                continue
            matches=[bank['observations'][j][1] for j in cols]
            idx=cols[np.lexsort((matches,-scores[sections[q]+cols]))]
            ids=[bank['observations'][i][1] for i in idx]
            assert track in ids
            file=Path(bank['image_root'])/(f'{f:06}'+('.jpg' if t=='SportsMOT' else '.png'))
            phase[key]=dict(direction=d,video=v,target=t,frame=f,query=q,text=texts[q],slot=r['slot'],
                            track=track,tracks=ids,rows=idx.tolist(),image=str(file),
                            source_count=int((scores[sections[q]+idx]>0).sum()),
                            boxes=[list(map(float,bank['lines'][i].split(',')[2:6])) for i in idx])
        collection[d].extend(stable_sample(phase.values(),12) if t=='KITTI-V2' else phase.values())
    rows=[]
    for d,value in sorted(collection.items()):
        rows.extend(stable_sample(value,16) if PAIRS[d][1]!='KITTI-V2' else value)
    rows.sort(key=lambda a:(a['direction'],a['video'],a['frame'],a['query']))
    for i,r in enumerate(rows):
        assert units_key(r) not in used
        r.update(index=i,image_sha=file_sha(Path(r['image'])))
    assert set(collection)==set(PAIRS) and not guard
    atomic_json(OUT/'plan.json',dict(prior=file_sha(prior),excluded=file_sha(old),rows=rows,GT_open_attempts=0))
    print('fresh plans',dict(Counter(x['direction'] for x in rows)),flush=True)


def worker(index):
    configure_worker()
    guard=generation_guard()
    path=OUT/'plan.json'
    gpu=OUT/'gpu.json'
    layout=read(gpu)
    assert layout['plan']==file_sha(path)
    inventory=read(path)
    assert not inventory['GT_open_attempts']
    teacher=PeripheralFovealTeacher(ROOT,[],OUT/f'worker{index}.sqlite',pf_mode='FACE_V6')
    backend=teacher.backend
    backend.pre_hook.remove()
    backend.post_hook.remove()
    sequestered={}
    for i in layout['assign'][index]:
        row=inventory['rows'][i]
        assert row['index']==i
        f=Path(row['image'])
        assert file_sha(f)==row['image_sha']
        with Image.open(f) as image:
            original=image.convert('RGB')
        marked,*_=visual_pair(original,row,backend)
        plain=original.copy()
        plain.thumbnail((672,672),Image.Resampling.BICUBIC)
        plain=[plain,marked[1]]
        views=(plain,marked)
        prompts=(COUNT_PROMPT.format(query=json.dumps(row['text'])),COUNT_PROMPT.format(query=json.dumps(row['text']))+EXPLICIT)
        keys=[images_sha(x) for x in views]
        assert keys[0]!=keys[1] and views[0][0].size==views[1][0].size
        dest=OUT/'outputs'/f'{i:03}.json'
        saved=read(dest)['responses'] if dest.exists() else {}
        rotation=(i+index)%len(ARMS)
        for arm in ARMS[rotation:]+ARMS[:rotation]:
            picture=int(arm.startswith('MARKED'))
            word=int(arm.endswith('EXPLICIT'))
            if arm in saved:
                assert saved[arm]['images']==keys[picture] and saved[arm]['prompt']==digest(prompts[word])
                continue
            R=decode(backend,views[picture],prompts[word],12)
            try:
                n=parse(R['raw'],'COUNT_DUAL',len(row['tracks']))
                valid=True
            except ValueError:
                n=row['source_count']
                valid=False
            R.update(count=n,valid=valid,images=keys[picture],prompt=digest(prompts[word]),
                     only_frame=row['frame'],weight=backend.weight_sha)
            saved[arm]=R
            atomic_json(dest,dict(i=i,responses=saved,GT_open_attempts=len(guard)))
        assert len({x['visual_tokens'] for x in saved.values()})==1 and not guard
        sequestered[str(dest)]=file_sha(dest)
        print(i,[saved[m]['count'] for m in ARMS],flush=True)
    proof=backend.seal_frozen()
    teacher.close()
    assert not guard
    atomic_json(OUT/f'worker_{index}.json',dict(files=sequestered,proof=proof,gpu=file_sha(gpu),GT_open_attempts=0))


def launch():
    guard=generation_guard()
    source=OUT/'plan.json'
    plan=read(source)
    g=OUT/'gpu.json'
    assert not plan['GT_open_attempts']
    n=len(plan['rows'])
    if not g.exists():
        cards,audit=admit()
        if not cards:
            raise RuntimeError('A800 admission requires 25 GB free')
        cards=cards[:3]
        assign=[list(range(i,n,len(cards))) for i in range(len(cards))]
        atomic_json(g,dict(cards=cards,assign=assign,plan=file_sha(source),audit=audit,limit=.16))
    spec=read(g)
    assert spec['plan']==file_sha(source)
    pending=[(i,x) for i,x in enumerate(spec['cards']) if not (OUT/f'worker_{i}.json').exists()]
    if pending:
        ready,_=admit()
        assert all(card in ready for _,card in pending)

        def run(task):
            i,card=task
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_count_visual_factorial','worker',str(i)],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=card), check=True,stdout=f,stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(run,pending))
    files={}
    receipts=[OUT/f'worker_{i}.json' for i in range(len(spec['cards']))]
    for p in receipts:
        x=read(p)
        assert x['proof']['frozen_parameters_unchanged'] and x['gpu']==file_sha(g) and not x['GT_open_attempts']
        files.update(x['files'])
    assert len(files)==n and not guard
    atomic_json(OUT/'before_GT.json',dict(files=files,plan=file_sha(source),gpu=file_sha(g),
                GT_open_attempts=0,wall=max(x.stat().st_mtime for x in receipts)-g.stat().st_mtime))
    print('sealed all',n,'independent lists and',n*4,'real requests',flush=True)


def cluster_interval(rows):
    per_recording=defaultdict(list)
    for v,scores in rows:
        root=re.sub(r'_c\d+$','',v)
        per_recording[root].append(scores)
    chunks=list(per_recording.values())
    if len(chunks)<2:
        return [None]*len(EFFECTS)
    lattice=np.array([np.sum(x,axis=0) for x in chunks])
    count=np.array([len(x) for x in chunks])
    sampled=np.random.RandomState(0).randint(0,len(chunks),(2000,len(chunks)))
    slopes=lattice[sampled].sum(1)/count[sampled].sum(1)[:,None]
    return np.quantile(slopes,[.025,.975],axis=0).T.tolist()


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    f=OUT/'before_GT.json'
    src=OUT/'plan.json'
    receipt=read(f)
    assert receipt['plan']==file_sha(src) and not receipt['GT_open_attempts']
    table_stats=defaultdict(Counter)
    costs=defaultdict(Counter)
    slices=defaultdict(Counter)
    caches={}
    samples=defaultdict(list)
    rows=[]
    for row in read(src)['rows']:
        i,d,v,t=(row[x] for x in ('index','direction','video','target'))
        out=OUT/'outputs'/f'{i:03}.json'
        assert receipt['files'][str(out)]==file_sha(out)
        local=read(out)
        assert local['i']==i and not local['GT_open_attempts']
        if (t,v) not in caches:
            meta=subset_metadata(t,v)
            caches[t,v]=({z['expression_id']:j for j,z in enumerate(meta['episodes'])},truth(meta,t,v))
        q,labels=caches[t,v]
        y=labels[q[row['query']],row['rows']]
        n=int(y.sum())
        y_f1={}
        qs=family(t,row['text']) or 'other'
        for arm,k in local['responses'].items():
            assert k['weight']==EXPECTED_WEIGHT_SHA and k['only_frame']==row['frame']
            pred=int(k['count'])
            hit=int(y[:pred].sum())
            f1=2*hit/(pred+n) if pred+n else 1.
            y_f1[arm]=f1
            missed=int(n>0 and pred==0)
            false=int(n==0 and pred>0)
            stats=dict(lists=1,tp=hit,gt=n,k=pred,f1=f1,present=int(n>0),present_f1=f1 if n else 0.,
                       mae=abs(pred-n),capacity=min(pred,n),empty_fp=false,empty_fn=missed)
            table_stats[d,arm].update(stats)
            slices[d,qs,arm].update(stats)
            cost=costs[d,arm]
            cost.update(valid=int(k['valid']),calls=1,tokens=k['visual_tokens'],in_lang=k['input_language_tokens'],
                        out=k['output_tokens'],seconds=k['seconds'])
            cost['peak']=max(cost['peak'],k['allocated_peak_bytes']/2**30)
        samples[d].append((v,contrasts(y_f1)))
        rows.append(dict(i=i,direction=d,video=v,frame=row['frame'],query=row['query'],gs=n,f1=y_f1))
    cats=['列表','真匹配','可匹配真行','输出数','F1','有目标F1','人数MAE','数量能容纳真行','空列表误选','有目标却给零']
    fields=['lists','tp','gt','k','f1','present_f1','mae','capacity','empty_fp','empty_fn']
    def measures(c):
        m=dict(c)
        m['f1']/=m['lists']; m['present_f1']/=max(1,m['present']); m['mae']/=m['lists']
        return [m[k] for k in fields]
    arm_table=[[d,m,*measures(c)] for (d,m),c in sorted(table_stats.items())]
    st=[[d,typ,m,*measures(c)] for (d,typ,m),c in sorted(slices.items())]
    effect={d:np.mean([x for _,x in r],axis=0).tolist() for d,r in sorted(samples.items())}
    ci={d:cluster_interval(r) if PAIRS[d][1]!='KITTI-V2' else [None]*len(EFFECTS) for d,r in samples.items()}
    total={m:sum(x['seconds'] for (d,a),x in costs.items() if a==m) for m in ARMS}
    macro=np.mean(list(effect.values()),axis=0).tolist()
    eligibility={}
    winners=[]
    for variant in ('MARKED_SHORT','PLAIN_EXPLICIT'):
        v=EFFECTS.index(variant)
        wins=[d for d,line in effect.items() if line[v]>0]
        fp=sum(table_stats[d,variant]['empty_fp']-table_stats[d,'PLAIN_SHORT']['empty_fp'] for d in samples)
        mae=mean((table_stats[d,variant]['mae']-table_stats[d,'PLAIN_SHORT']['mae'])/len(samples[d]) for d in samples)
        ratio=total[variant]/total['PLAIN_SHORT']
        passed=macro[v]>=.04 and len(wins)>=4 and {'C2','C5'}.issubset(wins) and fp<=0 and mae<=0 and ratio<=1.20
        eligibility[variant]=dict(passed=passed,fp_delta=fp,mae_delta=mae,ratio=ratio,strict_wins=wins,delta=macro[v])
        if passed:
            winners.append(variant)
    chosen=min(winners,key=lambda m:(total[m],m!='MARKED_SHORT')) if winners else None
    ledger=[[d,m,*[x[j] for j in ('valid','calls','tokens','in_lang','out','seconds','peak')]] for (d,m),x in sorted(costs.items())]
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=arm_table,slices=st,effect=effect,ci=ci,macro=macro,names=EFFECTS,
        guard=eligibility,chosen=chosen,cost=ledger,details=rows,GT_open_attempts=0,wall=receipt['wall'],seal=file_sha(f)))
    good='；'.join(f'{m} F1 {q["delta"]:+.4f}，严格为正 {len(q["strict_wins"])}/6，空表误选变化 {q["fp_delta"]:+d}，模型秒 {q["ratio"]:.2f} 倍' for m,q in eligibility.items())
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 全景标记和计数提示的独立配对确认',
        f'排除旧先导地址，新增 {len(rows)} 个 DEV 列表和 {4*len(rows)} 次冻结教师请求。晋升臂为 {chosen or "无"}。',good,
        table(['方向','臂',*cats],arm_table),
        table(['方向',*EFFECTS],[[d,*a] for d,a in sorted(effect.items())]+[['六向等权',*macro]]),
        table(['方向','对比','原录像聚类 95% 区间'],[[d,m,f'[{q[0]:+.3f}, {q[1]:+.3f}]' if q else '点估计']
               for d,e in ci.items() for m,q in zip(EFFECTS,e,strict=True)]),
        table(['方向','臂','格式有效','调用','视觉 token','输入语言 token','新 token','模型秒','峰值 GiB'],ledger),
        f'GPU 调度到全部封存 {receipt["wall"]:.2f} 秒。每个真实地址的四臂视觉 token 相同，'
        '每臂真实名单只改变输出的人数。生成只读当前帧，目标 GT 打开为 0。'
        '持有其它臂是研究对照，部署费用按单臂计。此结果不等于正式跟踪或端到端提速。',
        '[登记](face_count_visual_factorial_protocol_20261202.md) · [机器表](face_count_visual_factorial_20261202.json)',
    ])+'\n')
    print('factorial effects',macro,eligibility,chosen,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','plan','launch','worker','evaluate'))
    p.add_argument('worker',type=int,nargs='?')
    a=p.parse_args()
    worker(a.worker) if a.phase=='worker' else globals()[a.phase]()
