"""Replay actual FACE-V6 requests with at most four causally ready questions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import cv2

from scripts import a800_face_shared_region as shared
from scripts.active_run import video_spec
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_measurement_tables import PUBLIC, table


NAME='face_causal_crossvideo_20261202'
OUT=CLOCK.parent/NAME
MODES=('SERIAL','QUEUE')
FIELDS=('target','video_id','frame_id','track_id','query_text','query_id','view')


def linear(episodes):
    for episode in episodes:
        for j,group in enumerate(episode['frames']):
            yield [(episode['i'],j,group)]


def interleaved(episodes):
    groups={e['i']:e['frames'] for e in episodes}
    ready=deque((u,0) for u in groups)
    while ready:
        u,j=ready.popleft()
        batch=[(u,j,groups[u][j])]
        space=4-len(batch[0][2])
        if space:
            remain=deque()
            while ready:
                v,k=ready.popleft()
                items=groups[v][k]
                if len(items)<=space:
                    batch.append((v,k,items))
                    space-=len(items)
                else:
                    remain.append((v,k))
            ready=remain
        yield batch
        # The caller finishes the forward before advancing this iterator.
        for v,k,_ in batch:
            if k+1<len(groups[v]):
                ready.append((v,k+1))


def check_order(episodes,batches):
    cursors=defaultdict(int)
    expected={x['i']:len(x['frames']) for x in episodes}
    for batch in batches:
        assert 0<sum(len(q) for _,_,q in batch)<=4
        assert len({u for u,_,_ in batch})==len(batch)
        for u,g,_ in batch:
            assert cursors[u]==g
            cursors[u]+=1
    assert dict(cursors)==expected


def contract():
    episodes=[dict(i=0,frames=[[0,1,2],[3,4],[5]]),dict(i=1,frames=[[6],[7,8,9,10]]),
              dict(i=2,frames=[[11,12],[13]])]
    seq=list(interleaved(episodes))
    check_order(episodes,seq)
    check_order(episodes,list(linear(episodes)))
    assert [(e,f) for e,f,_ in seq[0]]==[(0,0),(1,0)]
    assert [(e,f) for e,f,_ in seq[1]]==[(2,0),(0,1)]
    assert sum(len(q) for b in seq for _,_,q in b)==14
    print('verified release barrier, frame atomicity and at most four real requests',flush=True)


def plan():
    guard=shared.generation_guard()
    src=CLOCK/'before_GT.json'
    z=shared.read(src)
    assert not z['GT_open_attempts'] and z['calls']==14038 and len(z['units'])==148
    out=[]
    for path,h in sorted(z['units'].items()):
        f=Path(path)
        assert shared.file_sha(f)==h
        e=shared.read(f)
        j=Path(e['journal'])
        assert not e['GT_open_attempts'] and shared.file_sha(j)==e['journal_sha']
        buckets=defaultdict(list)
        rows=shared.read(j)
        for row in rows:
            assert max(row['causal_frames'])<=row['frame_id']
            buckets[row['frame_id']].append({k:row[k] for k in FIELDS})
        selected=sorted(buckets.items())[:4]
        assert selected and all(0<len(batch)<=4 for _,batch in selected)
        direction=e['direction']
        out.append(dict(i=len(out),direction=direction,target=shared.PAIRS[direction][1],video=e['video'],
                        frames=[b for _,b in selected],journal_sha=e['journal_sha']))
    assert not guard and len(out)==148
    total=sum(len(group) for e in out for group in e['frames'])
    assert total==1488
    shared.atomic_json(OUT/'plan.json',dict(source=shared.file_sha(src),episodes=out,logical_requests=total,GT_open_attempts=0))
    print('sealed',len(out),'independent episodes and',total,'original requests',flush=True)


def specs(episodes):
    covers=defaultdict(int)
    for e in episodes:
        key=(e['target'],e['video'])
        covers[key]=max(covers[key],max(g[0]['frame_id'] for g in e['frames']))
    answer=[]
    for (t,v),last in sorted(covers.items()):
        md=shared.subset_metadata(t,v)
        data=video_spec(t,v,md['videos'][v])
        data['observations']=[r for r in data['observations'] if r['frame_id']<=last]
        answer.append(data)
    return answer


def measure(client,episodes,mode,media):
    client.set_videos(media)
    totals=defaultdict(Counter)
    answers={}
    by_id={e['i']:e for e in episodes}
    for target in sorted({x['target'] for x in episodes}):
        source=[e for e in episodes if e['target']==target]
        batching=linear(source) if mode=='SERIAL' else interleaved(source)
        # A copy of the prescribed schedule checks the intended dependency topology, not inference outputs.
        check_order(source,linear(source) if mode=='SERIAL' else interleaved(source))
        for batch in batching:
            start=perf_counter()
            pictures,prompts,ids=[],[],[]
            for e,j,g in batch:
                assert by_id[e]['target']==target
                for k,q in enumerate(g):
                    name=f'{e}/{j}/{k}'
                    assert name not in answers and q['target']==target
                    cv2.setRNGSeed((e*65537+j*257+k)&0x7fffffff)
                    digest,images,prompt,desc=client.prepare(q)
                    causal=desc['clip']['causal_frames']
                    assert all(t<=q['frame_id'] for t in causal)
                    answers[name]=dict(input=digest,frames=causal,target=target)
                    ids.append(name)
                    pictures.append(images)
                    prompts.append(prompt)
            prepared=perf_counter()
            results=client.backend.forward(pictures,prompts)
            end=perf_counter()
            assert len(ids)==len(results) and len(ids)<=4
            batch_cost=totals[target]
            batch_cost.update(batches=1,requests=len(ids),render=prepared-start,model=end-prepared,total=end-start,
                              distinct_episodes=len(batch),multi_episode=int(len(batch)>1),
                              visual_tokens=sum(a['visual_tokens'] for a in results),
                              language_tokens=sum(a['language_tokens'] for a in results))
            for k,r in zip(ids,results,strict=True):
                answers[k].update(p=r['yes_probability'],margin=r['yes_logit']-r['no_logit'])
    assert len(answers)==sum(len(group) for e in episodes for group in e['frames'])
    assert client.stats['logical_calls']==0 and client.stats['cache_hits']==0
    return dict(data=answers,cost=totals,cache_hits=0)


def worker(index):
    shared.configure_worker()
    guard=shared.generation_guard()
    cv2.setNumThreads(1)
    p=OUT/'plan.json'
    ad=OUT/'admission.json'
    selected,job=shared.read(p),shared.read(ad)
    assert not selected['GT_open_attempts'] and job['plan']==shared.file_sha(p)
    episodes=[selected['episodes'][i] for i in job['shards'][index]]
    media=specs(episodes)
    npvs=len({(x['target'],x['video']) for x in episodes})
    assert len(media)==npvs
    q=shared.PeripheralFovealTeacher(shared.ROOT,[],OUT/f'empty_{index}.sqlite',pf_mode='FACE_V6')
    order=MODES if index%2==0 else MODES[::-1]
    arms={}
    for mode in order:
        arms[mode]=measure(q,episodes,mode,media)
        print(index,mode,sum(len(e['frames']) for e in episodes),flush=True)
    expected=arms['SERIAL']['data']
    after=arms['QUEUE']['data']
    assert set(expected)==set(after)
    assert all((e['input'],e['frames'])==(after[k]['input'],after[k]['frames']) for k,e in expected.items())
    proof=q.backend.seal_frozen()
    q.close()
    assert not guard
    shared.atomic_json(OUT/f'worker_{index}.json',dict(arms=arms,plan=job['plan'],admission=shared.file_sha(ad),
        es=[e['i'] for e in episodes],load=q.backend.load_seconds,proof=proof,GT_open_attempts=0))


def launch():
    guard=shared.generation_guard()
    p=OUT/'plan.json'
    v=shared.read(p)
    assert not v['GT_open_attempts']
    a=OUT/'admission.json'
    if not a.exists():
        gpu,audit=shared.admit()
        assert gpu
        shards=[[] for _ in gpu]
        loads=[0]*len(gpu)
        ids=sorted(v['episodes'],key=lambda z:(z['target'],z['direction'],z['video']))
        for e in ids:
            index=min(range(len(shards)),key=lambda j:(loads[j],j))
            shards[index].append(e['i'])
            loads[index]+=sum(map(len,e['frames']))
        shared.atomic_json(a,dict(cards=gpu,audit=audit,shards=shards,plan=shared.file_sha(p)))
    s=shared.read(a)
    assert s['plan']==shared.file_sha(p)
    needed=[(j,g) for j,g in enumerate(s['cards']) if not (OUT/f'worker_{j}.json').exists()]
    if needed:
        current,_=shared.admit()
        assert all(g in current for _,g in needed)
        def dispatch(item):
            i,g=item
            with (OUT/f'worker_{i}.log').open('a') as f:
                subprocess.run([sys.executable,'-m','scripts.a800_face_causal_crossvideo','worker',str(i)],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),stdout=f,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(needed)) as ex:
            list(ex.map(dispatch,needed))
    receipts=[OUT/f'worker_{i}.json' for i in range(len(s['cards']))]
    evidence={}
    ids=[]
    for f in receipts:
        z=shared.read(f)
        assert not z['GT_open_attempts'] and z['admission']==shared.file_sha(a) and z['plan']==shared.file_sha(p)
        assert z['proof']['frozen_parameters_unchanged']
        ids.extend(z['es'])
        evidence[str(f)]=shared.file_sha(f)
    assert not guard and sorted(ids)==list(range(148))
    shared.atomic_json(OUT/'seal.json',dict(plan=shared.file_sha(p),admission=shared.file_sha(a),files=evidence,
        GT_open_attempts=0,wall=max(r.stat().st_mtime for r in receipts)-a.stat().st_mtime))
    print('all 148 true-address replay units sealed',flush=True)


def full_clock_count(episodes,shards):
    """Apply the same release discipline to every original frame count, without running the model."""
    p=CLOCK/'before_GT.json'
    clock=shared.read(p)
    assert not clock['GT_open_attempts']
    full={}
    for name,h in clock['units'].items():
        q=Path(name)
        assert shared.file_sha(q)==h
        trace=shared.read(q)
        f=Path(trace['journal'])
        assert shared.file_sha(f)==trace['journal_sha'] and not trace['GT_open_attempts']
        counts=Counter(row['frame_id'] for row in shared.read(f))
        full[trace['direction'],trace['video']]=[[None]*n for frame,n in sorted(counts.items())]
    totals=defaultdict(Counter)
    for shard in shards:
        targets=defaultdict(list)
        for i in shard:
            e=episodes[i]
            targets[e['target']].append(dict(i=i,frames=full[e['direction'],e['video']]))
        for t,streams in targets.items():
            merged=list(interleaved(streams))
            check_order(streams,merged)
            totals[t].update(requests=sum(len(g) for b in merged for _,_,g in b),
                             serial=sum(len(e['frames']) for e in streams),queue=len(merged))
    count=[[t,x['requests'],x['serial'],x['queue'],x['serial']/x['queue']]
           for t,x in sorted(totals.items())]
    a,b,c=[sum(row[i] for row in count) for i in (1,2,3)]
    assert a==clock['calls']==14038
    return dict(source=shared.file_sha(p),rows=count+[['总计',a,b,c,b/c]])


def report():
    guard=shared.generation_guard()
    p=OUT/'plan.json'
    f=OUT/'seal.json'
    pins=shared.read(f)
    assert not pins['GT_open_attempts'] and pins['plan']==shared.file_sha(p)
    schedule=OUT/'admission.json'
    assert pins['admission']==shared.file_sha(schedule)
    capacity=full_clock_count(shared.read(p)['episodes'],shared.read(schedule)['shards'])
    costs=defaultdict(Counter)
    errors=defaultdict(Counter)
    units=[]
    for name,h in pins['files'].items():
        g=Path(name)
        assert shared.file_sha(g)==h
        z=shared.read(g)
        assert not z['GT_open_attempts']
        units.append(dict(worker=g.name,episodes=len(z['es']),teacher_load=z['load']))
        for mode,a in z['arms'].items():
            assert not a['cache_hits']
            for t,res in a['cost'].items():
                costs[t,mode].update(res)
        a,b=(z['arms'][m]['data'] for m in MODES)
        for key,x in a.items():
            y=b[key]
            assert (x['input'],x['frames'])==(y['input'],y['frames'])
            errors[x['target']].update(n=1,p_abs=abs(x['p']-y['p']),
                                      flip=int((x['margin']>0)!=(y['margin']>0)))
    fields=('requests','batches','multi_episode','distinct_episodes','visual_tokens','language_tokens','render','model','total')
    rows=[]
    total=defaultdict(Counter)
    for (target,mode),c in sorted(costs.items()):
        rows.append([target,mode,*[c[k] for k in fields],c['requests']/(4*c['batches'])])
        total[mode].update(c)
    rows.extend(['总计',m,*[c[k] for k in fields],c['requests']/(4*c['batches'])] for m,c in total.items())
    error=Counter()
    quality=[]
    for target,z in sorted(errors.items()):
        error.update(z)
        quality.append([target,z['n'],z['p_abs']/z['n'],z['flip'],z['flip']/z['n']])
    quality.append(['总计',error['n'],error['p_abs']/error['n'],error['flip'],error['flip']/error['n']])
    speed=total['SERIAL']['total']/total['QUEUE']['total']
    tgt=[[t,costs[t,'SERIAL']['total']/costs[t,'QUEUE']['total']] for t in sorted(errors)]
    passed=speed>=1.5 and quality[-1][2]<=.005 and quality[-1][-1]<=.01
    assert error['n']==shared.read(p)['logical_requests']==1488 and not guard
    shared.atomic_json(PUBLIC/(NAME+'.json'),dict(cost=rows,quality=quality,speed=speed,target_speed=tgt,pass_gate=passed,
        seal=shared.file_sha(f),GT_open_attempts=0,answer_cache_hits=0,wall=pins['wall'],workers=units,
        full_address_capacity=capacity))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 原 FACE-V6 请求的因果跨视频合批',
        f'全部 148 单元的 1,488 条原请求重新计算。每条的输入摘要和因果帧逐项一致。'
        f'渲染加前向累计倍率 {speed:.5f}，工程门槛{"通过" if passed else "未通过"}。'
        f'两臂顺序反平衡，模型加载另计，答案缓存命中为 0。调度至两臂完整封存 {pins["wall"]:.2f} 秒。',
        table(['目标','办法','请求','实际批','跨视频批','批内帧组累计','视觉token','语言token',
               '渲染秒','模型秒','完整教师秒','四问填充率'],rows),
        table(['目标','倍速'],tgt),
        table(['目标','问题','概率 MAE','符号翻转','翻转率'],quality),
        table(['工作器','视频单元','加载秒'],[[u['worker'],u['episodes'],u['teacher_load']] for u in units]),
        '用同一分片和已就绪规则，把检查扩展至全 14,038 条固定地址。此表只计批数，不代表墙钟。',
        table(['目标','固定地址','SERIAL 批','QUEUE 批','批数比'],capacity['rows']),
        '保持最大物理 batch_size=4。每个视频的下个帧只在当前答复返回后才放行。'
        '原地址回放不重新进行主动选题，前四个付费帧也不代替整视频。零目标 GT、零 HOTA 评估。',
        '[登记](face_causal_crossvideo_protocol_20261202.md) · [机器全表](face_causal_crossvideo_20261202.json)',
    ])+'\n')
    print('cross-video speed',speed,'quality',quality[-1],'pass',passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','plan','launch','worker','report'))
    p.add_argument('index',type=int,nargs='?')
    a=p.parse_args()
    worker(a.index) if a.phase=='worker' else globals()[a.phase]()
