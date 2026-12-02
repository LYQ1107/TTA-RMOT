"""Use verified wardrobe probabilities as causal side evidence while preserving paid supervision."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import string
import subprocess
import sys

import numpy as np
from PIL import Image

from scripts import a800_face_dance_garment_live as live
from scripts import a800_face_dance_state_observation as sensor
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_state_live_20261203'
OUT = live.OUT.with_name(NAME)
gaze, read, sha, write = live.gaze, live.read, live.sha, live.write
parts, parent, primary = live.parts, live.parent, live.primary
ARMS = ('TEXT','STATE_LOCAL','STATE_SHARED')


class Teacher(live.LiveTeacher):
    def __init__(self,path):
        super().__init__(path)
        vocab = self.client.backend.processor.tokenizer
        tokens = [vocab.encode(x,add_special_tokens=False) for x in string.ascii_uppercase[:18]]
        assert all(len(a)==1 for a in tokens)
        self.ids_state = [a[0] for a in tokens]

    def begin(self,arm,episodes):
        super().begin(arm,episodes)
        if arm=='STATE_LOCAL':
            self.matrix,self.menu = sensor.descriptions([r['query_text'] for r in episodes])
            assert len(self.menu)==len(self.ids_state)

    def capture(self,module,args,kwargs,output):
        if self.arm=='STATE_LOCAL':
            current = output.logits[:,-1,self.ids_state].detach().float().cpu().tolist()
            self.captured.extend(current)
        else:
            super().capture(module,args,kwargs,output)

    def ask(self,spec,requests):
        if self.arm=='TEXT':
            return super().ask(spec,requests)
        began = perf_counter()
        assert self.arm=='STATE_LOCAL' and spec['target']=='Dance' and 1<=len(requests)<=4
        self.client.set_videos([spec])
        t = requests[0]['frame_id']
        prepared = []
        for r in requests:
            assert r['frame_id']==t
            key,images,text,info = self.client.prepare(r)
            assert info['clip']['route']=='FOVEAL_CLEAN' and info['clip']['causal_frames']==[t]
            order = None
            q = self.index[r['query_id']]
            if parts.description(r['query_text']) is not None:
                raw = f"{spec['video_id']}/{t}/{r['track_id']}/{q}/state"
                seed = int(sha256(raw.encode()).hexdigest()[:8],16)
                order = np.random.RandomState(seed).permutation(len(self.menu))
                choices = ' '.join(f'{letter}: {self.menu[n]}.'
                                   for letter,n in zip(string.ascii_uppercase,order))
                text = 'Look only at the central person. Which one outfit describes this person? '+choices+' Answer with one letter only.'
                key = sha256(f'{key}\n{text}'.encode()).hexdigest()
            prepared.append((key,images,text,info,q,order))
        keys,images,texts,info,query,orders = zip(*prepared,strict=True)
        self.captured.clear()
        backend = self.client.backend
        raw = backend.forward(list(images),list(texts))
        answers = []
        for answer,key,meta,i,cd,logits in zip(raw,keys,info,query,orders,self.captured,strict=True):
            assert answer['visual_tokens']==100 and answer['frozen_weight_sha256']==backend.weight_sha
            if cd is not None:
                z,p = sensor.report_probabilities(logits,cd,self.matrix)
                answer.update(yes_probability=float(p[i]),state_logits=z.tolist(),state_probability=p.tolist())
            answers.append(dict(answer,request_id=key,cache_hit=False,clip=meta['clip']))
        total = raw[0]['batch_forward_seconds']
        self.client.stats['new_calls']+=len(raw)
        self.client.stats['logical_calls']+=len(raw)
        self.client.stats['batches']+=1
        self.client.stats['forward_seconds']+=total
        self.client.stats['equivalent_forward_seconds']+=total
        self.usage.update(calls=len(raw),factored=sum(o is not None for o in orders),
                          tokens=sum(x['visual_tokens'] for x in raw),language=sum(x['language_tokens'] for x in raw),
                          forward=total,teacher_wall=perf_counter()-began,batches=1)
        self.usage['peak'] = max(self.usage['peak'],raw[0]['allocated_peak_bytes'])
        self.batches.append(dict(frame=t,keys=keys,answers=answers))
        return answers


def shared_gate(obs, held, local, evidence):
    """Use the latest state on the currently visible track as an additional gate."""
    tracks,columns = np.unique(obs[:,1],return_inverse=True)
    latest = np.zeros((len(held),len(tracks)),dtype=bool)
    last = np.full(len(tracks),-2,dtype=int)
    out = local.copy()
    for frame,ix in parent.gaze.by_frame(obs).items():
        cols = columns[ix]
        ids = obs[ix,1]
        latest[:,cols[last[cols]!=frame-1]] = False
        if frame in evidence:
            positions = {int(t):i for i,t in enumerate(ids)}
            for q,track,probs in evidence[frame]:
                k = cols[positions[track]]
                latest[:,k] = np.asarray(probs)>.5
                latest[q,k] = False
        supported = (held[:,ix]&latest[:,cols]).any(1)
        out[:,ix] |= supported[:,None] & held[:,ix]
        last[cols] = frame
    return out


def contract():
    sensor.contract()
    primary.contract()
    obs=np.array([[1,5],[1,6],[2,5],[2,6],[3,6],[4,5],[4,6]])
    held=np.array([[True]*7,[False,True,True,True,True,True,True]])
    local=np.array([[True]*7,[False]*7])
    events={1:[(0,5,[.9,.8])]}
    full=shared_gate(obs,held,local,events)
    np.testing.assert_array_equal(full[1],[False,False,True,True,False,False,False])
    prefix=shared_gate(obs[:4],held[:,:4],local[:,:4],events)
    np.testing.assert_array_equal(full[:,:4],prefix)
    # A later actual state on the same track replaces older secondary support.
    newer={1:events[1],2:[(0,5,[.9,.4])]}
    np.testing.assert_array_equal(shared_gate(obs,held,local,newer),local)
    print('PASS current held witness, prefix, replacement, and loss of visibility',flush=True)


def consume(case, root, teacher, md, *, journal=None, batches=None, cutoff=None):
    d,v = case['pair'],case['evaluated_video']
    holder = []
    def make(*args):
        ranker=primary.BudgetGaze(*args,reader=gaze.Reader(case),dest=root,tag='F25',mode='KEEP',video=v)
        holder.append(ranker)
        return ranker
    extra={}
    _,actions,stats=gaze.stream(case,teacher,root,journal=journal,cutoff=cutoff,ranker_class=make,extra_readouts=extra,
                                 external_budget=False,feature_root=gaze.INPUT/'student'/d)
    actual = actions if journal is None else journal
    calls = teacher.batches if batches is None else batches
    if cutoff is not None:
        actual = [a for a in actual if a['frame_id']<=cutoff]
        calls = [a for a in calls if a['frame']<=cutoff]
    qids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    direct = primary.events(actual,qids)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    if 'width' not in bank:
        first_image = Path(bank['image_root'])/f'{int(obs[:,0].min()):06d}.png'
        with Image.open(first_image) as image:
            bank['width'] = image.width
    scores = gaze.outputs(case,extra['LEARNED']>0,holder[0],md,limit=cutoff)['HOLD']
    if cutoff is not None:
        obs = obs[obs[:,0]<=cutoff]
    local = primary.dance_gate(scores,obs,direct)[0]['AFFIRMATIVE']
    all_answers = {x['request_id']:x for batch in calls for x in batch['answers']}
    additional = defaultdict(list)
    for row in actual:
        f = row['frame_id']
        a = all_answers[row['key']]
        assert row['probability']==a['yes_probability'] and not row['cache_hit'] and row['causal_frames']==[f]
        if 'state_probability' in a:
            q=qids[row['query_id']]
            probs=a['state_probability']
            assert a['yes_probability']==probs[q] and len(probs)==len(qids)
            additional[f].append((q,row['track_id'],probs))
    return {'STATE_LOCAL':local,'STATE_SHARED':shared_gate(obs,scores,local,additional)},actions,stats


def state_unit(u,teacher):
    guard = gaze.generation_guard()
    case = u['case']
    d,v = case['pair'],case['evaluated_video']
    root = OUT/d/v
    file = root/'state_sealed.json'
    if file.exists():
        old=read(file)
        assert not old['GT_open_attempts'] and all(sha(root/p)==h for p,h in old['files'].items())
        return str(file),sha(file)
    root.mkdir(parents=True,exist_ok=True)
    md=gaze.subset_metadata('Dance',v)
    obs=np.asarray(md['videos'][v]['observations'])
    assert sha(Path(case['temporal_queries']))==case['temporal_queries_sha256'] and len(md['episodes'])==17
    teacher.begin('STATE_LOCAL',md['episodes'])
    start=perf_counter()
    masks,actions,stats=consume(case,root,teacher,md)
    wall=perf_counter()-start
    assert len(actions)==stats['actual_calls']==teacher.usage['calls'] and teacher.usage['tokens']==100*len(actions)
    assert max(len(b['keys']) for b in teacher.batches)<=4
    cut=(int(obs[0,0])+int(obs[-1,0]))//2
    prefix,_,_=consume(case,root,None,md,journal=actions,batches=teacher.batches,cutoff=cut)
    write(root/'state_actions.json',actions)
    write(root/'state_batches.json',teacher.batches)
    files=['state_actions.json','state_batches.json']
    tasks=[]
    for method,mask in masks.items():
        np.testing.assert_array_equal(mask[:,obs[:,0]<=cut],prefix[method])
        destination=root/method/'predictions'
        gaze.seal_mask(destination,md,mask.ravel(),target='Dance',model=gaze.PAIRS[d][0],
                       method=method,GT_open_attempts=0)
        files.append(f'{method}/predictions/predictions_seal.json')
        tasks.append(dict(pair=d,video=v,method=method,folder=str(destination)))
    assert not guard
    write(file,dict(tasks=tasks,GT_open_attempts=0,calls=len(actions),cost=dict(teacher.usage),wall=wall,cutoff=cut,
                    files={p:sha(root/p) for p in files}))
    print(d,v,'STATE',len(actions),teacher.usage['factored'],round(wall,2),flush=True)
    return str(file),sha(file)


def worker(slot):
    guard=gaze.generation_guard()
    parts.configure_worker()
    cases,source=live.harness()
    plan=read(OUT/'admission.json')
    assert plan['source']==source and not plan['GT_open_attempts']
    began=perf_counter()
    teacher=Teacher(OUT/f'no_cache{slot}.sqlite')
    pins={}
    for i in plan['shards'][slot]:
        for arm in (('TEXT','STATE') if i%2==0 else ('STATE','TEXT')):
            if arm=='TEXT':
                p,h=live.unit(cases[i],teacher,'TEXT',run_root=OUT)
            else:
                p,h=state_unit(cases[i],teacher)
            pins[p]=h
    teacher.hook.remove()
    proof=teacher.client.backend.seal_frozen()
    assert proof['frozen_parameters_unchanged'] and not guard and not teacher.client.stats['cache_hits']
    write(OUT/f'worker_{slot}.json',dict(units=pins,proof=proof,GT_open_attempts=0,elapsed=perf_counter()-began))


def launch():
    contract()
    guard=gaze.generation_guard()
    cases,source=live.harness()
    devices,inventory=parts.admit()
    assert devices
    stamp=OUT/'admission.json'
    if not stamp.exists():
        shards=[[] for _ in devices]
        loads=np.zeros(len(devices))
        for i,u in sorted(enumerate(cases),key=lambda z:-z[1]['case']['logical_budget']):
            s=np.argmin(loads)
            shards[s].append(i)
            loads[s]+=30+u['case']['logical_budget']
        write(stamp,dict(shards=shards,gpus=devices,inventory=inventory,source=source,GT_open_attempts=0))
    plan=read(stamp)
    assert plan['source']==source and not plan['GT_open_attempts']
    jobs=[(i,d) for i,d in enumerate(plan['gpus']) if not (OUT/f'worker_{i}.json').exists()]
    assert all(d in devices for _,d in jobs)
    start=perf_counter()

    def run(job):
        i,device=job
        with (OUT/f'worker_{i}.log').open('a') as fd:
            subprocess.run([sys.executable,'-u','-m','scripts.a800_face_dance_state_live','worker',str(i)],
                           check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=fd,stderr=subprocess.STDOUT)

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(run,jobs))
    files,workers={},{}
    for i in range(len(plan['gpus'])):
        p=OUT/f'worker_{i}.json'
        result=read(p)
        assert not result['GT_open_attempts']
        files.update(result['units'])
        workers[str(p)]=sha(p)
    assert len(files)==100 and not guard
    write(OUT/'before_GT.json',dict(units=files,workers=workers,admission=sha(stamp),wall=perf_counter()-start,
                                  GT_open_attempts=0,gpus=plan['gpus']))
    print('SEALED',len(files),'actual online runs, 150 prediction sets',flush=True)


def attribute(job):
    from scripts.a800_face_dance_scene_switch_report import label_presence
    d,v,folders=job
    md=gaze.subset_metadata('Dance',v)
    present,_,truth=label_presence(md,v)
    masks={a:gaze.mask_from_seal(Path(path),md) for a,path in folders.items()}
    added=masks['STATE_SHARED'] & ~masks['STATE_LOCAL']
    assert not (masks['STATE_LOCAL'] & ~masks['STATE_SHARED']).any()
    return d,v,dict(shared_added_gt=int((added & truth).sum()),shared_added_other=int((added & ~truth).sum()),
                    extra_empty=int(added[~present].sum()),
                    true_counts={a:int((q & truth).sum()) for a,q in masks.items()},
                    output_present={a:int((q.any(1)&present).sum()) for a,q in masks.items()})


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_deferred_gaze import result
    stamp=OUT/'before_GT.json'
    prior=read(stamp)
    assert not prior['GT_open_attempts'] and prior['admission']==sha(OUT/'admission.json')
    assert all(sha(Path(p))==h for p,h in (prior['units']|prior['workers']).items())
    controls=live.OUT/'official_receipts.json'
    archived=read(controls)
    initial=read(live.OUT/'before_GT.json')
    assert archived['source']==sha(live.OUT/'before_GT.json')
    assert all(sha(Path(path))==digest for path,digest in archived['receipts'].items())
    units={}
    for p,h in prior['units'].items():
        store=Path(p)
        unit=read(store)
        assert not unit['GT_open_attempts'] and all(sha(store.parent/k)==v for k,v in unit['files'].items())
        for t in unit.get('tasks',[unit.get('task')]):
            key=t['pair'],t['video'],t['method']
            assert key not in units
            units[key]=(t,unit)
            gaze.verify_predictions(Path(t['folder']))
    assert len(units)==150
    authority=[t for t,_ in units.values()]
    official=evaluate_many(authority,max_workers=16,use_cache=False)
    rectified={}
    for t in authority:
        folder=Path(t['folder'])
        p=folder/'official_completion.json'
        z=read(p)
        assert z['status']=='PASS' and z['prediction_seal_sha256']==sha(folder/'predictions_seal.json')
        assert z['detailed_sha256']==sha(folder/'results/pedestrian_detailed.csv')
        rectified[str(p)]=sha(p)
    write(OUT/'official_receipts.json',dict(source=sha(stamp),receipts=rectified))
    for p,h in initial['sets'].items():
        if Path(p).parent.name=='WHOLE':
            assert sha(Path(p))==h
            unit=read(Path(p))
            t=unit['task']
            units[t['pair'],t['video'],'WHOLE']=(t,unit)
    assert len(units)==200

    scores,paired,fees,gates,members,video_cost={}, {}, {}, {}, {}, {}
    for d in parent.DIRECTIONS:
        clips=sorted({v for pair,v,_ in units if pair==d})
        assert len(clips)==25
        clusters=defaultdict(dict)
        scores[d],fees[d],video_cost[d]={},{},{}
        for v in clips:
            video_cost[d][v]={a:[units[d,v,a][1]['calls'],units[d,v,a][1]['cost']['tokens']] for a in ('WHOLE',*ARMS)}
        for a in ('WHOLE',*ARMS):
            cases=[units[d,v,a] for v in clips]
            scores[d][a],values,error=result([t for t,_ in cases])
            assert error==0. and len(values)==25
            for v,x in values.items():
                clusters[v][a]=x
            acc=Counter()
            for _,unit in cases:
                acc.update(unit['cost'])
                acc.update(wall=unit['wall'])
            acc['peak']=max(x['cost']['peak'] for _,x in cases)
            fees[d][a]=dict(acc)
        comparisons=[('STATE_SHARED','WHOLE'),('STATE_SHARED','TEXT'),('STATE_LOCAL','TEXT'),
                     ('STATE_SHARED','STATE_LOCAL'),('TEXT','WHOLE'),('STATE_LOCAL','WHOLE')]
        paired[d]={f'{a}-{b}':parent.archive.intervals(clusters,a,b,False) for a,b in comparisons}
        gates[d]=dict(exact_cost=all(len({tuple(x) for x in a.values()})==1 for a in video_cost[d].values()),
                      positive=paired[d]['STATE_SHARED-WHOLE']['ci95'][0]>0.,
                      recall=scores[d]['STATE_SHARED']['DetRe']>=scores[d]['WHOLE']['DetRe']-1.,
                      no_hota_loss=paired[d]['STATE_SHARED-TEXT']['delta']>=0.)
        jobs=[(d,v,{a:units[d,v,a][0]['folder'] for a in ('WHOLE',*ARMS)}) for v in clips]
        with ProcessPoolExecutor(10) as pool:
            detail={v:z for _,v,z in pool.map(attribute,jobs)}
        members[d]=detail
    write(OUT/'offline_attribution.json',members)
    final=dict(scores=scores,comparisons=paired,costs=fees,gates=gates,video_cost=video_cost,
               pass_gate=all(all(g.values()) for g in gates.values()),source=sha(stamp),gpus=prior['gpus'],
               wall=prior['wall'],official=official,official_receipts=sha(OUT/'official_receipts.json'),
               offline_attribution=sha(OUT/'offline_attribution.json'),
               observations={d:{k:sum(x[k] for x in rows.values())
                                for k in ('shared_added_gt','shared_added_other','extra_empty')}
                             for d,rows in members.items()},GT_open_attempts=0,recompute_error=0.)
    write(parts.PUBLIC/(NAME+'.json'),final)
    report(final)
    print('RESULT',{d:{a:r['HOTA'] for a,r in z.items()} for d,z in scores.items()},gates,flush=True)


def report(z):
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','TP50','FP50','rows')
    cost=('calls','tokens','language','forward','wall')
    lines = [
        '# 共享服装状态的实时闭环验证',
        'C1/C6 各 25 个完整 DEV 视频、425 个表达。'
        + ('通过预注册条件。' if z['pass_gate'] else '未通过预注册条件。'),
        'STATE_SHARED 与 STATE_LOCAL 共享同一次真实采购和实时核更新，分别用有无共享证据的句门读出。',
        table(['方向','方案',*metrics],[[d,a,*[m[k] for k in metrics]] for d,x in z['scores'].items() for a,m in x.items()]),
        table(['方向','比较','HOTA 差','95% 录像区间'],
              [[d,k,v['delta'],ci(v['ci95'])] for d,x in z['comparisons'].items() for k,v in x.items()]),
        table(['方向','方案',*cost,'峰值 GiB'],
              [[d,a,*[m[k] for k in cost],m['peak']/1024**3] for d,x in z['costs'].items() for a,m in x.items()]),
        table(['方向','额外真匹配','额外未匹配','其中空表达额外行'],
              [[d,*row.values()] for d,row in z['observations'].items()]),
        table(['方向','视觉费逐录像一致','HOTA 区间下界为正','DetRe 损失 ≤1','相比 TEXT 不下降'],
              [[d,*['通过' if a else '未过' for a in s.values()]] for d,s in z['gates'].items()]),
        '逐流均通过原实问地址逐位重放及严格半片前缀。150 套完整预测先封存后独立官评，HOTA 聚合复算差 0。'
        'GT 打开次数、教师缓存命中与未来帧均为零。新增匹配为官评封存后的固定候选 IoU 归因。',
        f'GPU {z["gpus"]}。任务墙钟 {z["wall"]:.2f} 秒，含教师加载并核 SHA。'
        '每臂计时从封存 PCD 和视觉输入起算，STATE 的两个读出共用运行时间，不重复计量。',
        f'逐录像费用与测量日志在 `{OUT}`。'
    ]
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('stage',choices=('contract','launch','worker','evaluate'))
    parser.add_argument('slot',type=int,nargs='?')
    args=parser.parse_args()
    if args.stage=='worker':
        worker(args.slot)
    else:
        globals()[args.stage]()
