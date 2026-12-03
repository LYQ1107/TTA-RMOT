"""Held-out visual credits on SportsMOT and locked KITTI propagation counterfactuals."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_visual_credit as credit
from scripts.a800_face_paired_live import recording
from scripts.a800_face_measurement_tables import table

NAME = 'face_visual_credit_validation_20261203'
PRIOR = credit.OUT
OUT = PRIOR.with_name(NAME)
PILOT = 'v_00HRwkvvjtQ_c001'
gaze, face, read, write, sha = credit.gaze, credit.face, credit.read, credit.write, credit.sha
METHODS = ('BASE', 'RESCALE', 'REDIRECT', 'REDIRECT_AT_BASE', 'BASE_AT_REDIRECT')


def scope():
    all_cases = face.case_table()
    sample = {(d,v) for d,v in all_cases if d in ('C3','C4') and v != PILOT}
    assert len(sample) == 88
    return sample


def canonical_rows(meta, mask):
    assert mask.ndim == 1 and len(mask) == meta['episodes'][-1]['stop']
    for ep in meta['episodes']:
        video, query = ep['video_id'], ep['expression_id']
        selected = np.flatnonzero(mask[ep['start']:ep['stop']])
        lines = meta['videos'][video]['lines']
        content = ''.join(lines[i]+'\n' for i in selected).encode('utf-8')
        yield dict(video=video, expression=query, rows=len(selected), sha=sha256(content).hexdigest())


def save_mask(root, meta, mask, card, name, base):
    case = card['unit']['case']
    root.mkdir(parents=True, exist_ok=True)
    payload = root/'mask.npz'
    np.savez_compressed(payload, bits=np.packbits(mask), size=np.int64(mask.size))
    write(root/'packed.json', dict(version=1, size=mask.size, payload_sha=sha(payload), episodes=list(canonical_rows(meta,mask)),
                                  method=name, pair=case['pair'], video=case['evaluated_video'],
                                  candidate_provenance=card['baseline_sha'], GT_open_attempts=0))
    return dict(pair=case['pair'], video=case['evaluated_video'], method=name, folder=str(root))


def check_mask(root):
    marker = root/'packed.json'
    if not marker.exists():
        return gaze.verify_predictions(root)
    z = read(marker)
    assert not z['GT_open_attempts'] and sha(root/'mask.npz') == z['payload_sha']
    return z


def unpack(root):
    record = check_mask(root)
    with np.load(root/'mask.npz') as z:
        assert int(z['size']) == record['size']
        return np.unpackbits(z['bits'], count=record['size']).astype(bool)


def rehydrate(task, scratch):
    root = Path(task['folder'])
    marker = root/'packed.json'
    if not marker.exists():
        gaze.verify_predictions(root)
        return task
    r = check_mask(root)
    assert all(task[k] == r[k] for k in ('pair','video','method'))
    target = gaze.PAIRS[task['pair']][1]
    meta = gaze.subset_metadata(target, task['video'])
    mask = unpack(root)
    dest = scratch/task['pair']/task['video']/task['method']
    sealed = gaze.seal_mask(dest,meta,mask,target=target,model=gaze.PAIRS[task['pair']][0],method=task['method'],
                            GT_open_attempts=0,extra={'packed_seal_sha256':sha(marker)})
    produced = [dict(video=z['video'],expression=z['expression'],rows=z['selected_rows'],sha=z['prediction_sha256'])
                for z in sealed['episodes']]
    assert r['episodes'] == produced
    gaze.verify_predictions(dest)
    return dict(task, folder=str(dest))


def contract():
    credit.contract()
    before = np.array([True,False,True,False, True,False,False,False,True])
    case = dict(pair='C3',evaluated_video='test',target='SportsMOT')
    lines = [f'{i+1},1,0,0,1,1,1,-1,-1,-1' for i in range(9)]
    meta = dict(episodes=[dict(video_id='test',expression_id='example',start=0,stop=9)],videos={'test':dict(lines=lines)})
    synthetic = dict(unit={'case':case},baseline_sha='SYNTHETIC')
    with TemporaryDirectory() as d:
        root = Path(d)
        save_mask(root,meta,before,synthetic,'RESCALE',{})
        np.testing.assert_array_equal(before, unpack(root))
        mask = gaze.seal_mask(root/'expanded',meta,before,target='SportsMOT',model=gaze.PAIRS['C3'][0],
                              method='RESCALE',GT_open_attempts=0)
        a, = read(root/'packed.json')['episodes']
        b, = mask['episodes']
        assert a['sha'] == b['prediction_sha256'] and a['rows'] == b['selected_rows'] == 4
    print('PASS packed padding, exact selection and official MOT text SHA',flush=True)


def prepare():
    guard = gaze.generation_guard()
    contract()
    credit.OUT = OUT
    credit.prepare(scope())
    p = OUT/'plan.json'
    z = read(p)
    assert len(z['cards']) == 88 and not guard
    print('SportsMOT holdout physical videos',len({k.split('/')[1] for k in z['cards']}),
          'booked units',len(z['units']),'releasing credit',sum(bool(r['planned_saving']) for r in z['cards'].values()),
          'plan SHA',sha(p),flush=True)


def unit(name, plan, plan_hash, teacher):
    return credit.score(name,plan,plan_hash,teacher,publish=save_mask,verify=check_mask)


def worker(index):
    guard = gaze.generation_guard()
    credit.OUT = OUT
    credit.SWAPS = scope()
    credit.pilot.configure_worker()
    file = OUT/'plan.json'
    plan, fingerprint = read(file), sha(file)
    admission=read(OUT/'admission.json')
    assert admission['plan'] == fingerprint and not plan['GT_open_attempts']
    folder=OUT/f'worker_{index}'
    folder.mkdir(exist_ok=True)
    teacher=credit.LiveTeacher(folder/'unused.sqlite')
    results=dict(unit(k,plan,fingerprint,teacher) for k in admission['groups'][index])
    proof=teacher.client.backend.seal_frozen()
    teacher.client.close()
    assert not guard and proof['final_parameter_sha256']==credit.EXPECTED_WEIGHT_SHA
    write(folder/'receipt.json',dict(units=results,weights=proof,GT_open_attempts=len(guard)))


def launch():
    credit.pilot.launch(OUT,'scripts.a800_face_visual_credit_validation',
                        lambda g:'A800' in g['name'] and int(g['memory.free'])>=24*1024)


class LockedPropagation(credit.CreditGaze):
    """Reproduce the paid address tape and quarantine extra evidence from the kernel."""
    def __init__(self,*args,locked,**kw):
        super().__init__(*args,**kw)
        self.locked=locked
        self.direct=defaultdict(list)

    def select_bonus(self,frame,tracks,margin,probs,prediction,crosses,mix,q,k):
        if frame not in self.locked:
            return
        r=self.locked[frame]
        a,track=r['bonus']
        assert track in self.edge_ids and (a,track) not in self.bought
        b=self.edge_ids[track]
        assert (a,b) not in zip(q,k)
        q.append(a)
        k.append(b)
        self.spent+=int(self.rate[a])
        assert self.spent<=self.budget
        why=r['feedback']
        self.bonus=(a,why['member'],why['prev'],why['estimate'])

    def local_evidence(self,frame,tracks,q,k,y):
        if self.bonus is None:
            return super().local_evidence(frame,tracks,q,k,y)
        a,member,before,estimate=self.bonus
        assert a == q[-1]
        self.charges[-1]['feedback']=dict(prev=before,estimate=estimate,y=float(y[-1]),member=member)
        self.direct[a,int(tracks[k[-1]])].append((int(frame),float(y[-1])))
        keep=np.arange(len(q)-1)
        gaze.prune(self,keep,q[keep],k[keep])
        self.pending=self.pending[:len(keep)]
        return gaze.ReallocatedGaze.local_evidence(self,frame,tracks,q[keep],k[keep],y[keep])


def kit_one(job):
    import torch
    guard=gaze.generation_guard()
    torch.set_num_threads(1)
    key,card,marker_pin=job
    root=OUT/'kit'/key
    done=root/'sealed.json'
    if done.exists():
        r=read(done)
        assert not r['GT_open_attempts'] and r['source']==marker_pin
        for task in r['tasks']:
            check_mask(Path(task['folder']))
        return str(done),sha(done)
    c=card['unit']['case']
    d,v=key.split('/')
    marker=PRIOR/'units'/'REDIRECT'/d/v/'sealed.json'
    assert sha(marker)==marker_pin
    original=read(marker)
    for n,h in original['files'].items():
        assert sha(marker.parent/n)==h
    credits=read(marker.parent/'credits.json')
    moves=read(marker.parent/'actions.json')
    assert not original['GT_open_attempts'] and len(moves)==original['cost']['calls']
    assert all(not a['cache_hit'] and max(a['causal_frames']) <= a['frame_id'] for a in moves)
    base, _, meta, obs, args=credit.input_for(card)
    locked={z['frame']:z for z in credits if z['bonus'] is not None}
    root.mkdir(parents=True,exist_ok=True)
    state={}
    agents=[]
    def factory(*args0):
        h=LockedPropagation(*args0,reader=gaze.Reader(c),dest=root,tag='F25',mode='KEEP',video=v,**args,
                            arm='REDIRECT',locked=locked)
        agents.append(h)
        return h
    start=perf_counter()
    _,new,stats=gaze.stream(c,None,root,journal=moves,ranker_class=factory,feature_root=gaze.INPUT/'student'/d,
                            external_budget=False,extra_readouts=state)
    agent,=agents
    assert not new and agent.charges==credits and stats['actual_calls']==len(moves)
    drop=face.masks(c,meta,moves,state,agent)
    for key1,items in agent.direct.items():
        agent.calls[key1]=sorted([*agent.calls.get(key1,[]),*items])
    direct=face.masks(c,meta,moves,state,agent)
    assert drop.shape == direct.shape and drop.size == len(obs)*len(meta['episodes'])
    payloads=[save_mask(root/name,meta,x.ravel(),card,name,base['task']) for name,x in [('DROP',drop),('DIRECT',direct)]]
    assert not guard
    write(done,dict(tasks=payloads,source=marker_pin,ledger=original['files']['actions.json'],cost=original['cost'],
                    extra_questions=len(locked),GT_open_attempts=0,seconds=perf_counter()-start,charges_match=True))
    print('KITTI fixed-answer replay',key,len(locked),flush=True)
    return str(done),sha(done)


def kit():
    guard=gaze.generation_guard()
    previous=PRIOR/'before_GT.json'
    seal=read(previous)
    assert not seal['GT_open_attempts']
    jobs=[]
    for k,card in read(PRIOR/'plan.json')['cards'].items():
        if k.split('/')[0] not in ('C2','C5'):
            continue
        p=PRIOR/'units'/'REDIRECT'/k/'sealed.json'
        jobs.append((k,card,seal['units'][str(p)]))
    assert len(jobs)==8
    with ProcessPoolExecutor(max_workers=8) as pool:
        results=dict(pool.map(kit_one,jobs))
    assert not guard and len(results)==8
    write(OUT/'kit_before_GT.json',dict(units=results,prior=sha(previous),GT_open_attempts=0))


def checked_units(path):
    snapshot=read(path)
    assert not snapshot['GT_open_attempts']
    for file,fingerprint in snapshot['units'].items():
        fp=Path(file)
        r=read(fp)
        assert sha(fp)==fingerprint and not r['GT_open_attempts']
        for key,value in r.get('files',{}).items():
            assert sha(fp.parent/key)==value
        for task in r['tasks']:
            check_mask(Path(task['folder']))
    return snapshot


def sports_tasks():
    source=OUT/'before_GT.json'
    seal=checked_units(source)
    assert seal['plan']==sha(OUT/'plan.json') and seal['admission']==sha(OUT/'admission.json')
    cards=read(OUT/'plan.json')['cards']
    for name,fp in seal['workers'].items():
        row=read(Path(name))
        assert sha(Path(name))==fp and not row['GT_open_attempts'] and row['weights']['final_parameter_sha256']==credit.EXPECTED_WEIGHT_SHA
    units={}
    for key,c in cards.items():
        base=read(Path(c['baseline']))['task']
        group={'BASE':base}
        bills={}
        for arm in credit.MODES:
            p=OUT/'units'/arm/key/'sealed.json'
            if not p.is_file():
                assert not c['planned_saving']
                p=OUT/'units'/'RESCALE'/key/'sealed.json'
            assert sha(p)==seal['units'][str(p)]
            r=read(p)
            group.update({a['method']:a for a in r['tasks']})
            bills[arm]=dict(cost=r['cost'],extra=r.get('bonuses',0),wall=r.get('wall',0.),
                            adapt=r.get('stats',{}).get('adapt_and_emit_sec',0.))
        if not c['planned_saving']:
            group.update({name:dict(base,method=name) for name in METHODS[3:]})
        assert set(group)==set(METHODS)
        units[key]=dict(tasks=group,cost=dict(BASE=c['baseline_cost'],**bills),has_credit=bool(c['planned_saving']))
    assert len(units)==88
    return units


def kit_tasks():
    source=OUT/'kit_before_GT.json'
    registered=checked_units(source)
    original=checked_units(PRIOR/'before_GT.json')
    assert registered['prior']==sha(PRIOR/'before_GT.json')
    paid=read(PRIOR/'plan.json')['cards']
    units={}
    for p in registered['units']:
        f=Path(p)
        key=str(f.parent.relative_to(OUT/'kit'))
        c=paid[key]
        base=read(Path(c['baseline']))['task']
        group={'BASE':base}
        for arm in credit.MODES:
            source=PRIOR/'units'/arm/key/'sealed.json'
            assert str(source) in original['units']
            group[arm]=read(source)['tasks'][0]
        r=read(f)
        group.update({x['method']:x for x in r['tasks']})
        units[key]=dict(tasks=group,ledger=r['ledger'],extra_questions=r['extra_questions'],cost=r['cost'])
    assert len(units)==8
    return units


def compact_official(task, origin):
    source=Path(task['folder'])
    if source==Path(origin['folder']):
        return None
    directory=Path(origin['folder'])
    receipt=read(source/'official_completion.json')
    detailed=source/'results/pedestrian_detailed.csv'
    assert sha(detailed)==receipt['detailed_sha256']
    compressed=directory/'official_detailed.csv.gz'
    with compressed.open('wb') as file, gzip.GzipFile(fileobj=file,mode='wb',mtime=0) as z:
        z.write(detailed.read_bytes())
    assert sha256(gzip.decompress(compressed.read_bytes())).hexdigest()==receipt['detailed_sha256']
    stable=directory/'official_metrics.json'
    write(stable,dict(status=receipt['status'],metrics=receipt['metrics'],HOTA_unrounded=receipt['HOTA_unrounded'],
                      detailed_sha=receipt['detailed_sha256'],compressed_sha=sha(compressed),
                      packed_sha=sha(directory/'packed.json')))
    return str(stable),sha(stable)


def analyze(task_sets):
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    outputs={}
    with TemporaryDirectory(prefix='tta-face-credit-',dir='/dev/shm') as tmp:
        scratch=Path(tmp)
        for scope, units in task_sets.items():
            outputs[scope]={name:dict(z,real={a:rehydrate(t,scratch) for a,t in z['tasks'].items()}) for name,z in units.items()}
        pending={t['folder']:t for u in outputs.values() for z in u.values() for t in z['real'].values()
                 if not (Path(t['folder'])/'official_completion.json').exists()}
        result=evaluate_many(list(pending.values()),max_workers=18,use_cache=False)
        receipts={}
        for u in outputs.values():
            for row in u.values():
                for a,t in row['real'].items():
                    receipt=compact_official(t,row['tasks'][a])
                    if receipt:
                        receipts[receipt[0]]=receipt[1]
        final={scope:summarize(scope,v) for scope,v in outputs.items()}
    final['official']=result
    final['official_artifacts']=receipts
    return final


def cluster(weights,target,comparisons):
    video=sorted(next(iter(weights.values())))
    groups=sorted({recording(v) for v in video})
    draws=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
    result={}
    for arm,w in weights.items():
        values=np.array([sum(w[v] for v in video if recording(v)==item) for item in groups])
        pooled=values[draws].sum(axis=1)
        scores=100*np.sqrt(pooled[:,0]/np.maximum(pooled[:,1],1)).mean(axis=1)
        original=values.sum(axis=0)
        point=100*np.sqrt(original[0]/np.maximum(original[1],1)).mean()
        assert abs(point-target[arm]['HOTA'])<1e-9
        result[arm]=scores
    return dict(clusters=len(groups), intervals={f'{a}-{b}':np.quantile(result[a]-result[b],[.025,.975]).tolist()
                                                 for a,b in comparisons})


def propagation_rows(direction, units):
    from scripts.a800_face_proxy_risk import truth
    comparisons=(('DROP','RESCALE'),('DIRECT','DROP'),('REDIRECT','DIRECT'))
    grouped=defaultdict(Counter)
    for video,row in units.items():
        target=gaze.PAIRS[direction][1]
        meta=gaze.subset_metadata(target,video)
        y=truth(meta,target,video)
        selected={a:gaze.mask_from_seal(Path(row['real'][a]['folder']),meta)
                  for a in ('RESCALE','REDIRECT','DROP','DIRECT')}
        for a,b in comparisons:
            add=selected[a]&~selected[b]
            rem=selected[b]&~selected[a]
            grouped[f'{a}-{b}'].update(recovered=int((add&y).sum()),lost=int((rem&y).sum()),
                                      added_unmatched=int((add&~y).sum()),removed_unmatched=int((rem&~y).sum()))
    return {name:dict(count) for name,count in grouped.items()}


def summarize(scope,units):
    output={}
    directions=sorted({s.split('/')[0] for s in units})
    for d in directions:
        video={k.split('/')[1]:z for k,z in units.items() if k.startswith(d+'/')}
        methods=next(iter(video.values()))['real'].keys()
        stats,weights={},{}
        max_error=0.
        for mode in methods:
            stats[mode],weights[mode],err=face.result([z['real'][mode] for z in video.values()])
            max_error=max(err,max_error)
        metrics={v:{a:face.result([t])[0] for a,t in z['real'].items()} for v,z in video.items()}
        row=dict(count=len(video), metrics=stats, per_video=metrics, max_error=max_error)
        if scope=='SPORTS':
            compare=(('REDIRECT','BASE'),('REDIRECT','RESCALE'),('REDIRECT_AT_BASE','BASE'),('BASE_AT_REDIRECT','BASE'))
            row['bootstrap']=cluster(weights,stats,compare)
            eligible=[z for z in video.values() if z['has_credit']]
            row['credit_videos']=len(eligible)
            if eligible:
                row['credit_subset']={a:face.result([z['real'][a] for z in eligible])[0] for a in methods}
            row['effects']={m:sum(metrics[v][m]['HOTA']>metrics[v]['BASE']['HOTA'] for v in video) for m in methods}
            row['physical_cost']={}
            for a in ('BASE',*credit.MODES):
                bill=Counter()
                for x in video.values():
                    r=x['cost'][a]
                    if a=='BASE':
                        bill.update(calls=r['calls'],tokens=r['tokens'])
                    else:
                        bill.update(calls=r['cost']['calls'],tokens=r['cost']['tokens'],extras=r['extra'],
                                    wall=r['wall'], adaptation_seconds=r['adapt'],
                                    inference_seconds=r['cost'].get('forward_seconds',0.))
                row['physical_cost'][a]=dict(bill)
        else:
            row['prediction_transitions']=propagation_rows(d,video)
            row['equal_ledger_budget']=dict(calls=sum(z['cost']['calls'] for z in video.values()),
                                            tokens=sum(z['cost']['tokens'] for z in video.values()),
                                            extras=sum(z['extra_questions'] for z in video.values()))
        output[d]=row
    return output


def evaluate():
    tasks={'SPORTS':sports_tasks(),'KITTI':kit_tasks()}
    result=analyze(tasks)
    results=result['SPORTS']
    gate={d:dict(native=u['metrics']['REDIRECT']['HOTA']-u['metrics']['BASE']['HOTA']>=.2,
                 fixed_count=u['metrics']['REDIRECT_AT_BASE']['HOTA']>u['metrics']['BASE']['HOTA']) for d,u in results.items()}
    for d,z in results.items():
        assert z['physical_cost']['REDIRECT']['tokens']<=z['physical_cost']['BASE']['tokens']
    p=OUT/'before_GT.json'
    result.update(gate=gate,passed=all(all(z.values()) for z in gate.values()),
                  wall=p.stat().st_mtime-(OUT/'admission.json').stat().st_mtime,
                  seals={str(f):sha(f) for f in (p,OUT/'kit_before_GT.json')}, GT_open_attempts=0)
    public=face.PUBLIC/NAME
    write(public.with_suffix('.json'),result)
    doc=['# 视觉预算释放的跨录像确认与传播归因',
         f"SportsMOT 的跨录像门槛{'通过' if result['passed'] else '未通过'}。两个方向各覆盖独立的 44 个评测录像，排除先导录像。",
         table(['方向','有额度的录像','BASE','RESCALE','REDIRECT','R@O','O@R'],[
             [d,z['credit_videos'],*[z['metrics'][a]['HOTA'] for a in METHODS]] for d,z in results.items()]),
         table(['方向','比较','录像簇','HOTA 差值 95% 区间'],[
             [d,k,z['bootstrap']['clusters'],f'[{lo:+.3f}, {hi:+.3f}]']
             for d,z in results.items() for k,(lo,hi) in z['bootstrap']['intervals'].items()]),
         table(['方向','方法','核验次数','追加次数','视觉位置','流式墙钟秒之和','适配和输出秒之和'],[
             [d,a,z['calls'],z.get('extras',0),z['tokens'],z.get('wall','历史封存'),z.get('adaptation_seconds','历史封存')]
             for d,u in results.items() for a,z in u['physical_cost'].items()]),
         '## KITTI 同一批已付费问题的归因',
         table(['方向','回放方式','HOTA','DetA','AssA','DetRe','TP50','FP50'],[
             [d,a,*(r[k] for k in ('HOTA','DetA','AssA','DetRe','TP50','FP50'))]
             for d,u in result['KITTI'].items() for a,r in u['metrics'].items()]),
         table(['方向','比较','恢复真匹配','丢失真匹配','新增无匹配','删除无匹配'],[
             [d,comparison,*(r[k] for k in ('recovered','lost','added_unmatched','removed_unmatched'))]
             for d,u in result['KITTI'].items() for comparison,r in u['prediction_transitions'].items()]),
         'DROP 固定原问题在 REDIRECT 中的实测概率，只去除追加回答的观测影响。DIRECT 将追加回答直接归还给截至当前帧的相同查询、相同轨迹记忆。两个回放使用同一个已付费账本。'
         '匹配行使用固定候选的一对一 IoU 0.5 标注。前向对照、逐录像及检测关联指标、完整区间在机器数据。',
         '## 复算与封存',
         f"SportsMOT 从准入至封存 {result['wall']:.2f} 秒。原候选位图、每表达预测文本哈希及官方 CSV 压缩封存。"
         '在独立评测进程用未修改的官方 TrackEval，逐条恢复 MOT 文本并核对 SHA。GT 打开 0，教师固定，观察因果。',
         '[登记方案](face_visual_credit_validation_20261203_PROTOCOL.md) · [完整机器结果](face_visual_credit_validation_20261203.json)']
    public.with_suffix('.md').write_text('\n\n'.join(doc)+'\n')
    print('official',gate,result['passed'],flush=True)


def summarize_full_sports():
    from scripts.a800_face_latest_count_identity import archive
    public=face.PUBLIC/NAME
    record=read(public.with_suffix('.json'))
    current=archive.OUT/'before_GT.json'
    all_formal={}
    for file,fingerprint in read(current)['plans'].items():
        path=Path(file)
        if path.parent.name not in ('C3','C4'):
            continue
        assert sha(path)==fingerprint
        p=read(path)
        task=p['unit']['task']
        assert not p['GT_open_attempts'] and sha(Path(task['folder'])/'predictions_seal.json')==p['unit']['seal_sha256']
        all_formal[task['pair'],task['video']]=task
    assert len(all_formal)==90
    prior=read(PRIOR/'before_GT.json')
    assert not prior['GT_open_attempts']
    art=record['official_artifacts']
    held=sports_tasks()
    with TemporaryDirectory(prefix='tta-face-credit-csv-',dir='/dev/shm') as tmp:
        shadow=Path(tmp)
        cohorts={}
        for direction in ('C3','C4'):
            groups=defaultdict(list)
            for name,z in held.items():
                if name.split('/')[0]!=direction:
                    continue
                for a in ('BASE',*credit.MODES):
                    t=z['tasks'][a]
                    root=Path(t['folder'])
                    if (root/'packed.json').exists():
                        receipt=root/'official_metrics.json'
                        assert sha(receipt)==art[str(receipt)]
                        meta=read(receipt)
                        assert sha(root/'packed.json')==meta['packed_sha']
                        path=root/'official_detailed.csv.gz'
                        assert sha(path)==meta['compressed_sha']
                        data=gzip.decompress(path.read_bytes())
                        assert sha256(data).hexdigest()==meta['detailed_sha']
                        dest=shadow/direction/t['video']/a
                        (dest/'results').mkdir(parents=True)
                        (dest/'results'/'pedestrian_detailed.csv').write_bytes(data)
                        write(dest/'official_completion.json',dict(detailed_sha256=meta['detailed_sha']))
                        pred=read(root/'packed.json')
                        write(dest/'predictions_seal.json',dict(prediction_rows=sum(e['rows'] for e in pred['episodes'])))
                        t=dict(t,folder=str(dest))
                    groups[a].append(t)
            base=read(credit.exchange.INDEPENDENT/'units'/direction/PILOT/'sealed.json')['task']
            groups['BASE'].append(base)
            for mode in credit.MODES:
                path=PRIOR/'units'/mode/direction/PILOT/'sealed.json'
                assert sha(path)==prior['units'][str(path)]
                row=read(path)
                groups[mode].append(next(t for t in row['tasks'] if t['method']==mode))
            groups['CURRENT_FORMAL']=[t for (d,_),t in all_formal.items() if d==direction]
            cohorts[direction]={}
            for arm, tasks in groups.items():
                assert len(tasks)==45
                cohorts[direction][arm],_,error=face.result(tasks)
                assert error==0.
    record['full45_context']=dict(videos=45,pilot_included=True,metrics=cohorts,formal_seal={str(current):sha(current)})
    write(public.with_suffix('.json'),record)
    prefix='## 全 45 录像的同范围参照'
    body=public.with_suffix('.md').read_text().split(prefix,1)[0].rstrip()
    statement=[prefix,
               '将先导录像并回，只用于同范围比较。跨录像验收继续使用前述 44 录像。前期其他方法曾在这批官方 DEV 录像上开发。',
               table(['方向','独立 F25','RESCALE','REDIRECT','当前正式版','REDIRECT−当前正式版'],[
                   [d,*(z[a]['HOTA'] for a in ('BASE','RESCALE','REDIRECT','CURRENT_FORMAL')),
                    z['REDIRECT']['HOTA']-z['CURRENT_FORMAL']['HOTA']] for d,z in cohorts.items()])]
    public.with_suffix('.md').write_text(body+'\n\n'+'\n\n'.join(statement)+'\n')
    print({k:{a:b['HOTA'] for a,b in v.items()} for k,v in cohorts.items()},flush=True)


if __name__ == '__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('contract','prepare','launch','worker','kit','evaluate','summarize_full_sports'))
    p.add_argument('--index',type=int)
    args=p.parse_args()
    if args.action=='worker':
        worker(args.index)
    else:
        globals()[args.action]()
