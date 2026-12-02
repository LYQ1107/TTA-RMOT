"""Replay paid foveal audits without adding calls to the original KITTI budget."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.team_evidence import ProperMixture
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_disagreement_gaze import typed_output
from scripts.a800_face_first_identity_tracking import result
from scripts.a800_face_generic_reassign import INPUT, Reader, stream, student_features
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_kitti_scene_roi_stream import OUT as SENSOR, qualifiers
from scripts.a800_face_kitti_type_transfer import LockedType, address, typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_track_allocation import (
    atomic_json, file_sha, generation_guard, read, seal_mask, verify_predictions,
)

NAME = 'face_foveal_audit_20261202'
OUT = SENSOR.parent / NAME
MODES = ('RAW', 'FIXED', 'ADAPT')
REFERENCES = ('ORIGINAL', 'PIXEL', 'ROI')
MATCH = ('ADAPT_AT_ORIGINAL', 'ORIGINAL_AT_ADAPT')
SIDES = ('C2', 'C5')


def make_journals(key, schedule, global_answer, local_answer, prior, cutoff=None):
    """Build each counterfactual stream from precisely the same paid observations."""
    frames = defaultdict(list)
    for i, event in enumerate(schedule):
        frame = event['frame_id']
        if cutoff is not None and frame > cutoff:
            break
        frames[frame].append(i)
    reliability = defaultdict(ProperMixture)
    full_batches = 0
    records = []
    journals = {m: [] for m in MODES}
    audit_rows = []
    for frame, indexes in frames.items():
        audit = None
        replaced = None
        if len(indexes) == 4:
            full_batches += 1
            if full_batches % 4 == 0:
                certificate = sha256(f'0/{key}/{frame}'.encode()).digest()
                audit = indexes[int.from_bytes(certificate[:8], 'big') % 3]
                replaced = indexes[-1]
        update = None
        for i in indexes:
            event = schedule[i]
            if i == replaced:
                for journal in journals.values():
                    journal.append(dict(event, probability=.5, held_slot=True))
                records.append(dict(i=i, route='WITHHELD'))
                continue
            a,b = prior[i],global_answer[i]['probability']
            polarity = f'{int(a>.5)}{int(b>.5)}'
            mixer = reliability[polarity]
            weights = {'RAW':1., 'FIXED':.5, 'ADAPT':mixer.weight}
            estimates = {m:b if w==1 else a+w*(b-a) for m,w in weights.items()}
            if i == audit:
                local = local_answer[i]['probability']
                actual = dict.fromkeys(MODES, local)
                update = (mixer,a,b,local)
                audit_rows.append(dict(i=i,frame=frame,polarity=polarity,source=a,roi=b,local=local,
                                       weights=weights,forecasts=estimates))
                route = 'PIXEL_WITH_ROI'
            else:
                actual = estimates
                route = 'ROI'
            for mode,p in actual.items():
                journals[mode].append(dict(event, probability=float(p), held_slot=False))
            records.append(dict(i=i,route=route,polarity=polarity,source=a,roi=b,forecasts=estimates))
        if update is not None:
            mixer,a,b,local = update
            mixer.observe(a,b,local)
    return journals, records, audit_rows


def contract():
    class Unpaid:
        def __getitem__(self, i):
            raise AssertionError(f'unpurchased local answer read at slot {i}')

    schedule = [dict(frame_id=t, track_id=i, query_id='q') for t in range(1,10) for i in range(4)]
    roi = [dict(probability=.8)] * len(schedule)
    prior = [.2]*len(schedule)
    p = [dict(probability=.1)]*len(schedule)
    _,r,audits = make_journals('unit',schedule,roi,p,prior)
    assert [x['frame'] for x in audits] == [4,8]
    audited = {x['i'] for x in audits}
    dropped = {x['i'] for x in r if x['route']=='WITHHELD'}

    class OnlyPurchased:
        def __init__(self, valid, data):
            self.valid,self.data = valid,data

        def __getitem__(self, i):
            return self.data[i] if i in self.valid else Unpaid()[i]

    live = make_journals('unit',schedule,OnlyPurchased(set(range(len(schedule)))-dropped,roi),
                         OnlyPurchased(audited,p),prior)
    short = make_journals('unit',schedule,roi,p,prior,4)
    for mode in MODES:
        assert short[0][mode]==live[0][mode][:16]
        assert all(live[0][mode][i]['held_slot'] for i in dropped)
    assert short[1]==live[1][:16] and short[2]==audits[:1]
    assert audits[0]['weights']['ADAPT']==.5 and audits[1]['weights']['ADAPT']<.5
    assert len(dropped)==len(audited)==2
    print('verified balanced purchase, unread alternatives, independent prefix and lagged calibration', flush=True)


def verify_upstream(item):
    d,v = (item['case'][k] for k in ('pair','evaluated_video'))
    src = SENSOR/d/v
    teacher = src/'sensor.json'
    pin = read(SENSOR/'sensor_seal.json')
    assert not pin['GT_open_attempts'] and pin['units'][str(src)]==file_sha(teacher)
    receipts = read(teacher)
    assert not receipts['GT_open_attempts']
    summary = src/'sealed.json'
    master = read(SENSOR/'before_GT.json')
    assert not master['gt'] and master['units'][str(src)]==file_sha(summary)
    refs = read(summary)
    assert not refs['gt'] and refs['source']==file_sha(teacher)
    paths = dict(ORIGINAL=Path(item['journal']),ROI=src/'ROI.json',PIXEL=src/'PIXEL.json')
    hashes = dict(ORIGINAL=item['sha'], **receipts['journals'])
    assert all(file_sha(paths[m])==sha for m,sha in hashes.items())
    return refs,paths,hashes


def prepare_unit(item):
    guard = generation_guard()
    case=item['case']
    d,v=case['pair'],case['evaluated_video']
    refs,paths,hashes=verify_upstream(item)
    model,target,md,queries,obs,_,_,_=load_unit(d,v,item['parent'])
    sources={m:read(path) for m,path in paths.items()}
    actions=sources['ORIGINAL']
    assert all(len(actions)==len(a)==item['calls'] for a in sources.values())
    keys=[address(a) for a in actions]
    assert all(keys==[address(a) for a in source] for source in sources.values())
    assert all(max(a['causal_frames'])<=a['frame_id'] for source in sources.values() for a in source)
    marg=native_scores(d,v,md)
    indexes={tuple(row):i for i,row in enumerate(obs)}
    before=expit([marg[queries[r['query_id']],indexes[r['frame_id'],r['track_id']]] for r in actions]).tolist()
    full=make_journals(f'{d}/{v}',actions,sources['ROI'],sources['PIXEL'],before)
    short=make_journals(f'{d}/{v}',actions,sources['ROI'],sources['PIXEL'],before,refs['cutoff'])
    n=sum(x['frame_id']<=refs['cutoff'] for x in actions)
    assert all(full[0][m][:n]==short[0][m] for m in MODES)
    assert full[1][:n]==short[1] and [a for a in full[2] if a['frame']<=refs['cutoff']]==short[2]
    journals,r,a=full
    counts=Counter(x['route'] for x in r)
    assert counts['WITHHELD']==counts['PIXEL_WITH_ROI']==len(a) and sum(counts.values())==len(actions)
    assert counts['ROI']+2*counts['PIXEL_WITH_ROI']==len(actions) and not guard
    dest=OUT/d/v
    for m,rows in journals.items():
        atomic_json(dest/(m+'.json'),rows)
    atomic_json(dest/'evidence.json',dict(rows=r,audits=a,gt=0,counts=counts))
    pin=dest/'plan.json'
    atomic_json(pin,dict(item=item,files={f:file_sha(dest/f) for f in ('evidence.json',*(m+'.json' for m in MODES))},
                         refs=refs,sources=hashes,cutoff=refs['cutoff'],gt=0))
    return str(pin),file_sha(pin),len(actions),len(a)


def prepare():
    guard=generation_guard()
    source=SENSOR/'plan.json'
    assert read(SENSOR/'sensor_seal.json')['plan']==file_sha(source)
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        plans=list(pool.map(prepare_unit, read(source)['cases']))
    assert len(plans)==8 and sum(p[2] for p in plans)==10456 and not guard
    atomic_json(OUT/'registered.json',dict(plans={p:h for p,h,*_ in plans},gt=0,source=file_sha(source),
                                          wall=perf_counter()-start,calls=10456,audits=sum(p[3] for p in plans)))
    print('paired foveal audits and causal journals sealed',len(plans),sum(p[3] for p in plans),flush=True)


def stage_job(args):
    guard=generation_guard()
    name,digest,mode=args
    pin=Path(name)
    plan=read(pin)
    assert file_sha(pin)==digest and not plan['gt']
    item=plan['item']
    c=item['case']
    d,v=c['pair'],c['evaluated_video']
    model,target,md,ids,obs,_,_,_=load_unit(d,v,item['parent'])
    dest=pin.parent/mode
    dest.mkdir(exist_ok=True,parents=True)
    stamp=dest/'complete.json'
    if stamp.exists():
        old=read(stamp)
        assert old['input']==digest and not old['gt'] and file_sha(dest/'predictions_seal.json')==old['output']
        verify_predictions(dest)
        return old['task']
    student_features(c)
    path=pin.parent/(mode+'.json')
    assert file_sha(path)==plan['files'][path.name]
    journal=read(path)
    drop={(x['frame_id'],ids[x['query_id']],x['track_id']) for x in journal if x['held_slot']}
    types,_=typed_candidates(md['videos'][v])
    bank=md['videos'][v]
    with Image.open(Path(bank['image_root'])/f'{obs[:,0].min():06d}.png') as im:
        bank['width']=im.width
    query_file=Path(c['temporal_queries'])
    assert file_sha(query_file)==c['temporal_queries_sha256']
    texts=[x['query_text'] for x in read(query_file)['queries']]
    assert all(x['probability']==.5 for x in journal if x['held_slot'])

    def run(cut=None):
        held=[]
        def make(*args):
            agent=LockedType(*args,reader=Reader(c),dest=dest,video=v,ids=list(ids),answers=journal,drop=drop)
            held.append(agent)
            return agent
        data={}
        _,_,stats=stream(c,None,dest,journal=journal,cutoff=cut,ranker_class=make,
                         feature_root=INPUT/'student'/d,external_budget=False,extra_readouts=data)
        a,=held
        active=[x for x in journal if cut is None or x['frame_id']<=cut]
        assert stats['actual_calls']==len(active)
        assert sum(len(h) for h in a.calls.values())==sum(not x['held_slot'] for x in active)
        return typed_output(c,md,obs,types,texts,a,data['LEARNED'],cut)

    begin=perf_counter()
    full=run()
    front=obs[:,0]<=plan['cutoff']
    np.testing.assert_array_equal(full[:,front],run(plan['cutoff']))
    assert not guard
    seal_mask(dest,md,full.ravel(),target=target,model=model,method=mode,GT_open_attempts=len(guard))
    verify_predictions(dest)
    t=dict(pair=d,video=v,method=mode,folder=str(dest))
    atomic_json(stamp,dict(input=digest,output=file_sha(dest/'predictions_seal.json'),task=t,gt=0,
                           wall=perf_counter()-begin,logical=len(journal),withheld=len(drop)))
    print(d,v,mode,'sealed seconds',round(perf_counter()-begin,2),flush=True)
    return t


def match_item(job):
    guard=generation_guard()
    name,digest=job
    path=Path(name)
    plan=read(path)
    assert file_sha(path)==digest and not plan['gt']
    item=plan['item']
    d,v=item['case']['pair'],item['case']['evaluated_video']
    model,target,md,_,obs,_,_,_=load_unit(d,v,item['parent'])
    tasks=[read(path.parent/m/'complete.json')['task'] for m in MODES]
    ref={t['method']:t for t in plan['refs']['tasks']}
    orig=Path(ref['ORIGINAL']['folder'])
    assert file_sha(orig/'predictions_seal.json')==plan['refs']['masks']['ORIGINAL']
    base=mask_from_seal(orig,md)
    own=mask_from_seal(path.parent/'ADAPT',md)
    margins=native_scores(d,v,md)
    priority=np.empty_like(margins,dtype=np.int32)
    for frame in np.unique(obs[:,0]):
        cols=np.flatnonzero(obs[:,0]==frame)
        rank_order=np.argsort(-margins[:,cols],axis=1,kind='stable')
        ranks=np.empty_like(rank_order)
        np.put_along_axis(ranks,rank_order,-np.arange(len(cols))[None,:],axis=1)
        priority[:,cols]=ranks
    rows=len(obs)+1
    own_rank=priority+rows*own
    base_rank=priority+rows*base
    np.testing.assert_array_equal(project_framewise(own_rank,own,obs),own)
    np.testing.assert_array_equal(project_framewise(base_rank,base,obs),base)
    early=obs[:,0]<=plan['cutoff']
    for mode,r,k in zip(MATCH,(own_rank,base_rank),(base,own),strict=True):
        result=project_framewise(r,k,obs)
        np.testing.assert_array_equal(result[:,early],project_framewise(r[:,early],k[:,early],obs[early]))
        dest=path.parent/mode
        seal_mask(dest,md,result.ravel(),target=target,model=model,method=mode,GT_open_attempts=len(guard))
        verify_predictions(dest)
        tasks.append(dict(pair=d,video=v,method=mode,folder=str(dest)))
    assert not guard
    stamp=path.parent/'sealed.json'
    atomic_json(stamp,dict(plan=digest,tasks=tasks,refs=[ref[m] for m in REFERENCES],gt=0,
                           masks={t['method']:file_sha(Path(t['folder'])/'predictions_seal.json') for t in tasks}))
    return str(path.parent),file_sha(stamp),tasks


def decode():
    guard=generation_guard()
    pin=OUT/'registered.json'
    info=read(pin)
    assert not info['gt']
    start=perf_counter()
    cases=list(info['plans'].items())
    with ProcessPoolExecutor(12) as pool:
        list(pool.map(stage_job,[(p,h,m) for m in MODES for p,h in cases]))
    with ProcessPoolExecutor(8) as pool:
        records=list(pool.map(match_item,cases))
    tasks=[t for _,_,ts in records for t in ts]
    assert len(records)==8 and len(tasks)==40 and not guard
    atomic_json(OUT/'before_GT.json',dict(plans=file_sha(pin),units={p:h for p,h,_ in records},tasks=tasks,
                                         wall=perf_counter()-start,gt=0))
    print('all 40 live-readout and count-matched predictions sealed',flush=True)


def offline(job):
    from scripts.a800_face_proxy_risk import truth

    loc,sha=job
    dest=Path(loc)
    pin=dest/'sealed.json'
    assert file_sha(pin)==sha and not read(pin)['gt']
    plan=read(dest/'plan.json')
    assert file_sha(dest/'plan.json')==read(pin)['plan']
    item=plan['item']
    d,v=item['case']['pair'],item['case']['evaluated_video']
    _,target,md,ids,obs,base,_,_=load_unit(d,v,item['parent'])
    y=truth(md,target,v)
    feedback=dest/'evidence.json'
    assert plan['files'][feedback.name]==file_sha(feedback)
    m=read(feedback)
    _,paths,hashes=verify_upstream(item)
    addresses=read(paths['ORIGINAL'])
    slots={(f,t):i for i,(f,t) in enumerate(obs)}
    scores=defaultdict(Counter)
    audit=defaultdict(Counter)
    for r in m['rows']:
        if r['route']!='ROI':
            continue
        e=addresses[r['i']]
        q,i=ids[e['query_id']],slots[e['frame_id'],e['track_id']]
        yes=bool(y[q,i])
        previous=r['source']>.5
        for mode,p in r['forecasts'].items():
            k=mode,r['polarity']
            s=scores[k]
            s.update(n=1,brier=(p-yes)**2,fix=int((p>.5)==yes and previous!=yes),
                     harm=int((p>.5)!=yes and previous==yes))
    for r in m['audits']:
        e=addresses[r['i']]
        q,i=ids[e['query_id']],slots[e['frame_id'],e['track_id']]
        label=bool(y[q,i])
        scores_to_compare=dict(r['forecasts'], PIXEL=r['local'])
        for mode,p in scores_to_compare.items():
            a=audit[mode,r['polarity']]
            a.update(n=1,brier=(p-r['local'])**2,gt_brier=(p-label)**2,right=int((p>.5)==label))
            if mode!='PIXEL':
                a.update(weight=r['weights'][mode])
    review=[]
    queries=read(Path(item['case']['temporal_queries']))['queries']
    q_groups=qualifiers([a['query_text'] for a in queries])
    for t in read(pin)['tasks']:
        arm=t['method']
        mask_path=Path(t['folder'])
        assert file_sha(mask_path/'predictions_seal.json')==read(pin)['masks'][arm]
        predicted=mask_from_seal(mask_path,md)
        for k,ix in q_groups.items():
            old,new,lab=base[ix],predicted[ix],y[ix]
            review.append([d,v,arm,k,int((new&lab&~old).sum()),int((old&lab&~new).sum()),
                           int((~old&new&~lab).sum()),int((old&~new&~lab).sum())])
    return d,v,m['counts'],scores,audit,review


def audit_capacity():
    """How often the same reservation rule can buy a pair on the six-way clock."""
    clock=CLOCK/'before_GT.json'
    master=read(clock)
    assert not master['GT_open_attempts'] and len(master['units'])==148
    totals=defaultdict(Counter)
    for name,digest in master['units'].items():
        path=Path(name)
        assert file_sha(path)==digest
        unit=read(path)
        source=Path(unit['journal'])
        assert not unit['GT_open_attempts'] and file_sha(source)==unit['journal_sha']
        by_frame=Counter(r['frame_id'] for r in read(source))
        four=sum(n==4 for n in by_frame.values())
        pairs=four//4
        totals[unit['direction']].update(videos=1,calls=sum(by_frame.values()),batches=len(by_frame),
                                         four=four,audits=pairs,videos_with_audit=int(pairs>0))
    assert sum(s['calls'] for s in totals.values())==14038
    return dict(clock=file_sha(clock),directions={d:dict(t) for d,t in sorted(totals.items())})


def report():
    path=OUT/'before_GT.json'
    seal=read(path)
    assert seal['plans']==file_sha(OUT/'registered.json') and not seal['gt']
    official=official_part(path,OUT/'official.json')
    start=perf_counter()
    with ProcessPoolExecutor(8) as pool:
        diagnostics=list(pool.map(offline,seal['units'].items()))
    results={}
    table_rows=[]
    effects=[]
    videos=[]
    anatomy=[]
    direct=[]
    proxy=[]
    costs=[]
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50','FN50')
    for d in SIDES:
        units=[read(Path(p)/'sealed.json') for p in seal['units'] if Path(p).parent.name==d]
        references=[t for x in units for t in x['refs']]
        rows={}
        for arm in REFERENCES+MODES+MATCH:
            tasks=[t for t in references+seal['tasks'] if t['pair']==d and t['method']==arm]
            assert len(tasks)==4
            r=result(tasks)
            rows[arm]=r
            table_rows.append([d,arm,*[r[k] for k in metrics]])
            for t in tasks:
                s=result([t])
                videos.append([d,t['video'],arm,*[s[k] for k in ('HOTA','DetA','AssA')]])
        for mode in MATCH:
            parent='ORIGINAL' if mode==MATCH[0] else 'ADAPT'
            assert rows[mode]['rows']==rows[parent]['rows']
        results[d]=rows
        effects.append([d,*[rows['ADAPT']['HOTA']-rows[k]['HOTA'] for k in ('RAW','FIXED','ORIGINAL')],
                        rows[MATCH[0]]['HOTA']-rows['ORIGINAL']['HOTA'],
                        rows['ADAPT']['HOTA']-rows[MATCH[1]]['HOTA']])
        outcome,forecast=defaultdict(Counter),defaultdict(Counter)
        for dd,v,receipt,x,a,review in diagnostics:
            if dd==d:
                charges=receipt['PIXEL_WITH_ROI']
                costs.append([d,v,receipt['ROI']+charges,charges,receipt['WITHHELD'],receipt['ROI']+2*charges,
                              *[read(OUT/d/v/m/'complete.json')['wall'] for m in MODES]])
                anatomy.extend(review)
                for key,tot in x.items():
                    outcome[key].update(tot)
                for key,tot in a.items():
                    forecast[key].update(tot)
        direct.extend([d,*k,t['n'],t['fix'],t['harm'],t['fix']-t['harm'],t['brier']/t['n']]
                      for k,t in sorted(outcome.items()))
        proxy.extend([d,*k,t['n'],t['brier']/t['n'],t['gt_brier']/t['n'],t['right'],
                      t['weight']/t['n'] if k[0]!='PIXEL' else None] for k,t in sorted(forecast.items()))
    gate=all(min(row[1:3])>0 and row[3]>=.5 for row in effects)
    capacity=audit_capacity()
    assert sum(capacity['directions'][d]['audits'] for d in SIDES)==read(OUT/'registered.json')['audits']
    out=dict(results=results,effects=effects,by_video=videos,qualifier_changes=anatomy,paid_decisions=direct,
             held_out_proxy=proxy,cost=costs,full_clock_capacity=capacity,passed=gate,gt=0,teacher_new=0,source=file_sha(path),
             kept_seals={p:h for p,h in seal['units'].items()},replay_wall=seal['wall'],official=official['official'],
             report_wall=perf_counter()-start)
    atomic_json(PUBLIC/(NAME+'.json'),out)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 同费局部复核能否校准共享全景',
        f'两方向各四个 KITTI 开发视频，固定 10,456 个原名额。递归准入{"通过" if gate else "未通过"}。'
        '三新臂购买相同实际回答。保持既有学生和固定候选。',
        table(['方向','方法',*metrics],table_rows),
        table(['方向','ADAPT−RAW','ADAPT−FIXED','ADAPT−ORIGINAL',
               '原人数下 ADAPT 排序差','ADAPT 人数下 ADAPT 排序差'],effects),
        table(['方向','视频','方法','HOTA','DetA','AssA'],videos),
        table(['方向','方法','源/全景票','普通付费槽','纠正','破坏','净纠正','GT Brier'],direct),
        table(['方向','核验前预报','源/全景票','局部复核','局部软答 Brier','复核点 GT Brier','复核点判对','平均全景权重'],
              [[*r[:-1],r[-1] if r[-1] is not None else '—'] for r in proxy]),
        table(['方向','视频','全景请求','像素复核请求','放弃的旧地址','实际逻辑总数',
               'RAW CPU 秒','FIXED CPU 秒','ADAPT CPU 秒'],costs),
        table(['方向','全范围单元','原请求','付费帧','四问帧','可安排局部复核','可执行复核的单元'],[
            [d,*[x[k] for k in ('videos','calls','batches','four','audits','videos_with_audit')]]
            for d,x in capacity['directions'].items()]),
        '上表后三项在全 148 单元只做原预算容量复算，C1/C3/C4/C6 没有产生新预测或成对问答。',
        table(['方向','视频','办法','表达切面','恢复真匹配','丢失真匹配','新增误选','消除误选'],anatomy),
        '0/1 指冻结源与全景概率是否严格超过 .5。所有局部复核预报在该批反馈更新前锁定。'
        '回放生成 GT 打开为零，先封存再官方评测及一对一匹配诊断。'
        '此前物理前向复用，新增 Qwen/GPU 调用为零。观看同帧同对象的两种输入可能产生相关错误。',
        '[预登记](face_foveal_audit_protocol_20261202.md) · [完整机器表](face_foveal_audit_20261202.json)',
    ])+'\n')
    print('official foveal replay effects',effects,'passed',gate,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('contract','prepare','decode','report'))
    stage=parser.parse_args().stage
    globals()[stage]()
