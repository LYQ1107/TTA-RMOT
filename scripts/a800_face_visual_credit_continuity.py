"""Rank the sealed visual-credit roster with causal probabilities and fixed-size continuity."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_visual_credit_scene as scene
from scripts.a800_face_measurement_tables import table

NAME='face_visual_credit_continuity_20261203'
OUT=scene.OUT.with_name(NAME)
read,write,sha,gaze,face=scene.read,scene.write,scene.sha,scene.gaze,scene.face
stored,credit=scene.stored,scene.credit
ARMS=('POST_AT_FORMAL','STAY_AT_FORMAL','SHAM_AT_FORMAL','STAY_NATIVE')
REFS=('FORMAL','SCENE_ORIGINAL_LOCK','OURS_AT_FORMAL','FORMAL_AT_OURS')
BAND=.10


def continuity(obs, nominal, p, signs, locks, eligible, sham=False):
    """One uncertainty-bounded membership exchange per query and frame."""
    result=nominal.copy()
    previous={}
    last=None
    stats=Counter()
    for frame,cols in gaze.by_frame(obs).items():
        tracks=obs[cols,1]
        past=previous if last==frame-1 else {}
        shared=np.array([i for i,t in enumerate(tracks) if t in past],dtype=int)
        member=np.zeros((len(eligible),len(cols)),bool)
        if len(shared):
            member[:,shared]=np.stack([past[tracks[i]] for i in shared],axis=1)
            if sham:
                order=shared[np.argsort(tracks[shared],kind='stable')]
                member[:,order]=np.roll(member[:,order],1,axis=1)
        initial=nominal[:,cols]
        free=~locks[:,cols]
        entering=member & ~initial & free
        leaving=~member & initial & free
        for q in np.flatnonzero(eligible & entering.any(1) & leaving.any(1)):
            stay,drop=np.flatnonzero(entering[q]),np.flatnonzero(leaving[q])
            a,b=cols[stay],cols[drop]
            gap=np.abs(p[q,a][:,None]-p[q,b][None,:])
            ok=(signs[q,a][:,None]==signs[q,b][None,:]) & (gap<=BAND)
            i,j=np.where(ok)
            if len(i):
                j0=np.lexsort((tracks[drop[j]],tracks[stay[i]],gap[i,j]))[0]
                result[q,a[i[j0]]],result[q,b[j[j0]]]=True,False
                stats['exchanges']+=1
            stats['available_exchanges']+=len(i)
        current=result[:,cols]
        np.testing.assert_array_equal(initial.sum(1),current.sum(1))
        np.testing.assert_array_equal(initial[~free],current[~free])
        previous=dict(zip(tracks,current.T,strict=True))
        last=frame
    return result,dict(stats)


def contract():
    obs=np.array([[1,8],[1,9],[2,8],[2,9],[4,8],[4,9]])
    original=np.array([[True,False,False,True,False,True]])
    prob=np.array([[.53,.51,.51,.53,.51,.53]])
    zero=np.zeros_like(original,dtype=np.int8)
    unlocked=np.zeros_like(original)
    enabled=np.array([True])
    a,info=continuity(obs,original,prob,zero,unlocked,enabled)
    np.testing.assert_array_equal(a,[[True,False,True,False,False,True]])
    assert info['exchanges']==1
    np.testing.assert_array_equal(continuity(obs[:4],original[:,:4],prob[:,:4],zero[:,:4],
                                             unlocked[:,:4],enabled)[0],a[:,:4])
    np.testing.assert_array_equal(continuity(obs,original,prob,zero,unlocked,enabled,sham=True)[0],original)
    locked=unlocked.copy()
    locked[0,2]=True
    np.testing.assert_array_equal(continuity(obs,original,prob,zero,locked,enabled)[0],original)
    different=zero.copy()
    different[0,2]=1
    np.testing.assert_array_equal(continuity(obs,original,prob,different,unlocked,enabled)[0],original)
    large_gap=prob.copy()
    large_gap[0,2]=0.2
    np.testing.assert_array_equal(continuity(obs,original,large_gap,zero,unlocked,enabled)[0],original)
    print('PASS exact counts, query/track constraints, paid identity, gap reset, sham and causal prefix',flush=True)


class RecordProbability:
    def emit(self, margin, prediction):
        result=super().emit(margin,prediction)
        self.readouts['CAUSAL_PROBABILITY']=prediction.astype(np.float32)
        return result


class CreditPosterior(RecordProbability,credit.CreditGaze):
    pass


def replay(card,context,root,ledger,cutoff=None):
    root.mkdir(parents=True,exist_ok=True)
    c=card['unit']['case']
    _,_,meta,_,args=context
    states={}
    agent=[]
    def make(*args0):
        ranker=CreditPosterior(*args0,reader=gaze.Reader(c),dest=root,tag='F25',mode='FEEDBACK',
                               video=c['evaluated_video'],arm='REDIRECT',**args)
        agent.append(ranker)
        return ranker
    _,fresh,stats=gaze.stream(c,None,root,journal=ledger,cutoff=cutoff,ranker_class=make,
                             feature_root=gaze.INPUT/'student'/c['pair'],external_budget=False,extra_readouts=states)
    assert not fresh
    a,=agent
    local=[r for r in ledger if cutoff is None or r['frame_id']<=cutoff]
    assert len(local)==stats['actual_calls']
    mask=face.masks(c,meta,local,states,a,cutoff)
    return mask,states['CAUSAL_PROBABILITY'],a.charges


def alias(row):
    tasks=row['tasks']
    return dict(FORMAL=tasks['FORMAL'],SCENE_ORIGINAL_LOCK=tasks['SCENE_ORIGINAL_LOCK'],
                OURS_AT_FORMAL=tasks['OURS_AT_FORMAL'],FORMAL_AT_OURS=tasks['FORMAL_AT_OURS'],
                POST_AT_FORMAL=tasks['OURS_AT_FORMAL'],STAY_AT_FORMAL=tasks['OURS_AT_FORMAL'],
                SHAM_AT_FORMAL=tasks['OURS_AT_FORMAL'],STAY_NATIVE=tasks['SCENE_ORIGINAL_LOCK'])


def one(job):
    import torch
    torch.set_num_threads(1)
    guard=gaze.generation_guard()
    key,scene_pin,inputs=job
    d,v=key.split('/')
    root=OUT/'units'/key
    marker=root/'sealed.json'
    if marker.exists():
        previous=read(marker)
        assert previous['parent_pin']==scene_pin and not previous['GT_open_attempts']
        for t in previous['tasks'].values():
            stored.check_mask(Path(t['folder']))
        return str(marker),sha(marker)
    start=perf_counter()
    scene_path=scene.OUT/'units'/key/'sealed.json'
    assert sha(scene_path)==scene_pin
    saved=read(scene_path)
    assert not saved['GT_open_attempts'] and saved['repeat_official_bit_exact']
    if not saved['extra']:
        root.mkdir(parents=True,exist_ok=True)
        write(marker,dict(tasks=alias(saved),parent_pin=scene_pin,GT_open_attempts=len(guard),teacher_calls=0,
                          stats={},ledger_cost=saved['budget'],extra=0,seconds=0))
        return str(marker),sha(marker)
    card=inputs['card']
    context=credit.input_for(card)
    baseline,original,meta,obs,_=context
    source=scene.scene.workflow.sports.native_scores(d,v,meta)
    raw_source=Path(inputs['outcomes']['REDIRECT']['path'])
    assert sha(raw_source)==inputs['outcomes']['REDIRECT']['pin']
    prior=read(raw_source)
    for n,pin in prior['files'].items():
        assert sha(raw_source.parent/n)==pin
    assert not prior['GT_open_attempts'] and prior['bonuses']==saved['extra']
    ledger=read(raw_source.parent/'actions.json')
    claims=read(raw_source.parent/'credits.json')
    assert all(not r['cache_hit'] and max(r['causal_frames'])<=r['frame_id'] for r in ledger)
    cid=int((obs[0,0]+obs[-1,0])//2)
    early=obs[:,0]<=cid
    mask,live,actual=replay(card,context,root/'replay',ledger)
    p_mask,p_live,p_actual=replay(card,context,root/'prefix',ledger,cutoff=cid)
    np.testing.assert_array_equal(mask[:,early],p_mask)
    np.testing.assert_array_equal(live[:,early],p_live[:,early])
    assert actual==claims and p_actual==[r for r in claims if r['frame']<=cid]
    prev_task=next(t for t in prior['tasks'] if t['method']=='REDIRECT')
    np.testing.assert_array_equal(mask,scene.read_decision(prev_task,meta))

    official=Path(inputs['formal'])
    assert sha(official)==inputs['formal_pin']
    official=read(official)
    raw_formal=gaze.mask_from_seal(Path(baseline['task']['folder']),meta)
    known={a:scene.read_decision(saved['tasks'][a],meta) for a in REFS}
    ids={q['expression_id']:i for i,q in enumerate(meta['episodes'])}
    text=[q['query_text'] for q in meta['episodes']]
    rules=scene.scene.parsed(text)
    assert list(rules)==official['scope']
    generic=[scene.scene.workflow.describe(t) for t in text]
    enabled=np.array([not g or g-scene.scene.workflow.SPORTS!={'player'} for g in generic])
    c=scene.scene.chroma.Reader(dict(target='SportsMOT',evaluated_video=v))
    assert np.array_equal(c.obs,obs) and c.sha==official['evidence'] and (c.times[c.index]<=obs[:,0]).all()
    saved_paid,events=scene.fair.history(original,ids)
    fixed=scene.scene.workflow.sports.direct_cells(obs,len(ids),saved_paid)
    locks=scene.scene.workflow.sports.direct_cells(obs,len(ids),scene.fair.history(ledger,ids)[0])|fixed
    cues=scene.scene.replay(obs,raw_formal,fixed,source,c.hist,c.index,c.times[c.index],events,rules,include_signs=True)
    signs=cues[3]
    np.testing.assert_array_equal(cues[0]['SCENE_SET'],known['FORMAL'])
    np.testing.assert_array_equal(scene.apply_scene(mask,fixed,signs),known['SCENE_ORIGINAL_LOCK'])
    order=scene.fair.score_order(live,known['SCENE_ORIGINAL_LOCK'],signs,obs)
    frozen=scene.fair.score_order(source,known['SCENE_ORIGINAL_LOCK'],signs,obs)
    project=scene.fair.project_framewise
    post=project(order,known['FORMAL'],obs)
    np.testing.assert_array_equal(project(order,known['SCENE_ORIGINAL_LOCK'],obs),known['SCENE_ORIGINAL_LOCK'])
    np.testing.assert_array_equal(project(frozen,known['FORMAL'],obs),known['OURS_AT_FORMAL'])
    fixed_stay,fstats=continuity(obs,post,live,signs,locks,enabled)
    sham,shstats=continuity(obs,post,live,signs,locks,enabled,sham=True)
    native,nstats=continuity(obs,known['SCENE_ORIGINAL_LOCK'],live,signs,locks,enabled)
    p_stay,_=continuity(obs[early],post[:,early],p_live[:,early],signs[:,early],locks[:,early],enabled)
    np.testing.assert_array_equal(fixed_stay[:,early],p_stay)
    np.testing.assert_array_equal(fixed_stay[~enabled],post[~enabled])
    np.testing.assert_array_equal(native[~enabled],known['SCENE_ORIGINAL_LOCK'][~enabled])
    for cols in gaze.by_frame(obs).values():
        for res in (post,fixed_stay,sham):
            np.testing.assert_array_equal(res[:,cols].sum(1),known['FORMAL'][:,cols].sum(1))
        np.testing.assert_array_equal(native[:,cols].sum(1),known['SCENE_ORIGINAL_LOCK'][:,cols].sum(1))
    tasks={a:saved['tasks'][a] for a in REFS}
    cache=[(known[a],t) for a,t in tasks.items()]
    for name,new in zip(ARMS,(post,fixed_stay,sham,native),strict=True):
        alias_task=next((t for a,t in cache if np.array_equal(a,new)),None)
        task=alias_task or stored.save_mask(root/name,meta,new.ravel(),card,name,baseline['task'])
        tasks[name]=task
        cache.append((new,task))
    assert not guard
    write(marker,dict(tasks=tasks,parent_pin=scene_pin,ledger=prior['files']['actions.json'],
                      GT_open_attempts=0,teacher_calls=0,
                      stats=dict(STAY_AT_FORMAL=fstats,SHAM_AT_FORMAL=shstats,STAY_NATIVE=nstats),
                      ledger_cost=saved['budget'],extra=saved['extra'],seconds=perf_counter()-start))
    print(key,'fixed swaps',fstats.get('exchanges',0),'native swaps',nstats.get('exchanges',0),flush=True)
    return str(marker),sha(marker)


def generate():
    guard=gaze.generation_guard()
    contract()
    origin=scene.OUT/'before_GT.json'
    z=read(origin)
    assert not z['GT_open_attempts'] and len(z['units'])==90
    assert z['plan']==sha(scene.OUT/'plan.json')
    cards=read(scene.OUT/'plan.json')['cards']
    jobs=[]
    for name,pin in z['units'].items():
        path=Path(name)
        key=str(path.parent.relative_to(scene.OUT/'units'))
        assert key in cards
        jobs.append((key,pin,cards[key]))
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        sealed=dict(pool.map(one,sorted(jobs)))
    assert not guard and len(sealed)==90
    write(OUT/'before_GT.json',dict(units=sealed,GT_open_attempts=0,new_teacher_calls=0,
                                    parent={str(origin):sha(origin)},generation_wall=perf_counter()-started))
    print('sealed fixed-count continuity',len(sealed),'units',flush=True)


def archived_metric(task,scratch,hashes):
    root=Path(task['folder'])
    receipt=root/'official_metrics.json'
    if not (root/'packed.json').is_file():
        return task
    if str(receipt) not in hashes:
        return stored.rehydrate(task,scratch)
    assert sha(receipt)==hashes[str(receipt)]
    meta=read(receipt)
    assert meta['packed_sha']==sha(root/'packed.json')
    zipped=root/'official_detailed.csv.gz'
    assert sha(zipped)==meta['compressed_sha']
    raw=gzip.decompress(zipped.read_bytes())
    assert sha256(raw).hexdigest()==meta['detailed_sha']
    dst=scratch/'archived'/task['pair']/task['video']/task['method']
    (dst/'results').mkdir(parents=True,exist_ok=True)
    (dst/'results/pedestrian_detailed.csv').write_bytes(raw)
    write(dst/'official_completion.json',dict(detailed_sha256=meta['detailed_sha']))
    write(dst/'predictions_seal.json',dict(prediction_rows=sum(row['rows'] for row in read(root/'packed.json')['episodes'])))
    return dict(task,folder=str(dst))


def summarize(all_units,files,leave_pilot):
    results={}
    comparisons=[(name,'FORMAL') for name in ARMS]
    comparisons += [('POST_AT_FORMAL','OURS_AT_FORMAL'),('STAY_AT_FORMAL','POST_AT_FORMAL'),
                    ('STAY_AT_FORMAL','SHAM_AT_FORMAL'),('STAY_NATIVE','SCENE_ORIGINAL_LOCK')]
    for d in ('C3','C4'):
        cases={k.split('/')[1]:z for k,z in all_units.items()
               if k.startswith(d+'/') and not (leave_pilot and k.endswith('/'+scene.PILOT))}
        assert len(cases)==(44 if leave_pilot else 45)
        arm_stats,weights={},{}
        max_exact=0
        for m in (*REFS,*ARMS):
            arm_stats[m],weights[m],e=face.result([files[z['tasks'][m]['folder']] for z in cases.values()])
            max_exact=max(e,max_exact)
        totals={}
        for a in ARMS[1:]:
            b=Counter()
            for z in cases.values():
                b.update(z['stats'].get(a,{}))
            totals[a]=dict(b)
        results[d]=dict(metrics=arm_stats,bootstrap=stored.cluster(weights,arm_stats,comparisons),
                        volume=len(cases),exchange=totals,max_exact_recomputation_error=max_exact)
    return results


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    source=OUT/'before_GT.json'
    z=read(source)
    assert not z['GT_open_attempts'] and not z['new_teacher_calls'] and len(z['units'])==90
    assert all(sha(Path(f))==v for f,v in z['parent'].items())
    rows={}
    for a,h in z['units'].items():
        f=Path(a)
        unit=read(f)
        assert sha(f)==h and not unit['GT_open_attempts']
        for t in unit['tasks'].values():
            stored.check_mask(Path(t['folder']))
        rows[str(f.parent.relative_to(OUT/'units'))]=unit
    source_report=face.PUBLIC/(scene.NAME+'.json')
    cached=read(source_report)
    hashes=cached['csv_archive']
    refs={t['folder']:t for r in rows.values() for t in r['tasks'].values()}
    with TemporaryDirectory(prefix='tta-credit-continuity-',dir='/dev/shm') as temp:
        scratch=Path(temp)
        paths={k:archived_metric(t,scratch,hashes) for k,t in refs.items()}
        pending=[t for t in paths.values() if not (Path(t['folder'])/'official_completion.json').exists()]
        done=evaluate_many(pending,max_workers=16,use_cache=False) if pending else {'evaluated':0}
        csv={}
        for task in pending:
            key=next(k for k,t in paths.items() if t==task)
            p=stored.compact_official(task,refs[key])
            if p:
                csv[p[0]]=p[1]
        panels=dict(FULL45=summarize(rows,paths,False),HOLDOUT44=summarize(rows,paths,True))
    judgement={}
    for panel,stats in panels.items():
        judgement[panel]={}
        for d,r in stats.items():
            m=r['metrics']
            a,b,c=m['STAY_AT_FORMAL'],m['FORMAL'],m['STAY_NATIVE']
            gate=dict(fixed=a['HOTA']>b['HOTA'],native=c['HOTA']-b['HOTA']>=.20)
            if d=='C4':
                gate.update(posterior=a['HOTA']>m['POST_AT_FORMAL']['HOTA'],
                            sham=a['HOTA']>m['SHAM_AT_FORMAL']['HOTA'],association=a['AssA']>b['AssA'])
            judgement[panel][d]=gate
    passed=all(all(all(m.values()) for m in p.values()) for p in judgement.values())
    dest=face.PUBLIC/NAME
    data=dict(panels=panels,gate=judgement,passed=passed,csv_archive=csv,official=done,
              sealed={str(source):sha(source)},comparison_source={str(source_report):sha(source_report)},
              GT_open_attempts=0,new_teacher_calls=0,GPU_hours=0,generation_seconds=z['generation_wall'])
    write(dest.with_suffix('.json'),data)
    doc=['# SportsMOT 固定人数排序与因果连续性',
         f"验收门槛{'通过' if passed else '未通过'}。每帧与每表达的两种人数来源全部通过精确计数检查。"]
    for panel,u in panels.items():
        doc.extend([f'## {panel}',table(['方向','读出','HOTA','DetA','AssA','IDF1'],
           [[d,a,*(x[k] for k in ('HOTA','DetA','AssA','IDF1'))] for d,res in u.items() for a,x in res['metrics'].items()]),
           table(['方向','比较','配对 95% 区间'],[
              [d,a,f'[{lo:+.3f}, {hi:+.3f}]'] for d,res in u.items() for a,(lo,hi) in res['bootstrap']['intervals'].items()]),
           table(['方向','方法','实际交换'],[
              [d,a,r.get('exchanges',0)] for d,res in u.items() for a,r in res['exchange'].items()])])
    doc.extend([f"CPU 回放和位图封存墙钟 {z['generation_wall']:.2f} 秒。继承可恢复的实际问答与视觉预算。新教师调用 0，生成 GT 打开 0。",
                '原概率流与遮罩复现均通过，同 ID 连续性优化和错配对照均保持同一名单人数和确定性问答保护。',
                '[预注册](face_visual_credit_continuity_20261203_PROTOCOL.md) · [机器结果](face_visual_credit_continuity_20261203.json)'])
    dest.with_suffix('.md').write_text('\n\n'.join(doc)+'\n')
    print(judgement,passed,flush=True)


if __name__ == '__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().action]()
