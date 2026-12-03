"""Apply the current SportsMOT jersey decoder to the released-credit answer tapes."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from scripts import a800_face_sports_uniform_fair as fair
from scripts import a800_face_sports_uniform_partition as scene
from scripts import a800_face_visual_credit_validation as stored
from scripts.a800_face_measurement_tables import table

NAME = 'face_visual_credit_scene_20261203'
OUT = stored.OUT.with_name(NAME)
gaze, face, read, write, sha = stored.gaze, stored.face, stored.read, stored.write, stored.sha
credit = stored.credit
PILOT = stored.PILOT
ARMS = ('SCENE_LOW','SCENE_CREDIT','SCENE_ORIGINAL_LOCK','OURS_AT_FORMAL','FORMAL_AT_OURS')


def apply_scene(mask, fixed, signs):
    return np.where(~fixed & (signs != 0), signs > 0, mask)


def contract():
    scene.contract()
    pred = np.array([[False, False, True, True, True]])
    signs = np.array([[1, 1, -1, 0, -1]])
    fixed = np.array([[True, False, False, False, True]])
    np.testing.assert_array_equal(apply_scene(pred,fixed,signs), [[False,True,False,True,True]])
    print('PASS unchanged paid cells, sign abstention and forced relative jersey observations',flush=True)


def input_cards():
    validation=stored.checked_units(stored.OUT/'before_GT.json')
    holdout=stored.sports_tasks()
    pilot_seal=stored.checked_units(stored.PRIOR/'before_GT.json')
    original=read(scene.OUT/'before_GT.json')
    assert not original['GT_open_attempts'] and len(original['units']) == 90
    stored_cards=read(stored.OUT/'plan.json')['cards']
    pilot_cards=read(stored.PRIOR/'plan.json')['cards']
    plan={}
    for p,pin in original['units'].items():
        root=Path(p)
        d,v=root.parent.name,root.name
        key=f'{d}/{v}'
        is_pilot=v == PILOT
        card=(pilot_cards if is_pilot else stored_cards)[key]
        outcomes={}
        for arm in credit.MODES:
            base=stored.PRIOR if is_pilot else stored.OUT
            path=base/'units'/arm/key/'sealed.json'
            if not card['planned_saving']:
                path=base/'units'/'RESCALE'/key/'sealed.json'
            master=pilot_seal if is_pilot else validation
            assert str(path) in master['units']
            outcomes[arm]={'path':str(path),'pin':master['units'][str(path)]}
        assert is_pilot or key in holdout
        plan[key]=dict(formal=str(root/'sealed.json'),formal_pin=pin,card=card,outcomes=outcomes)
    assert len(plan)==90 and set(k for k in plan if not k.endswith('/'+PILOT))==set(holdout)
    return plan


def register():
    guard=gaze.generation_guard()
    contract()
    cards=input_cards()
    original_fair=fair.OUT/'before_GT.json'
    known=read(original_fair)
    assert len(known['units'])==90 and not known['GT_open_attempts']
    for key,job in cards.items():
        path=fair.OUT/'units'/key
        job['fair']=str(path/'sealed.json')
        job['fair_pin']=known['units'][str(path)]
    assert not guard
    write(OUT/'plan.json',dict(cards=cards,GT_open_attempts=0,coverage=90,
                               sealed_fair={str(original_fair):sha(original_fair)}))
    print('fixed original photographs and frozen answer tapes',len(cards),'direction-video units',flush=True)


def read_decision(p,meta):
    root=Path(p['folder'])
    if (root/'packed.json').is_file():
        return stored.unpack(root).reshape(len(meta['episodes']),-1)
    return gaze.mask_from_seal(root,meta)


def arm_input(entry,name,meta,archive):
    path=Path(entry['outcomes'][name]['path'])
    assert sha(path)==entry['outcomes'][name]['pin']
    r=read(path)
    assert not r['GT_open_attempts'] and r['cost']['tokens']<=r['budget']
    folder=path.parent
    task=next(t for t in r['tasks'] if t['method']==name)
    if r['unchanged']:
        book=archive
    else:
        for key,pin in r['files'].items():
            assert sha(folder/key)==pin
        book=read(folder/'actions.json')
        assert len(book)==r['cost']['calls']
    assert all(not t['cache_hit'] and max(t['causal_frames'])<=t['frame_id'] for t in book)
    return read_decision(task,meta),book,r


def one(item):
    guard=gaze.generation_guard()
    key,z=item
    d,v=key.split('/')
    target='SportsMOT'
    root=OUT/'units'/key
    marker=root/'sealed.json'
    if marker.is_file():
        r=read(marker)
        assert not r['GT_open_attempts'] and r['formal_pin']==z['formal_pin']
        for t in r['tasks'].values():
            stored.check_mask(Path(t['folder']))
        return str(marker),sha(marker)
    started=perf_counter()
    f=Path(z['formal'])
    assert sha(f)==z['formal_pin']
    formal=read(f)
    assert formal['parent_sha']==z['card']['baseline_sha'] and not formal['GT_open_attempts']
    form_task=formal['arms']['SCENE_SET']['task'] or formal['parent']
    ctrl=Path(z['fair'])
    assert sha(ctrl)==z['fair_pin']
    fairness=read(ctrl)
    assert not fairness['GT_open_attempts'] and fairness['primary']==z['formal_pin']
    meta=gaze.subset_metadata(target,v)
    obs=np.asarray(meta['videos'][v]['observations'])
    rules=scene.parsed([e['query_text'] for e in meta['episodes']])
    assert list(rules)==formal['scope']
    source=scene.workflow.sports.native_scores(d,v,meta)
    ids={r['expression_id']:i for i,r in enumerate(meta['episodes'])}
    reader=scene.chroma.Reader(dict(target=target,evaluated_video=v))
    assert reader.sha==formal['evidence'] and np.array_equal(reader.obs,obs)
    times=reader.times[reader.index]
    assert np.all(times<=obs[:,0])
    parent=read(Path(z['card']['baseline']))
    book_path=Path(parent['book'])
    assert sha(book_path)==parent['answers_sha']
    original=read(book_path)
    base=gaze.mask_from_seal(Path(formal['parent']['folder']),meta)
    actual=gaze.mask_from_seal(Path(form_task['folder']),meta)
    paid,events=fair.history(original,ids)
    fixed=scene.workflow.sports.direct_cells(obs,len(ids),paid)
    controls,_,_,signs=scene.replay(obs,base,fixed,source,reader.hist,reader.index,times,events,rules,include_signs=True)
    np.testing.assert_array_equal(controls['SCENE_SET'],actual)
    np.testing.assert_array_equal(apply_scene(base,fixed,signs),actual)
    prefix=obs[:,0]<=int((obs[0,0]+obs[-1,0])//2)
    truncated=scene.replay(obs[prefix],base[:,prefix],fixed[:,prefix],source[:,prefix],reader.hist,reader.index[prefix],
                           times[prefix],events,rules,include_signs=True)
    np.testing.assert_array_equal(signs[:,prefix],truncated[3])
    low,low_events,low_receipt=arm_input(z,'RESCALE',meta,original)
    released,release_events,receipt=arm_input(z,'REDIRECT',meta,original)
    low_fixed=scene.workflow.sports.direct_cells(obs,len(ids),fair.history(low_events,ids)[0])
    release_fixed=scene.workflow.sports.direct_cells(obs,len(ids),fair.history(release_events,ids)[0])
    booked=[(r['frame_id'],r['query_id'],r['track_id']) for r in original]
    booked_set=set(booked)
    assert len(booked)==len(booked_set)
    assert [(r['frame_id'],r['query_id'],r['track_id']) for r in low_events]==booked
    requested=[(r['frame_id'],r['query_id'],r['track_id']) for r in release_events]
    assert [r for r in requested if r in booked_set]==booked
    low_out=apply_scene(low,low_fixed,signs)
    release_out=apply_scene(released,release_fixed,signs)
    preferred=apply_scene(released,fixed,signs)
    formal_order=fair.score_order(source,actual,signs,obs)
    release_order=fair.score_order(source,preferred,signs,obs)
    project=fair.project_framewise
    np.testing.assert_array_equal(project(formal_order,actual,obs),actual)
    np.testing.assert_array_equal(project(release_order,preferred,obs),preferred)
    candidate=(low_out,release_out,preferred,project(release_order,actual,obs),project(formal_order,preferred,obs))
    maps=dict(zip(ARMS,candidate,strict=True))
    tasks={'FORMAL':form_task}
    evaluated=[(actual,form_task)]
    for name,prediction in maps.items():
        same=next((task for mask,task in evaluated if np.array_equal(mask,prediction)),None)
        task=same or stored.save_mask(root/name,meta,prediction.ravel(),z['card'],name,form_task)
        evaluated.append((prediction,task))
        tasks[name]=task
    effective=(signs!=0)&(released!=(signs>0))
    covered=release_fixed&~fixed
    uncovered=fixed&~release_fixed
    confusion=effective&covered
    different=effective&(fixed^release_fixed)
    totals=dict(new_protected_rows=int(covered.sum()),new_protected_conflict_rows=int(confusion.sum()),
                lost_protected_rows=int(uncovered.sum()), lost_protected_conflict_rows=int((effective&uncovered).sum()),
                signs_positive=int((signs>0).sum()),signs_negative=int((signs<0).sum()))
    np.testing.assert_array_equal(preferred!=release_out,different)
    assert not guard
    write(marker,dict(tasks=tasks,protection=totals,formal_pin=z['formal_pin'],role=z['outcomes'],
                      budget={'FORMAL':z['card']['baseline_cost'],'SCENE_LOW':low_receipt['cost'],
                              'SCENE_CREDIT':receipt['cost']},extra=receipt.get('bonuses',0),seconds=perf_counter()-started,
                      fair_costs=fairness['costs'],GT_open_attempts=0,repeat_official_bit_exact=True))
    print(key,'actual credit',receipt.get('bonuses',0),'locked conflicts',totals['new_protected_conflict_rows'],flush=True)
    return str(marker),sha(marker)


def generate():
    guard=gaze.generation_guard()
    original=OUT/'plan.json'
    plan=read(original)
    assert not plan['GT_open_attempts']
    started=perf_counter()
    with ProcessPoolExecutor(max_workers=12) as pool:
        done=dict(pool.map(one,sorted(plan['cards'].items())))
    assert not guard and len(done)==90
    write(OUT/'before_GT.json',dict(plan=sha(original),units=done,GT_open_attempts=0,
                                    new_teacher_calls=0,elapsed=perf_counter()-started))
    print('sealed all',len(done),'units',flush=True)


def proposal_rows(row, materialized, video):
    from scripts.a800_face_proxy_risk import truth
    meta=gaze.subset_metadata('SportsMOT',video)
    y=truth(meta,'SportsMOT',video)
    masks={name:gaze.mask_from_seal(Path(materialized[t['folder']]['folder']),meta)
           for name,t in row['tasks'].items() if name in ('FORMAL','SCENE_LOW','SCENE_CREDIT','SCENE_ORIGINAL_LOCK')}
    old=masks['FORMAL']
    return {name:dict(recovered=int((new&~old&y).sum()),lost=int((~new&old&y).sum()),
                      added_unmatched=int((new&~old&~y).sum()),removed_unmatched=int((~new&old&~y).sum()))
            for name,new in masks.items() if name!='FORMAL'}


def point_tables(loaded, shadow, leave_pilot):
    stats={}
    for direction in ('C3','C4'):
        selected={n.split('/')[1]:z for n,z in loaded.items() if n.split('/')[0]==direction
                  and not (leave_pilot and n.endswith('/'+PILOT))}
        assert len(selected)==(44 if leave_pilot else 45)
        metrics,weights={},{}
        errors=[]
        for arm in ('FORMAL',*ARMS):
            metrics[arm],weights[arm],err=face.result([shadow[z['tasks'][arm]['folder']] for z in selected.values()])
            errors.append(err)
        comparisons=[(a,'FORMAL') for a in ARMS]+[('SCENE_ORIGINAL_LOCK','SCENE_CREDIT')]
        model=stored.cluster(weights,metrics,comparisons)
        stats[direction]=dict(metrics=metrics,bootstrap=model,exact_error=max(errors),videos=len(selected))
    return stats


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    p=OUT/'before_GT.json'
    done=read(p)
    assert done['plan']==sha(OUT/'plan.json') and not done['GT_open_attempts']
    assert not done['new_teacher_calls'] and len(done['units'])==90
    sealed={}
    for path,fingerprint in done['units'].items():
        file=Path(path)
        z=read(file)
        assert sha(file)==fingerprint and not z['GT_open_attempts'] and z['repeat_official_bit_exact']
        sealed[str(file.parent.relative_to(OUT/'units'))]=z
    all_assets={t['folder']:t for u in sealed.values() for t in u['tasks'].values()}
    with TemporaryDirectory(prefix='tta-sports-scene-',dir='/dev/shm') as tmp:
        scratch=Path(tmp)
        shadow={key:stored.rehydrate(t,scratch) for key,t in all_assets.items()}
        pending=[r for r in shadow.values() if not (Path(r['folder'])/'official_completion.json').is_file()]
        official=evaluate_many(pending,max_workers=16,use_cache=False) if pending else {'evaluated':0}
        print('TrackEval outputs written',len(pending),flush=True)
        csv_pins={}
        for key,t in shadow.items():
            d=stored.compact_official(t,all_assets[key])
            if d:
                csv_pins[d[0]]=d[1]
        panels=dict(FULL45=point_tables(sealed,shadow,False),HOLDOUT44=point_tables(sealed,shadow,True))
        interpretation=defaultdict(lambda:defaultdict(Counter))
        for key,z in sealed.items():
            d,v=key.split('/')
            for name,values in proposal_rows(z,shadow,v).items():
                interpretation[d][name].update(values)
    budget=defaultdict(lambda:defaultdict(Counter))
    costs=defaultdict(Counter)
    scene_counts=defaultdict(Counter)
    for key,z in sealed.items():
        d,v=key.split('/')
        for name,row in z['budget'].items():
            budget[d][name].update({k:row[k] for k in ('calls','tokens')})
        budget[d]['SCENE_CREDIT']['extras']+=z['extra']
        for view,r in z['fair_costs'].items():
            if view=='P':
                continue
            origin=z['budget']['SCENE_CREDIT']
            costs[d].update({view+'_match_both':int(r['calls']>=origin['calls'] and r['tokens']>=origin['tokens']),
                             view+'_match_visual':int(r['tokens']>=origin['tokens'])})
        scene_counts[d].update(z['protection'])
    assert all(u['SCENE_CREDIT']['tokens']<=u['FORMAL']['tokens'] for u in budget.values())
    gate={name:{d:dict(native=z['metrics']['SCENE_ORIGINAL_LOCK']['HOTA']-z['metrics']['FORMAL']['HOTA']>=.2,
                       fixed=z['metrics']['OURS_AT_FORMAL']['HOTA']>z['metrics']['FORMAL']['HOTA'])
                for d,z in panel.items()} for name,panel in panels.items()}
    passed=all(all(all(x.values()) for x in t.values()) for t in gate.values())
    result=dict(panels=panels,passed=passed,gate=gate,budget=budget,fair_cost_coverage=costs,
                attribution=interpretation,protection=scene_counts,official=official,csv_archive=csv_pins,
                new_teacher_calls=0,GPU_hours=0,GT_open_attempts=0,source={str(p):sha(p)},
                generation_seconds=done['elapsed'])
    dest=face.PUBLIC/NAME
    write(dest.with_suffix('.json'),result)
    details=['# 视觉预算释放与正式队服解码的同范围比较',
             f"晋级门槛{'通过' if passed else '未通过'}。正式预测在 C3/C4 各 45 录像逐行复现。"]
    for name,panel in panels.items():
        details += [f"## {name}",
                    table(['方向','方法','HOTA','DetA','AssA','IDF1'],[
                               [d,a,*(v[k] for k in ('HOTA','DetA','AssA','IDF1'))]
                               for d,r in panel.items() for a,v in r['metrics'].items()]),
                    table(['方向','比较','聚类配对 95% 区间'],[
                               [d,a,f'[{x:+.3f}, {y:+.3f}]'] for d,r in panel.items()
                               for a,(x,y) in r['bootstrap']['intervals'].items()])]
    details += ['## 预算与新证据',
                table(['方向','方法','核验数','视觉位置','新核验'],[
                    [d,a,u['calls'],u['tokens'],u.get('extras',0)] for d,b in budget.items() for a,u in b.items()]),
                table(['方向','原对照','调用次数和视觉位置均覆盖录像数','视觉位置覆盖录像数'],[
                    [d,v,c.get(v+'_match_both',0),c.get(v+'_match_visual',0)] for d,c in costs.items()
                    for v in ('FACE','SINGLE')]),
                table(['方向','方法','恢复真匹配','丢失真匹配','新增无匹配','删除无匹配'],[
                    [d,a,*(m[k] for k in ('recovered','lost','added_unmatched','removed_unmatched'))]
                    for d,u in interpretation.items() for a,m in u.items()]),
                table(['方向','新增保护行','新增保护与队服判断冲突行','失去保护行','失去保护与队服判断冲突行'],[
                    [d,*(v[k] for k in ('new_protected_rows','new_protected_conflict_rows',
                                        'lost_protected_rows','lost_protected_conflict_rows'))] for d,v in scene_counts.items()]),
                f"全部沿用冻结教师已封存的问答。生成 CPU 墙钟 {done['elapsed']:.2f} 秒。"
                '正负行变化使用 IoU 0.5 的固定候选一对一标注。正式 TrackEval 复算差和 SHA 留在机器记录。'
                '原公平对照的双预算覆盖以单录像独立核对，不应用于超出其覆盖的录像。',
                '[登记方案](face_visual_credit_scene_20261203_PROTOCOL.md) · [机器记录](face_visual_credit_scene_20261203.json)']
    dest.with_suffix('.md').write_text('\n\n'.join(details)+'\n')
    print(gate,passed,flush=True)


def diagnose():
    import csv
    import gzip
    from hashlib import sha256
    import io
    from statistics import mean

    dest=face.PUBLIC/NAME
    z=read(dest.with_suffix('.json'))
    before=OUT/'before_GT.json'
    assert sha(before)==z['source'][str(before)]
    manifest=read(before)
    attrs=('HOTA_TP','HOTA_FP','HOTA_FN','AssA')
    methods=('FORMAL','SCENE_ORIGINAL_LOCK','OURS_AT_FORMAL','FORMAL_AT_OURS')
    groups=defaultdict(Counter)
    accum=defaultdict(lambda:np.zeros((4,19)))
    for file,fingerprint in manifest['units'].items():
        f=Path(file)
        assert sha(f)==fingerprint
        run=read(f)
        direction,video=f.parent.relative_to(OUT/'units').parts
        meta=gaze.subset_metadata('SportsMOT',video)
        texts=[e['query_text'] for e in meta['episodes']]
        jersey=scene.parsed(texts)
        families={}
        for i,e in enumerate(meta['episodes']):
            tags=scene.workflow.describe(e['query_text'])
            generic=tags and tags-scene.workflow.SPORTS=={'player'}
            family='JERSEY' if i in jersey else 'GENERIC_PLAYER' if generic else 'OTHER'
            families[video+'+'+e['expression_id']]=family
            groups[direction][family]+=1
        for method in methods:
            task=run['tasks'][method]
            root=Path(task['folder'])
            if (root/'packed.json').exists():
                file=root/'official_metrics.json'
                assert sha(file)==z['csv_archive'][str(file)]
                stamp=read(file)
                compressed=root/'official_detailed.csv.gz'
                assert sha(compressed)==stamp['compressed_sha']
                raw=gzip.decompress(compressed.read_bytes())
                assert sha256(raw).hexdigest()==stamp['detailed_sha']
            else:
                raw=(root/'results/pedestrian_detailed.csv').read_bytes()
                assert sha256(raw).hexdigest()==read(root/'official_completion.json')['detailed_sha256']
            used=set()
            for row in csv.DictReader(io.StringIO(raw.decode())):
                if row['seq']=='COMBINED':
                    continue
                seq=row['seq']
                assert seq in families and seq not in used
                used.add(seq)
                arr=np.array([[float(row[f'{k}___{j}']) for j in range(5,100,5)] for k in attrs])
                arr[3]*=arr[0]
                accum[direction,families[seq],method]+=arr
            assert used==families.keys()
    def score(x):
        tp,fp,fn,a=x
        return dict(HOTA=float(100*np.mean(np.sqrt(a/np.maximum(tp+fp+fn,1)))),
                    DetA=float(100*np.mean(tp/np.maximum(tp+fp+fn,1))),
                    AssA=float(100*np.mean(a/np.maximum(tp,1))))
    values={}
    lines=[]
    archive=face.PUBLIC/'face_latest_count_identity_20261203.json'
    historical=read(archive)
    composition={}
    for direction,arms in historical['metrics'].items():
        base=arms['BASE']['HOTA']
        metrics=z['panels']['FULL45'].get(direction,{}).get('metrics',{})
        new=metrics['SCENE_ORIGINAL_LOCK']['HOTA'] if metrics else base
        if metrics:
            assert abs(base-metrics['FORMAL']['HOTA'])<1e-9
        composition[direction]=dict(formal=base,conditional=new,delta=new-base,
                                    vs_full_single=new-historical['single_box_reference'][direction]['single'])
    composed={k:mean(v[k] for v in composition.values()) for k in composition['C1']}
    for direction,g in sorted(groups.items()):
        values[direction]={}
        primary=z['panels']['FULL45'][direction]['metrics']
        for m in methods:
            total=sum(accum[direction,k,m] for k in g)
            assert abs(score(total)['HOTA']-primary[m]['HOTA'])<1e-9
        for family,n in sorted(g.items()):
            part={m:score(accum[direction,family,m]) for m in methods}
            values[direction][family]=dict(episodes=n,metrics=part)
            b,r=[part[a] for a in ('FORMAL','OURS_AT_FORMAL')]
            lines.append([direction,family,n,b['HOTA'],r['HOTA'],r['HOTA']-b['HOTA'],
                          r['DetA']-b['DetA'],r['AssA']-b['AssA']])
    z.update(query_slices=values,conditional_composition=composition,conditional_macro=composed,
             conditional_historical={str(archive):sha(archive)})
    write(dest.with_suffix('.json'),z)
    prefix='## 固定原人数的表达切面与条件组合'
    text=dest.with_suffix('.md').read_text().split(prefix,1)[0].rstrip()
    notes=[prefix,
           '用已封存的官方逐表达统计按原词表分组，并对每组重新按 TP 聚合。不把分组差值加总为整集差值。',
           table(['方向','表达类型','序列数','正式 HOTA','固定人数 HOTA','HOTA 差','DetA 差','AssA 差'],lines),
           '将新 SportsMOT 原生输出并入原有四方向的条件 DEV 对照。当前正式版、独立验收和双向排序门槛继续采用原登记标准。',
           table(['方向','当前正式 HOTA','条件组合 HOTA','增益','条件组合较历史满额单框'],[
               [d,*r.values()] for d,r in ((*composition.items(),('宏平均',composed)))]),
           f"CPU 逐方向–视频生成秒之和 {sum(read(Path(f))['seconds'] for f in manifest['units']):.2f}。"
           '上表生成墙钟只计恢复后最后一次调用。首次运行的辅助保护断言已按地址核验修正，复用当时封存的单位。']
    dest.with_suffix('.md').write_text(text+'\n\n'+'\n\n'.join(notes)+'\n')
    print(composed,lines,flush=True)


if __name__ == '__main__':
    p=ArgumentParser()
    p.add_argument('action',choices=('contract','register','generate','evaluate','diagnose'))
    globals()[p.parse_args().action]()
