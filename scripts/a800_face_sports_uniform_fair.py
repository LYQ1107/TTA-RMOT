"""Give the exact SportsMOT jersey evidence to the same-budget controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np

from scripts import a800_face_sports_uniform_partition as partition
from scripts import a800_face_visual_budget_dominance as budget
from scripts.a800_face_causal_pareto_counts import project_framewise
from scripts.a800_face_kitti_complementary_side import REPORT as KITTI
from scripts.a800_face_measurement_tables import table

NAME='face_sports_uniform_fair_20261202'
OUT=partition.OUT.with_name(NAME)
REPORT=partition.REPORT.with_name(NAME)
scene=partition.workflow
gaze,read,write,sha=partition.gaze,partition.read,partition.write,partition.sha
SPORTS=partition.SPORTS
OPPONENTS=('FACE_SOFT_KD','FACE_POOLED','SINGLE_SOFT_KD','SINGLE_POOLED')
PAIRED=OPPONENTS[:2]


def history(data,ids,control=False):
    recent=defaultdict(list)
    every=defaultdict(list)
    for a in data:
        r=a['request'] if control else a
        q,t,f=ids[r['query_id']],r['track_id'],r['frame_id']
        y=a['answer']['yes_probability'] if control else a['probability']
        assert max(a['causal_frames'])<=f
        recent[q,t].append((f,y))
        every[f].append((q,t,y))
    return recent,every


def score_order(raw,bits,signs,obs):
    return scene.operational_order(scene.operational_order(raw,signs!=-1,obs),bits,obs)


def one(item):
    guard=gaze.generation_guard()
    entry,primary_pin,kd_pins=item
    d,v=entry['direction'],entry['video']
    root=OUT/'units'/d/v
    mark=root/'sealed.json'
    if mark.exists():
        s=read(mark)
        assert not s['GT_open_attempts'] and s['primary']==primary_pin and s['controls']==kd_pins
        return str(root),sha(mark)
    md=gaze.subset_metadata('SportsMOT',v)
    obs=np.asarray(md['videos'][v]['observations'])
    ids={r['expression_id']:i for i,r in enumerate(md['episodes'])}
    rules=partition.parsed([r['query_text'] for r in md['episodes']])
    path=partition.OUT/'units'/d/v/'sealed.json'
    assert sha(path)==primary_pin
    primary=read(path)
    assert not primary['GT_open_attempts'] and primary['scope']==list(rules)
    raw_task=primary['parent']
    our=primary['arms']['SCENE_SET']['task'] or raw_task
    base=gaze.mask_from_seal(Path(raw_task['folder']),md)
    decoded=gaze.mask_from_seal(Path(our['folder']),md)
    score=scene.sports.native_scores(d,v,md)
    source=budget.independent.OUT/'units'/d/v/'sealed.json'
    assert sha(source)==primary['parent_sha']
    s=read(source)
    book=Path(s['book'])
    assert s['task']['folder']==raw_task['folder'] and sha(book)==s['answers_sha']
    seen,events=history(read(book),ids)
    fixed=scene.sports.direct_cells(obs,len(ids),seen)
    rd=partition.chroma.Reader(dict(target='SportsMOT',evaluated_video=v))
    assert rd.sha==primary['evidence'] and np.array_equal(rd.obs,obs) and (rd.times[rd.index]<=obs[:,0]).all()
    replayed,_,_,signs=partition.replay(obs,base,fixed,score,rd.hist,rd.index,rd.times[rd.index],
                                       events,rules,include_signs=True)
    np.testing.assert_array_equal(decoded,replayed['SCENE_SET'])
    ours=score_order(score,decoded,signs,obs)
    keep=[dict(our,method='P')]
    jobs=[]
    score_pins={}
    costs={'P':dict(calls=entry['main_calls'],tokens=entry['main_tokens'])}

    def seal(name,value):
        destination=root/name
        gaze.seal_mask(destination,md,value.ravel(),target='SportsMOT',model=gaze.PAIRS[d][0],
                       method=name,GT_open_attempts=len(guard))
        gaze.verify_predictions(destination)
        jobs.append(dict(pair=d,video=v,method=name,folder=str(destination)))

    for view,part in entry['views'].items():
        tag=part['tag']
        location=budget.kd.OUT/'units'/tag/d/v
        path=location/'sealed.json'
        assert sha(path)==kd_pins[view]
        row=read(path)
        cfg=row['outputs'][view]
        assert not row['GT_open_attempts'] and cfg['steps']==4800 and cfg['features']==9352
        book=location/view/'answers.json'
        assert sha(book)==cfg['answers_sha']
        observations=read(book)
        timeline,_=history(observations,ids,control=True)
        protection=scene.sports.direct_cells(obs,len(ids),timeline)
        calls=len(observations)
        tokens=sum(a['answer']['visual_tokens'] for a in observations)
        assert (calls,tokens)==tuple(part['options'][tag])
        assert calls>=entry['main_calls'] and tokens>=entry['main_tokens']
        costs[view]=dict(tag=tag,calls=calls,tokens=tokens)
        for t in part['tasks']:
            label=t['method']
            f=Path(t['folder'])
            rival=gaze.mask_from_seal(f,md)
            score_path=f/'causal_scores.npy'
            score_pins[str(score_path)]=sha(score_path)
            order=np.load(score_path,mmap_mode='r')
            np.testing.assert_array_equal(order>0,rival)
            replacement=np.where((signs!=0)&~protection,signs>0,rival)
            np.testing.assert_array_equal(replacement[protection],rival[protection])
            keep.append(dict(t,method=label+'_RAW'))
            if np.array_equal(replacement,rival):
                keep.append(dict(t,method=label))
            else:
                seal(label,replacement)
            if label in PAIRED:
                adjusted=score_order(order,replacement,signs,obs)
                seal('P_AT_'+label,project_framewise(ours,replacement,obs))
                seal(label+'_AT_P',project_framewise(adjusted,decoded,obs))
    assert not guard
    root.mkdir(parents=True,exist_ok=True)
    write(mark,dict(primary=primary_pin,controls=kd_pins,reference=keep,tasks=jobs,GT_open_attempts=0,
                   costs=costs,scope=len(rules),score_pins=score_pins,repeat_primary_bit_exact=True))
    return str(root),sha(mark)


def generate():
    guard=gaze.generation_guard()
    p=partition.OUT/'before_GT.json'
    b=budget.OUT/'before_score.json'
    k=budget.kd.OUT/'before_GT.json'
    primary,assignment,controls=(read(x) for x in (p,b,k))
    assert not any(x['GT_open_attempts'] for x in (primary,assignment,controls))
    assert assignment['opponents']==sha(k) and assignment['primary']==sha(budget.independent.OUT/'before_GT.json')
    jobs=[]
    for r in assignment['units']:
        d,v=r['direction'],r['video']
        if d not in SPORTS:
            continue
        pin=primary['units'][str(partition.OUT/'units'/d/v)]
        opposite={s:controls['units'][str(budget.kd.OUT/'units'/z['tag']/d/v)] for s,z in r['views'].items()}
        jobs.append((r,pin,opposite))
    with ProcessPoolExecutor(10) as pool:
        done=dict(pool.map(one,jobs))
    assert len(done)==90 and not guard
    tasks=[t for root in done for t in read(Path(root)/'sealed.json')['tasks']]
    write(OUT/'before_GT.json',dict(units=done,tasks=tasks,sources={str(x):sha(x) for x in (p,b,k)},GT_open_attempts=0))
    print(len(tasks),'new official sets',flush=True)


def evaluate():
    p=OUT/'before_GT.json'
    m=read(p)
    assert not m['GT_open_attempts'] and all(sha(Path(x))==h for x,h in m['sources'].items())
    official=gaze.official_part(p,OUT/'official.json')['official']
    group=defaultdict(lambda:defaultdict(list))
    costs=defaultdict(lambda:defaultdict(Counter))
    for folder,pin in m['units'].items():
        receipt=Path(folder)/'sealed.json'
        assert sha(receipt)==pin
        u=read(receipt)
        d=u['reference'][0]['pair']
        for t in u['reference']+u['tasks']:
            group[d][t['method']].append(t)
        for stream,x in u['costs'].items():
            costs[d][stream].update({k:x[k] for k in ('calls','tokens')})
    values,rows,comparisons={},{},[]
    for d, methods in sorted(group.items()):
        for name,tasks in methods.items():
            assert len(tasks)==45
            metrics,weight,error=scene.sports.result(tasks)
            assert error==0
            clusters=defaultdict(lambda:np.zeros((2,19)))
            for v,w in weight.items():
                clusters[scene.sports.recording(v)]+=w
            values[d,name]=metrics
            rows[d,name]=np.stack([clusters[k] for k in sorted(clusters)])
        n=len(rows[d,'P'])
        draw=np.random.RandomState(0).randint(n,size=(2000,n))
        def compare(a,b):
            delta=values[d,a]['HOTA']-values[d,b]['HOTA']
            v,w=(scene.sports.hota(rows[d,r][draw].sum(1)) for r in (a,b))
            return [d,a,b,delta,*np.quantile(v-w,[.025,.975])]
        for b in OPPONENTS:
            comparisons.extend((compare(b,b+'_RAW'),compare('P',b)))
            if b in PAIRED:
                comparisons.extend((compare('P_AT_'+b,b),compare('P',b+'_AT_P')))
    prior=read(KITTI.with_suffix('.json'))['composition']
    composition={}
    for d,old in prior['directions'].items():
        new=values[d,'P']['HOTA'] if d in SPORTS else old['HOTA']
        delta=new-old['HOTA']
        composition[d]=dict(HOTA=new,original=old['HOTA'],vs_single_full=old['vs_single_full']+delta,
                            vs_full_strongest=old['vs_best_full']+delta)
    macro={k:mean(v[k] for v in composition.values()) for k in next(iter(composition.values()))}
    doc='# 给充分蒸馏对照同一相对队服证据\n\n'
    doc+=('采用独立 F25 的逐视频实际费用上配，所有对照的调用、视觉 token 均不少于新方法。'
          '这里 9,352D、4,800 步、原问答和其直接判断保护均维持。\n\n')
    doc+=table(['方向','方法','HOTA','DetA','AssA','IDF1'],[[d,a,*[x[k] for k in ('HOTA','DetA','AssA','IDF1')]]
              for (d,a),x in sorted(values.items()) if '_AT_' not in a])
    doc+='\n\n'+table(['方向','方法','参照','HOTA 差','95% 下界','95% 上界'],comparisons)
    doc+='\n\n'+table(['方向','预算','实际调用','视觉 token'],
                     [[d,a,k['calls'],k['tokens']] for d,c in sorted(costs.items()) for a,k in sorted(c.items())])
    doc+='\n\n六方向组合对比仍使用此前的原满额对照。两支新的 Sports 导出经过独立 TrackEval。KITTI 与 Dance 用封存旧值。此表为 DEV 组合，不代表统一版本的冷启动。\n\n'
    doc+=table(['方向','HOTA','此前组合','较原满额单框','较原最强满额'],
                 [[d,*v.values()] for d,v in (*composition.items(),('宏平均',macro))])+'\n'
    REPORT.with_suffix('.md').write_text(doc,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(seal=sha(p),official=official,costs=costs,comparisons=comparisons,
          scores={f'{d}/{a}':x for (d,a),x in values.items()},composition=composition,macro=macro,
          previous_composition=sha(KITTI.with_suffix('.json')),GT_open_attempts=0,new_teacher=0,new_GPU=0))
    print(macro,comparisons,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('generate','evaluate'))
    globals()[p.parse_args().phase]()
