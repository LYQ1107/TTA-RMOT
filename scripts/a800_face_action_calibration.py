"""Separate the cost of admitting a new member and removing an existing one."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import json

import numpy as np
from PIL import Image
from scipy.special import expit

from flex_uda.active.foveated_closed_form_core import build_v4_signed_query_kernel
from scripts.a800_face_causal_count_transport import load_unit, native_scores
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_colour_constancy import frame_index, read_features
from scripts.a800_face_count_full_clock import OUT as CLOCK
from scripts.a800_face_cross_identity_graph import OUT as GRAPH, replay, track_geometry
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_stream25_counts import project_framewise
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, file_sha, generation_guard, read, seal_mask, subset_metadata, verify_predictions,
)

NAME = 'face_action_calibration_20261202'
OUT = GRAPH.parent / NAME
MAIN = 'POOLED_COST'
POLICIES = ('RAW', 'SYMMETRIC', 'LOCAL', 'POOLED', MAIN)
MODES = ('BASE', 'LEGACY', *POLICIES, 'ADD_ONLY', 'DROP_ONLY', 'COST_AT_BASE', 'BASE_AT_COST')
# DROP=1, ADD=0, occupied={0,1}, three confidence bands, success and exposure.
SHAPE = (2, 2, 3, 2)
DELTAMIN = .04


def proposed(base, source, delta):
    sign = np.where(base, -1, 1)
    edits = sign*delta >= DELTAMIN
    guess = np.clip(source+delta, 0, 1)
    success = np.where(base, 1-guess, guess)
    confidence = np.searchsorted([.5,.75], success, side='right')
    return edits, success, confidence


def score(name, p, action, occupied, confidence, live, inherited):
    if name == 'RAW':
        return p
    if name == 'SYMMETRIC':
        evidence = live.sum(axis=(0,1))[confidence]
    elif name == 'LOCAL':
        evidence = live.sum(axis=1)[action,confidence]
    else:
        evidence = (live+inherited)[action,occupied,confidence]
    return (4*p + evidence[...,0])/(4+evidence[...,1])


def calibrate(obs, source, anchor, legacy, base, receipts, inherited):
    updates = np.zeros(SHAPE)
    outs = {m: base.copy() for m in POLICIES}
    order = np.zeros(base.shape,dtype='float32')
    stream = defaultdict(list)
    for r in receipts:
        stream[r[0]].append(r)
    forecast = []
    for frame, j in frame_index(obs).items():
        occupied = base[:,j].any(axis=1).astype(int)
        action = base[:,j].astype(int)
        edits, p, binid = proposed(base[:,j],source[:,j],legacy[:,j]-anchor[:,j])
        for m in POLICIES:
            correct = score(m,p,action,occupied[:,None],binid,updates,inherited)
            threshold = np.where(base[:,j],.5,2/3) if m==MAIN else .5
            mask = np.where(edits & (correct>threshold),~base[:,j],base[:,j])
            outs[m][:,j] = mask
            if m==MAIN:
                margin = np.where(edits,np.where(base[:,j],threshold-correct,correct-threshold),0.)
                order[:,j] = mask + .49*margin
        # A paid address is protected for output, but measures the predicted edit before protection.
        feedback = []
        for r in stream[frame]:
            _, q, track, k, answer, fresh, _, _, informative,s, _,_,g,_ = r
            prior = bool(base[q,k])
            act = int(prior)
            occ = int(occupied[q])
            should, prob, band = proposed(prior,s,g-s)
            if not (should and informative):
                continue
            vote = 1-answer if prior else answer
            row = [float(score(m,prob,act,occ,band,updates,inherited)) for m in POLICIES]
            forecast.append([int(frame),q,track,k,act,occ,int(band),vote,bool(fresh),*row])
            if fresh:
                feedback.append((act,occ,band,vote))
        for act,occ,band,vote in feedback:
            updates[act,occ,band] += (vote,1)
    outs['ADD_ONLY'] = base | outs[MAIN]
    outs['DROP_ONLY'] = base & outs[MAIN]
    np.testing.assert_array_equal(project_framewise(order,outs[MAIN],obs),outs[MAIN])
    np.testing.assert_array_equal(project_framewise(anchor,base,obs),base)
    outs['COST_AT_BASE'] = project_framewise(order,base,obs)
    outs['BASE_AT_COST'] = project_framewise(anchor,outs[MAIN],obs)
    return outs, forecast, updates


def contract():
    old = np.array([False,True,False,True])
    apply, prob, bands = proposed(old, np.array([.7,.4,.6,.4]), np.array([.1,-.1,-.2,.1]))
    np.testing.assert_array_equal(apply, [True,True,False,False])
    np.testing.assert_array_equal(bands, [2,1,0,1])
    bank = np.zeros(SHAPE)
    bank[0,0,1] = [0,8]
    assert score('LOCAL',.6,0,0,1,bank,bank) < .5
    assert score('LOCAL',.6,1,0,1,bank,bank) == .6
    assert score('POOLED',.6,0,1,1,bank,bank) == .6
    obs = np.array([[0,1],[0,2],[1,1],[1,2]])
    src = np.full((1,4),.55)
    base = np.array([[False,False,False,True]])
    prior = np.where(base,.55,.45)
    pred = np.array([[.55,.55,.55,.45]])
    # Both events at frame 0 see exactly the same state.
    same = [0,0,1,0,.1,True,True,False,True,.55,.55,.55,.65,.55]
    twin = same.copy()
    twin[2:4] = [2,1]
    mask, checked, learn = calibrate(obs,src,prior,pred,base,[same,twin],np.zeros(SHAPE))
    assert checked[0][9:] == checked[1][9:]
    assert learn[0,0,1,1] == 2
    assert mask['RAW'][0,0] and not mask[MAIN][0,0]
    assert mask['ADD_ONLY'][0,3]
    json.dumps(checked)
    print('action, occupancy, confidence, asymmetric costs, batch holdout and serialization contracts pass',flush=True)


def graph_inputs(case, old, obs, md, ids):
    target,video=case['target'],case['evaluated_video']
    text_path=Path(case['temporal_queries'])
    assert file_sha(text_path)==case['temporal_queries_sha256']
    text=read(text_path)['queries']
    assert [q['query_id'] for q in text]==list(ids)
    signed,conflict,_,_=build_v4_signed_query_kernel([q['query_text'] for q in text],np.zeros(0))
    signed[(signed<.25)|conflict]=0
    middle=int((obs[:,0].min()+obs[:,0].max())//2)
    colors,_,photo=read_features(target,video,obs,middle)
    bank=md['videos'][video]
    types=typed_candidates(bank)[0] if target=='KITTI-V2' else np.zeros(len(obs),int)
    width,height=bank.get('width'),bank.get('height')
    if not width or not height:
        image=Path(bank['image_root'])/f'{int(obs[:,0].min()):06d}.png'
        with Image.open(image) as picture:
            width,height=picture.size
    boxes=np.array([line.split(',')[2:6] for line in bank['lines']],float)
    geo=track_geometry(obs,boxes,width,height,FPS[target])
    journal=Path(old['journal'])
    assert file_sha(journal)==old['journal_sha'] and not old['GT_open_attempts']
    events=defaultdict(list)
    for a in read(journal):
        assert a['frame_id'] >= max(a['causal_frames'])
        events[a['frame_id']].append((ids[a['query_id']],a['track_id'],float(a['probability'])))
    return events,signed,geo,np.sqrt(colors[-1]),types,FPS[target],photo,middle


def run_unit(job, inherited, guard):
    case, source, digest, graphdir, graphsha = job
    d,v=case['pair'],case['evaluated_video']
    start=perf_counter()
    path=Path(source)
    assert file_sha(path)==digest
    orig=read(path)
    graph=Path(graphdir)
    assert file_sha(graph/'sealed.json')==graphsha
    graph_receipt=read(graph/'sealed.json')
    assert graph_receipt['source']==digest and graph_receipt['gt']==0 and graph_receipt['prefix']
    assert file_sha(Path(orig['parent']['folder'])/'predictions_seal.json')==orig['parent_sha']
    m,t,md,ids,obs,base,_,_=load_unit(d,v,orig['parent'])
    src=expit(native_scores(d,v,md).astype(float))
    events,signed,geo,color,types,fps,photo,middle=graph_inputs(case,orig,obs,md,ids)
    assert photo==graph_receipt['photo']
    arrays,forecast,_=replay(obs,src,base,events,signed,geo,color,types,fps)
    assert file_sha(graph/'teacher_forecast.json')==graph_receipt['forecast']
    assert forecast==read(graph/'teacher_forecast.json') and len(forecast)==orig['calls']
    legacy=next(t for t in graph_receipt['tasks'] if t['method']=='ADAPT')
    legacy_mask=np.where(arrays['ADAPT']==.5,base,arrays['ADAPT']>.5)
    np.testing.assert_array_equal(legacy_mask,mask_from_seal(Path(legacy['folder']),md))
    output, checks, learned=calibrate(obs,src,arrays['BASE'],arrays['ADAPT'],base,forecast,inherited)
    short=obs[:,0]<=middle
    a,p,_=replay(obs[short],src[:,short],base[:,short], {f:e for f,e in events.items() if f<=middle},
                 signed,geo[short],color[short],types[short],fps)
    h,j,_=calibrate(obs[short],src[:,short],a['BASE'],a['ADAPT'],base[:,short],p,inherited)
    assert j==[r for r in checks if r[0]<=middle]
    for tag in output:
        np.testing.assert_array_equal(h[tag],output[tag][:,short])
    target=OUT/'units'/d/v
    tasks=[dict(orig['parent'],method='BASE'),dict(legacy,method='LEGACY')]
    for tag,mask in output.items():
        if np.array_equal(mask,base) or np.array_equal(mask,legacy_mask):
            ref=orig['parent'] if np.array_equal(mask,base) else legacy
            tasks.append(dict(ref,method=tag))
            continue
        folder=target/tag
        seal_mask(folder,md,mask.ravel(),target=t,model=m,method=tag,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=d,video=v,method=tag,folder=str(folder)))
    dest=target/'prepay.json'
    atomic_json(dest,checks)
    f=target/'sealed.json'
    assert not guard
    atomic_json(f,dict(gt=0,prefix=True,source=digest,graph_sha=graphsha,calls=orig['calls'],queries=len(ids),
        forecasts=file_sha(dest),ref=orig['parent_sha'],tasks=tasks,wall=perf_counter()-start,
        prior=inherited.tolist(),feedback=learned.tolist()))
    return str(target),file_sha(f),tasks,learned,orig['calls'],len(ids)


def direction(job):
    d,groups=job
    guard=generation_guard()
    inherited=np.zeros(SHAPE)
    items=[]
    history=[]
    for origin,clips in sorted(groups.items()):
        reference=inherited.copy()
        increment=np.zeros(SHAPE)
        for clip in sorted(clips,key=lambda c:c[0]['evaluated_video']):
            unit=run_unit(clip,reference,guard)
            increment+=unit[3]
            items.append(unit)
        history.append(dict(origin=origin,clips=len(clips),feedback=increment.tolist(),
                            prior=reference.tolist()))
        inherited+=increment
    assert not guard
    return d,items,history


def generate():
    guard=generation_guard()
    start=perf_counter()
    gp=GRAPH/'before_GT.json'
    g=read(gp)
    clk=CLOCK/'before_GT.json'
    c=read(clk)
    assert g['clock']==file_sha(clk) and not g['gt'] and not c['GT_open_attempts']
    jobs={d:defaultdict(list) for d in PAIRS}
    for rec in g['margins'].values():
        assert file_sha(Path(rec['path']))==rec['sha']
    from scripts.a800_face_track_allocation import cohort

    cases={(z['pair'],z['evaluated_video']):z for z in cohort('full')}
    for path,digest in c['units'].items():
        rec=read(Path(path))
        d,v=rec['direction'],rec['video']
        case=cases[d,v]
        code=v.rsplit('_c',1)[0] if case['target']=='SportsMOT' else v
        graph=str(GRAPH/'units'/d/v)
        jobs[d][code].append((case,path,digest,graph,g['units'][graph]))
    with ProcessPoolExecutor(6) as pool:
        groups=list(pool.map(direction,jobs.items()))
    units=[z for _,ls,_ in groups for z in ls]
    assert len(units)==148 and sum(x[-2] for x in units)==14038 and sum(x[-1] for x in units)==3506
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(gt=0,graph=file_sha(gp),clock=file_sha(clk),wall=perf_counter()-start,
        units={x[0]:x[1] for x in units},tasks=[t for x in units for t in x[2]],origin={d:h for d,_,h in groups}))
    print('all 148 direction-video units, 1628 arms and action forecasts sealed',flush=True)


def eval_unit(item):
    from scripts.a800_face_proxy_risk import truth

    name,sha=item
    p=Path(name)
    d,v=p.parts[-2:]
    t=PAIRS[d][1]
    md=subset_metadata(t,v)
    a=p/'sealed.json'
    assert file_sha(a)==sha
    rz=read(a)
    assert not rz['gt'] and rz['prefix']
    y=truth(md,t,v)
    base=mask_from_seal(Path(rz['tasks'][0]['folder']),md)
    stats={}
    for r in rz['tasks'][1:]:
        selected=mask_from_seal(Path(r['folder']),md)
        add=selected&~base
        drop=base&~selected
        stats[r['method']]=[int(x.sum()) for x in (add&y,drop&y,add&~y,drop&~y)]
    b=p/'prepay.json'
    assert file_sha(b)==rz['forecasts']
    rows=np.asarray(read(b),float).reshape(-1,9+len(POLICIES))
    forecast={}
    for stratum,name in enumerate(('ADD','DROP')):
        z=rows[(rows[:,4]==stratum)&(rows[:,8]>0)]
        fit=z[:,9:]
        hit=y[z[:,1].astype(int),z[:,3].astype(int)]
        truth_score=hit if stratum==0 else ~hit
        teacher=z[:,7]
        numbers=[len(z),int(truth_score.sum()),float(teacher.sum())]
        for j,m in enumerate(POLICIES):
            p0=fit[:,j]
            threshold=2/3 if m==MAIN and stratum==0 else .5
            accept=p0>threshold
            numbers.extend([float(((p0-truth_score)**2).sum()),float(((p0-teacher)**2).sum()),
                            int(accept.sum()),int((truth_score&accept).sum()),float(teacher[accept].sum())])
        forecast[name]=numbers
    return d,v,stats,forecast


def report():
    pin=OUT/'before_GT.json'
    master=read(pin)
    assert not master['gt'] and len(master['units'])==148 and len(master['tasks'])==148*len(MODES)
    receipt=official_part(pin,OUT/'official.json')
    start=perf_counter()
    with ProcessPoolExecutor(11) as pool:
        changes=list(pool.map(eval_unit,master['units'].items()))
    metrics=('HOTA','DetA','DetRe','AssA','IDF1','IDSW','rows','TP50','FP50')
    by_direction={}
    errors=[]
    ref=read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    dense=read(PUBLIC/'face_full_budget_fixed4800_20261201.json')['results']
    for d,(_,target) in PAIRS.items():
        units=[r for r in changes if r[0]==d]
        groups=defaultdict(dict)
        values={}
        for m in MODES:
            tasks=[r for r in master['tasks'] if r['pair']==d and r['method']==m]
            assert len(tasks)==len(units)
            stats, per_video, error=result(tasks)
            values[m]=stats
            errors.append(error)
            for v,z in per_video.items():
                code=v.rsplit('_c',1)[0] if target=='SportsMOT' else v
                groups[code][m]=groups[code].get(m,np.zeros_like(z))+z
        same=ref[d]['metrics'][ref[d]['strongest']]['HOTA']
        full=max(dense[d]['metrics'][k]['HOTA'] for k in ('FIXED4800_SOFT_KD_FACE_FULL',
                       'FIXED4800_POOLED_FACE_FULL','FIXED4800_SOFT_KD_SINGLE_FULL'))
        by_direction[d]=dict(metrics=values,reference=[same,full],
            edit={a:np.sum([z[2][a] for z in units],axis=0).tolist() for a in MODES[1:]},
            comparison={a:intervals(groups,MAIN,a,target=='KITTI-V2') for a in
                        ('BASE','LEGACY','RAW','SYMMETRIC','LOCAL','POOLED','ADD_ONLY','DROP_ONLY')},
            same_count=intervals(groups,'COST_AT_BASE','BASE',target=='KITTI-V2'),
            forecast={m:np.sum([z[3][m] for z in units],axis=0).tolist() for m in ('ADD','DROP')})
        assert values['BASE']['rows']==values['COST_AT_BASE']['rows']
        assert values[MAIN]['rows']==values['BASE_AT_COST']['rows']
    macro={a:float(np.mean([x['metrics'][a]['HOTA'] for x in by_direction.values()])) for a in MODES}
    deltas={a:macro[MAIN]-macro[a] for a in ('BASE','LEGACY','RAW')}
    wins=sum(x['metrics'][MAIN]['HOTA']>x['metrics']['BASE']['HOTA'] for x in by_direction.values())
    count=macro['COST_AT_BASE']-macro['BASE']
    passed=min(deltas.values())>=.3 and wins>=4 and count>0
    wall=perf_counter()-start
    costs=dict(generation=master['wall'],official=receipt['official']['total_wall_seconds'],offline=wall,
               teacher_calls_new=0,gpu=0,teacher_calls_shared=14038)
    atomic_json(PUBLIC/(NAME+'.json'),dict(directions=by_direction,macro=macro,passed=passed,wins=wins,
           count_delta=count,deltas=deltas,costs=costs,GT_open_attempts=0,per_video=changes,
           max_error=max(errors),plan=file_sha(pin),official=file_sha(OUT/'official.json')))
    audit=[]
    for d,row in by_direction.items():
        for kind,z in row['forecast'].items():
            n,true,soft=z[:3]
            for m,stats in zip(POLICIES,np.array(z[3:]).reshape(-1,5),strict=True):
                bg,bt,accept,correct,teacher=stats.tolist()
                audit.append([d,kind,m,int(n),int(true),soft/n if n else None,bg/n if n else None,
                              bt/n if n else None,int(accept),int(correct),teacher if n else None])
    rows=[[d,m,*[v[k] for k in metrics]] for d,row in by_direction.items() for m,v in row['metrics'].items()]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 增删校准和不对称代价的全量跟踪评测',
        f'复用 14,038 份实际答复。全部 148 单元、3,506 表达，先封存 1,628 份方法评测单元和所有独立问前预报。'
        f'生成 GT 打开 0 次、GPU 与教师新增 0。晋级 {passed}。',
        table(['方法','六向 HOTA'],list(macro.items())),
        table(['方向','方法',*metrics],rows),
        table(['方向','对照','POOLED_COST 差','95% CI'],
              [[d,a,z['delta'],z['ci95']] for d,x in by_direction.items() for a,z in x['comparison'].items()]+
              [[d,'BASE（同人数）',x['same_count']['delta'],x['same_count']['ci95']] for d,x in by_direction.items()]),
        table(['方向','方法','恢复真','损失真','新增误选','移除误选'],
              [[d,a,*z] for d,x in by_direction.items() for a,z in x['edit'].items()]),
        table(['方向','动作','方法','新身份核验数','真纠正','教师赞成均值','GT Brier','教师 Brier',
               '采纳','真纠正且采纳','采纳的教师预期纠正数'],audit),
        table(['方向','同预算最强','POOLED_COST 差','满预算最强','POOLED_COST 差'],
              [[d,x['reference'][0],x['metrics'][MAIN]['HOTA']-x['reference'][0],x['reference'][1],
                x['metrics'][MAIN]['HOTA']-x['reference'][1]] for d,x in by_direction.items()]),
        f'生成、官方、独立归因分别 {costs["generation"]:.2f} / {costs["official"]:.2f} / {wall:.2f} 秒。'
        f'官方 HOTA 独立复算最大误差 {max(errors):.12g}。无新增冷启动测速。',
        '[事前登记](face_action_calibration_protocol_20261202.md) · [机器表](face_action_calibration_20261202.json)',
    ])+'\n')
    print(macro,deltas,wins,count,passed,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','report'))
    globals()[cli.parse_args().phase]()
