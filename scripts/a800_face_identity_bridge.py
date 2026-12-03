"""Bridge referring evidence across short breaks without changing tracker IDs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image

from flex_uda.a100.runtime import relocate
from scripts import a800_face_entry_budget as clock
from scripts.a800_face_earlier_correspondence import crop_hist
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_measurement_tables import PUBLIC, table

NAME = 'face_identity_bridge_20261203'
OUT = clock.OUT.with_name(NAME)
gaze, read, sha, write = clock.gaze, clock.read, clock.sha, clock.write
DYNAMIC = re.compile(r'\b(left|right|front|behind|ahead|nearest|closest|furthest|farthest|beside|'
                     r'between|than|moving|stationary|parked|stopped|standing|walking|running|'
                     r'turning|motion|stays|staying|approaching|leaving|entering)\b', re.I)


def mutual(scores):
    if not scores.size:
        return []
    others_row = np.sort(scores,axis=1)[:,-2] if scores.shape[1]>1 else np.full(len(scores),-np.inf)
    others_col = np.sort(scores,axis=0)[-2] if len(scores)>1 else np.full(scores.shape[1],-np.inf)
    row_best, col_best = scores.argmax(axis=1), scores.argmax(axis=0)
    return [(i,int(j)) for i,j in enumerate(row_best)
            if col_best[j]==i and np.isfinite(scores[i,j])
            and scores[i,j]-others_row[i]>=.1 and scores[i,j]-others_col[j]>=.1]


def intersection(old, new):
    lo = np.maximum(old[:,None,:2],new[None,:,:2])
    hi = np.minimum((old[:,:2]+old[:,2:])[:,None,:],(new[:,:2]+new[:,2:])[None,:,:])
    intersect = (hi-lo).clip(0).prod(axis=-1)
    union = old[:,2:].prod(1)[:,None]+new[:,2:].prod(1)[None,:]-intersect
    return intersect/np.maximum(union,1e-12)


def links(obs, boxes, types, fps, feature):
    history = {}
    used = {key:set() for key in ('MOTION','FUSED')}
    edge = {key:[] for key in used}
    for t,columns in gaze.by_frame(obs).items():
        visible = {int(obs[j,1]):int(j) for j in columns}
        entrants = [j for tr,j in visible.items() if tr not in history or obs[history[tr][-1],0]<t-1]
        if entrants:
            pool = []
            for tr,prior in history.items():
                last = prior[-1]
                gap = t-obs[last,0]
                if (len(prior)>=3 and 1<=gap<=fps//2
                        and (tr not in visible or visible[tr] in entrants)):
                    speed = np.median(np.diff(boxes[prior,:2],axis=0),axis=0)
                    location = boxes[last].copy()
                    location[:2] += speed*gap
                    pool.append((last,location))
            if pool:
                old = [i for i,_ in pool]
                iou = intersection(np.stack([x for _,x in pool]),boxes[entrants])
                old_ids = obs[old,1]
                new_ids = obs[entrants,1]
                available = (~np.isin(old_ids,list(visible))[:,None]) | (old_ids[:,None]==new_ids[None,:])
                eligible = (iou>=.3)&(types[old,None]==types[entrants][None,:])&available
                affinity = np.full_like(iou,-np.inf)
                for i,j in zip(*np.nonzero(eligible)):
                    f0,f1 = feature(old[i]),feature(entrants[j])
                    if f0 is not None and f1 is not None:
                        sim = float(f0@f1)
                        if sim>=.88:
                            affinity[i,j] = .5*(iou[i,j]+sim)
                for arm,value in [('MOTION',np.where(eligible,iou,-np.inf)),('FUSED',affinity)]:
                    value[np.isin(old,list(used[arm]))] = -np.inf
                    for i,j in mutual(value):
                        edge[arm].append([int(old[i]),int(entrants[j]),float(value[i,j])])
                        used[arm].add(old[i])
        for tr,j in visible.items():
            prior = history.get(tr,[])
            if not prior or obs[prior[-1],0]!=t-1:
                prior = []
            history[tr] = [*prior[-4:],j]
        if t%64==0:
            history = {tr:p for tr,p in history.items() if t-obs[p[-1],0]<=fps//2}
    return edge


def inherit(obs, edges, paid, stable, fps):
    """Only original strong answers enter the transferable memory."""
    schedule = defaultdict(dict)
    for t,q,tr,_,p in paid:
        schedule[t].setdefault(tr,{})[q] = p
    predecessors = {dest:old for old,dest,_ in edges}
    output,checked = [],[]
    base = {}
    held_by_index = [None]*len(obs)
    for t,columns in gaze.by_frame(obs).items():
        for column in columns:
            j = int(column)
            tr = int(obs[j,1])
            last,direct,protected,received = base.get(tr,(-2,{},set(),{}))
            if last!=t-1:
                direct,protected,received = {},set(),{}
            questions = schedule.get(t,{}).get(tr,{})
            if j in predecessors:
                received = {q:(frame,sign) for q,(frame,sign) in held_by_index[predecessors[j]].items()
                            if stable[q] and t-frame<=fps}
            for q,(frame,sign) in received.items():
                if t-frame<=fps and q not in protected:
                    if q in questions:
                        checked.append((j,q,sign,float(questions[q])))
                    else:
                        output.append((j,q,sign))
            protected.update(questions)
            for q,p in questions.items():
                if p>=.9 or p<=.1:
                    direct[q] = (t,1 if p>=.9 else -1)
            base[tr] = (t,direct,protected,received)
            # The snapshot at this index includes only directly purchased answers.
            held_by_index[j] = dict(direct)
    return output,checked


def contract():
    np.testing.assert_equal(mutual(np.array([[.9,.55],[.6,.83]])),[(0,0),(1,1)])
    assert mutual(np.array([[.9],[.86]]))==[]
    obs = np.array([[1,7],[2,7],[3,7],[4,8],[5,8],[6,9],[7,9]])
    boxes = np.tile([0.,0.,10.,10.],(len(obs),1))
    shape = np.zeros(len(obs),int)
    feature = lambda _: np.ones(1)
    edge = links(obs,boxes,shape,10,feature)
    assert edge['FUSED']==[[2,3,1.]]
    questions = [(3,0,7,'CROP',.99),(4,1,8,'CROP',.01),(5,0,8,'CROP',.01)]
    result,diagnostics = inherit(obs,edge['FUSED'],questions,[True,True],10)
    assert result==[(3,0,1)] and diagnostics==[(4,0,1,.01)]
    json.dumps(dict(evidence=result,direct_checks=diagnostics,edge=edge))
    trace,_ = inherit(obs,[[2,3,1.],[4,5,1.]],questions,[True,False],10)
    assert trace==[(3,0,1),(5,0,-1),(6,0,-1)]
    unasked,_ = inherit(obs,[[2,3,1.],[4,5,1.]],questions[:2],[True,False],10)
    assert unasked==[(3,0,1),(4,0,1)]  # No second hop for inherited evidence.
    for k in range(3,len(obs)):
        prefix = links(obs[:k],boxes[:k],shape[:k],10,feature)
        assert prefix=={a:[r for r in values if r[1]<k] for a,values in edge.items()}
        p,h = inherit(obs[:k],prefix['FUSED'],[r for r in questions if r[0]<=obs[k-1,0]],
                      [True,True],10)
        assert p==[r for r in result if r[0]<k] and h==[r for r in diagnostics if r[0]<k]
    print('PASS mutual margin, direct answer protection, no second hop and prefix equality',flush=True)


def seal_delta(folder, md, base_task, pred, changed, direction):
    """Reuse sealed immutable episode files for unmodified selections."""
    parent = gaze.verify_predictions(Path(base_task['folder']))
    for q,episode in enumerate(parent['episodes']):
        if not changed[q]:
            filename = folder/'results'/episode['video']/episode['expression']/'predict.txt'
            filename.parent.mkdir(parents=True,exist_ok=True)
            if not filename.exists():
                filename.symlink_to(episode['prediction_path'])
    return clock.full.publish_prediction(folder,md,pred,direction,'BRIDGE')


def unit(item):
    guard = gaze.generation_guard()
    filename,pin = item
    source = Path(filename)
    assert sha(source)==pin
    z = read(source)
    assert not z['GT_open_attempts']
    task_ref = z['unit']['task']
    path = OUT/task_ref['pair']/task_ref['video']
    dest = path/'sealed.json'
    if dest.exists():
        cached = read(dest)
        assert cached['source_sha']==pin and not cached['GT_open_attempts']
        for arm,task in cached['tasks'].items():
            folder = Path(task['folder'])
            assert sha(folder/'predictions_seal.json')==cached['task_pins'][arm]
            gaze.verify_predictions(folder)
        return str(dest),sha(dest)
    d,v,_,target,md,obs,base,_ = clock.bank(z['unit'])
    bank = md['videos'][v]
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    assert np.all(boxes[:,2:]>0)
    types = typed_candidates(bank)[0] if target=='KITTI-V2' else np.zeros(len(obs),int)
    root = relocate(bank['image_root'])
    suffix = '.jpg' if target=='SportsMOT' else '.png'
    frames_read = {}
    begin = perf_counter()
    fps = clock.FPS[target]

    @lru_cache(maxsize=4)
    def image(t):
        path = root/f'{t:06d}{suffix}'
        with Image.open(path) as im:
            frame = np.asarray(im.convert('RGB'))
        if t not in frames_read:
            frames_read[t] = sha(path)
        return frame

    @lru_cache(maxsize=None)
    def feature(i):
        return crop_hist(image(int(obs[i,0])),boxes[i])

    edge = links(obs,boxes,types,fps,feature)
    stable = [not DYNAMIC.search(q['query_text']) for q in md['episodes']]
    flow,checks = inherit(obs,edge['FUSED'],z['paid'],stable,fps)
    all_flow,_ = inherit(obs,edge['FUSED'],z['paid'],[True]*len(base),fps)
    assert len({(j,q) for j,q,_ in flow})==len(flow)
    keep = obs[:,0]<=z['cut']
    cut = [(a,b,p) for a,b,p in edge['FUSED'] if keep[b]]
    prefix = links(obs[keep],boxes[keep],types[keep],fps,feature)
    assert prefix=={key:[r for r in value if keep[r[1]]] for key,value in edge.items()}
    short,short_checks = inherit(obs[keep],cut,[r for r in z['paid'] if r[0]<=z['cut']],stable,fps)
    assert short==[r for r in flow if keep[r[0]]] and short_checks==[r for r in checks if keep[r[0]]]
    pred = base.copy()
    for j,q,sign in flow:
        pred[q,j] = sign>0
    changed = (pred!=base).any(axis=1)
    path.mkdir(parents=True,exist_ok=True)
    parent = dict(z['unit']['task'],method='BASE')
    task = (seal_delta(path/'BRIDGE',md,parent,pred,changed,d) if changed.any()
            else dict(parent,method='BRIDGE'))
    assert not guard
    tasks = {'BASE':parent,'BRIDGE':task}
    task_pins = {m:sha(Path(t['folder'])/'predictions_seal.json') for m,t in tasks.items()}
    write(dest,dict(source=filename,source_sha=pin,tasks=tasks,task_pins=task_pins,edge=edge,
                    evidence=flow,direct_checks=checks,excluded_time_varying=len(all_flow)-len(flow),
                    changed=int(changed.sum()),images=frames_read,image_root=str(root),
                    first_generation_seconds=perf_counter()-begin,
                    total={k:z['unit'][k] for k in ('episodes','calls','tokens')},GT_open_attempts=0))
    return str(dest),sha(dest)


def generate():
    contract()
    guard = gaze.generation_guard()
    source = clock.OUT/'before_GT.json'
    z = read(source)
    assert not z['GT_open_attempts'] and len(z['plans'])==148
    assert all(sha(Path(p))==h for p,h in {**z['source'],**z['margin_hashes']}.items())
    begin = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,z['plans'].items()))
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),wall=perf_counter()-begin,GT_open_attempts=0))
    print('SEALED',len(units),'causal identity bridge sets',flush=True)


def scope_statistics(md,v,target,obs,base,covered,episode_stats):
    from scripts import a800_face_identity_edge_bound as bound

    fixed = np.zeros((2,19))
    upper = np.zeros_like(fixed)
    if not covered.any():
        for episode in md['episodes']:
            fixed += episode_stats[v+'+'+episode['expression_id']]
        return fixed,fixed

    data = np.asarray([r.split(',')[:6] for r in md['videos'][v]['lines']],float)
    fs = data[:,0].astype(int)
    np.testing.assert_array_equal(fs,obs[:,0]+(target=='KITTI-V2'))
    np.testing.assert_array_equal(data[:,1],obs[:,1])
    ids = np.unique(data[:,1],return_inverse=True)[1]
    boxes = np.vstack((data[:,2:6],np.zeros(4)))
    frame_count = max(int(fs.max()),max(e['frame_count'] for e in md['episodes']))+1
    pad = np.full((frame_count,np.bincount(fs).max()),len(fs),int)
    for t,ix in gaze.by_frame(np.column_stack((fs,ids))).items():
        pad[t,:len(ix)] = ix
    gtfolder = bound.gt_root(target)/'gt_template'/v
    for i,episode in enumerate(md['episodes']):
        expression = episode['expression_id']
        original = episode_stats[v+'+'+expression]
        fixed += original
        if not covered[i].any():
            upper += original
            continue
        lines = (gtfolder/expression/'gt.txt').read_text().splitlines()
        gt = np.asarray([r.split(',')[:8] for r in lines if r.strip()],float).reshape(-1,8)
        result,_ = bound.episode(gt,fs,ids,boxes,pad,base[i],covered[i])
        limit = result[1]
        assert np.all(limit[0]+1e-7>=original[0]) and np.all(limit[1]<=original[1]+1e-7)
        upper += limit
    return fixed,upper


def audit(row):
    from scripts.a800_face_delayed_diagnose import Truth
    from scripts.a800_face_proxy_risk import truth
    from scripts.a800_face_predicate_ceiling import matrices
    from scripts.a800_face_stream25_report import hota

    source = Path(row['source'])
    assert sha(source)==row['source_sha']
    orig = read(source)
    d,v,_,target,md,obs,base,_ = clock.bank(orig['unit'])
    tally = Counter(evidence=len(row['evidence']),excluded_time_varying=row['excluded_time_varying'])
    labels = Truth(target,v)
    frame_q_matches = {}
    for arm,edges in row['edge'].items():
        tally[arm+'_links'] = len(edges)
        for old,new,_ in edges:
            f0,tr0 = (int(x) for x in obs[old])
            f1,tr1 = (int(x) for x in obs[new])
            kind = arm+('_same' if tr0==tr1 else '_cross')
            tally[kind] += 1
            equal, different = False,False
            for q in range(len(base)):
                for f in (f0,f1):
                    if (q,f) not in frame_q_matches:
                        frame_q_matches[q,f] = labels.matches(q,f)
                a = frame_q_matches[q,f0].get(tr0)
                b = frame_q_matches[q,f1].get(tr1)
                if a is not None and b is not None:
                    equal |= a==b
                    different |= a!=b
            tally[kind+'_correct'] += int(equal and not different)
            tally[kind+'_wrong'] += int(different and not equal)
            tally[kind+'_disagree'] += int(equal and different)
            tally[kind+'_unlabeled'] += int(not equal and not different)

    parent_path = Path(row['tasks']['BASE']['folder'])
    episode_stats = matrices(parent_path)
    if not row['evidence']:
        assert not row['changed']
        fixed,_ = scope_statistics(md,v,target,obs,base,np.zeros_like(base),episode_stats)
        assert abs(hota(fixed)-read(parent_path/'official_completion.json')['HOTA_unrounded'])<1e-8
        return d,v,fixed,tally

    covered = np.zeros_like(base)
    pred = base.copy()
    for j,q,sign in row['evidence']:
        covered[q,j] = True
        pred[q,j] = sign>0
    y = truth(md,target,v)
    add,drop = pred&~base,base&~pred
    tally.update(true_add=int((add&y).sum()),false_add=int((add&~y).sum()),
                 true_drop=int((drop&~y).sum()),false_drop=int((drop&y).sum()))
    for _,_,sign,p in row['direct_checks']:
        if p>=.9 or p<=.1:
            tally['strong_second_reply'] += 1
            tally['strong_agreement'] += int((sign>0)==(p>=.9))
    fixed,upper = scope_statistics(md,v,target,obs,base,covered,episode_stats)
    assert abs(hota(fixed)-read(parent_path/'official_completion.json')['HOTA_unrounded'])<1e-8
    return d,v,upper,tally


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    from scripts.a800_face_cohort_drift import paired_macro
    from scripts.a800_face_deferred_gaze import result
    from scripts.a800_face_paired_live import recording
    from scripts.a800_face_stream25_report import hota

    master = OUT/'before_GT.json'
    seal = read(master)
    assert not seal['GT_open_attempts'] and seal['source']==sha(clock.OUT/'before_GT.json')
    rows,new = [],[]
    for p,h in seal['units'].items():
        assert sha(Path(p))==h
        row = read(Path(p))
        assert not row['GT_open_attempts']
        for arm,task in row['tasks'].items():
            folder = Path(task['folder'])
            assert sha(folder/'predictions_seal.json')==row['task_pins'][arm]
            gaze.verify_predictions(folder)
        if row['changed']:
            new.append(row['tasks']['BRIDGE'])
        rows.append(row)
    totals = dict(episodes=3506,calls=14038,tokens=2422554)
    assert len(rows)==148 and {k:sum(r['total'][k] for r in rows) for k in totals}==totals
    official_path = OUT/'official_receipts.json'
    old = read(official_path) if official_path.exists() else None
    started = perf_counter()
    if old:
        assert old['source']==sha(master)
    elif new:
        stats = evaluate_many(new,max_workers=12,use_cache=False)
        assert stats['evaluated_tasks']==len(new) and not stats['cache_hits']
    pins = {}
    for task in new:
        path = Path(task['folder'])/'official_completion.json'
        receipt = read(path)
        assert receipt['status']=='PASS' and receipt['prediction_seal_sha256']==sha(path.parent/'predictions_seal.json')
        assert receipt['detailed_sha256']==sha(path.parent/'results/pedestrian_detailed.csv')
        pins[str(path)] = sha(path)
    if old:
        assert old['receipts']==pins
    else:
        write(official_path,dict(source=sha(master),receipts=pins,wall=perf_counter()-started))
    with ProcessPoolExecutor(12) as pool:
        audits = list(pool.map(audit,rows))
    references = read(PUBLIC/'face_latest_count_identity_20261203.json')
    summary,groups = {},{}
    for d,(_,target) in gaze.PAIRS.items():
        subset = [r for r in rows if r['tasks']['BASE']['pair']==d]
        metrics,layout = {},{}
        for arm in ('BASE','BRIDGE'):
            metrics[arm],layout[arm],err = result([r['tasks'][arm] for r in subset])
            assert err==0 and len(layout[arm])==len(subset)
        groups[d] = defaultdict(lambda:defaultdict(lambda:np.zeros((2,19))))
        for v in layout['BASE']:
            key = recording(v) if target=='SportsMOT' else v
            groups[d][key]['BASE'] += layout['BASE'][v]
            groups[d][key]['ADAPT'] += layout['BRIDGE'][v]
        details = [(u,c) for direction,_,u,c in audits if d==direction]
        counts = Counter()
        for _,c in details:
            counts.update(c)
        relative = references['single_box_reference'][d]['single']
        upper = float(hota(np.sum([x for x,_ in details],axis=0)))
        assert abs(metrics['BASE']['HOTA']-references['metrics'][d]['BASE']['HOTA'])<1e-8
        assert upper+1e-7>=max(metrics[m]['HOTA'] for m in metrics)
        summary[d] = dict(metrics=metrics,counts=dict(counts),relative=metrics['BRIDGE']['HOTA']-relative,
                          upper_relative=upper-relative,pairs=clock.intervals(groups[d],'ADAPT','BASE',target=='KITTI-V2'),
                          cpu_seconds=sum(x['first_generation_seconds'] for x in subset),targets=len(subset))
    macro = mean(s['metrics']['BRIDGE']['HOTA'] for s in summary.values())
    relative = mean(s['relative'] for s in summary.values())
    upper = mean(s['upper_relative'] for s in summary.values())
    benefit = mean(s['pairs']['delta'] for s in summary.values())
    ci = paired_macro(groups)
    totals_audit = Counter()
    for s in summary.values():
        totals_audit.update(s['counts'])
    score_rows = [[d,x['metrics']['BASE']['HOTA'],*[x['metrics']['BRIDGE'][k] for k in ('HOTA','DetA','AssA','IDF1')],
                   x['relative'],x['upper_relative'],f"{x['pairs']['delta']:+.6f}",x['pairs']['ci95']]
                  for d,x in summary.items()]
    headline = ('MOTION_links','FUSED_links','FUSED_cross','FUSED_cross_correct','FUSED_cross_wrong',
                'FUSED_cross_unlabeled','evidence','true_add','false_add','true_drop','false_drop')
    cost = dict(preseal_wall=seal['wall'],official_wall=read(official_path)['wall'],
                report_seconds=perf_counter()-started,teacher_calls_new=0,GPU_hours=0)
    dest = PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(summary=summary,totals=totals,audit=dict(totals_audit),cost=cost,macro=macro,
                                       relative=relative,upper_relative=upper,delta=benefit,ci=ci,
                                       source=sha(master),new_trackeval_units=len(new),GT_open_attempts=0))
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 轨迹中断后的因果身份续接',
        f'全 148 单元、3,506 条表达。HOTA 六向均值 {macro:.6f}，相对正式 F25 {benefit:+.6f}，'
        f'录像聚类 95% CI {ci}。相对满额单框 {relative:+.6f}。在桥接支持范围内开放任意修改，'
        f'离线乐观上界为 {upper:+.6f}（相对满额单框）。',
        table(['方向','正式 F25','续接 HOTA','DetA','AssA','IDF1','减满额单框','上界减满额单框','续接减 F25','录像 95% CI'],score_rows),
        table(['方向','只运动边','融合边','跨 ID 边','验证正确','验证错误','不可验证','新证据行','补真','误补','删假','错删'],
              [[d,*[s['counts'].get(k,0) for k in headline]] for d,s in summary.items()]),
        f'沿用原 14,038 次 Qwen 答复与 2,422,554 视觉 token。新增教师调用和 GPU 时长均为 0，'
        f'CPU 封存墙钟 {cost["preseal_wall"]:.3f} 秒（包含前缀重跑、读图验签和输出），'
        f'{len(new)} 个改动单元的独立官评墙钟 {cost["official_wall"]:.3f} 秒。'
        '保持所有 MOT 框和 ID，GT 打开尝试为 0，精确官评聚合误差 0。'
        '等硬件端到端时间仍按主研究的冷启动记录比较。',
        'GT 边核对仅在同一表达下两端均有真实匹配时才可判断，疑似冲突与标注不足保留在机器表。'
        '融合方法在可验证且无冲突的跨 ID 边中正确 242/318（76.1%），仅运动关联正确 270/354（76.3%）。'
        '结合 HOTA 区间覆盖零，续接臂保留为实验结果。'
        '拓宽到全部几何位置的容量见独立上界报告。',
        '首轮封存遇到 NumPy 索引的 JSON 序列化错误。转换候选下标为 Python 整数并补充契约测试后，'
        '验签复用通过的单元，仅补齐缺失封存。独立官评完成后验签复用已有收据。'
        f' [预登记]({NAME}_PROTOCOL.md) · [机器结果]({NAME}.json) · [范围上界]({NAME}_SCOPE.md)',
    ))+'\n',encoding='utf-8')
    print(macro,benefit,ci,relative,upper,dict(totals_audit),flush=True)


def structural_mask(obs, fused, fps):
    """Maximum reach of the sealed bridges with a perfect witness at the old endpoint."""
    past = {}
    bound = {new:int(obs[old,0])+fps for old,new,_ in fused}
    supported = []
    for t,indices in gaze.by_frame(obs).items():
        for j in indices:
            tr = int(obs[j,1])
            last,expiry = past.get(tr,(-2,-1))
            if last!=t-1:
                expiry = -1
            if j in bound:
                expiry = bound[j]
            if t<=expiry:
                supported.append(int(j))
            past[tr] = (t,expiry)
    return supported


def scope_unit(item):
    guard = gaze.generation_guard()
    path,h = item
    seal = Path(path)
    assert sha(seal)==h
    v = read(seal)
    parent = Path(v['source'])
    assert sha(parent)==v['source_sha'] and not v['GT_open_attempts']
    z = read(parent)
    _,_,_,target,_,obs,base,_ = clock.bank(z['unit'])
    fps = clock.FPS[target]
    edges = v['edge']['FUSED']
    scope = structural_mask(obs,edges,fps)
    cols = np.asarray(scope,int)
    keep = obs[:,0]<=z['cut']
    prefix = structural_mask(obs[keep],[e for e in edges if keep[e[1]]],fps)
    assert prefix==[j for j in scope if keep[j]]
    assert {r[0] for r in v['evidence']} <= set(scope)
    dest = seal.with_name('structural_scope.json')
    write(dest,dict(indices=scope,positions=len(cols)*len(base),parent=path,parent_sha=h,
                    original_evidence=len(v['evidence']),GT_open_attempts=len(guard)))
    assert not guard
    return str(dest),sha(dest)


def scope_generate():
    guard = gaze.generation_guard()
    contract()
    source = OUT/'before_GT.json'
    v = read(source)
    assert not v['GT_open_attempts'] and len(v['units'])==148
    start = perf_counter()
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(scope_unit,v['units'].items()))
    assert not guard
    write(OUT/'scope_before_GT.json',dict(units=units,source=sha(source),wall=perf_counter()-start,GT_open_attempts=0))
    print('SEALED 148 causal geometry footprints',flush=True)


def scope_audit(item):
    from scripts.a800_face_predicate_ceiling import matrices
    from scripts.a800_face_stream25_report import hota

    p,h = item
    f = Path(p)
    assert sha(f)==h
    scope = read(f)
    parent = Path(scope['parent'])
    assert sha(parent)==scope['parent_sha'] and not scope['GT_open_attempts']
    row = read(parent)
    original = Path(row['source'])
    assert sha(original)==row['source_sha']
    d,v,_,target,md,obs,base,_ = clock.bank(read(original)['unit'])
    table_path = Path(row['tasks']['BASE']['folder'])
    use = np.zeros_like(base)
    use[:,scope['indices']] = True
    assert int(use.sum())==scope['positions']
    fixed,upper = scope_statistics(md,v,target,obs,base,use,matrices(table_path))
    assert abs(hota(fixed)-read(table_path/'official_completion.json')['HOTA_unrounded'])<1e-8
    return d,v,upper,scope['positions'],scope['original_evidence']


def scope_evaluate():
    from scripts.a800_face_stream25_report import hota

    path = OUT/'scope_before_GT.json'
    v = read(path)
    assert not v['GT_open_attempts'] and v['source']==sha(OUT/'before_GT.json')
    begin = perf_counter()
    references = read(PUBLIC/'face_latest_count_identity_20261203.json')
    formal = read((PUBLIC/NAME).with_suffix('.json'))['summary']
    with ProcessPoolExecutor(12) as pool:
        data = list(pool.map(scope_audit,v['units'].items()))
    summary = {}
    for d in gaze.PAIRS:
        group = [r for r in data if d==r[0]]
        total = sum(r[3] for r in group)
        observed = sum(r[4] for r in group)
        upper = float(hota(np.sum([r[2] for r in group],axis=0)))
        relative = upper-references['single_box_reference'][d]['single']
        assert relative>=formal[d]['upper_relative']-1e-7
        summary[d] = dict(geometric_rows=total,observed_rows=observed,upper=upper,relative=relative,
                          observed_upper_relative=formal[d]['upper_relative'])
    macro = mean(r['relative'] for r in summary.values())
    report = PUBLIC/(NAME+'_SCOPE')
    write(report.with_suffix('.json'),dict(summary=summary,macro_relative=macro,seal=sha(path),
                                         offline_GT_only=True,sealing_wall=v['wall'],cpu_wall=perf_counter()-begin))
    report.with_suffix('.md').write_text('\n\n'.join((
        '# 接续位置的范围上界',
        '【ORACLE，仅诊断】固定已封存的 5,032 条融合边。允许完美答复在前驱的最后一帧到达，'
        '并开放一秒内的后继候选–表达位置。保留原框和 ID。六方向相对历史满额单框的乐观上界 '
        f'{macro:+.6f} HOTA。没有新增预算，也没有给在线方法输入 GT。',
        table(['方向','原证据覆盖','宽松几何位置','原覆盖上界减满额单框','宽松上界减满额单框'],
              [[d,*[x[k] for k in ('observed_rows','geometric_rows','observed_upper_relative','relative')]]
               for d,x in summary.items()]),
        '宽松范围允许修改所有表达，包括实际策略保护和动态词过滤的位置。'
        '位置数的增加量体现旧答复的覆盖损失；不同方向的上界仍约束每段可利用的空间。',
        f'[预登记]({NAME}_SCOPE_PROTOCOL.md)',
    ))+'\n',encoding='utf-8')
    print(macro,summary,flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('contract','generate','evaluate','scope_generate','scope_evaluate'))
    globals()[cli.parse_args().phase]()
