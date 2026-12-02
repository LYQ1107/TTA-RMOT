"""Compare visible raw and camera-compensated foot references at paid KITTI addresses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from flex_uda.teacher.decompose_inputs import images_sha
from flex_uda.teacher.peripheral_foveal_views import _draw_peripheral_frame
from scripts import a800_face_kitti_reply_scope as fixed
from scripts import a800_face_kitti_reference_line as probe
from scripts import a800_face_road_motion as road
from scripts.a800_face_deferred_gaze import result
from scripts.a800_face_kitti_nomination_slices import complete_statistics
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

NAME = 'face_kitti_projected_foot_20261203'
MODULE = 'scripts.a800_face_kitti_projected_foot'
OUT = fixed.OUT.with_name(NAME)
gaze, joint, read, write, sha = fixed.gaze, fixed.joint, fixed.read, fixed.write, fixed.sha
REPORT = joint.primary.PUBLIC / NAME
ARMS = ('REPEAT','RAW_FOOT','PROJECTED_FOOT')
LAGS = (3,6)
PACK = ('frame_id','query_id','track_id')


def feet(boxes):
    return np.column_stack(((boxes[:,0]+boxes[:,2])/2, boxes[:,3]))


def rings(image, points, ratio):
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    for lag,x,y in points:
        x,y = round(x*ratio),round(y*ratio)
        r = 4 if lag==LAGS[0] else 7
        draw.ellipse((x-r,y-r,x+r,y+r),outline=(25,235,255),width=2)
    return marked


def projected_prompt(text):
    return ('Image 1 is the current scene. The red box marks the target. Cyan rings mark earlier '
            'reference positions for the bottom center of the same target in the current view. '
            'The large ring is from further back in time. Compare the rings with the lower middle of the red box '
            'for evidence of movement. Image 2 shows the current target in close-up. '
            f'Does this target match the description: "{text}"? Answer Yes or No.')


def contract():
    np.testing.assert_array_equal(feet(np.array([[8,9,12,15],[2,3,8,11]])), [[10,15],[5,11]])
    H = np.array([[1.,0.,4.],[0.,1.,-1.],[0.,0.,1.]])
    np.testing.assert_array_equal(2*road.project(np.array([30.,20.])/2,H), [38,18])
    original = Image.new('RGB',(100,60))
    real = np.asarray(rings(original,[(3,20,30),(6,70,30)],1.))
    control = np.asarray(rings(original,[(3,45,30),(6,82,30)],1.))
    assert not np.asarray(original).any() and real.sum()==control.sum()
    assert not np.array_equal(real,control) and real.shape==control.shape
    assert projected_prompt('white trucks moving').count('white trucks moving')==1
    print('PASS homogeneous projection, immutable frame, equal ring area and prompt',flush=True)


def geometry(job, lags=LAGS):
    video,md,addresses,queries_sha = job
    guard = gaze.generation_guard()
    cv2.setNumThreads(1)
    obs = np.asarray(md['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in md['lines']],dtype=float)
    boxes[:,2:] += boxes[:,:2]
    points = feet(boxes)
    by_frame = {t:{obs[j,1]:j for j in cols} for t,cols in gaze.by_frame(obs).items()}
    base = Path(md['image_root'])

    @lru_cache(maxsize=16)
    def gray(t):
        with Image.open(base/f'{t:06d}.png') as image:
            return cv2.resize(np.asarray(image.convert('L')),None,fx=.5,fy=.5,
                              interpolation=cv2.INTER_AREA),image.size

    @lru_cache(maxsize=48)
    def fit(t,lag):
        before,_ = gray(t-lag)
        now,size = gray(t)
        h,error = road.reference(before,now,boxes[list(by_frame[t-lag].values())]/2,
                                 boxes[list(by_frame[t].values())]/2,True)
        return h,error,size

    lists = []
    support = Counter()
    for (t,query,tr),q in sorted(addresses.items()):
        row = dict(frame=t,query=q['query'],tracks=[tr],side=None,directions=q['directions'],group=q['group'])
        raw, adjusted, checks = [], [], {}
        for lag in lags:
            assert t-lag in by_frame and tr in by_frame[t-lag]
            H,error,size = fit(t,lag)
            checks[str(lag)] = None if not np.isfinite(error) else float(error)
            if H is None:
                continue
            start = points[by_frame[t-lag][tr]]
            end = 2*road.project(start/2,H)
            if np.all((start>=0)&(start<np.asarray(size))&(end>=0)&(end<np.asarray(size))):
                raw.append([lag,*start.tolist()])
                adjusted.append([lag,*end.tolist()])
        support.update({str(len(raw)):1})
        if not raw:
            continue
        row.update(raw=raw, projected=adjusted, error=checks)
        lists.append(row)
    assert len(addresses)==sum(support.values()) and not guard
    return video,dict(lists=lists,coverage=support,registered=len(addresses),queries_sha=queries_sha)


def input_tasks():
    source = fixed.parent.OUT/'before_GT.json'
    master = read(source)
    assert not master['GT_open_attempts']
    videos, assignments = {}, defaultdict(dict)
    for row in joint.fixed.registration():
        c = row['unit']['case']
        d,v = c['pair'],c['evaluated_video']
        src = fixed.parent.OUT/'units'/d/v/fixed.parent.ARM
        _,md,obs,setup,journal,_,_,qids = fixed.books(row,master['units'][str(src)])
        _,_,entered = blocks(obs)
        cols = {tuple(x):j for j,x in enumerate(obs)}
        videos[v] = (md['videos'][v],c['temporal_queries_sha256'])
        for action in journal:
            t,q,k = fixed.address(action)
            qi = qids[q]
            group = setup['groups'][qi]
            if setup['routes'][qi]!='DORSAL_EGO_KINEMATIC' or group not in ('moving','still'):
                continue
            if t-entered[cols[t,k]] < max(LAGS):
                continue
            req = {key:action[key] for key in ('query_id','query_text','view')}
            record = assignments[v].setdefault((t,q,k),dict(query=req,group=group,directions={}))
            assert record['query']==req and record['group']==group and d not in record['directions']
            record['directions'][d] = dict(probability=action['probability'],key=action['key'],
                                           moved=(t,qi,k) in setup['moved'])
    return [(v,md,assignments[v],query_sha) for v,(md,query_sha) in sorted(videos.items())], sha(source)


def plan():
    guard = gaze.generation_guard()
    jobs, source = input_tasks()
    with ProcessPoolExecutor(4) as pool:
        cases = dict(pool.map(geometry,jobs))
    assert len(cases)==4 and not guard
    OUT.mkdir(exist_ok=True,parents=True)
    registration = dict(cases=cases,source=source,protocol=sha(REPORT.with_name(NAME+'_PROTOCOL.md')),
                        GT_open_attempts=0)
    p = OUT/'plan.json'
    if p.exists():
        assert read(p)==registration
    else:
        write(p,registration)
    print({v:r['coverage'] for v,r in cases.items()},flush=True)


def expanded_geometry(job):
    return geometry(job,lags=tuple(range(1,7)))


def coverage():
    """Check whether causal offsets outside the registered pair improve geometry coverage."""
    guard = gaze.generation_guard()
    jobs, source = input_tasks()
    baseline = read(OUT/'plan.json')
    assert baseline['source']==source and not baseline['GT_open_attempts']
    with ProcessPoolExecutor(4) as pool:
        cases = dict(pool.map(expanded_geometry,jobs))
    stats = {}
    for v,bank in cases.items():
        old = {(r['frame'],r['query']['query_id'],r['tracks'][0]) for r in baseline['cases'][v]['lists']}
        new = {(r['frame'],r['query']['query_id'],r['tracks'][0]) for r in bank['lists']}
        stats[v] = dict(considered=bank['registered'],registered_pair=len(old),all_lags=len(new),
                        extra=len(new-old),lost=len(old-new),
                        extra_with_lag_ge_3=sum(any(lag>=3 for lag,_,_ in r['projected'])
                            for r in bank['lists'] if (r['frame'],r['query']['query_id'],r['tracks'][0]) not in old))
    assert len(stats)==4 and not guard
    write(OUT/'geometry_coverage_only.json',dict(source=source,plan=sha(OUT/'plan.json'),units=stats,
                                                 GT_open_attempts=0))
    print(stats,flush=True)


def render(arm,row,images,prompt,info,teacher):
    assert len(images)==2 and max(info['clip']['causal_frames'])<=row['frame']
    if arm=='REPEAT':
        return images,prompt
    t,q,tr = (info[k] for k in PACK)
    vk = info['target'],info['video_id']
    assert row['frame']==t and row['query']['query_id']==q and row['tracks']==[tr]
    now = teacher.views.frame(vk,t)[0]
    current = teacher.views.observations[vk,t,tr]
    peripheral,_ = _draw_peripheral_frame(now,current,max_side=teacher.periph_max_side)
    assert peripheral.size==images[0].size
    points = row['raw' if arm=='RAW_FOOT' else 'projected']
    assert all(t-lag<t and (vk,t-lag,tr) in teacher.views.observations for lag,_,_ in points)
    return [rings(peripheral,points,min(1.,teacher.periph_max_side/max(now.size))),images[1]],projected_prompt(info['query_text'])


def worker(video):
    probe.worker(video,output=OUT,arms=ARMS,render=render)


def launch():
    probe.launch(output=OUT,module=MODULE)


def photos(video):
    master, before = (read(OUT/name) for name in ('plan.json','before_GT.json'))
    assert before['plan']==sha(OUT/'plan.json') and not before['GT_open_attempts']
    root = OUT/video
    sealed = read(root/'sealed.json')
    assert sha(root/'sealed.json')==before['pins'][video] and not sealed['GT_open_attempts']
    assert sha(root/'scores.json')==sealed['scores_sha']
    plan_rows = {(r['frame'],r['query']['query_id'],r['tracks'][0]):r for r in master['cases'][video]['lists']}
    out = {}
    for item in read(root/'scores.json'):
        k = fixed.address(item)
        row = plan_rows[k]
        a,b,c = (item['arms'][m] for m in ARMS)
        assert len({a['tokens'],b['tokens'],c['tokens']})==1 and b['prompt_sha256']==c['prompt_sha256']
        assert max(item['causal_frames'])<=k[0] and k not in out
        assert all(receipt['key']==item['key'] for receipt in row['directions'].values())
        out[k] = row,item
    assert len(out)==len(plan_rows)==sealed['rows']
    return out,sealed


def unit(job):
    arm,row,source_pin = job
    guard = gaze.generation_guard()
    start = perf_counter()
    c = row['unit']['case']
    d,v = c['pair'],c['evaluated_video']
    result_dir = OUT/'replay'/d/v/arm
    saved,md,obs,setup,ledger,_,parent,_ = fixed.books(row,source_pin)
    changes,view_pin = photos(v)
    result_dir.mkdir(exist_ok=True,parents=True)
    marker = result_dir/'sealed.json'
    if marker.exists():
        r = read(marker)
        assert r['source']==source_pin and r['photos']==view_pin['scores_sha'] and not r['GT_open_attempts']
        for task in r['tasks']:
            gaze.verify_predictions(Path(task['folder']))
        return str(result_dir),sha(marker)
    matched = 0
    altered = []
    for a in ledger:
        if (k:=fixed.address(a)) in changes and d in changes[k][0]['directions']:
            b = changes[k][1]['arms'][arm]
            assert changes[k][1]['key']==a['key']
            a = dict(a,probability=b['prob'])
            matched += 1
        altered.append(a)
    assert matched==sum(d in plan['directions'] for plan,_ in changes.values())
    original = gaze.mask_from_seal(Path(parent['folder']),md)
    mask,raw,fresh,timing,_ = joint.replay(row,result_dir,setup,journal=altered,arm='FULL_'+arm,
                                         ranker=fixed.FixedAddressClock)
    assert not fresh and timing['actual_calls']==len(ledger)
    end = int((obs[:,0].min()+obs[:,0].max())//2)
    keep = obs[:,0]<=end
    prefix,p_raw,fresh,times,_ = joint.replay(row,result_dir,setup,journal=altered,cutoff=end,
                                           arm='FULL_'+arm,ranker=fixed.FixedAddressClock)
    assert not fresh and times['actual_calls']==sum(a['frame_id']<=end for a in altered)
    np.testing.assert_array_equal(mask[:,keep],prefix)
    np.testing.assert_array_equal(raw[:,keep],p_raw[:,keep])
    ranking = fixed.operational_order(raw,mask,obs)
    matched_count = fixed.project_framewise(ranking,original,obs)
    for cols in gaze.by_frame(obs).values():
        np.testing.assert_array_equal(matched_count[:,cols].sum(1),original[:,cols].sum(1))
    assert not guard
    tasks = []
    for key,pred in ((arm,mask),(arm+fixed.PROJECTED,matched_count)):
        p = result_dir/key
        gaze.seal_mask(p,md,pred.ravel(),target='KITTI-V2',model=gaze.PAIRS[d][0],method=key,GT_open_attempts=0)
        gaze.verify_predictions(p)
        tasks.append(dict(folder=str(p),pair=d,video=v,method=key))
    write(marker,dict(tasks=tasks,source=source_pin,photos=view_pin['scores_sha'],replaced=matched,
                      calls=len(ledger),GT_open_attempts=len(guard),seconds=perf_counter()-start,
                      parent=dict(parent,method='P'),retained=saved['tasks'][0]))
    print(d,v,arm,matched,round(perf_counter()-start,2),flush=True)
    return str(result_dir),sha(marker)


def replay():
    guard = gaze.generation_guard()
    origin = fixed.parent.OUT/'before_GT.json'
    upstream = read(origin)
    assert read(OUT/'plan.json')['source']==sha(origin)
    jobs = []
    for row in joint.fixed.registration():
        c = row['unit']['case']
        p = fixed.parent.OUT/'units'/c['pair']/c['evaluated_video']/fixed.parent.ARM
        jobs.extend((arm,row,upstream['units'][str(p)]) for arm in ARMS)
    jobs.sort(key=lambda r:-r[1]['calls'])
    start = perf_counter()
    with ProcessPoolExecutor(24) as pool:
        seals = dict(pool.map(unit,jobs))
    tasks = [t for p in seals for t in read(Path(p)/'sealed.json')['tasks']]
    assert len(tasks)==48 and len(seals)==24 and not guard
    write(OUT/'predictions_before_eval.json',dict(units=seals,tasks=tasks,views=sha(OUT/'before_GT.json'),
                                                 original=sha(origin),GT_open_attempts=0,seconds=perf_counter()-start))


def motion_score(refs, current, scale):
    lags = np.asarray([r[0] for r in refs])
    points = np.asarray([r[1:] for r in refs])
    return float(np.median(np.linalg.norm(points-current,axis=1)/(lags*scale)))


def accuracy(video,appended,geometry_evidence):
    from scripts.a800_face_proxy_risk import truth

    photo,_ = photos(video)
    md = gaze.subset_metadata('KITTI-V2',video)
    labels = truth(md,'KITTI-V2',video)
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    bank = md['videos'][video]
    coords = {tuple(a):i for i,a in enumerate(bank['observations'])}
    sensitivity = Counter()
    for (f,q,tr),(plan,row) in photo.items():
        j = coords[f,tr]
        actual = labels[qids[q],j]
        x,y,w,h = map(float,bank['lines'][j].split(',')[2:6])
        current = [x+w/2,y+h]
        scale = max(1.,np.hypot(w,h))
        sign = 1 if plan['group']=='moving' else -1
        displacement = [sign*motion_score(plan[k],current,scale) for k in ('raw','projected')]
        raw, projected = (row['arms'][a] for a in ARMS[1:])
        sensitivity.update(requests=1, pixels=int(raw['visual']!=projected['visual']),
                           probabilities=int(raw['prob']!=projected['prob']),
                           binary=int((raw['prob']>.5)!=(projected['prob']>.5)))
        for direction,old in plan['directions'].items():
            geometry_evidence[direction,plan['group']].append((int(actual),*displacement))
            first = (old['probability']>.5)==actual
            for arm,reply in row['arms'].items():
                p = reply['prob']
                yes = p>.5
                checks = dict(total=1, truth=int(actual), TP=int(yes and actual), FP=int(yes and not actual),
                              recovery=int(yes==actual and not first), damage=int(yes!=actual and first),
                              loss=float((p-actual)**2),changed=int(yes!=(old['probability']>.5)))
                for key in ('all',plan['group'],f"{len(plan['projected'])}_references"):
                    appended[direction,arm,key].update(checks)
    return sensitivity


def evaluate():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'predictions_before_eval.json'
    sealed = read(p)
    assert not sealed['GT_open_attempts'] and sealed['views']==sha(OUT/'before_GT.json')
    groups = defaultdict(lambda:defaultdict(list))
    detail, costs, coverage = {}, [], {}
    for name,pin in sorted(sealed['units'].items()):
        r = Path(name)/'sealed.json'
        assert sha(r)==pin
        x = read(r)
        d,v,arm = r.parts[-4:-1]
        assert not x['GT_open_attempts']
        detail[f'{d}/{v}/{arm}'] = dict(receipt=str(r),sha256=pin,seconds=x['seconds'],replaced=x['replaced'])
        for t in x['tasks']:
            groups[d][t['method']].append(t)
        if arm=='REPEAT':
            groups[d]['P'].append(x['parent'])
            groups[d]['RETAIN'].append(x['retained'])
            old = fixed.parent.OUT/'projected'/d/v/'RETAIN_at_P'
            groups[d]['RETAIN_AT_P'].append(dict(x['retained'],method='RETAIN_AT_P',folder=str(old)))

    report = REPORT.with_suffix('.json')
    if report.exists():
        published = read(report)
        assert published['before_eval']==sha(p) and published['detail']==detail
        official = published['official']
    else:
        official = evaluate_many(sealed['tasks'],max_workers=20,use_cache=False)
    slices, official_pins = complete_statistics([t for m in groups.values() for tasks in m.values() for t in tasks])
    values, rows, video_scores = defaultdict(dict), [], {}
    ordering = ('P','RETAIN','RETAIN_AT_P',*(arm+suffix for arm in ARMS for suffix in ('',fixed.PROJECTED)))
    for d,m in sorted(groups.items()):
        for arm in ordering:
            tasks = m[arm]
            assert len({t['video'] for t in tasks})==4
            z,_,error = result(tasks)
            assert error==0 and abs(z['HOTA']-slices[d,'ALL'][arm]['HOTA'])<1e-9
            values[d][arm] = z
            rows.append([d,arm,*[z[k] for k in ('HOTA','DetA','AssA','IDF1','rows')]])
            video_scores[f'{d}/{arm}'] = {t['video']:result([t])[0]['HOTA'] for t in tasks}
    evidence, sensitivity, geometry_evidence = defaultdict(Counter), {}, defaultdict(list)
    for video,plan in sorted(read(OUT/'plan.json')['cases'].items()):
        _,r = photos(video)
        coverage[video] = plan['coverage']
        sensitivity[video] = accuracy(video,evidence,geometry_evidence)
        for arm,price in r['costs'].items():
            costs.append([video,arm,price['samples'],price['tokens'],price['forward'],price['wall'],r['physical_gpu']])
    tests = {}
    for d,m in sorted(values.items()):
        z = lambda a: evidence[d,a,'all']['loss']/evidence[d,a,'all']['total']
        score = lambda a: m[a]['HOTA']
        tests[d] = dict(Brier=z('PROJECTED_FOOT')<min(z('REPEAT'),z('RAW_FOOT')),
                        native=score('PROJECTED_FOOT')>max(score('REPEAT'),score('RETAIN')),
                        rank=score('PROJECTED_FOOT_AT_P')>max(score('REPEAT_AT_P'),score('RAW_FOOT_AT_P'),score('P')))
    selected = ('P','REPEAT_AT_P','RAW_FOOT_AT_P','PROJECTED_FOOT_AT_P')
    questions = [[d,a,g,s['total'],s['truth'],s['TP'],s['FP'],s['recovery'],s['damage'],s['loss']/s['total']]
                 for (d,a,g),s in sorted(evidence.items())]
    text = '# KITTI 以因果脚点投影复核教师判断\n\n'
    passed = all(all(x.values()) for x in tests.values())
    text += f"晋级条件{'全部通过' if passed else '未全部通过'}。八个方向–视频均采用原付费时钟。48 套新预测先封存再官评，复算误差 0.0。生成 GT 打开 0。\n\n"
    text += table(['方向','臂','HOTA','DetA','AssA','IDF1','行数'],rows)
    text += '\n\n'+table(['方向','固定人数切面','表达数',*selected],
                           [[d,g,s['P']['expressions'],*[s[a]['HOTA'] for a in selected]]
                            for (d,g),s in sorted(slices.items()) if g!='ALL'])
    text += '\n\n'+table(['方向','臂','分组','调用数','真匹配','真肯定','误肯定','纠正原错答','引入错答','Brier'],questions)
    text += '\n\n'+table(['视频','无支持','单段支持','双段支持'],
                           [[v,*[n.get(str(k),0) for k in range(3)]] for v,n in sorted(coverage.items())])
    text += '\n\n'+table(['视频','实际地址','像素改变','概率改变','决策改变'],
                           [[v,*[s[k] for k in ('requests','pixels','probabilities','binary')]]
                            for v,s in sorted(sensitivity.items())])
    motion_audit = []
    for (d,group),records in sorted(geometry_evidence.items()):
        y,raw,projected = np.asarray(records).T
        truth = y.astype(bool)
        motion_audit.append([d,group,len(y),int(y.sum()),
                             *[probe.auc(truth,k) if 0 < y.sum() < len(y) else None
                               for k in (raw,projected)]])
    text += '\n\n'+table(['方向','表达切面','地址','真匹配','原位移 AUROC','补偿位移 AUROC'],motion_audit)
    text += '\n\n位移诊断只在预测封存后使用当前指代真值。按脚点位移、当前框对角线和时间间隔归一化后取区间中位数，静止查询反向排序。指代真值含外观等条件，表只反映对这些查询的排序关联。诊断不参与晋级。'
    text += '\n\n'+table(['视频','臂','实际前向','视觉 token','前向秒','测量墙钟秒','GPU'],costs)
    diagnostic = OUT/'geometry_coverage_only.json'
    expansion = read(diagnostic)
    assert expansion['plan']==sha(OUT/'plan.json') and not expansion['GT_open_attempts']
    keys = ('considered','registered_pair','all_lags','extra','extra_with_lag_ge_3')
    text += '\n\n'+table(['视频','候选地址','登记两档','检索 1–6 帧','新增支持','新增中含至少 3 帧间隔'],
                           [[v,*[s[k] for k in keys]] for v,s in sorted(expansion['units'].items())])
    text += '\n\n最后一表是无 GT 的几何覆盖盘点。新增支持地址未用于这轮教师实测或官评。视觉 token 每个地址等量。走原臂的时刻、候选和未改答复一致。前向墙钟从已计划的地址开始。几何准备与 CPU 回放独立于该列。KITTI 仅四个物理录像，机器记录提供各录像点估计。'
    text += '\n\n'+f'[预登记]({NAME}_PROTOCOL.md) · [机器记录]({NAME}.json)\n'
    REPORT.with_suffix('.md').write_text(text,encoding='utf-8')
    write(REPORT.with_suffix('.json'),dict(metrics=values,by_video=video_scores,gates=tests,passed=passed,coverage=coverage,
          results=questions,costs=costs,detail=detail,official=official,official_detail_hashes=official_pins,
          geometry_expansion=expansion,sensitivity=sensitivity,motion_audit=motion_audit,
          slices={f'{d}/{g}':s for (d,g),s in slices.items()},before_eval=sha(p),GT_open_attempts=0))
    print(rows,tests,flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','plan','coverage','launch','worker','replay','evaluate'))
    ap.add_argument('video',nargs='?')
    args = ap.parse_args()
    if args.phase=='worker':
        worker(args.video)
    else:
        globals()[args.phase]()
