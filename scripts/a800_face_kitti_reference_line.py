"""Compare true and shifted image reference lines at matched frozen-teacher addresses."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
from scipy.stats import rankdata

from flex_uda.teacher.decompose_inputs import images_sha
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_kitti_query_refresh import side_queries
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_reference_line_20261203'
OUT = full.OUT.with_name(NAME)
MODULE = 'scripts.a800_face_kitti_reference_line'
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write
ARMS = ('ORIGINAL','CENTER','SHIFTED')
CONTEXT = ' The cyan vertical guide marks the horizontal center of Image 1.'
TARGET = 'KITTI-V2'


def guide(im, position):
    w,h = im.size
    x = round(position*(w-1))
    segment = max(1,h//5)
    draw_width = max(1,w//240)
    scene = im.copy()
    brush = ImageDraw.Draw(scene)
    brush.line((x,0,x,segment-1),fill=(30,230,255),width=draw_width)
    brush.line((x,h-segment,x,h-1),fill=(30,230,255),width=draw_width)
    return scene


def digest(*args):
    return sha256('/'.join(map(str,args)).encode()).hexdigest()


def choose(video, obs, queries):
    frames = gaze.by_frame(obs)
    eligible = [int(f) for f,cols in frames.items() if len(cols)>=2]
    qs = defaultdict(list)
    for yes,q in zip(side_queries([r['query_text'] for r in queries]),queries,strict=True):
        if yes and (p:=parse(q['query_text'])) and p[1]=='location':
            qs[p[0]].append(q)
    rows = []
    for f in [eligible[i] for i in np.rint(np.linspace(0,len(eligible)-1,8)).astype(int)]:
        tracks = sorted(map(int,obs[frames[f],1]))
        for side in ('left','right'):
            q = min(qs[side],key=lambda row:digest(video,f,side,row['query_id']))
            rows.append(dict(frame=f,tracks=tracks,query=q,side=side,
                             shifted=.25 if int(digest(video,f),16)%2 else .75))
    assert len({(x['frame'],x['query']['query_id']) for x in rows})==16
    return rows


def contract():
    image = Image.new('RGB',(128,64),(0,0,0))
    a,b = [np.asarray(guide(image,x)) for x in (.5,.25)]
    assert not np.asarray(image).any() and a.sum()==b.sum() and a.sum()>0
    assert not a[16:48].any() and not b[16:48].any() and not np.array_equal(a,b)
    q = [dict(query_text='automobiles are located to the left',query_id='a'),
         dict(query_text='cars on the right side',query_id='c')]
    obs = np.array([(t,k) for t in range(16) for k in (1,2,3)])
    rows = choose('camera',obs,q)
    assert all(x['tracks']==[1,2,3] for x in rows)
    assert all(rows[i]['frame'] < rows[i+2]['frame'] for i in range(0,14,2))
    print('PASS equal mark pixels, unchanged crop area, deterministic causal list census',flush=True)


def plan():
    guard = gaze.generation_guard()
    contract()
    upstream = full.OUT/'plan.json'
    cases = {}
    for u in read(upstream)['cases']:
        c = u['case']
        if c['pair']!='C2':
            continue
        v = c['evaluated_video']
        query_path = Path(c['temporal_queries'])
        assert sha(query_path)==c['temporal_queries_sha256']
        md = gaze.subset_metadata(TARGET,v)
        queries = read(query_path)['queries']
        assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
        rows = choose(v,np.asarray(md['videos'][v]['observations']),queries)
        cases[v] = dict(lists=rows,queries_sha=sha(query_path))
    assert len(cases)==4 and not guard
    write(OUT/'plan.json',dict(cases=cases,upstream_sha=sha(upstream),GT_open_attempts=0))
    print({v:sum(len(x['tracks']) for x in a['lists']) for v,a in cases.items()},flush=True)


def reference_input(arm,row,images,prompt):
    if arm=='ORIGINAL':
        return images,prompt
    return [guide(images[0],.5 if arm=='CENTER' else row['shifted']),images[1]],prompt+CONTEXT


def worker(video, *, output=OUT, arms=ARMS, variant=reference_input, render=None, observe=None, native_routes=False):
    from scripts.a800_face_causal_pareto_kd import configure

    guard = gaze.generation_guard()
    configure()
    master = output/'plan.json'
    root = output/video
    root.mkdir(parents=True,exist_ok=True)
    pin = root/'sealed.json'
    if pin.exists():
        u = read(pin)
        assert not u['GT_open_attempts'] and u['plan']==sha(master) and u['scores_sha']==sha(root/'scores.json')
        return
    source = read(master)
    assert not source['GT_open_attempts']
    case = source['cases'][video]
    md = gaze.subset_metadata(TARGET,video)['videos'][video]
    obs = np.asarray(md['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in md['lines']],dtype=float)
    history = []
    spec = dict(target=TARGET,video_id=video,image_root=md['image_root'],observations=history,
                image_offset=0,extension='.png',delta=1)
    clock = perf_counter()
    T = full.run.raw.IncrementalTeacher
    cache = root/'reference_answers.sqlite'
    if cache.exists():
        cache.rename(cache.with_name(f'prior_{cache.stat().st_mtime_ns}.sqlite'))
    te = T(full.run.cold.kd.ROOT,[],cache,pf_mode='FACE_V6')
    if observe is not None:
        observe(te.backend)
    te.set_videos([spec])
    old = 0
    values = []
    cost = {n:dict(samples=0,tokens=0,forward=0.,wall=0.) for n in arms}
    for row in case['lists']:
        time = row['frame']
        end = int(np.searchsorted(obs[:,0],time,side='right'))
        history.extend(dict(frame_id=int(f),track_id=int(k),bbox_xywh=b.tolist())
                       for (f,k),b in zip(obs[old:end],boxes[old:end],strict=True))
        old = end
        te.set_videos([spec])
        q = row['query']
        ordered = [dict(target=TARGET,video_id=video,frame_id=time,track_id=k,query_text=q['query_text'],
                        query_id=q['query_id'],view=q['view']) for k in row['tracks']]
        for start in range(0,len(ordered),4):
            batch = ordered[start:start+4]
            prepared = [te.prepare(a) for a in batch]
            assert all(max(info['clip']['causal_frames'])<=time and
                       len(images)==(1 if native_routes and info['clip']['route']=='FOVEAL_CLEAN' else 2)
                       for _,images,_,info in prepared)
            arm_data = {}
            for arm in arms:
                timer = perf_counter()
                if render is None:
                    variants = [variant(arm,row,imgs,p) for _,imgs,p,_ in prepared]
                else:
                    variants = [render(arm,row,imgs,p,info,te) for _,imgs,p,info in prepared]
                inputs,prompts = map(list,zip(*variants,strict=True))
                answers = te.backend.forward(inputs,prompts)
                assert len(answers)==len(batch)
                assert all(a['frozen_weight_sha256']==full.run.raw.visual.EXPECTED_WEIGHT_SHA for a in answers)
                for j,a in enumerate(answers):
                    assert all(a['visual_tokens']==arm_data[p][j]['tokens'] for p in arm_data)
                a_cost = cost[arm]
                a_cost['samples']+=len(batch)
                a_cost['tokens']+=sum(a['visual_tokens'] for a in answers)
                a_cost['forward']+=answers[0]['batch_forward_seconds']
                a_cost['wall']+=perf_counter()-timer
                arm_data[arm] = [dict(prob=a['yes_probability'],tokens=a['visual_tokens'],
                                      visual=images_sha(imgs),prompt_sha256=digest(p),
                                      **a.get('extra_evidence',{}))
                                 for a,imgs,p in zip(answers,inputs,prompts,strict=True)]
            for j,row_req in enumerate(batch):
                key,imgs,p,info = prepared[j]
                values.append(dict(row_req,side=row['side'],key=key,local_sha256=images_sha([imgs[-1]]),
                                   causal_frames=info['clip']['causal_frames'],arms={n:arm_data[n][j] for n in arms}))
    model = te.close()
    assert not guard and not model['cache_hits'] and model['backend_unmodified']
    total = sum(len(x['tracks']) for x in case['lists'])
    assert len(values)==total and all(a['samples']==total for a in cost.values())
    scores = root/'scores.json'
    write(scores,values)
    write(pin,dict(plan=sha(master),scores_sha=sha(scores),rows=total,wall_seconds=perf_counter()-clock,
                   costs=cost,teacher=model,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],GT_open_attempts=0))
    print(video,total,[round(cost[a]['forward'],2) for a in arms],flush=True)


def launch(*, output=OUT, module=MODULE, expected=4, worker_flags=()):
    guard = gaze.generation_guard()
    p = output/'plan.json'
    cases = read(p)['cases']
    assert len(cases)==expected
    pending = [v for v in cases if not (output/v/'sealed.json').exists()]
    if pending:
        snapshot = full.run.cold.snapshot()
        cards = [g for g,s in snapshot.items() if full.run.cold.admitted(s) and not s['jobs']]
        assert len(cards)>=len(pending)
        assigned = dict(zip(pending,cards[:len(pending)],strict=True))
        write(output/'admission.json',dict(cards=assigned,plan=sha(p),snapshot=snapshot))

        def execute(item):
            v,gpu = item
            with (output/f'worker_{v}.log').open('a') as log:
                subprocess.run([sys.executable,'-u','-m',module,'worker',v,*worker_flags],check=True,
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=subprocess.STDOUT)

        with ThreadPoolExecutor(len(pending)) as pool:
            list(pool.map(execute,assigned.items()))
    pins = {}
    for v in cases:
        s = output/v/'sealed.json'
        r = read(s)
        assert not r['GT_open_attempts'] and r['plan']==sha(p) and r['scores_sha']==sha(s.with_name('scores.json'))
        pins[v]=sha(s)
    assert not guard
    write(output/'before_GT.json',dict(pins=pins,plan=sha(p),GT_open_attempts=0))


def auc(y,p):
    n = y.sum()
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))


def metrics(cases, arms=ARMS):
    y = np.concatenate([a['truth'] for a in cases])
    out = {}
    for arm in arms:
        prob = np.concatenate([a['prob'][arm] for a in cases])
        matched = {}
        for d in ('C2','C5'):
            count = 0
            for row in cases:
                rank = np.lexsort((row['track_ids'],-row['prob'][arm]))
                count += int(row['truth'][rank[:row['counts'][d]]].sum())
            matched[d]=count
        mixed = [auc(a['truth'],a['prob'][arm]) for a in cases if 0<a['truth'].sum()<len(a['truth'])]
        out[arm] = dict(Brier=float(np.square(prob-y).mean()),TP=int((y & (prob>=.5)).sum()),
                        FP=int((~y & (prob>=.5)).sum()),FN=int((y & (prob<.5)).sum()),matches=matched,
                        macro_AUC=float(np.mean(mixed)) if mixed else None)
    return out


def report():
    from scripts.a800_face_proxy_risk import truth

    pin = OUT/'before_GT.json'
    reg = read(pin)
    assert not reg['GT_open_attempts'] and sha(OUT/'plan.json')==reg['plan']
    panels,cases,costs = defaultdict(list),[],[]
    parent = read(full.OUT/'before_GT.json')
    for v,h in reg['pins'].items():
        folder = OUT/v
        sealed = folder/'sealed.json'
        assert h==sha(sealed)
        r = read(sealed)
        assert not r['GT_open_attempts'] and sha(folder/'scores.json')==r['scores_sha']
        md = gaze.subset_metadata(TARGET,v)
        labels = truth(md,TARGET,v)
        obs = np.asarray(md['videos'][v]['observations'])
        ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
        index = {(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
        donor = {}
        for d in ('C2','C5'):
            task = next(x for x in parent['tasks'] if (x['pair'],x['video'],x['method'])==(d,v,'REFRESH'))
            p = Path(task['folder'])
            assert sha(p/'predictions_seal.json')==parent['predictions'][str(p)]
            donor[d]=gaze.mask_from_seal(p,md)
        grouped = defaultdict(list)
        for a in read(folder/'scores.json'):
            grouped[a['frame_id'],a['query_id']].append(a)
        assert len(grouped)==16
        for (frame,q),rows in grouped.items():
            tid = [a['track_id'] for a in rows]
            ix = [index[frame,k] for k in tid]
            i = ids[q]
            panels[v].append(dict(track_ids=tid,truth=np.asarray(labels[i,ix],bool),side=rows[0]['side'],
                                   counts={d:int(r[i,ix].sum()) for d,r in donor.items()},
                                   prob={arm:np.array([x['arms'][arm]['prob'] for x in rows]) for arm in ARMS}))
        cases.extend(panels[v])
        for arm,r_cost in r['costs'].items():
            costs.append([v,arm,r_cost['samples'],r_cost['tokens'],r_cost['forward'],r_cost['wall']])
    aggregate = metrics(cases)
    arms = ('ORIGINAL','SHIFTED')
    check = aggregate['CENTER']
    passed = all(check['Brier']<aggregate[a]['Brier'] and all(check['matches'][d]>aggregate[a]['matches'][d]
                                                            for d in ('C2','C5')) for a in arms)
    groups = {'全部':aggregate,**{v:metrics(panels[v]) for v in panels},
              **{s:metrics([a for a in cases if a['side']==s]) for s in ('left','right')}}
    rows = [[k,a,*[r[p] for p in ('Brier','macro_AUC','TP','FP','FN')],r['matches']['C2'],r['matches']['C5']]
            for k,g in groups.items() for a,r in g.items()]
    ceilings = []
    for d in ('C2','C5'):
        allocated = sum(x['counts'][d] for x in cases)
        available = sum(int(x['truth'].sum()) for x in cases)
        hit_cap = sum(min(x['counts'][d],int(x['truth'].sum())) for x in cases)
        ceilings.append([d,allocated,available,hit_cap,*[aggregate[a]['matches'][d] for a in ARMS]])
    out = full.run.PUBLIC/NAME
    write(out.with_suffix('.json'),dict(before_GT=sha(pin),groups=groups,cost=costs,passed=passed,lists=len(cases),
                                       fixed_count_matching_ceilings=ceilings))
    out.with_suffix('.md').write_text('\n\n'.join((
        '# 冻结教师的同地址参考线实验',
        '在 KITTI 四视频取相同候选、两图输入、批次、原有问题与因果轨迹。CENTER 与 SHIFTED 共用参考说明，只有线的位置不同。'
        '原版、真实参考线、错参考线各独立运行。全部分数封存后读取官方候选匹配。',
        table(['分组','输入','Brier','混合名单 AUROC','TP@.5','FP@.5','FN@.5','固定 C2 人数命中','固定 C5 人数命中'],rows),
        table(['视频','输入','真实调用','视觉 token','GPU 前向秒','干预与前向秒'],costs),
        '事后容量核对使用官方匹配。在各名单保持原选人数时，上界取该人数与可匹配候选数的最小值。',
        table(['人数来源','原总名额','存在的匹配候选','固定人数命中上界',*ARMS],ceilings),
        f'通过预登记门槛 {passed}。每臂 {len(cases)} 个完全相同的问题名单。'
        '本试验隔离视觉观察，对端到端 HOTA 和冷启动不下结论。',
        f'[预登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(aggregate,passed,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','plan','launch','worker','report'))
    cli.add_argument('video',nargs='?')
    a = cli.parse_args()
    worker(a.video) if a.phase=='worker' else globals()[a.phase]()
