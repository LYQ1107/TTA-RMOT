"""Measure torso-relative leg motion and expose the same evidence to frozen Qwen."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image

from scripts import a800_face_kitti_accounted_surround as runtime
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_articulated_motion_20261203'
MODULE = 'scripts.a800_face_kitti_articulated_motion'
OUT = runtime.OUT.with_name(NAME)
REPORT = runtime.REPORT.with_name(NAME)
prior,gaze,read,write,sha = runtime.prior,runtime.gaze,runtime.read,runtime.write,runtime.sha
ARMS = ('BASE','NOTE','ARROWS','SHAM')
W,H = 56,96
LAG = 2
NOTE = (' The magenta arrows, when visible near the marked person’s legs in Image 1, show local leg '
        'motion relative to the torso between two observed frames. They do not show camera motion. '
        'Use the images and the expression to judge the highlighted person.')


def normalize(gray, box):
    x,y,r,b = np.asarray(box)
    h,w = gray.shape
    width,height = r-x,b-y
    if width<16 or height<40:
        return None
    visible = max(0.,min(r,w)-max(x,0))*max(0.,min(b,h)-max(y,0))/(width*height)
    if visible<.9:
        return None
    transform = np.array([[width/W,0.,x],[0.,height/H,y]])
    return cv2.warpAffine(gray,transform,(W,H),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def lk(a,b,area):
    left,top,right,bottom = np.rint(np.asarray(area)*[W,H,W,H]).astype(int)
    active = np.zeros_like(a)
    active[top:bottom,left:right] = 255
    x = cv2.goodFeaturesToTrack(a,maxCorners=32,qualityLevel=.01,minDistance=4,mask=active,blockSize=5)
    if x is None or len(x)<4:
        return None
    opts = dict(winSize=(13,13),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,20,.03))
    y,good,_ = cv2.calcOpticalFlowPyrLK(a,b,x,None,**opts)
    reverse,back,_ = cv2.calcOpticalFlowPyrLK(b,a,y,None,**opts)
    x,y,reverse = (np.asarray(p).reshape(-1,2) for p in (x,y,reverse))
    keep = (good.ravel()==1)&(back.ravel()==1)&(np.linalg.norm(reverse-x,axis=1)<=1.25)
    keep &= (y[:,0]>=left)&(y[:,0]<right)&(y[:,1]>=top)&(y[:,1]<bottom)
    if keep.sum()<4:
        return None
    return y[keep],y[keep]-x[keep]


def body_flow(previous,current):
    torso = lk(previous,current,(.25,.20,.75,.54))
    legs = lk(previous,current,(.20,.60,.80,.92))
    if torso is None or legs is None:
        return None
    common = np.median(torso[1],axis=0)
    shift = legs[1]-common
    mag = np.linalg.norm(shift,axis=1)
    chosen = np.argsort(-mag,kind='stable')[:4]
    return dict(score=float(np.quantile(mag,.75)),torso=common.tolist(),
                points=legs[0][chosen].tolist(),vectors=shift[chosen].tolist(),
                tracks=[len(torso[0]),len(legs[0])])


def contract():
    cv2.setNumThreads(1)
    source = np.random.RandomState(0).randint(0,256,(H,W)).astype(np.uint8)
    rigid = cv2.warpAffine(source,np.array([[1.,0.,2.],[0.,1.,0.]]),(W,H),borderMode=cv2.BORDER_REFLECT)
    leg = rigid.copy()
    leg[int(.56*H):] = cv2.warpAffine(source,np.array([[1.,0.,6.],[0.,1.,0.]]),(W,H),
                                   borderMode=cv2.BORDER_REFLECT)[int(.56*H):]
    a,b = [body_flow(source,x) for x in (rigid,leg)]
    assert a is not None and b is not None and a['score']<.35 and b['score']>2.
    assert len(a['points'])==len(b['vectors'])==4
    assert body_flow(np.zeros_like(source),source) is None
    print('PASS rigid-shift removal, articulated leg response and no-texture abstention',flush=True)


def observe(v,bank,scoped,paid,queries,base,cutoff):
    obs = np.asarray(bank['observations'])
    boxes = np.asarray([r.split(',')[2:6] for r in bank['lines']],float)
    boxes[:,2:] += boxes[:,:2]
    types,_ = prior.typed_candidates(bank)
    frames = {int(f):{int(obs[i,1]):int(i) for i in ix}
              for f,ix in gaze.by_frame(obs).items() if f<=cutoff}
    root = Path(bank['image_root'])
    @lru_cache(maxsize=4)
    def image(t):
        with Image.open(root/f'{t:06d}.png') as p:
            return np.asarray(p.convert('L'))

    visits = Counter()
    rows,signals,last = [],{},{}
    for f,current in frames.items():
        before = frames.get(f-LAG,{})
        mid = frames.get(f-1,{})
        ids = [t for t,i in current.items() if types[i]==2 and t in mid and t in before]
        if not ids:
            continue
        a,b = image(f-LAG),image(f)
        local = {}
        for t in sorted(ids):
            now,past = normalize(b,boxes[current[t]]),normalize(a,boxes[before[t]])
            if now is None or past is None:
                continue
            tracked = body_flow(past,now)
            if tracked is not None:
                local[t] = tracked
                signals[current[t]] = tracked['score']
        if len(local)<2 or f not in paid:
            continue
        tracks = list(local)
        for kind,available in scoped.items():
            if visits[kind]>=8 or f-last.get(kind,-100)<10:
                continue
            q = min(available,key=lambda k:prior.probe.digest(v,f,kind,queries[k]['query_id']))
            visits[kind] += 1
            last[kind] = f
            rows.append(dict(frame=f,side=kind,tracks=tracks,query=queries[q],
                             shape=list(b.shape[::-1]),flow=local,
                             counts={d:int(m[q,[current[t] for t in tracks]].sum()) for d,m in base.items()},
                             image_sha={str(t):sha(root/f'{t:06d}.png') for t in (f-LAG,f)}))
    return rows,signals,dict(visits)


def prepare_one(item):
    v,refs = item
    cv2.setNumThreads(1)
    guard = gaze.generation_guard()
    clock = perf_counter()
    paid,masks = set(),{}
    md = None
    for file,digest in refs:
        p = Path(file)
        assert sha(p)==digest
        u = read(p)
        d,video,_,target,md,obs,base,_ = prior.archive.bank(u['unit'])
        assert v==video and target==prior.TARGET and not u['GT_open_attempts']
        paid.update(r[0] for r in u['paid'])
        masks[d] = base
    ref = prior.archive.full.independent.primary.case_table()['C2',v]
    qfile = Path(ref['temporal_queries'])
    assert sha(qfile)==ref['temporal_queries_sha256']
    queries = read(qfile)['queries']
    assert [q['query_id'] for q in queries]==[e['expression_id'] for e in md['episodes']]
    scoped = {g:[i for i,_ in items] for (g,k),items in prior.previous.queries_by_motion(queries).items() if k==2}
    bank = md['videos'][v]
    end = int(obs[-1,0])
    params = v,bank,scoped,paid,queries,masks
    rows,signals,visits = observe(*params,end)
    earlier,seen,_ = observe(*params,end//2)
    assert earlier==[r for r in rows if r['frame']<=end//2]
    assert seen=={i:r for i,r in signals.items() if obs[i,0]<=end//2}
    path = OUT/'signals'/f'{v}.json'
    write(path,dict(rows=signals,ordered_observations=len(obs)))
    assert not guard
    return v,dict(lists=rows,refs=refs,queries_sha=sha(qfile),sensor=str(path),sensor_sha=sha(path),
                  visits=visits,scope={k:len(r) for k,r in scoped.items()},candidates=len(signals),
                  seconds=perf_counter()-clock)


def plan():
    contract()
    guard = gaze.generation_guard()
    source = prior.common.oracle_archive.OUT/'before_GT.json'
    data = read(source)
    assert not data['GT_open_attempts']
    group = defaultdict(list)
    for f,h in sorted(data['plans'].items()):
        p = Path(f)
        if p.parent.name in prior.DIRECTIONS:
            group[p.stem].append((f,h))
    assert len(group)==4 and all(len(r)==2 for r in group.values())
    with ProcessPoolExecutor(4) as pool:
        cases = dict(pool.map(prepare_one,sorted(group.items())))
    assert not guard and any(r['lists'] for r in cases.values())
    p = OUT/'plan.json'
    write(p,dict(cases=cases,source=str(source),source_sha=sha(source),GT_open_attempts=0))
    for part in (0,1):
        write(OUT/f'part{part}'/'plan.json',dict(plan=sha(p),GT_open_attempts=0,
                         cases={v:dict(lists=r['lists'][part::2]) for v,r in cases.items()}))
    print('SEALED SENSORS',{v:[r['candidates'],len(r['lists']),sum(len(s['tracks']) for s in r['lists'])]
                            for v,r in cases.items()},flush=True)


def render(arm,row,images,prompt,info,_):
    if arm=='BASE':
        return images,prompt
    if arm=='NOTE':
        return images,prompt+NOTE
    t = info['track_id']
    other = row['tracks'][(row['tracks'].index(t)+1)%len(row['tracks'])]
    points = row['flow'][str(t)]['points']
    displacements = row['flow'][str(t if arm=='ARROWS' else other)]['vectors']
    box = np.asarray(info['input']['bbox'])
    factor = np.asarray(images[0].size)/row['shape']
    delta = (box[2:]-box[:2]) / [W,H] * factor
    origin = box[:2]*factor
    scene = np.asarray(images[0]).copy()
    for spot,step in zip(points,displacements,strict=True):
        if np.linalg.norm(step)<.30:
            continue
        tail = np.rint(origin+(spot-np.clip(step,-10.,10.))*delta).astype(int)
        tip = np.rint(origin+spot*delta).astype(int)
        cv2.arrowedLine(scene,tuple(tail),tuple(tip),(230,45,230),1,cv2.LINE_8,tipLength=.35)
    return [Image.fromarray(scene),images[1]],prompt+NOTE


def worker(video,part):
    cv2.setNumThreads(1)
    prior.probe.worker(video,output=OUT/f'part{part}',arms=ARMS,render=render)


def launch():
    runtime.OUT,runtime.MODULE = OUT,MODULE
    runtime.launch()


def report():
    from scripts.a800_face_proxy_risk import truth

    source = OUT/'before_GT.json'
    sealed = read(source)
    p = OUT/'plan.json'
    plan = read(p)
    assert sealed['plan']==sha(p) and sealed['GT_open_attempts']==plan['GT_open_attempts']==0
    choices, costs, rows_count = [],[],0
    rendered = Counter()
    scope = {v:{k:r[k] for k in ('scope','candidates','seconds','visits')} for v,r in plan['cases'].items()}
    for file,h in sealed['pins'].items():
        pin = Path(file)
        assert sha(pin)==h
        r = read(pin)
        score = pin.with_name('scores.json')
        assert sha(score)==r['scores_sha'] and not r['teacher']['cache_hits']
        v = pin.parent.name
        ref = plan['cases'][v]
        assert sha(Path(ref['sensor']))==ref['sensor_sha']
        md = gaze.subset_metadata(prior.TARGET,v)
        y = truth(md,prior.TARGET,v)
        qi = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
        j = {tuple(obs):i for i,obs in enumerate(md['videos'][v]['observations'])}
        available = {(r['frame_id'],r['query_id'],r['track_id']):r for r in read(score)}
        lists = read(pin.parents[1]/'plan.json')['cases'][v]['lists']
        for a in lists:
            f,q = a['frame'],a['query']['query_id']
            rows = [available.pop((f,q,t)) for t in a['tracks']]
            yq = np.asarray(y[qi[q],[j[f,t] for t in a['tracks']]],bool)
            for row in rows:
                assert max(row['causal_frames'])<=f
                h = [row['arms'][k] for k in ARMS]
                assert len({z['tokens'] for z in h})==1
                assert h[0]['visual']==h[1]['visual']
                assert h[1]['prompt_sha256']==h[2]['prompt_sha256']==h[3]['prompt_sha256']
                rendered['ARROWS'] += int(h[2]['visual']!=h[0]['visual'])
                rendered['SHAM'] += int(h[3]['visual']!=h[0]['visual'])
            s = np.array([a['flow'][str(t)]['score'] for t in a['tracks']])
            if a['side']=='still':
                s = -s
            raw = {k:np.array([r['arms'][k]['prob'] for r in rows]) for k in ARMS}
            choices.append(dict(video=v,scope=a['side'],truth=yq,prob=raw,track_ids=a['tracks'],
                                counts=a['counts'],gait=s,sham=np.roll(s,-1)))
            rows_count += len(rows)
        assert not available
        for k,z in r['costs'].items():
            costs.append([v,pin.parent.parent.name,r['physical_gpu'],k,z['samples'],z['tokens'],z['forward'],
                          r['teacher']['peak_allocated_bytes']/1024**3])
    groups = {'全部':choices}
    for s in ('moving','still',*plan['cases']):
        rs = [r for r in choices if s in (r['video'],r['scope'])]
        if rs:
            groups[s] = rs
    scores = {k:prior.probe.metrics(r,ARMS) for k,r in groups.items()}
    total = scores['全部']
    gate = (total['ARROWS']['Brier']<=min(total[a]['Brier'] for a in ('BASE','NOTE','SHAM'))-.005
            and all(total['ARROWS']['matches'][d]>=1+max(total[a]['matches'][d] for a in ('BASE','NOTE','SHAM'))
                    for d in prior.DIRECTIONS))

    def score(group,k):
        values = [prior.probe.auc(r['truth'],r[k]) for r in group if 0<r['truth'].sum()<len(r['truth'])]
        return float(np.mean(values)) if values else None

    sensor = [[k,len(r),score(r,'gait'),score(r,'sham')] for k,r in groups.items()]
    write(REPORT.with_suffix('.json'),dict(GT_open_attempts=0,source=sha(source),gate=gate,metrics=scores,scope=scope,
          sensor=sensor,costs=costs,addresses=rows_count,calls=rows_count*len(ARMS),rendered=dict(rendered),
          seconds=sealed['seconds']))
    text = [
        '# KITTI 腿部相对运动的可辨识性',
        f'四视频预检查，共 {len(choices)} 个帧–表达列表、{rows_count} 个共同候选。晋级 {gate}。',
        table(['视频','有效光流候选','送教师列表','原图测量含前缀复验秒'],
              [[v,r['candidates'],sum(r['visits'].values()),r['seconds']] for v,r in scope.items()]),
        table(['组','帧表达列表','真实腿部运动帧内 AUROC','错配腿部运动帧内 AUROC'],sensor),
        table(['组','臂','Brier','帧内 AUROC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],
              [[g,k,o['Brier'],o['macro_AUC'],o['TP'],o['FP'],o['FN'],*o['matches'].values()]
               for g,r in scores.items() for k,o in r.items()]),
        table(['视频','分片','GPU','臂','调用','视觉位置','前向秒','峰值 GiB'],costs),
        f'真实前向 {rows_count*len(ARMS)} 次，启动到封存 {sealed["seconds"]:.2f} 秒。'
        f'真实及错配箭头分别改动 {rendered["ARROWS"]}/{rendered["SHAM"]} 个候选的输入像素。'
        '冻结模型 SHA 匹配，缓存 0，生成打开 GT 0，未来帧 0。独立 GT 评测。'
        '运动分及冻结教师评价局限在有可用原图裁剪的 DEV 列表。未产生整集 HOTA 或端到端速度结论。',
        f'[预登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gate,sensor,total,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('plan','worker','launch','report'))
    parser.add_argument('video',nargs='?')
    parser.add_argument('part',type=int,nargs='?')
    args = parser.parse_args()
    worker(args.video,args.part) if args.phase=='worker' else globals()[args.phase]()
