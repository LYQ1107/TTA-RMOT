"""Use a leave-track-out shirt reference only within a confirmed volleyball side."""
from argparse import ArgumentParser
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from scripts import a800_face_sports_court_lines as court
from scripts import a800_face_sports_partial_court as partial
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME = 'face_sports_libero_court_palette_20261203'
OUT = partial.OUT.with_name(NAME)
REPORT = partial.REPORT.with_name(NAME)
common,gaze,read,write,sha,compact = court.common,court.gaze,court.read,court.write,court.sha,court.compact
ARMS = ('DIRECT','FIXED','IMAGE_AT_DIRECT','SHAM_AT_DIRECT')


def contrast(colors):
    distance = np.linalg.norm(colors[:,None,:]-colors[None,:,:],axis=2)
    out = np.full(len(colors),np.nan)
    for q,value in enumerate(colors):
        others = np.flatnonzero(np.arange(len(colors))!=q)
        near = distance[np.ix_(others,others)]<=18.
        modes = near.sum(1)
        i = int(np.argmax(modes))
        if modes[i]>=3 and 2*modes[i]>len(others):
            center = np.median(colors[others[near[i]]],axis=0)
            out[q] = np.linalg.norm(value-center)
    return out


def selection(scores):
    indices = np.argsort(-scores,kind='stable')
    if len(indices)<2:
        return None
    a,b = indices[:2]
    return int(a) if scores[a]>=24. and scores[a]-scores[b]>=8. else None


def crop_lab(lab,b,boxes,at):
    x,y,w,h = b
    x0,y0,x1,y1 = np.rint([x+.28*w,y+.18*h,x+.72*w,y+.46*h]).astype(int)
    x0,y0 = max(0,x0),max(0,y0)
    x1,y1 = min(lab.shape[1],x1),min(lab.shape[0],y1)
    size = (x1-x0)*(y1-y0)
    if x1<=x0 or y1<=y0 or size<24:
        return None
    width = np.maximum(0.,np.minimum(x1,boxes[:,0]+boxes[:,2])-np.maximum(x0,boxes[:,0]))
    height = np.maximum(0.,np.minimum(y1,boxes[:,1]+boxes[:,3])-np.maximum(y0,boxes[:,1]))
    overlap = width*height
    overlap[at] = 0.
    if overlap.max()>.35*size:
        return None
    result = np.median(lab[y0:y1,x0:x1].reshape(-1,3),axis=0)
    return result*[100./255.,1.,1.]-[0.,128.,128.]


def observe(bank,frames,sides,box,limit):
    rows = np.full(len(frames),np.nan)
    live = {}
    read_frame = -10
    last = -10
    stats = Counter()
    for f,ix in gaze.by_frame(frames).items():
        if f>limit:
            break
        ix = ix[np.argsort(frames[ix,1],kind='stable')]
        points = ix[np.isfinite(sides[ix])&(np.abs(sides[ix])>=.04)]
        id_map = {int(frames[i,1]):int(np.sign(sides[i])) for i in points}
        if f!=last+1:
            live.clear()
        for t in list(live):
            if t not in id_map or live[t][0]!=id_map[t]:
                live.pop(t)
        last = f
        if not len(points):
            continue
        if f//5!=read_frame//5:
            path = Path(bank['image_root'])/f'{f:06d}.jpg'
            image = cv2.imread(str(path))
            assert image is not None
            lab = cv2.cvtColor(image,cv2.COLOR_BGR2Lab)
            boxes = np.asarray(box[ix])*np.asarray([image.shape[1]/bank['width'],image.shape[0]/bank['height']]*2)
            for i in points:
                at = int(np.flatnonzero(ix==i)[0])
                value = crop_lab(lab,boxes[at],boxes,at)
                if value is None:
                    continue
                t = int(frames[i,1])
                _,colors = live.setdefault(t,(id_map[t],deque(maxlen=5)))
                colors.append((f,value))
                stats['valid_crops']+=1
            read_frame = f
            stats['rgb_frames']+=1
        for sign in (-1,1):
            src,colors = [],[]
            for i in points:
                t = int(frames[i,1])
                if t not in live or id_map[t]!=sign:
                    continue
                _,history = live[t]
                a = [value for time,value in history if f-time<=25]
                if a:
                    src.append(i)
                    colors.append(np.median(a,axis=0))
            if len(src)>=4:
                values = contrast(np.asarray(colors))
                rows[src] = values
                stats['contrast_rows']+=int(np.isfinite(values).sum())
    return rows,dict(stats)


def test():
    colors = np.array([[45.,17.,11.],[46.,16.,10.],[44.,18.,10.],[44.,17.,12.],[78.,0.,0.]])
    a = contrast(colors)
    assert selection(a)==4 and np.all(a[:4]<5.)
    assert selection(np.array([50.,45.,40.])) is None
    assert np.isnan(contrast(np.asarray([[0.,0,0],[50,50,50],[0,50,0],[70,0,0]]))).all()
    print('PASS leave-track-out dominant palette, unique outlier and ambiguous abstention',flush=True)


def measurement(item):
    v,coord = item
    guard = gaze.generation_guard()
    clock = perf_counter()
    cv2.setNumThreads(1)
    md = gaze.subset_metadata(court.TARGET,v)
    if coord['sensor'] is None or not any(z[2]=='libero' for z in court.semantics(md['episodes']).values()):
        return v,dict(path=None)
    p = Path(coord['sensor'])
    assert sha(p)==coord['sha']
    with np.load(p) as data:
        sides = data['values'][2]
    bk = md['videos'][v]
    obs = np.asarray(bk['observations'])
    bbox = np.asarray([r.split(',')[2:6] for r in bk['lines']],float)
    end = int(obs[-1,0])
    values,stats = observe(bk,obs,sides,bbox,end)
    clip,_ = observe(bk,obs,sides,bbox,end//2)
    k = obs[:,0]<=end//2
    np.testing.assert_equal(values[k],clip[k])
    f = OUT/'palette'/f'{v}.npz'
    f.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(f,votes=values,sides=sides)
    assert not guard
    return v,dict(path=str(f),sha=sha(f),stats=stats,seconds=perf_counter()-clock)


def rank(scores,n):
    return np.argsort(np.argsort(-scores,kind='stable'),kind='stable')<n


def decode(obs,x,base,locks,colors,sides,roles,generic):
    result = {a:base.copy() for a in ARMS}
    audit = Counter()
    for i in gaze.by_frame(obs).values():
        i = i[np.argsort(obs[i,1],kind='stable')]
        for q,sign in roles.items():
            side = sign*sides[i]>=.04
            if np.any(side&locks[q,i]&base[q,i]):
                continue
            j = i[side&np.isfinite(colors[i])&generic[i]&~locks[q,i]]
            if len(j)<2:
                continue
            audit['rankable_lists']+=1
            a = colors[j]
            winner = selection(a)
            if winner is None:
                continue
            audit['confident_lists']+=1
            audit['distinct_winner:'+str(int(obs[j[winner],1]))]+=1
            result['DIRECT'][q,j] = False
            result['DIRECT'][q,j[winner]] = True
            result['FIXED'][q,j] = rank(a,int(base[q,j].sum()))
            result['SHAM_AT_DIRECT'][q,j] = rank(np.roll(a,1),1)
            result['IMAGE_AT_DIRECT'][q,j] = rank(sign*(x[j]-.5),1)
    return result,dict(audit)


def predictions(task):
    filename,h,palettes = task
    src = Path(filename)
    assert sha(src)==h
    guard = gaze.generation_guard()
    a = read(src)
    assert not a['GT_open_attempts']
    d,v,_,_,md,obs,base,_ = court.frame.archive.bank(a['unit'])
    p = palettes[v]
    ref = a['unit']['task']
    entries = dict.fromkeys(('BASE',*ARMS),ref)
    info = {}
    scopes = defaultdict(list)
    roles = {}
    for q,(sign,_,scope) in court.semantics(md['episodes']).items():
        scopes[scope].append(v+'+'+md['episodes'][q]['expression_id'])
        if scope=='libero':
            roles[q] = sign
    if p['path'] is not None:
        f = Path(p['path'])
        assert sha(f)==p['sha']
        with np.load(f) as data:
            color,side = data['votes'],data['sides']
        bk = md['videos'][v]
        box = np.asarray([r.split(',')[2:6] for r in bk['lines']],float)
        x = (box[:,0]+box[:,2]*.5)/bk['width']
        locks = lock_rows(obs,base.shape,a['paid'])
        person, = [q for q,e in enumerate(md['episodes']) if e['query_text'].casefold().strip(' .')=='player']
        generic = base[person]
        out,info = decode(obs,x,base,locks,color,side,roles,generic)
        keeps = obs[:,0]<=obs[-1,0]//2
        head,_ = decode(obs[keeps],x[keeps],base[:,keeps],locks[:,keeps],color[keeps],side[keeps],roles,generic[keeps])
        pins = {sha256(np.packbits(base)).digest():ref}
        card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
        for k,m in out.items():
            np.testing.assert_array_equal(m[:,keeps],head[k])
            np.testing.assert_array_equal(m[locks],base[locks])
            key = sha256(np.packbits(m)).digest()
            if key not in pins:
                pins[key] = compact.save_mask(OUT/'units'/d/v/k,md,m.ravel(),card,k,ref)
            entries[k] = pins[key]
    assert not guard
    return common.seal(OUT/'units'/d/v,dict(key=f'{d}/{v}',tasks=entries,scopes=dict(scopes),
                       source={filename:h},audit=dict(rules=info,sensor=p)))


def generate():
    test()
    guard = gaze.generation_guard()
    begin = perf_counter()
    field = partial.OUT/'sensor_seal.json'
    before = common.oracle_archive.OUT/'before_GT.json'
    a,b = read(field),read(before)
    assert not a['GT_open_attempts'] and not b['GT_open_attempts']
    with ProcessPoolExecutor(12) as pool:
        palettes = dict(pool.map(measurement,a['videos'].items()))
    sensors = OUT/'sensor_seal.json'
    write(sensors,dict(palettes=palettes,GT_open_attempts=0,field_sha=sha(field),seconds=perf_counter()-begin))
    print('SEALED RGB PALETTES',{v:p['stats'] for v,p in palettes.items() if p['path']},flush=True)
    inputs = [(f,h,palettes) for f,h in sorted(b['plans'].items()) if Path(f).parent.name in court.SOURCES]
    assert len(inputs)==90
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(predictions,inputs))
    protocol = REPORT.with_name(NAME+'_PROTOCOL.md')
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (sensors,field,before,protocol)},
          GT_open_attempts=0,totals=dict(queries=932,calls=1816,tokens=318088),seconds=perf_counter()-begin))
    print('SEALED 90 SportsMOT masks',flush=True)


def evaluate():
    pairs = [(a,'BASE') for a in ARMS]+[('DIRECT',a) for a in ('IMAGE_AT_DIRECT','SHAM_AT_DIRECT')]
    r = common.evaluate(OUT,methods=ARMS,expected_units=90,comparisons=pairs)
    m = r['metrics']['native']
    subset = court.scope_summary(OUT)
    passed = all(v['DIRECT']['HOTA']>=v['BASE']['HOTA']+.25 and v['FIXED']['HOTA']>v['BASE']['HOTA']
                 and v['DIRECT']['HOTA']>max(v[a]['HOTA'] for a in ('IMAGE_AT_DIRECT','SHAM_AT_DIRECT'))
                 for v in m.values())
    results = []
    for d,x in m.items():
        for a,y in x.items():
            edits = [s[a] for key,s in r['fixed_match_edits'].items() if key.startswith(f'native/{d}/') and a in s]
            change = np.sum(edits,axis=0).tolist() if edits else [0,0,0,0]
            l = subset[d][a]['libero']
            results.append([d,a,y['HOTA'],y['HOTA']-x['BASE']['HOTA'],y['DetA'],y['AssA'],l['HOTA'],
                            l['HOTA']-subset[d]['BASE']['libero']['HOTA'],l['TP50'],l['FP50'],*change])
    palette = read(OUT/'sensor_seal.json')
    coverage = [[v,*[x['stats'].get(k,0) for k in ('rgb_frames','valid_crops','contrast_rows')],x['seconds']]
                for v,x in palette['palettes'].items() if x['path']]
    write(REPORT.with_suffix('.json'),dict(r,gate=passed,slices=subset,palette=coverage))
    report = [
        '# SportsMOT 以场地侧别确定自由人队服参照',
        f'两向 90 单元、932 条方向–表达。联合门槛 {passed}。独立官评复算误差 0.0。',
        table(['方向','方案','HOTA','差','DetA','AssA','自由人 HOTA','自由人差','自由人 TP50','自由人 FP50',
               '增真','撤真','增假','撤假'],results),
        table(['录像','原图帧','可用球衣裁剪','可测颜色反差行','含前缀复验秒'],coverage),
        '轨迹、源预报、付费和候选固定。新增模型、教师、GPU 与生成 GT 打开为 0。'
        '前缀核验逐行相同。数值为开发集，全组原录像 bootstrap 见机器文件。',
        f'[预登记]({NAME}_PROTOCOL.md) · [场线参照]({partial.NAME}.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(report)+'\n',encoding='utf-8')
    print(passed,results,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
