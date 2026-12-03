"""Project SportsMOT feet onto a color-and-line court reference."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from flex_uda.active.team_evidence import RelativeSide
from scripts import a800_face_cardinality_containment as frame
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_sports_court_lines_20261203'
OUT = frame.OUT.with_name(NAME)
REPORT = frame.REPORT.with_name(NAME)
common,gaze,read,write,sha,compact = frame.common,frame.gaze,frame.read,frame.write,frame.sha,frame.compact
ARMS = ('COLOR','COURT','COURT_AT_BASE','IMAGE_AT_COURT','TRACK_AT_COURT')
TARGET = 'SportsMOT'
SOURCES = ('C3','C4')
UNIT = np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]],np.float32)


def project(points,matrix):
    return cv2.perspectiveTransform(np.asarray(points,np.float32).reshape(-1,1,2),matrix).reshape(-1,2)


def visible_quad(hsv):
    h,w = hsv.shape[:2]
    hue,sat,lum = hsv.transpose(2,0,1)
    warm = ((hue<=24)|(hue>=172))&(sat>=57)&(lum>=106)
    warm[:round(h*.31)] = False
    warm[round(h*.94):] = False
    mask = warm.astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((11,11),np.uint8))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    shapes,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not shapes:
        return None
    hull = cv2.convexHull(max(shapes,key=cv2.contourArea))
    area = cv2.contourArea(hull)
    if not .11<=area/(w*h)<=.62:
        return None
    hull_size = cv2.arcLength(hull,True)
    for fraction in (.008,.015,.024,.036,.05):
        outline = cv2.approxPolyDP(hull,hull_size*fraction,True)
        if len(outline)!=4 or cv2.contourArea(outline)<.87*area:
            continue
        xy = outline.reshape(4,2)
        height = xy[np.argsort(xy[:,1],kind='stable')]
        top = height[:2][np.argsort(height[:2,0],kind='stable')]
        bottom = height[2:][np.argsort(height[2:,0],kind='stable')]
        if min(top[1,0]-top[0,0],bottom[1,0]-bottom[0,0])<.20*w:
            continue
        if min(bottom[:,1])-max(top[:,1])<.14*h:
            continue
        if max(np.ptp(top[:,1]),np.ptp(bottom[:,1]))>.085*h:
            continue
        if np.any(top[:,0]<.02*w) or np.any(top[:,0]>.98*w):
            continue
        pix = np.vstack((top,bottom[::-1])).astype(np.float32)
        check = np.zeros_like(mask)
        cv2.fillConvexPoly(check,pix.astype(int),1)
        if np.count_nonzero(warm&(check>0))/max(1,int(check.sum()))<.73:
            continue
        return pix,check
    return None


def check_lines(hsv,roi,matrix):
    valid = ((hsv[:,:,1]<=68)&(hsv[:,:,2]>=166)&(roi>0)).astype(np.uint8)
    valid = cv2.morphologyEx(valid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))*255
    lines = cv2.HoughLinesP(valid,1,np.pi/180,16,minLineLength=19,maxLineGap=8)
    if lines is None:
        return None
    spans = [[],[]]
    for line in lines.reshape(-1,2,2):
        q = project(line,matrix)
        x,y = q.T
        length = abs(y[0]-y[1])
        if length<.24 or abs(x[0]-x[1])>.08 or not np.all((y>=-.03)&(y<=1.03)):
            continue
        pos = float(x.mean())
        if .16<=pos<=.43:
            spans[0].append((pos,length))
        elif .57<=pos<=.84:
            spans[1].append((pos,length))
    if not all(spans):
        return None
    a,b = [max(side,key=lambda z:z[1])[0] for side in spans]
    if not .23<=b-a<=.47 or abs((a+b)*.5-.5)>.08:
        return None
    return (a+b)*.5


def court(hsv):
    q = visible_quad(hsv)
    if q is None:
        return None
    pix, mask = q
    transform = cv2.getPerspectiveTransform(pix,UNIT)
    return transform,check_lines(hsv,mask,transform)


def contract():
    cv2.setNumThreads(1)
    image = np.full((256,480,3),[92,198,110],np.uint8)
    corners = np.array([[80,95],[365,95],[449,208],[31,210]],np.float32)
    cv2.fillConvexPoly(image,corners.astype(int),(9,117,215))
    toward = cv2.getPerspectiveTransform(UNIT,corners)
    for u in (1./3,2./3):
        marks = np.rint(project([[u,.10],[u,.93]],toward)).astype(int)
        cv2.line(image,tuple(marks[0]),tuple(marks[1]),(0,5,245),3)
    h,split = court(image)
    assert split is not None and abs(split-.5)<.035
    points = project([[.25,.55],[.75,.55]],toward)
    np.testing.assert_allclose(project(points,h)[:,0],[.25,.75],atol=.03)
    assert court(np.full_like(image,[92,120,120])) is None
    print('PASS color support, line verification, projection and missing-court fallback',flush=True)


def semantics(episodes):
    fields = {}
    for q,e in enumerate(episodes):
        text = e['query_text'].casefold().strip(' .?!')
        match = parse(text)
        if not match or match[1]!='team':
            continue
        side = -1 if match[0]=='left' else 1
        bare = text in {'left-side team player','right-side team player'}
        typ = 'bare_team' if bare else 'libero' if 'libero' in text.split() else 'team_clause'
        fields[q] = (side,bare,typ)
    return fields


def observe(video,bank,obs,box,cutoff):
    values = np.full((3,len(obs)),np.nan)
    stats = Counter()
    root = Path(bank['image_root'])
    previous = -10
    record = None
    for f,ix in gaze.by_frame(obs).items():
        if f>cutoff:
            break
        if f//5!=previous//5:
            previous = f
            p = root/f'{f:06d}.jpg'
            im = cv2.imread(str(p))
            assert im is not None, p
            shape = (480,round(im.shape[0]*480/im.shape[1]))
            img = cv2.resize(im,shape,interpolation=cv2.INTER_AREA)
            record = court(cv2.cvtColor(img,cv2.COLOR_BGR2HSV))
            stats['frames_read'] += 1
            stats['shape_frames'] += int(record is not None)
            if record is not None:
                stats['line_frames'] += int(record[1] is not None)
        assert 0<=f-previous<=4
        if record is not None:
            map_to_field,split = record
            feet = np.column_stack((box[ix,0]+.5*box[ix,2],box[ix,1]+box[ix,3]))
            point = project(feet*np.array(shape)/[bank['width'],bank['height']],map_to_field)
            u,v = point.T
            legal = (u>=.02)&(u<=.98)&(v>=.02)&(v<=.98)
            values[0,ix[legal]] = u[legal]-.5
            values[1,ix[legal]] = v[legal]
            if split is not None:
                values[2,ix[legal]] = u[legal]-split
    return values,dict(stats)


def generate_sensor(v, *, out=OUT, measure=observe):
    guard = gaze.generation_guard()
    clock = perf_counter()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    md = gaze.subset_metadata(TARGET,v)
    roles = semantics(md['episodes'])
    if not roles:
        assert not guard
        return v,dict(sensor=None,seconds=perf_counter()-clock)
    bk = md['videos'][v]
    obs = np.asarray(bk['observations'])
    box = np.asarray([r.split(',')[2:6] for r in bk['lines']],float)
    limit = int(obs[-1,0])
    coords,stats = measure(v,bk,obs,box,limit)
    prefix,_ = measure(v,bk,obs,box,limit//2)
    earlier = obs[:,0]<=limit//2
    np.testing.assert_equal(coords[:,earlier],prefix[:,earlier])
    r = out/'coordinates'/f'{v}.npz'
    r.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(r,values=coords)
    assert not guard
    return v,dict(sensor=str(r),sha=sha(r),stats=stats,seconds=perf_counter()-clock)


def top(preference,selected,n):
    # A matching side takes priority. On the same side, preserve the old identity preference.
    edge = (preference>0)*4.+2.*selected+np.clip(preference,-1.,1.)
    return np.argsort(np.argsort(-edge,kind='stable'),kind='stable')<n


def decode(obs,x,base,locks,values,roles,generic):
    changes = {a:base.copy() for a in ARMS}
    info = Counter()
    history = RelativeSide()
    for ix in gaze.by_frame(obs).values():
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        tilt = history.observe(obs[ix,1],x[ix])
        if not np.isfinite(values[0,ix]).any():
            continue
        for q,(sign,bare,_) in roles.items():
            free = ~locks[q,ix]&generic[ix]
            for name,s in [('COLOR',values[0,ix]),('COURT',values[2,ix])]:
                scope = np.isfinite(s)&(np.abs(s)>=.04)&free
                if (scope&(s>0)).sum()<2 or (scope&(s<0)).sum()<2:
                    continue
                sub = ix[scope]
                own = base[q,sub]
                order = sign*s[scope]
                membership = order>0.
                edited = membership if bare else own&membership
                changes[name][q,sub] = edited
                info[name+'_lists']+=1
                info[name+'_add']+=int((edited&~own).sum())
                info[name+'_drop']+=int((own&~edited).sum())
                if name=='COURT':
                    changes['COURT_AT_BASE'][q,sub] = top(order,own,int(own.sum()))
                    for arm,priority in [('IMAGE_AT_COURT',sign*(x[sub]-.5)),('TRACK_AT_COURT',sign*tilt[scope])]:
                        changes[arm][q,sub] = top(priority,own,int(edited.sum()))
                        assert changes[arm][q,sub].sum()==edited.sum()
    return changes,dict(info)


def unit(item, *, out=OUT):
    file,pin,all_sensors = item
    guard = gaze.generation_guard()
    clock = perf_counter()
    p = Path(file)
    assert sha(p)==pin
    orig = read(p)
    assert not orig['GT_open_attempts']
    d,v,_,target,md,obs,base,_ = frame.archive.bank(orig['unit'])
    assert target==TARGET
    sensor=all_sensors[v]
    roles = semantics(md['episodes'])
    scopes = defaultdict(list)
    for q,(_,_,typ) in roles.items():
        scopes[typ].append(v+'+'+md['episodes'][q]['expression_id'])
    scopes['goalkeeper'] = [v+'+'+e['expression_id'] for e in md['episodes'] if e['query_text'].casefold()=='goalkeeper']
    ref = orig['unit']['task']
    tasks = dict.fromkeys(('BASE',*ARMS),ref)
    info = {}
    if sensor['sensor'] is not None:
        f = Path(sensor['sensor'])
        assert sha(f)==sensor['sha']
        with np.load(f) as z:
            values = z['values']
        bk = md['videos'][v]
        box = np.asarray([r.split(',')[2:6] for r in bk['lines']],float)
        x = (box[:,0]+.5*box[:,2])/bk['width']
        lock = lock_rows(obs,base.shape,orig['paid'])
        selected, = [i for i,e in enumerate(md['episodes']) if e['query_text'].casefold().strip(' .')=='player']
        generic = base[selected]
        arguments = obs,x,base,lock,values,roles,generic
        response,info = decode(*arguments)
        k = obs[:,0]<=obs[-1,0]//2
        head,_ = decode(obs[k],x[k],base[:,k],lock[:,k],values[:,k],roles,generic[k])
        seen = {sha256(np.packbits(base)).digest():ref}
        card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
        for a,m in response.items():
            np.testing.assert_array_equal(m[:,k],head[a])
            np.testing.assert_array_equal(m[lock],base[lock])
            marker = sha256(np.packbits(m)).digest()
            if marker not in seen:
                seen[marker] = compact.save_mask(out/'units'/d/v/a,md,m.ravel(),card,a,ref)
            tasks[a] = seen[marker]
    assert not guard
    return common.seal(out/'units'/d/v,dict(key=f'{d}/{v}',tasks=tasks,source={file:pin},scopes=dict(scopes),
              audit=dict(info,sensor=sensor,seconds=perf_counter()-clock,queries=len(base),
                         calls=orig['unit']['calls'],tokens=orig['unit']['tokens'])))


def generate(*, out=OUT, check=contract, measure=generate_sensor, produce=unit,
             protocol=REPORT.with_name(NAME+'_PROTOCOL.md')):
    check()
    guard = gaze.generation_guard()
    clock = perf_counter()
    src = common.oracle_archive.OUT/'before_GT.json'
    master = read(src)
    assert not master['GT_open_attempts']
    subset = [(f,h) for f,h in sorted(master['plans'].items()) if Path(f).parent.name in SOURCES]
    videos = sorted({Path(f).stem for f,_ in subset})
    assert len(subset)==90 and len(videos)==45
    with ProcessPoolExecutor(12) as pool:
        pins = dict(pool.map(measure,videos))
    sensor = out/'sensor_seal.json'
    write(sensor,dict(videos=pins,GT_open_attempts=0,seconds=perf_counter()-clock))
    print('SEALED SENSORS', {v:r['stats'] for v,r in pins.items() if r['sensor']},flush=True)
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(produce,[(f,h,pins) for f,h in subset]))
    sums = Counter()
    for f in units:
        a = read(Path(f))['audit']
        sums.update({k:a[k] for k in ('queries','calls','tokens')})
    assert not guard and sums['queries']==932 and sums['calls']==1816
    write(out/'before_GT.json',dict(units=units,sources={str(f):sha(f) for f in (src,sensor,protocol)},
          GT_open_attempts=0,totals=dict(sums),seconds=perf_counter()-clock))
    print('SEALED 90 SportsMOT predictions',flush=True)


def scope_summary(out=OUT):
    grouped = defaultdict(lambda:np.zeros((4,19)))
    master = read(out/'before_GT.json')
    for x,h in master['units'].items():
        p = Path(x)
        assert sha(p)==h
        unit = read(p)
        d,_ = unit['key'].split('/')
        scopes = unit['scopes']
        by_name = {seq:k for k,r in scopes.items() for seq in r}
        if not by_name:
            continue
        cached = {}
        for a,t in unit['tasks'].items():
            folder = Path(t['folder'])
            if folder not in cached:
                p = folder/'official_detailed.csv.gz'
                if p.is_file():
                    official = read(folder/'official_metrics.json')
                    assert sha(p)==official['compressed_sha']
                    handle = gzip.open(p,'rt')
                else:
                    p = folder/'results/pedestrian_detailed.csv'
                    assert sha(p)==read(folder/'official_completion.json')['detailed_sha256']
                    handle = p.open()
                seen = set()
                parts = defaultdict(lambda:np.zeros((4,19)))
                with handle:
                    for r in csv.DictReader(handle):
                        key = r['seq']
                        if key not in by_name:
                            continue
                        seen.add(key)
                        tp,fp,fn,ass = np.asarray([[float(r[f'{m}___{z}']) for z in range(5,100,5)]
                                                    for m in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
                        parts[by_name[key]] += (tp,fp,fn,tp*ass)
                assert seen==set(by_name),(folder,sorted(set(by_name)-seen))
                cached[folder] = parts
            for scope,x in cached[folder].items():
                grouped[d,a,scope] += x
    values = defaultdict(lambda:defaultdict(dict))
    for (d,a,scope),(tp,fp,fn,ass) in grouped.items():
        values[d][a][scope] = dict(HOTA=float(100*np.sqrt(ass/np.maximum(tp+fp+fn,1)).mean()),
                                  TP50=int(tp[9]),FP50=int(fp[9]),FN50=int(fn[9]))
    return values


def evaluate(*, out=OUT, report=REPORT, protocol_name=NAME):
    comparisons = [(a,'BASE') for a in ARMS]+[('COURT',a) for a in ('IMAGE_AT_COURT','TRACK_AT_COURT','COLOR')]
    r = common.evaluate(out,methods=ARMS,expected_units=90,comparisons=comparisons)
    m = r['metrics']['native']
    part = scope_summary(out)
    gate = all(s['COURT']['HOTA']>=s['BASE']['HOTA']+.25
               and s['COURT_AT_BASE']['HOTA']>s['BASE']['HOTA']
               and s['COURT']['HOTA']>max(s[a]['HOTA'] for a in ('IMAGE_AT_COURT','TRACK_AT_COURT'))
               for s in m.values())
    rows,details = [],[]
    for d,s in m.items():
        for name,x in s.items():
            edits = [z[name] for k,z in r['fixed_match_edits'].items() if k.startswith(f'native/{d}/') and name in z]
            y = np.sum(edits,axis=0).tolist() if edits else [0]*4
            rows.append([d,name,x['HOTA'],x['HOTA']-s['BASE']['HOTA'],x['DetA'],x['AssA'],x['rows'],*y])
            for k,v in part[d][name].items():
                details.append([d,name,k,v['HOTA'],v['HOTA']-part[d]['BASE'][k]['HOTA'],v['TP50'],v['FP50']])
    sensors = read(out/'sensor_seal.json')
    coverage = [[v,r['stats']['frames_read'],r['stats']['shape_frames'],r['stats'].get('line_frames',0),r['seconds']]
                for v,r in sensors['videos'].items() if r['sensor']]
    write(report.with_suffix('.json'),dict(r,gate=gate,slices=part,court_sensor=coverage))
    text = [
        '# SportsMOT 队伍侧别的场线参照',
        f'覆盖 C3/C4 全 90 个方向–视频、932 条方向–表达。门槛 {gate}。'
        '逐帧输入及预测先封存，官评复算误差 0.0。固定原付费、候选、框和 ID。',
        table(['方向','方案','HOTA','差','DetA','AssA','行数','增真','撤真','增假','撤假'],rows),
        table(['方向','方案','切面','HOTA','差','TP50','FP50'],details),
        table(['视频','读帧','颜色支持帧','双标记支持帧','原图含前缀复验秒'],coverage),
        f'感知封存累计墙钟 {sensors["seconds"]:.2f} 秒。'
        '新增训练、教师、GPU、生成 GT 打开均为 0。其余视频和角色保留原名单。'
        '机器文件含原录像聚类成对区间。同费池化的双向名单验证和完整冷启动仍独立验收。均为 DEV 数据。',
        f'[预登记]({protocol_name}_PROTOCOL.md)']
    report.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gate,rows,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
