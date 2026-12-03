"""Test locally referenced lightness on fixed, already paid KITTI outputs."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_motion_memory as context
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_kitti_paraphrase_pool import frame_ranks, pick
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows

NAME='face_kitti_achromatic_20261203'
OUT=context.OUT.with_name(NAME)
PUBLIC=context.PUBLIC
gaze,archive,read,write,sha=context.gaze,context.archive,context.read,context.write,context.sha
common=context.common
ARMS=('RELATIVE','LUMA_MATCHED','SHAM_MATCHED','RELATIVE_AT_BASE')
BODY={'white':1,'light':1,'black':-1,'dark':-1}
SRGB=np.arange(256)/255.
LINEAR=np.where(SRGB<=.04045,SRGB/12.92,((SRGB+.055)/1.055)**2.4).astype(np.float32)
Y=np.asarray([.2126,.7152,.0722],np.float32)


def semantic(text):
    tags=predicate(text)
    if not tags or 'vehicle' not in tags:
        return 0
    hues=[s[5:] for s in tags if s.startswith('body:')]
    return BODY.get(hues[0],0) if len(hues)==1 else 0


def sufficient(brightness,neutral,area,fraction,sample_quantile):
    use=neutral & area
    if use.sum()<24 or use.sum()<fraction*area.sum():
        return np.nan
    return float(np.quantile(brightness[use],sample_quantile))


def inspect(scene, box, other):
    x,y,w,h=box
    if w<24 or h<20:
        return np.array([np.nan,np.nan])
    h0,w0=scene.shape[:2]
    x0=max(0,int(np.floor(x-.5*w)))
    x1=min(w0,int(np.ceil(x+1.5*w)))
    y0=max(0,int(np.floor(y+.54*h)))
    y1=min(h0,int(np.ceil(y+h)))
    yy,xx=np.mgrid[y0:y1,x0:x1]+.5
    keep=np.ones(yy.shape,bool)
    for ox,oy,ow,oh in other:
        keep &= ~((xx>=ox)&(xx<ox+ow)&(yy>=oy)&(yy<oy+oh))
    body=keep&(xx>=x+.22*w)&(xx<x+.78*w)&(yy>=y+.54*h)&(yy<y+.80*h)
    surround=keep&((xx<x)|(xx>=x+w))&(yy>=y+.56*h)&(yy<y+h)
    rgb=LINEAR[scene[y0:y1,x0:x1]]
    bright=rgb[...,0]*Y[0]+rgb[...,1]*Y[1]+rgb[...,2]*Y[2]
    high=rgb.max(2)
    neutral=(high-rgb.min(2))<=.22*high
    a=sufficient(bright,neutral,body,.30,.5)
    b=sufficient(bright,neutral,surround,.20,.75)
    return np.array([a,b])


def scan(obs,measured):
    legal=np.zeros(len(obs),bool)
    score=np.zeros((2,len(obs)))
    sign=np.zeros(len(obs),np.int8)
    index={tuple(o):i for i,o in enumerate(obs)}
    for j,(t,tr) in enumerate(obs):
        if not all((t-k,tr) in index for k in range(1,5)):
            continue
        ix=[index[t-k,tr] for k in (4,2,0)]
        curve=measured[ix]
        if not np.isfinite(curve).all():
            continue
        a,b=curve.T
        ratio=np.maximum(a,1e-4)/np.maximum(b,1e-4)
        legal[j]=True
        score[:,j] = np.median(a),np.median(np.log(ratio))
        if ((a>=.22)&(ratio>=1.4)).all():
            sign[j]=1
        if ((a<=.10)&(ratio<=.35)).all():
            sign[j]=-1
    return legal,score,sign


def emit(obs, types, base, margin, lock, rules, measured):
    legitimate, scores, signs=scan(obs,measured)
    legal=legitimate & (types==1)
    result={m:base.copy() for m in ARMS}
    edits=Counter()
    for _,cols in gaze.by_frame(obs).items():
        valid=cols[legal[cols]]
        valid=valid[np.argsort(obs[valid,1],kind='stable')]
        if not len(valid):
            continue
        ids=obs[valid,1]
        raw,contrast=scores[:,valid]
        pseudo=np.roll(contrast,1)
        for q,polarity in rules.items():
            free=~lock[q,valid]
            parent=base[q,valid]
            contradiction=signs[valid]==-polarity
            remove=free & parent & contradiction
            n=int(remove.sum())
            if not n:
                continue
            result['RELATIVE'][q,valid[remove]]=False
            pool=np.flatnonzero(parent & free)
            for method,score in (('LUMA_MATCHED',raw),('SHAM_MATCHED',pseudo)):
                order=np.lexsort((ids[pool],polarity*score[pool]))[:n]
                result[method][q,valid[pool[order]]]=False
                assert int(result[method][q,valid].sum())==int(parent.sum())-n
            order=2.*parent+frame_ranks(margin[q,valid][None,:])[0]-4.*contradiction
            fixed=pick(order[None,:],parent[None,:],~free[None,:])[0]
            result['RELATIVE_AT_BASE'][q,valid]=fixed
            np.testing.assert_array_equal(fixed.sum(),parent.sum())
            edits['changed_lists']+=1
            edits['relative_drops']+=n
    for m,a in result.items():
        np.testing.assert_array_equal(a[lock],base[lock])
    return result,dict(edits,legal=int(legal.sum()),dark=int((signs==-1).sum()),light=int((signs==1).sum()))


def contract():
    cloth=np.full((72,96,3),127,np.uint8)
    cloth[28:56,36:60]=220
    bright=inspect(cloth,(24,0,48,64),[])
    assert np.isfinite(bright).all() and bright[0]>bright[1]
    assert np.isnan(inspect(cloth,(24,0,48,64),[(0,0,96,72)])).all()
    gain=.64
    raw=np.array([[.30,.10]]*5)
    obs=np.array([(t,1) for t in range(5)])
    a,b,c=scan(obs,raw)
    np.testing.assert_allclose(b[1],scan(obs,gain*raw)[1][1])
    assert a.tolist()==[False]*4+[True] and c.tolist()==[0]*4+[1]
    assert semantic('dark cars on the right')==-1 and semantic('silver cars')==0
    assert semantic('cars with black and white color')==0
    print('PASS occluder exclusion, neutral lightness scale, semantic negation and causal triple',flush=True)


def observe_video(item):
    guard=gaze.generation_guard()
    start=perf_counter()
    v,ref=item
    md=gaze.subset_metadata('KITTI-V2',v)
    bank=md['videos'][v]
    obs=np.asarray(bank['observations'])
    boxes=np.array([r.split(',')[2:6] for r in bank['lines']],float)
    types,meta=typed_candidates(bank)
    measured=np.full((len(obs),2),np.nan)
    image_pins={}
    for f,cols in gaze.by_frame(obs).items():
        vehicles=cols[types[cols]==1]
        if not len(vehicles):
            continue
        p=Path(bank['image_root'])/f'{f:06d}.png'
        with Image.open(p) as im:
            scene=np.asarray(im.convert('RGB'))
        image_pins[str(p)]=sha(p)
        for i in vehicles:
            measured[i]=inspect(scene,boxes[i],boxes[cols[cols!=i]])
    assert not guard
    root=OUT/'appearance'/v
    root.mkdir(parents=True,exist_ok=True)
    p=root/'neutral.npz'
    np.savez_compressed(p,obs=obs,types=types,measure=measured)
    f=root/'sealed.json'
    write(f,dict(files={str(p):sha(p)},images=image_pins,tracker=meta['refs'],reference=ref,
                 seconds=perf_counter()-start,GT_open_attempts=0))
    return v,(str(f),sha(f))


def unit(item):
    f,h,s,sensor=item
    guard=gaze.generation_guard()
    t0=perf_counter()
    p=Path(f)
    assert sha(p)==h and sha(Path(s))==sensor
    old=read(p)
    optical=read(Path(s))
    assert not (old['GT_open_attempts'] or optical['GT_open_attempts'])
    d,v,_,_,md,obs,base,margin=archive.bank(old['unit'])
    data=Path(s).with_name('neutral.npz')
    assert sha(data)==optical['files'][str(data)]
    with np.load(data) as r:
        np.testing.assert_array_equal(obs,r['obs'])
        types,measure=r['types'],r['measure']
    rules={q:r for q,x in enumerate(md['episodes']) if (r:=semantic(x['query_text']))}
    locks=lock_rows(obs,base.shape,old['paid'])
    masks,audit=emit(obs,types,base,margin,locks,rules,measure)
    cut=obs[:,0]<=old['cut']
    prefix, _=emit(obs[cut],types[cut],base[:,cut],margin[:,cut],locks[:,cut],rules,measure[cut])
    baseline=old['unit']['task']
    tasks={'BASE':baseline}
    root=OUT/'native'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
    prior={sha256(np.packbits(base).tobytes()).digest():baseline}
    for a,z in masks.items():
        np.testing.assert_array_equal(z[:,cut],prefix[a])
        key=sha256(np.packbits(z).tobytes()).digest()
        if key not in prior:
            prior[key]=common.compact.save_mask(root/a,md,z.ravel(),card,a,baseline)
        tasks[a]=prior[key]
    assert not guard
    audit.update(rule_scope=len(rules),bright=sum(p>0 for p in rules.values()),sensor_seconds=optical['seconds'],
                 decode_seconds=perf_counter()-t0,calls=old['unit']['calls'],tokens=old['unit']['tokens'])
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={f:h,s:sensor},audit=audit))


def generate():
    contract()
    guard=gaze.generation_guard()
    start=perf_counter()
    source=common.oracle_archive.OUT/'before_GT.json'
    previous=read(source)
    assert not previous['GT_open_attempts']
    units=[(f,h) for f,h in previous['plans'].items() if Path(f).parent.name in ('C2','C5')]
    assert len(units)==8
    videos={Path(f).stem:h for f,h in units if Path(f).parent.name=='C2'}
    assert len(videos)==4
    with ProcessPoolExecutor(4) as pool:
        sensors=dict(pool.map(observe_video,sorted(videos.items())))
    with ProcessPoolExecutor(8) as pool:
        outputs=dict(pool.map(unit,[(f,h,*sensors[Path(f).stem]) for f,h in units]))
    assert len(outputs)==8 and not guard
    prereg=PUBLIC/(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=outputs,sources={str(p):sha(p) for p in (source,prereg)},
         sensor=sensors,seconds=perf_counter()-start,totals=dict(units=8,episodes=1724),GT_open_attempts=0))
    print('SEALED',len(outputs),flush=True)


def slices(tasks,queries):
    q={}
    for v,groups in queries.items():
        md=gaze.subset_metadata('KITTI-V2',v)
        rows={}
        for r in md['episodes']:
            tag=semantic(r['query_text'])
            k=r['expression_id']
            rows[k]=groups[k]+(['neutral_lightness','light' if tag>0 else 'dark'] if tag else [])
        q[v]=rows
    return common.context.slices(tasks,q)


def evaluate():
    r=common.evaluate(OUT,methods=ARMS,expected_units=8,slice_report=slices)
    summary=list()
    gates={}
    for d,rows in r['metrics']['native'].items():
        baseline=rows['BASE']['HOTA']
        wants=rows['RELATIVE']['HOTA']
        gates[d]=wants-baseline>=.20 and wants>max(rows[m]['HOTA'] for m in ('LUMA_MATCHED','SHAM_MATCHED'))
        gates[d]&=rows['RELATIVE_AT_BASE']['HOTA']>=baseline
        for k,m in rows.items():
            edits=None
            if k!='BASE':
                edits=np.sum([v[k] for key,v in r['fixed_match_edits'].items() if f'/{d}/' in key],axis=0).tolist()
            seg=m['slices']
            summary.append([d,k,m['HOTA'],m['HOTA']-baseline,m['DetA'],m['AssA'],m['IDF1'],m['rows'],
                            *[seg[s]['HOTA'] if s in seg else None for s in ('neutral_lightness','light','dark')],
                            *(edits or [0]*4)])
    a=[[v,x['rule_scope'],x['bright'],x['legal'],x['dark'],x['light'],x.get('relative_drops',0),
        x['calls'],x['tokens'],x['sensor_seconds'],x['decode_seconds']] for v,x in r['audits'].items()]
    r.update(gates=gates)
    write(PUBLIC/(NAME+'.json'),r)
    text=[
        '# KITTI 车辆局部明度反证',
        f'晋级 {gates}。四视频、两方向全部表达，原输入框、ID 和付费账本保持。'
        '实际令牌账本复用，新增教师与 GPU 为 0。生成 GT 打开为 0，预测封存后官评，精确复算误差为 0.0。',
        table(['方向','配置','HOTA','差','DetA','AssA','IDF1','行数','明暗组','浅色','深色','增真','减真','增假','减假'],summary),
        table(['单元','命中表达','浅句','合法车辆观测','明确深','明确浅','删行','原调用','原 token','像素秒','解码与前缀秒'],a),
        f'生成阶段墙钟 {r["generated_seconds"]:.2f} s。独立官方评测及固定匹配 {r["eval_seconds"]:.2f} s。'
        '本轮像素管线只额外产生 CPU 工作。KITTI 四视频保持 DEV。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gates,[(x[0],x[1],x[3]) for x in summary],flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
