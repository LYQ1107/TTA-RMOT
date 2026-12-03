"""Test frozen source symmetry on exact KITTI frames at an unchanged Qwen budget."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
from time import perf_counter

import numpy as np

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_accounted_surround as admission
from scripts import a800_face_raw_source_pairs as environment
from scripts.a800_face_kitti_student_mirror_score import flip_bank
from scripts.a800_face_kitti_tracker_type import intent, typed_candidates
from scripts.a800_face_kitti_paraphrase_pool import frame_ranks
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_spatial_factor import parse

NAME = 'face_kitti_student_mirror_20261203'
OUT = common.OUT.with_name(NAME)
REPORT = common.PUBLIC / NAME
PROTOCOL = REPORT.with_name(NAME + '_PROTOCOL.md')
ARCHIVE = common.oracle_archive.OUT / 'before_GT.json'
DIRECTIONS = ('C2', 'C5')
TARGET = 'KITTI-V2'
ARMS = ('RAW', 'MIRROR', 'IMAGE_ONLY', 'MATCH_RAW')
SIDE = re.compile(r'\b(left|right)\b', re.I)
COMPLEX_DIRECTION = re.compile(
    r'\b(?:from|towards?|while|or|neither|faster|slower|near|behind|ahead|between|turn(?:ing|s)?|'
    r'driv(?:ing|es)\s+(?:to|on)|mov(?:ing|es)\s+(?:to|toward)|'
    r'walk(?:ing|s)\s+(?:to|toward)|cross(?:es|ing)?)\b', re.I)

read, write, sha, gaze = common.read, common.write, common.sha, common.gaze


def mirrored_query(text):
    s = parse(text)
    kind, _ = intent(text)
    if not (kind and s and s[1]=='location') or COMPLEX_DIRECTION.search(text):
        return None
    hits = list(SIDE.finditer(text))
    if len(hits)!=1:
        return None
    q = hits[0]
    word = 'left' if q.group().lower()=='right' else 'right'
    if q.group().isupper():
        word = word.upper()
    elif q.group()[0].isupper():
        word = word.capitalize()
    return kind, 1 if s[0]=='right' else -1, text[:q.start()] + word + text[q.end():]


def contract():
    location = 'blue cars on the Left-hand side'
    assert mirrored_query(location)==(1,-1,'blue cars on the Right-hand side')
    assert mirrored_query(mirrored_query(location)[2])==(1,1,location)
    assert mirrored_query('cars on the left of the bus') is None
    assert mirrored_query('pedestrians walking to the right') is None
    assert mirrored_query('moving cars on the right side')==(1,1,'moving cars on the left side')
    source = dict(observations=[[1,7],[2,7]],lines=['2,7,1,7,3,4,1,-1,-1,-1','3,7,11,5,25,4,1,-1,-1,-1'])
    img = flip_bank(source,100)
    assert [float(x.split(',')[2]) for x in img['lines']]==[96,64]
    assert img['observations']==source['observations']
    assert [[float(z) for z in x.split(',')] for x in flip_bank(img,100)['lines']]==[
        [float(z) for z in x.split(',')] for x in source['lines']
    ]
    print('PASS on-screen wording and reflection of all four-frame box coordinates',flush=True)


def schedule():
    guard = gaze.generation_guard()
    book = read(ARCHIVE)
    assert not book['GT_open_attempts']
    by_video = {}
    for name,h in sorted(book['plans'].items()):
        path = Path(name)
        d,v = path.parent.name,path.stem
        if d not in DIRECTIONS:
            continue
        assert sha(path)==h
        u = read(path)
        assert not u['GT_open_attempts']
        md = gaze.subset_metadata(TARGET,v)
        queries = md['episodes']
        selected = {i:mirrored for i,q in enumerate(queries) if (mirrored:=mirrored_query(q['query_text']))}
        by_video[f'{d}/{v}'] = dict(path=name,input_sha=h,text=selected,queries=len(queries),
                                  frames=len(set(f for f,_ in md['videos'][v]['observations'])))
    assert len(by_video)==8 and not guard and all(u['text'] for u in by_video.values())
    write(OUT/'plan.json',dict(units=by_video,prereg=sha(PROTOCOL),archive=sha(ARCHIVE),GT_open_attempts=0))
    print('PLAN', {k:(len(v['text']),v['frames']) for k,v in by_video.items()},flush=True)


def launch():
    guard = gaze.generation_guard()
    contract()
    if not (OUT/'plan.json').is_file():
        schedule()
    p = OUT/'plan.json'
    reg = read(p)
    assert reg['prereg']==sha(PROTOCOL) and reg['archive']==sha(ARCHIVE)
    pending = [k for k in reg['units'] if not (OUT/'source'/k/'sealed.json').is_file()]
    clock = perf_counter()
    if pending:
        sample = admission.prior.probe.full.run.cold.snapshot()
        cards = sorted((k for k,v in sample.items() if admission.admitted(v)),
                       key=lambda k:(len(sample[k]['jobs']),-int(sample[k]['memory.free']),int(k)))
        assert cards
        pending.sort(key=lambda k:-reg['units'][k]['frames']*len(reg['units'][k]['text']))
        mapping = {k:pending[i::len(cards)] for i,k in enumerate(cards) if i<len(pending)}
        write(OUT/'admission.json',dict(jobs=mapping,snapshot=sample,plan=sha(p)))

        def run(item):
            gpu, row = item
            for key in row:
                assert admission.admitted(admission.prior.probe.full.run.cold.snapshot()[gpu])
                d,v = key.split('/')
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONDONTWRITEBYTECODE='1',
                           OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                           PYTHONPATH=f'{Path.cwd() / "compat"}:/data2/user/TTA-RMOT-assets/flexhook/pydeps')
                with (OUT/f'{d}_{v}.log').open('a') as log:
                    subprocess.run([environment.PYTHON,'-u','-m','scripts.a800_face_kitti_student_mirror_score',d,v],
                                   env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

        with ThreadPoolExecutor(len(mapping)) as pool:
            list(pool.map(run,mapping.items()))
    pins = {}
    for k in reg['units']:
        pin = OUT/'source'/k/'sealed.json'
        s = read(pin)
        assert s['plan']==sha(p) and s['file_sha256']==sha(pin.with_name('margin.npz')) and not s['GT_open_attempts']
        pins[str(pin)] = sha(pin)
    assert not guard
    write(OUT/'source_before_GT.json',dict(plan=sha(p),pins=pins,seconds=perf_counter()-clock,GT_open_attempts=0))
    print('FROZEN SOURCE',len(pins),flush=True)


def picks(scores, mask, lock):
    valid = (mask & ~lock).any() and (~mask & ~lock).any()
    if not valid:
        return None
    inside = int(np.argmin(np.where(mask&~lock,scores,np.inf)))
    outside = int(np.argmax(np.where(~mask&~lock,scores,-np.inf)))
    return inside,outside


def update(obs, types, x, side, query_types, base, initial, scores, locked, width):
    after = {a:base.copy() for a in ARMS}
    audit = Counter()
    for cols in gaze.by_frame(obs).values():
        cols = cols[np.argsort(obs[cols,1],kind='stable')]
        for kind in (1,2):
            for loc in (-1,1):
                ix = cols[(types[cols]==kind)&(np.sign(x[cols]-width/2)==loc)]
                choose = np.flatnonzero((query_types==kind)&(side==loc))
                if len(ix)<2 or not len(choose):
                    continue
                p = frame_ranks(initial[np.ix_(choose,ix)])
                m = frame_ranks(scores['MIRROR'][np.ix_(choose,ix)])
                n = frame_ranks(scores['IMAGE_ONLY'][np.ix_(choose,ix)])
                for i,q in enumerate(choose):
                    active,lock = base[q,ix],locked[q,ix]
                    prior = .5*active
                    all_ranks = {'RAW':p[i]+prior,'MIRROR':.5*(p[i]+m[i])+prior,
                                 'IMAGE_ONLY':.5*(p[i]+n[i])+prior}
                    changed = {}
                    for arm,z in all_ranks.items():
                        pair=picks(z,active,lock)
                        if pair is None:
                            continue
                        audit[arm+'_available']+=1
                        left,right=pair
                        if z[right]>z[left]:
                            after[arm][q,ix[left]]=False
                            after[arm][q,ix[right]]=True
                            changed[arm]=pair
                            audit[arm+'_swaps']+=1
                    if 'MIRROR' in changed:
                        left,right=picks(all_ranks['RAW'],active,lock)
                        after['MATCH_RAW'][q,ix[left]]=False
                        after['MATCH_RAW'][q,ix[right]]=True
                        audit['MATCH_RAW_swaps']+=1
    return after,audit


def unit(job):
    filename,h=job
    guard=gaze.generation_guard()
    pin=Path(filename)
    assert sha(pin)==h
    frozen=read(pin)
    d,v=pin.parts[-3:-1]
    s=read(OUT/'plan.json')['units'][f'{d}/{v}']
    source=Path(s['path'])
    assert sha(source)==s['input_sha'] and not frozen['GT_open_attempts']
    item=read(source)
    _,_,_,_,md,obs,base,margin=common.archive.bank(item['unit'])
    assert sha(pin.with_name('margin.npz'))==frozen['file_sha256']
    with np.load(pin.with_name('margin.npz')) as bank:
        np.testing.assert_array_equal(obs,bank['obs'])
        qs=bank['chosen']
        scores={k:bank[k] for k in ('MIRROR','IMAGE_ONLY')}
        width=int(bank['width'])
    assert qs.tolist()==sorted(map(int,s['text']))
    kinds,side = np.asarray([s['text'][str(q)][:2] for q in qs]).T
    types,_=typed_candidates(md['videos'][v])
    xy=np.asarray([r.split(',')[2:6] for r in md['videos'][v]['lines']],dtype=float)
    center=xy[:,0]+xy[:,2]*.5
    lock=lock_rows(obs,base.shape,item['paid'])
    result,audit=update(obs,types,center,side,kinds,base[qs],margin[qs],scores,lock[qs],width)
    half = obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
    short,_=update(obs[half],types[half],center[half],side,kinds,base[qs][:,half],margin[qs][:,half],
                   {k:a[:,half] for k,a in scores.items()},lock[qs][:,half],width)
    ref=item['unit']['task']
    tasks={'BASE':ref}
    root=OUT/'native'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
    saved={sha256(np.packbits(base).tobytes()).digest():ref}
    for arm,chosen in result.items():
        np.testing.assert_array_equal(chosen[:,half],short[arm])
        pred=base.copy()
        pred[qs]=chosen
        np.testing.assert_array_equal(pred[lock],base[lock])
        for cols in gaze.by_frame(obs).values():
            np.testing.assert_array_equal(pred[:,cols].sum(1),base[:,cols].sum(1))
        stamp=sha256(np.packbits(pred).tobytes()).digest()
        if stamp not in saved:
            saved[stamp]=common.compact.save_mask(root/arm,md,pred.ravel(),card,arm,ref)
        tasks[arm]=saved[stamp]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={filename:h,str(source):s['input_sha']},
                       audit=dict(edits=audit,frozen=frozen,calls=item['unit']['calls'],tokens=item['unit']['tokens'])))


def generate():
    guard=gaze.generation_guard()
    t=perf_counter()
    f=OUT/'source_before_GT.json'
    r=read(f)
    assert not r['GT_open_attempts'] and r['plan']==sha(OUT/'plan.json')
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,sorted(r['pins'].items())))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(p):sha(p) for p in (f,PROTOCOL)},
          totals=dict(units=8,episodes=1724),seconds=perf_counter()-t,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def evaluate():
    from scripts.a800_face_kitti_family_nuisance import single_video

    r=common.evaluate(OUT,methods=ARMS,expected_units=8)
    with ProcessPoolExecutor(8) as pool:
        details=dict(pool.map(single_video,sorted(read(OUT/'before_GT.json')['units'].items())))
    aggregate,counts,costs,slices=[],[],[],[]
    gates={}
    for d,x in r['metrics']['native'].items():
        base=x['BASE']['HOTA']
        for a,m in x.items():
            aggregate.append([d,a,m['HOTA'],m['HOTA']-base,*[m[k] for k in ('DetA','DetRe','AssA','IDF1','rows')]])
            slices.extend([d,a,k,v['HOTA']] for k,v in m['slices'].items())
            if a!='BASE':
                changes=np.sum([v[a] for k,v in r['fixed_match_edits'].items() if '/'+d+'/' in k],axis=0)
                counts.append([d,a,*changes.tolist()])
        mirror=x['MIRROR']['HOTA']
        gates[d] = mirror-base>=.15 and mirror>max(x[a]['HOTA'] for a in ARMS if a!='MIRROR')
    for k,u in r['audits'].items():
        c=u['frozen']
        o=c['control_baseline']
        costs.append([k,c['source_gpu'],c['observed_frames'],c['expressions'],c['margin_rows_per_arm'],
                      o['max_abs_drift'],o['sign_flips'],o['seconds'],c['extra_seconds'],
                      c['load_to_seal'],c['peak_bytes']/1024**3,u['calls'],u['tokens']])
    r.update(gates=gates,by_video=details)
    write(REPORT.with_suffix('.json'),r)
    text=[
        '# KITTI 的冻结 FlexHook 镜像排序',
        f'晋级 {gates}。八个完整视频单元与 1,724 条方向–表达仍在官方协议内。仅明确方位、当前帧同类同侧候选可以换位。'
        '不改变候选框、ID、已付费成员及人数。新增教师次数为零。生成 GT 打开和未来帧为零，预测封存后官评分数独立复算差 0.0。',
        table(['方向','臂','HOTA','差','DetA','DetRe','AssA','IDF1','行数'],aggregate),
        table(['方向','臂','新增真','丢失真','新增假','删除假'],counts),
        table(['视频',*next(iter(details.values())).keys()],[[k,*a.values()] for k,a in details.items()]),
        table(['方向','臂','切面','HOTA'],slices),
        table(['单元','GPU','原帧','可做表达','每镜像臂分数','原分最大重放误差','原分符号变化','原图核对秒',
               '两个镜像读出秒','含模型加载分片秒','峰值 GiB','原 Qwen 次数','原视觉 token'],costs),
        f'镜像生成的分片并行墙钟 {read(OUT/"source_before_GT.json")["seconds"]:.2f} 秒。'
        '组件成本集中在阶段诊断，含正确与错句两个镜像读出。完整冷启动速度单独验收。'
        f'[预登记]({PROTOCOL.name})',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gates,aggregate,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','schedule','launch','generate','evaluate'))
    globals()[p.parse_args().phase]()
