"""Hold the production cue fixed when reading a full set of clause states."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts import a800_face_agreement_clauses as main

NAME = 'face_agreement_clauses_context_20261203'
OUT = main.OUT.with_name(NAME)
gaze, read, sha, write, pilot = main.gaze, main.read, main.sha, main.write, main.pilot
ARMS = (*main.ARMS,'CONTEXT')
KEYS = ('frame','query_id','track')


def key(row):
    return tuple(row[k] for k in KEYS)


def source():
    f = main.OUT/'before_GT.json'
    s = read(f)
    assert not s['GT_open_attempts'] and s['plan']==sha(main.OUT/'plan.json')
    return f,s


def prepare():
    guard = gaze.generation_guard()
    f,s = source()
    intended = read(main.OUT/'plan.json')['units']
    units, refs = {}, {}
    for p,h in s['units'].items():
        path = Path(p)
        assert sha(path)==h
        z = read(path)
        output = path.with_name('scores.json')
        assert z['scores']==sha(output) and not z['GT_open_attempts']
        d,v = path.parts[-3:-1]
        u = f'{d}/{v}'
        accepted = {key(x) for x in read(output)}
        rows = [r for r in intended[u] if key(r) in accepted]
        assert len(rows)==len(accepted)==z['budget']['accepted']
        if rows:
            units[u]=rows
            refs[u]=[p,h]
    assert not guard and units
    write(OUT/'plan.json',dict(parent=sha(f),units=units,refs=refs,GT_open_attempts=0))
    print('SEALED identical samples',len(units),sum(map(len,units.values())),flush=True)


def indexed(ref):
    p,h = ref
    path = Path(p)
    assert sha(path)==h
    response = path.with_name('scores.json')
    z = read(path)
    assert not z['GT_open_attempts'] and z['scores']==sha(response)
    rows = read(response)
    return {key(r):r for r in rows}


def worker(slot):
    guard = gaze.generation_guard()
    pilot.configure_worker()
    m = OUT/'plan.json'
    plan = read(m)
    admission = read(OUT/'admission.json')
    pin = sha(m)
    assert admission['plan']==pin and not plan['GT_open_attempts']
    output = OUT/f'worker_{slot}'
    output.mkdir(parents=True,exist_ok=True)
    model = main.raw.IncrementalTeacher(pilot.ROOT,[],output/'unused.sqlite',pf_mode='FACE_V6')
    enc = [model.backend.processor.tokenizer.encode(a,add_special_tokens=False) for a in main.LETTERS]
    assert all(len(x)==1 for x in enc) and len({x[0] for x in enc})==5
    tokens = [x[0] for x in enc]
    units = {}
    for u in admission['groups'][slot]:
        records = indexed(plan['refs'][u])
        p,h = main.score_unit(u,plan['units'][u],pin,model,tokens,output=OUT,reference=records)
        assert read(Path(p))['budget']==dict(accepted=len(records))
        units[p]=h
    proof = model.backend.seal_frozen()
    model.close()
    assert not guard and proof['frozen_parameters_unchanged']
    assert proof['final_parameter_sha256']==main.EXPECTED_WEIGHT_SHA
    write(output/'receipt.json',dict(units=units,weights=proof,GT_open_attempts=0))


def load(args):
    plan, item = args
    p,h = item
    d,v,rows,seal = main.read_result((p,h,plan['sha']))
    refs = indexed(plan['refs'][f'{d}/{v}'])
    assert set(refs)=={key(r) for r in rows}
    for r in rows:
        old = refs[key(r)]
        assert r['view_sha']==old['view_sha']
        r['readout'].update(old['readout'])
    return d,v,rows,seal['cost']['CONTEXT']


def interval(groups,a,b):
    import numpy as np

    x = np.array([[main.assess(z,a)['net']-main.assess(z,b)['net'],len(z)] for z in groups.values() if z])
    if not len(x):
        return None
    draw = np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
    sums = x[draw].sum(1)
    return np.quantile(sums[:,0]/sums[:,1],[.025,.975]).tolist()


def report():
    p = OUT/'plan.json'
    plan = read(p)
    f = OUT/'before_GT.json'
    seal = read(f)
    old,s = source()
    assert not seal['GT_open_attempts'] and plan['parent']==sha(old)
    assert seal['plan']==sha(p) and all(sha(Path(u))==h for u,h in seal['workers'].items())
    with ProcessPoolExecutor(8) as pool:
        records = list(pool.map(load,[(dict(plan,sha=sha(p)),item) for item in seal['units'].items()]))
    display,metrics,budget,details = [],[],[],{}
    old_report = read(pilot.PUBLIC/f'{main.NAME}.json')
    for d in gaze.PAIRS:
        chosen = [(r,c) for name,_,r,c in records if name==d]
        rows = [x for r,_ in chosen for x in r]
        assert len(rows)==int(old_report['directions'][d]['counts'].get('accepted',0))
        for a in ARMS:
            for t,selected in enumerate(('未选','入选')):
                z = main.assess([r for r in rows if r['state']==t],a)
                metrics.append([d,a,selected,*[z[k] for k in (
                    'n','positive','tp','fp','corrected','broken','unknown')],z['brier']/z['n'] if z['n'] else None])
        stats = Counter()
        peak = 0
        for _,c in chosen:
            peak=max(peak,c['peak'])
            stats.update({k:v for k,v in c.items() if k!='peak'})
        budget.append([d,*[stats[k] for k in ('calls','visual','language','forward','wall')],peak/2**30])
    for target in ('Dance','KITTI-V2','SportsMOT'):
        groups = defaultdict(list)
        for d,v,r,_ in records:
            if gaze.PAIRS[d][1]==target:
                groups[pilot.recording(v) if target=='SportsMOT' else v].extend(r)
        rows = [x for z in groups.values() for x in z]
        pooled = {a:main.assess(rows,a) for a in ARMS}
        tests = {}
        for arm in ('CLAUSE','CONTEXT'):
            for baseline in ARMS[:ARMS.index(arm)]:
                a,b = pooled[arm],pooled[baseline]
                delta=(a['net']-b['net'])/max(1,len(rows))
                good=a['drop_good']-b['drop_good']
                bad=a['drop_bad']-b['drop_bad']
                passed=bool(delta>=.03 and a['keep']>=12 and good>bad)
                ci=interval(groups,arm,baseline) if target!='KITTI-V2' else None
                tests[arm+'-'+baseline] = dict(delta=delta,interval=ci,extra_good=good,extra_bad=bad,passed=passed)
                display.append([target,arm,baseline,len(rows),a['keep'],delta,str(ci),good,bad,passed])
        details[target]=dict(tests=tests,arms={a:dict(a1) for a,a1 in pooled.items()})
    promoted=all(details[t]['tests']['CONTEXT-JOINT']['passed'] for t in ('KITTI-V2','SportsMOT'))
    dest = pilot.PUBLIC/NAME
    write(dest.with_suffix('.json'),dict(details=details,budget=budget,metrics=metrics,promoted=promoted,
                                       source=sha(old),seal=sha(f),wall=seal['wall']))
    header=['方向','问法','一致组','地址','真匹配','TP','FP','改对','改错','未知','Brier']
    dest.with_suffix('.md').write_text('\n\n'.join((
        '# 原提示上下文不变时的条件核验',
        '生产坐标、方位、运动线索保留。全部已接受地址逐一重渲染，图像、时间前缀、原生产提示与视觉 token 核对一致。'
        '同址 JOINT、CLAUSE 数字直接引用原真实答复。CONTEXT 先封存再评价。',
        pilot.table(['目标','问法','参照','地址','原入选','净正确率差','95%区间','增加正确删','增加错误删','门槛'],display),
        pilot.table(header,metrics),
        pilot.table(['方向','新增真实调用','视觉token','语言token','前向秒','前向墙钟秒','峰值GiB'],budget),
        f'CONTEXT 在 {len(seal["workers"])} 张 A800 上并行用时 {seal["wall"]:.3f} 秒。'
        f'两目标均通过为 {promoted}。原正式名单、HOTA 和端到端耗时口径保持。',
        f'[登记]({NAME}_PROTOCOL.md) · [原两臂]({main.NAME}.md)',
    ))+'\n',encoding='utf-8')
    print({k:v['tests']['CONTEXT-JOINT'] for k,v in details.items()},flush=True)


def contract():
    row = dict(video='v',frame=4,query_id='q',track=2,conditions=['side','visual A.','visual B.'])
    a = 'Image 1 shows the full scene. Target position in scene: left side. Does this target match the description: "car"?'
    b = 'The normalized position of the car or person in the picture is <0.3 0.7>.Determine whether this description matches this image: people.'
    assert main.prompt(row,a).startswith(a.split('Does this target match')[0])
    assert main.prompt(row,b).startswith(b.split('Determine whether')[0])
    print('PASS single-view coordinates and production spatial/motion context prefix',flush=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('contract','prepare','launch','worker','report'))
    ap.add_argument('--index',type=int)
    args=ap.parse_args()
    if args.phase=='launch':
        pilot.launch(OUT,__spec__.name,lambda s:'A800' in s['name'] and int(s['memory.free'])>=24*1024)
    elif args.phase=='worker':
        worker(args.index)
    else:
        globals()[args.phase]()
