"""Decompose the gains from dense paraphrase votes into counts and identities."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts import a800_face_kitti_paraphrase_pool as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_paraphrase_votes_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
common, fair = prior.common, prior.fair
gaze,archive,compact,read,sha,write = prior.gaze,prior.archive,prior.compact,prior.read,prior.sha,prior.write
COUNTS = ('MAIN','MAIN_VOTE','POOL','POOL_VOTE')
RANKS = ('BASE_MAIN','VOTE_MAIN','BASE_POOL','VOTE_POOL')
PROJECTIONS = tuple(f'{r}__{d}' for r in RANKS for d in COUNTS)
ARMS = ('MAJORITY','POOL','POOL_MAJORITY',*PROJECTIONS,'SHIFT_MAIN__MAIN','SHIFT_MAIN__POOL_VOTE')


def majority(roster,tally,locked):
    left = 2*tally<=len(roster)
    yes = 2*tally>=len(roster)
    return np.where(locked | (left&yes),roster,yes)


def project(obs,types,groups,raw,base,locked):
    # A count donor covers all unmodified singletons, other classes and paid cells.
    counts = dict(base,MAIN_VOTE=base['MAIN'].copy(),POOL_VOTE=base['POOL'].copy())
    output = {}
    touched = []
    for cols in gaze.by_frame(obs).values():
        by_type = {k:cols[types[cols]==k] for k in (1,2)}
        for qs,kind in groups:
            xx = by_type[kind]
            if len(xx)<2:
                continue
            ix = np.ix_(qs,xx)
            freeze = locked[ix]
            provider = {side:r[ix] for side,r in base.items()}
            ballot = {side:r.sum(0) for side,r in provider.items()}
            for side,r in provider.items():
                counts[side+'_VOTE'][ix] = majority(r,ballot[side],freeze)
            scores = {}
            for side,r in provider.items():
                secondary = r + .5*prior.frame_ranks(raw[side][ix])
                scores['BASE_'+side] = secondary
                scores['VOTE_'+side] = 3.*ballot[side]+secondary
            perm = np.argsort(obs[xx,1],kind='stable')
            n = np.empty_like(ballot['MAIN'])
            n[perm] = np.roll(ballot['MAIN'][perm],1)
            scores['SHIFT_MAIN'] = 3.*n+scores['BASE_MAIN']
            touched.append((ix,freeze,scores))
    for name in (*PROJECTIONS,'SHIFT_MAIN__MAIN','SHIFT_MAIN__POOL_VOTE'):
        output[name] = counts[name.split('__')[-1]].copy()
    for ix,freeze,scores in touched:
        for name in output:
            rank,donor = name.split('__')
            target = counts[donor][ix]
            out = prior.pick(scores[rank],target,freeze)
            np.testing.assert_array_equal(out[freeze],target[freeze])
            np.testing.assert_array_equal(out.sum(1),target.sum(1))
            output[name][ix] = out
    for s in ('MAIN','POOL'):
        np.testing.assert_array_equal(output['BASE_'+s+'__'+s],counts[s])
        np.testing.assert_array_equal(output['VOTE_'+s+'__'+s+'_VOTE'],counts[s+'_VOTE'])
    return dict(output,MAJORITY=counts['MAIN_VOTE'],POOL_MAJORITY=counts['POOL_VOTE'])


def contract():
    obs = np.array([[f,k] for f in range(3) for k in (1,2,3)])
    a = np.array([[True,False,True]*3,[False,True,True]*3,[False,True,True]*3])
    b = np.array([[True,False,True]*3]*3)
    raw = {'MAIN':np.array([[.9,.6,.1]*3]*3),'POOL':np.array([[.5,.4,.6]*3]*3)}
    lock = np.zeros_like(a)
    lock[0,1] = True
    grouped = [(np.arange(3),1)]
    bank = {'MAIN':a,'POOL':b}
    result = project(obs,np.array([1,1,2]*3),grouped,raw,bank,lock)
    np.testing.assert_array_equal(result['MAJORITY'][0], [False,False,True]+[False,True,True]*2)
    np.testing.assert_array_equal(result['VOTE_MAIN__POOL'],result['VOTE_MAIN__POOL_VOTE'])
    np.testing.assert_array_equal(result['BASE_POOL__POOL'],b)
    for name,r in result.items():
        np.testing.assert_array_equal(r[:,2::3],a[:,2::3])
    print('PASS majority ties, source rank parity and locked bidirectional counts',flush=True)


def unit(item):
    guard = gaze.generation_guard()
    t0 = perf_counter()
    folder,pin = item
    p = Path(folder)
    old = read(p)
    assert sha(p)==pin and not old['GT_open_attempts'] and all(sha(Path(f))==h for f,h in old['inputs'].items())
    pair,video = old['key'].split('/')
    parent = read(next(Path(f) for f in old['inputs'] if Path(f).parent.name==pair and Path(f).stem==video))
    d,v,_,_,md,obs,a,margin = archive.bank(parent['unit'])
    assert (d,v)==(pair,video)
    tasks = old['tasks']
    pools = fair.source_mask(tasks['POOL'],old['pins']['POOL'],md)
    pscore = np.load(next(Path(f) for f in old['inputs'] if Path(f).name=='causal_scores.npy'),mmap_mode='r')
    book = read(next(Path(f) for f in old['inputs'] if Path(f).name=='answers.json'))
    ids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    locked = prior.lock_rows(obs,a.shape,[r[:3] for r in parent['paid']])
    locked |= fair.fair.paid_mask(book,obs,ids,control=True)
    types,_ = prior.typed_candidates(md['videos'][v])
    groups = prior.equivalent_groups([e['query_text'] for e in md['episodes']])
    providers,raw = {'MAIN':a,'POOL':pools},{'MAIN':margin,'POOL':pscore}
    new = project(obs,types,groups,raw,providers,locked)
    cut = obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
    def prefix(arms):
        return {k:x[:,cut] for k,x in arms.items()}
    short = project(obs[cut],types[cut],groups,prefix(raw),prefix(providers),locked[:,cut])
    np.testing.assert_array_equal(new['MAJORITY'],fair.source_mask(tasks['MAJORITY'],old['pins']['MAJORITY'],md))
    known = {'BASE':a,'POOL':pools,'MAJORITY':new['MAJORITY']}
    seal = {s:tasks[s] for s in known}
    def digest(bits):
        return sha256(np.packbits(bits).tobytes()).hexdigest()
    cached = {digest(b):seal[s] for s,b in known.items()}
    root = OUT/'units'/d/v
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    for r,bits in new.items():
        np.testing.assert_array_equal(bits[:,cut],short[r])
        content = digest(bits)
        if content not in cached:
            cached[content] = compact.save_mask(root/r,md,bits.ravel(),card,r,tasks['BASE'])
        seal[r] = cached[content]
    assert set(seal)=={'BASE',*ARMS} and not guard
    root.mkdir(parents=True,exist_ok=True)
    return common.seal(root,dict(key=f'{d}/{v}',tasks=seal,parent=pin,
        audit=dict(cost=old['audit']['cost'],queries=old['audit']['queries'],seconds=perf_counter()-t0)))


def generate():
    contract()
    guard = gaze.generation_guard()
    t0 = perf_counter()
    source = prior.OUT/'before_GT.json'
    old = read(source)
    assert not old['GT_open_attempts'] and len(old['units'])==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,sorted(old['units'].items())))
    assert not guard
    s = {str(source):sha(source),str(REPORT.with_name(NAME+'_PROTOCOL.md')):sha(REPORT.with_name(NAME+'_PROTOCOL.md'))}
    write(OUT/'before_GT.json',dict(units=units,sources=s,seconds=perf_counter()-t0,GT_open_attempts=0,
          totals=dict(units=len(units),episodes=1724)))
    print('SEALED',len(units),flush=True)


def report():
    r = common.evaluate(OUT,methods=ARMS,expected_units=8)
    table_rows,comparisons,gates, gains = [],[],{},{}
    for d,results in r['metrics']['native'].items():
        val = {a:s['HOTA'] for a,s in results.items()}
        for arm,s in results.items():
            table_rows.append([d,arm,*[s[x] for x in ('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')]])
        own = val['MAJORITY']-val['BASE']
        count = val['BASE_MAIN__MAIN_VOTE']-val['BASE']
        fixed = val['VOTE_MAIN__MAIN']-val['BASE']
        interaction = own-count-fixed
        matched = [val['VOTE_MAIN__'+donor]-val['VOTE_POOL__'+donor] for donor in COUNTS]
        sham = val['VOTE_MAIN__MAIN']-val['SHIFT_MAIN__MAIN']
        gains[d] = own
        comparisons.append([d,own,count,fixed,interaction,*matched,sham])
        gates[d] = own>0 and val['MAJORITY']>val['POOL_MAJORITY'] and min(matched)>0 and fixed>0 and sham>0
    base_macro = read(common.PUBLIC/'face_kitti_matched_identity_20261203.json')
    h = base_macro['macro']['HOTA']
    conditional = h+sum(gains.values())/6.
    video_rows = []
    for f in read(OUT/'before_GT.json')['units']:
        u = read(Path(f))
        scores = {}
        for arm in ('BASE','MAJORITY','VOTE_MAIN__MAIN','BASE_MAIN__MAIN_VOTE','POOL','POOL_MAJORITY'):
            root = Path(u['tasks'][arm]['folder'])
            marker = 'official_metrics.json' if (root/'packed.json').exists() else 'official_completion.json'
            rec = read(root/marker)
            assert rec['status']=='PASS'
            scores[arm] = rec['HOTA_unrounded']
        video_rows.append([u['key'],*scores.values(),
                           scores['MAJORITY']-scores['BASE'],scores['POOL_MAJORITY']-scores['POOL']])
    r.update(comparisons=comparisons,gates=gates,conditional_macro=conditional,official_macro=h,by_video=video_rows,
             conditional_single_delta=base_macro['macro']['single']+sum(gains.values())/6.)
    write(REPORT.with_suffix('.json'),r)
    doc = [
        '# KITTI 同义表决的人数与身份贡献',
        f'晋级 {all(gates.values())}。八个方向–视频和 1,724 条表达，沿用双方原付费账本和同一完整 MOT 候选。'
        '两份表决原生名单与交叉组合按四种人数全部封存。半视频前缀和直接保护通过。'
        '独立官方复算误差为 0.0，生成 GT 打开为 0。',
        table(['方向','原生增益','原排序新人数','固定原人数','交互','固定正式人数主差','固定正式表决人数主差',
               '固定池化人数主差','固定池化表决人数主差','固定正式人数较错配'],comparisons),
        f'只替入 KITTI 两向的条件宏为 {conditional:.6f}，原正式宏为 {h:.6f}。',
        table(['单元','原正式','正式表决','表决排序原人数','原排序表决人数','原池化','池化表决',
               '正式表决差','池化表决差'],video_rows),
        table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50','行数'],table_rows),
        f"生成 {r['generated_seconds']:.2f} 秒，独立官评及归因 {r['eval_seconds']:.2f} 秒。"
        '新增教师、模型前向和 GPU 时长为 0。四个 DEV 视频仅给点估计。',
        f'[预登记]({NAME}_PROTOCOL.md) · [首次同义试验](face_kitti_paraphrase_pool_20261203.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gates,comparisons,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','report'))
    globals()[p.parse_args().phase]()
