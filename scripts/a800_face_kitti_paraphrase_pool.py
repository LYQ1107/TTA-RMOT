"""Causal cross-paraphrase tracking consensus with the same evidence for both rankers."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_causal_association_gain as common
from scripts import a800_face_kitti_retained_fair as fair
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_tracker_type import typed_candidates
from scripts.a800_face_signed_decision import lock_rows
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_paraphrase_pool_20261203'
OUT = common.OUT.with_name(NAME)
REPORT = common.PUBLIC/NAME
gaze, archive, compact = common.gaze, common.archive, common.compact
read,write,sha = common.read,common.write,common.sha
DIRECTIONS = ('C2','C5')
MODES = ('RAW','MEDIAN','SWAPPED','RECURSIVE')
PAIRS = ('MAIN','MAIN_AT_POOL','POOL','POOL_AT_MAIN')
ARMS = ('POOL','MAJORITY','RECURSIVE_AT_MAJORITY','RAW_AT_MAJORITY',
        *(m+'__'+p for m in MODES for p in PAIRS))
SOURCE = common.oracle_archive.OUT/'before_GT.json'
POOL_SOURCE = fair.OUT/'before_GT.json'
PARKED = re.compile(r'\bparked\b',re.I)


def equivalent_groups(texts):
    groups = defaultdict(list)
    for q,text in enumerate(texts):
        tags = predicate(text)
        if tags:
            key = tuple(sorted(tags)), bool(PARKED.search(text))
            groups[key].append(q)
    return [(np.asarray(ids),1 if 'vehicle' in tags else 2)
            for (tags,_),ids in sorted(groups.items()) if len(ids)>=2]


class Reliability:
    def __init__(self):
        self.statistics = np.zeros(2)
        self.by_track = {}

    def weight(self,track):
        pair = self.by_track.get(track)
        count = len(self.by_track) - (pair is not None)
        if count<4:
            return .5
        total, norm = self.statistics if pair is None else self.statistics-pair
        return np.clip((total+.5)/(norm+1.),0.,1.)

    def update(self,track,x,a,y):
        if track in self.by_track:
            return False
        d = a-x
        value = np.asarray([d*(y-x),d*d])
        self.by_track[track] = value
        self.statistics += value
        return True


def frame_ranks(raw):
    return (rankdata(raw,axis=1)-.5)/raw.shape[1]


def pick(scores,donor,locked):
    open_scores = np.where(locked,-np.inf,scores)
    order = np.argsort(-open_scores,axis=1,kind='stable')
    chosen = np.argsort(order,axis=1,kind='stable') < (donor&~locked).sum(1)[:,None]
    return chosen | (donor&locked)


def decode(obs,types,groups,scores,base,protection,book):
    """All current-frame decisions are issued before the first-answer ledger is read."""
    known = protection['MAIN']|protection['POOL']
    outputs = {'MAJORITY':base['MAIN'].copy(),
               'RECURSIVE_AT_MAJORITY':base['MAIN'].copy(),'RAW_AT_MAJORITY':base['MAIN'].copy()}
    outputs.update({m+'__'+p:base[p.split('_AT_')[-1]].copy() for m in MODES for p in PAIRS})
    events = {side:defaultdict(list) for side in base}
    for side,records in book.items():
        for f,q,t,p in records:
            events[side][f].append((q,t,p))
    sources = {side:[Reliability() for _ in groups] for side in base}
    audit = {side:Counter() for side in base}
    group_by_q = {int(q):(g,i,kind) for g,(ids,kind) in enumerate(groups) for i,q in enumerate(ids)}
    for frame, cols in gaze.by_frame(obs).items():
        # Both score providers see the same canonical text groups and MOT classes.
        prepared = {side:{} for side in base}
        by_type = {kind:cols[types[cols]==kind] for kind in (1,2)}
        for g,(qs,kind) in enumerate(groups):
            cc = by_type[kind]
            if len(cc)<2:
                continue
            address = np.ix_(qs,cc)
            track_ids = obs[cc,1]
            pos = {int(t):j for j,t in enumerate(track_ids)}
            locked = known[address]
            provider = {side:z[address] for side,z in base.items()}
            majority = provider['MAIN'].sum(0)
            ballots = np.where(2*majority==len(qs),provider['MAIN'],2*majority>len(qs))
            voted = np.where(locked,provider['MAIN'],ballots)
            outputs['MAJORITY'][address] = voted
            for side in base:
                p = frame_ranks(scores[side][address])
                # A query must be predicted by other phrasings, never by itself.
                aliases = np.stack([np.median(p[np.arange(len(qs))!=q],axis=0) for q in range(len(qs))])
                sorted_ids = np.argsort(track_ids,kind='stable')
                wrong = np.empty_like(aliases)
                wrong[:,sorted_ids] = np.roll(aliases[:,sorted_ids],1,axis=1)
                w = np.asarray([sources[side][g].weight(t) for t in track_ids])
                live = p+w*(aliases-p)
                priority = .25*provider[side]
                ranks = {'RAW':p+priority,'MEDIAN':.5*(p+aliases)+priority,
                         'SWAPPED':.5*(p+wrong)+priority,'RECURSIVE':live+priority}
                other = 'POOL' if side=='MAIN' else 'MAIN'
                for variant,s in ranks.items():
                    outputs[variant+'__'+side][address] = pick(s,provider[side],locked)
                    outputs[variant+'__'+side+'_AT_'+other][address] = pick(s,provider[other],locked)
                if side=='MAIN':
                    outputs['RECURSIVE_AT_MAJORITY'][address] = pick(ranks['RECURSIVE'],voted,locked)
                    outputs['RAW_AT_MAJORITY'][address] = pick(ranks['RAW'],voted,locked)
                prepared[side][g] = pos,p,aliases,live
                audit[side].update(eligible=len(cc)*len(qs),
                                   weights_sum=float(w.sum())*len(qs),
                                   nonzero_weights=int((w!=.5).sum())*len(qs))
        for side in base:
            for q,t,y in events[side].get(frame,()):
                location = group_by_q.get(q)
                if location is None:
                    continue
                group,i,_ = location
                if group not in prepared[side]:
                    continue
                pos,p,aliases,live = prepared[side][group]
                if t not in pos:
                    continue
                j = pos[t]
                x,a,estimate = p[i,j],aliases[i,j],live[i,j]
                if sources[side][group].update(t,x,a,y):
                    audit[side].update(audits=1,raw_sq=float((x-y)**2),
                                       alias_sq=float((a-y)**2),recursive_sq=float((estimate-y)**2))
    return outputs,{k:dict(r) for k,r in audit.items()}


def contract():
    groups = equivalent_groups(['blue cars moving','cars that are moving and blue','car is red',
                                'parked cars','stationary autos','red cars in front of us'])
    assert len(groups)==1 and groups[0][0].tolist()==[0,1] and groups[0][1]==1
    # Training and prediction exclude the track's own contribution.
    recheck = Reliability()
    for t in range(5):
        assert recheck.update(t,.1,.9,1.)
        assert not recheck.update(t,.9,.1,0.)
    np.testing.assert_allclose(recheck.weight(2),(.5+4*.8*.9)/(1.+4*.8**2))
    # Borrow each provider's counts while preserving output on paid memberships.
    obs = np.array([[f,k] for f in range(3) for k in range(3)])
    native = np.array([[True,False,True]*3,[False,True,True]*3])
    second = np.array([[False,True,True]*3,[False,False,True]*3])
    paid = np.zeros_like(native)
    paid[:,0] = True
    scores = {'MAIN':np.array([[.1,.3,.9]*3,[.8,.1,.6]*3]),'POOL':np.ones_like(native,float)}
    parent = {'MAIN':native,'POOL':second}
    lock = {'MAIN':paid,'POOL':np.zeros_like(paid)}
    events = {'MAIN':[(1,0,0,.99)],'POOL':[]}
    a,_ = decode(obs,np.array([1,1,2]*3),groups,scores,parent,lock,events)
    for name,p in a.items():
        ref = parent['POOL'] if name.endswith('POOL') else native
        np.testing.assert_array_equal(p[paid],ref[paid])
        np.testing.assert_array_equal(p[:,2::3],ref[:,2::3])
    print('PASS conservative aliases, leave-track-out weights and locked count donors',flush=True)


def sources():
    return {'formal':SOURCE,'pooled':POOL_SOURCE,**fair.SOURCES,'protocol':common.PUBLIC/(NAME+'_PROTOCOL.md')}


def unit(item):
    guard = gaze.generation_guard()
    start = perf_counter()
    f,h,pool_f,pool_h = item
    assert sha(Path(f))==h and sha(Path(pool_f))==pool_h
    saved,near = read(Path(f)),read(Path(pool_f))
    assert not (saved['GT_open_attempts'] or near['GT_open_attempts'])
    d,v,_,_,md,obs,base,margin = archive.bank(saved['unit'])
    assert near['address']==[d,v]
    original = saved['unit']['task']
    other = near['tasks']['NEAR_FACE_POOLED']
    pooled = fair.source_mask(other,near['seals']['NEAR_FACE_POOLED'],md)
    registration = {k:read(p) for k,p in fair.SOURCES.items()}
    cases = next(x for x in registration['old_half']['units'] if (x['main']['pair'],x['main']['video'])==(d,v))
    cost = next(x for x in registration['budget']['units'] if (x['direction'],x['video'])==(d,v))
    raw = next(Path(t['folder']) for t in cases['refs'] if t['method']=='NEAR_FACE_POOLED_RAW')
    directory = fair.budget.kd.OUT/'units'/cost['views']['FACE']['tag']/d/v
    stamp = directory/'sealed.json'
    assert sha(stamp)==registration['kd']['units'][str(directory)]
    receipt = read(stamp)
    cfg = receipt['outputs']['FACE']
    assert cfg['steps']==4800 and cfg['features']==9352 and not receipt['GT_open_attempts']
    assert str(raw) in {t['folder'] for t in receipt['tasks']}
    pool_scores = raw/'causal_scores.npy'
    raw_mask = gaze.mask_from_seal(raw,md)
    order = np.load(pool_scores,mmap_mode='r')
    np.testing.assert_array_equal(raw_mask,order>0)
    p = directory/'FACE'/'answers.json'
    assert sha(p)==cfg['answers_sha']
    answers = read(p)
    ids = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
    entry = fair.book_events(answers,ids,control=True)
    reference_paid = [(int(f),int(q),int(t),float(y)) for f,e in entry.items() for q,t,y in e]
    original_paid = [(f,q,t,y) for f,q,t,_,y in saved['paid']]
    paid = {'MAIN':original_paid,'POOL':reference_paid}
    protect = {side:lock_rows(obs,base.shape,[e[:3] for e in rows]) for side,rows in paid.items()}
    types,_ = typed_candidates(md['videos'][v])
    groups = equivalent_groups([e['query_text'] for e in md['episodes']])
    providers = {'MAIN':base,'POOL':pooled}
    score = {'MAIN':margin,'POOL':order}
    pred,audit = decode(obs,types,groups,score,providers,protect,paid)
    assert set(pred)==set(ARMS)-{'POOL'}
    half = obs[:,0]<=(int(obs[0,0])+int(obs[-1,0]))//2
    trimmed = {s:[e for e in rows if e[0]<=int(obs[half][-1,0])] for s,rows in paid.items()}
    def prefix(rows):
        return {k:x[:,half] for k,x in rows.items()}
    short,_ = decode(obs[half],types[half],groups,prefix(score),prefix(providers),prefix(protect),trimmed)
    keys = np.asarray(sorted({q for group,_ in groups for q in group}),dtype=int)
    untouched = np.ones(len(base),bool)
    untouched[keys] = False
    guard_union = protect['MAIN']|protect['POOL']
    by_type = [cols[types[cols]==kind] for cols in gaze.by_frame(obs).values() for kind in (1,2)]
    tasks = {'BASE':original,'POOL':other}
    root = OUT/'units'/d/v
    root.mkdir(parents=True,exist_ok=True)
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=h)
    for name,bits in pred.items():
        np.testing.assert_array_equal(bits[:,half],short[name])
        donor = 'POOL' if name.endswith('POOL') else 'MAIN'
        par = providers[donor]
        np.testing.assert_array_equal(bits[untouched],par[untouched])
        np.testing.assert_array_equal(bits[guard_union],par[guard_union])
        if name!='MAJORITY':
            count = pred['MAJORITY'] if name.endswith('_AT_MAJORITY') else par
            for ix in by_type:
                np.testing.assert_array_equal(bits[:,ix].sum(1),count[:,ix].sum(1))
        reference = other if donor=='POOL' else original
        tasks[name] = reference if np.array_equal(bits,par) else compact.save_mask(root/name,md,bits.ravel(),
                                                                                   card,name,reference)
    assert not guard
    calls = {'MAIN':[saved['unit']['calls'],saved['unit']['tokens']],
             'POOL':[len(answers),sum(x['answer']['visual_tokens'] for x in answers)]}
    assert calls['POOL']==near['costs']['NEAR_FACE'] and all(a>=b for a,b in zip(calls['POOL'],calls['MAIN']))
    receipt = dict(key=f'{d}/{v}',tasks=tasks, inputs={f:h,pool_f:pool_h,str(stamp):sha(stamp),str(p):sha(p),
                   str(pool_scores):sha(pool_scores)},audit=dict(states=audit,groups=len(groups),queries=len(keys),
                   total_queries=len(base),cost=calls,seconds=perf_counter()-start))
    return common.seal(root,receipt)


def generate():
    contract()
    guard = gaze.generation_guard()
    start = perf_counter()
    pins = {str(p):sha(p) for p in sources().values()}
    main,opp = read(SOURCE),read(POOL_SOURCE)
    assert not (main['GT_open_attempts'] or opp['GT_open_attempts'])
    near = {tuple(read(Path(f))['address']):(f,h) for f,h in opp['records'].items()}
    records = [(f,h,*near[Path(f).parent.name,Path(f).stem]) for f,h in main['plans'].items()
               if Path(f).parent.name in DIRECTIONS]
    assert len(records)==8
    with ProcessPoolExecutor(8) as pool:
        units = dict(pool.map(unit,records))
    assert not guard
    write(OUT/'before_GT.json',dict(units=units,sources=pins,seconds=perf_counter()-start,GT_open_attempts=0,
          totals=dict(units=8,episodes=1724)))
    print('SEALED',len(units),flush=True)


def evaluate():
    result = common.evaluate(OUT,methods=ARMS,expected_units=8)
    scores = result['metrics']['native']
    rows, pairs, gate = [], [], {}
    for d,s in scores.items():
        h = {a:r['HOTA'] for a,r in s.items()}
        for a,r in s.items():
            rows.append([d,a,*[r[x] for x in ('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')]])
        gap = {}
        for arm in MODES:
            gap[arm] = [h[arm+'__MAIN_AT_POOL']-h[arm+'__POOL'],h[arm+'__MAIN']-h[arm+'__POOL_AT_MAIN']]
            pairs.append([d,arm,*gap[arm],h[arm+'__MAIN']-h['BASE'],h[arm+'__POOL']-h['POOL']])
        gate[d] = (h['RECURSIVE__MAIN']>max(h['BASE'],h['RAW__MAIN']) and min(gap['RECURSIVE'])>0
                   and gap['RECURSIVE'][0]>max(gap['MEDIAN'][0],gap['SWAPPED'][0]))
    result.update(gates=gate,comparisons=pairs)
    write(REPORT.with_suffix('.json'),result)
    audits = []
    for addr,u in result['audits'].items():
        for side,r in u['states'].items():
            n = r.get('audits',0)
            losses = [r.get(x,0.)/n for x in ('raw_sq','alias_sq','recursive_sq')] if n else ['—']*3
            audits.append([addr,side,u['groups'],u['queries'],r.get('eligible',0),n,
                           r.get('nonzero_weights',0),*losses,*u['cost'][side]])
    doc = [
        '# KITTI 稠密同义表达排序',
        f'晋级 {all(gate.values())}。全 C2/C5 八个方向–视频、1,724 条表达。双方沿用各自封存的完整候选、'
        '冻结分数和原付费账本。相同类别内按同义组交换排名，固定双方付费保护的并集。'
        '预测封存后由独立进程官评。生成 GT 打开 0，官方 HOTA 复算误差 0.0。',
        table(['方向','方法','HOTA','DetA','AssA','IDF1','TP50','FP50','行数'],rows),
        table(['方向','方法','固定 pooled 人数差','固定正式人数差','主排序较正式','池化排序较原池化'],pairs),
        table(['单元','读出','同义组','覆盖表达','候选与表达','合格反馈','非初始权重地址',
               '原秩 Brier','同义秩 Brier','混合 Brier','原调用','原视觉 token'],audits),
        f"生成 {result['generated_seconds']:.2f} 秒，独立官评与归因 {result['eval_seconds']:.2f} 秒。"
        '新增教师、模型前向及 GPU 时长均为零。两方向点估计，四视频属于 DEV。',
        f'[登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(gate,pairs,flush=True)


def audit_equivalence():
    """Measure disagreements of the official candidate matches after sealing."""
    from scripts.a800_face_proxy_risk import truth

    p = OUT/'before_GT.json'
    assets = read(p)
    official = read(OUT/'official_receipts.json')
    assert official['predictions']==sha(p) and not assets['GT_open_attempts']
    assert all(sha(Path(f))==h for f,h in assets['units'].items())
    stats = {}
    for v in sorted(read(Path(f))['key'].split('/')[1] for f in assets['units'] if '/C2/' in f):
        md = gaze.subset_metadata('KITTI-V2',v)
        bank = md['videos'][v]
        obs = np.asarray(bank['observations'])
        types,_ = typed_candidates(bank)
        y = truth(md,'KITTI-V2',v)
        groups = equivalent_groups([e['query_text'] for e in md['episodes']])
        pairs = [(int(q),int(r),kind) for qs,kind in groups for j,q in enumerate(qs) for r in qs[j+1:]]
        tally = Counter()
        for q,r,kind in pairs:
            ix = types==kind
            a,b = y[q,ix],y[r,ix]
            tally.update(positive_candidate_unions=int((a|b).sum()),disagree_candidate_rows=int((a^b).sum()),
                         pairs=len(a)>0,different_pairs=bool((a^b).any()))
        for cols in gaze.by_frame(obs).values():
            for q,r,kind in pairs:
                ix = cols[types[cols]==kind]
                a,b = y[q,ix],y[r,ix]
                if (a|b).any():
                    tally.update(positive_list_pairs=1,different_list_pairs=bool((a^b).any()),
                                 nonnested_lists=bool((a&~b).any() and (b&~a).any()))
        stats[v] = dict(tally)
    write(REPORT.with_name(NAME+'_EQUIVALENCE.json'),dict(stats=stats,prediction_seal=sha(p),
          official_receipt=sha(OUT/'official_receipts.json'),oracle_diagnostic=True))
    columns = ('pairs','different_pairs','positive_candidate_unions','disagree_candidate_rows',
               'positive_list_pairs','different_list_pairs','nonnested_lists')
    doc = [
        '# KITTI 同义组与官方候选匹配',
        '【ORACLE，仅诊断】以下指标在预测和官评收据封存后计算。只计与文本类别一致的官方 MOT 候选。'
        '活跃帧的称谓配对至少一侧有匹配。两侧各有另一侧未匹配的候选时，两个真匹配名单不嵌套，'
        '无法通过同一个候选排序的两个不同截断同时实现。',
        table(['视频','同义配对','至少一帧匹配不同','候选正并集','候选匹配不同',
               '活跃句对帧','真名单不同','真名单不嵌套'],
              [[v,*[x.get(k,0) for k in columns]] for v,x in stats.items()]),
        f'[同义组实验]({NAME}.md)',
    ]
    REPORT.with_name(NAME+'_EQUIVALENCE.md').write_text('\n\n'.join(doc)+'\n',encoding='utf-8')
    print(stats,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate','audit_equivalence'))
    globals()[p.parse_args().phase]()
