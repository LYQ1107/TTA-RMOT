"""Choose new glimpses or higher-resolution checks on a sealed evidence tape."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from scripts import a800_face_dance_pair_refixation as parent
from scripts.a800_face_measurement_tables import PUBLIC, table

paired, budget = parent.paired, parent.budget
read, write, sha = paired.read, paired.write, paired.sha
NAME = 'face_dance_interleaved_gaze_20261203'
OUT = paired.OUT.with_name(NAME)
ARMS = ('SWEEP_MAX', 'INTERLEAVE_FIXED', 'INTERLEAVE_RECURSIVE')
REFERENCES = ('SINGLE_224', 'SINGLE_320', 'PAIR_224', 'PAIR_REFINE')
CENTERS = np.array([1/6, 1/2, 5/6])
PRIOR = 8


def bins(p):
    return np.minimum(np.asarray(p*3, dtype=int), 2)


class Evidence:
    def __init__(self, margin, tracks, queries, tape):
        self.margin, self.tracks, self.queries, self.tape = margin, np.asarray(tracks), queries, tape
        self.columns = np.arange(len(tracks))
        self.pending = []
        self.raw = np.full(margin.shape, np.nan)
        self.fine = self.raw.copy()
        for q, row in enumerate(tape):
            pairs = [(i*2, i*2+1) for i in range(len(row['swapped']))]
            if row['tail']:
                pairs.append((len(tracks)-1,))
            costs = [r['vision'] for r in row['joint']['PAIR_224'] + row['tail']]
            assert sorted(j for p in pairs for j in p) == self.columns.tolist()
            blocks = list(zip(pairs, costs, strict=True))
            self.pending.append(sorted(blocks, key=lambda v: (-margin[q,list(v[0])].max(), min(tracks[j] for j in v[0]))))
        self.cost = 0
        self.actions = []

    def debit(self, q, cols, price, action):
        self.cost += price
        self.actions.append(dict(query=q, columns=list(cols), cost=price, kind=action))

    def survey(self, q, cols, price):
        legal = tuple(cols), price
        self.pending[q].remove(legal)
        self.debit(q, cols, price, 'survey')
        p = parent.probabilities(self.tape[q], 'PAIR_224', cols)
        for j in cols:
            self.raw[q,j] = p[j]

    def confirm(self, q, j, p):
        assert np.isfinite(self.raw[q,j]) and np.isnan(self.fine[q,j])
        self.debit(q, (j,), 100, 'confirm')
        row = self.tape[q]
        original = row['independent']['SINGLE_320'] + row['tail']
        assert original[j]['vision'] == 100
        probability = original[j]['p']
        self.fine[q,j] = probability
        self.actions[-1].update(forecast=float(p), raw=float(self.raw[q,j]), answer=probability)

    def estimate(self, q, recursive):
        coarse = np.nan_to_num(self.raw[q])
        disagreement = np.full(3, .25)
        if recursive:
            context = np.isfinite(self.fine)
            context[q] = False
            low, high = self.raw[context], self.fine[context]
            idx = bins(low)
            n = np.bincount(idx, minlength=3)
            expected = (np.bincount(idx, weights=high, minlength=3) + PRIOR*CENTERS)/(n+PRIOR)
            disagreement = (np.bincount(idx, weights=np.abs(high-low), minlength=3) + PRIOR*.25)/(n+PRIOR)
            coarse = expit(logit(np.clip(coarse, 1e-12, 1-1e-12)) + (logit(expected)-logit(CENTERS))[bins(coarse)])
        coarse[np.isnan(self.raw[q])] = 0
        p = np.where(np.isnan(self.fine[q]), coarse, self.fine[q])
        return p, disagreement[bins(np.nan_to_num(self.raw[q]))]

    def next(self, cap, recursive):
        remaining = cap - self.cost
        choices = []
        for q, name in enumerate(self.queries):
            p, error = self.estimate(q, recursive)
            next_block = next((b for b in self.pending[q] if b[1]<=remaining), None)
            if next_block:
                cols, price = next_block
                n = sum(r['query']==q and r['kind']=='survey' for r in self.actions)
                value = .25*(1-p.max())/(1+n)/price
                choices.append((-float(value), name, 0, q, cols, price, None))
            untested = self.columns[np.isfinite(self.raw[q]) & np.isnan(self.fine[q])]
            if len(untested) and remaining>=100:
                j = min(untested, key=lambda j: (-p[j],-self.margin[q,j],self.tracks[j]))
                value = max(p[j]*(1-p[j]),error[j]) * (1-np.nan_to_num(self.fine[q]).max())/100
                choices.append((-float(value), name, 1, q, (int(j),), 100, p[j]))
        if not choices:
            return False
        _,_,kind,q,cols,price,guess = min(choices)
        if kind==0:
            self.survey(q,cols,price)
        else:
            self.confirm(q,cols[0],guess)
        return True

    def output(self, cap, recursive):
        assert self.cost<=cap
        return dict(presence=[float(self.estimate(q, recursive)[0].max()) for q in range(len(self.queries))],
                    coverage=[np.flatnonzero(np.isfinite(row)).tolist() for row in self.raw],
                    actions=self.actions, vision=self.cost, cap=cap)


def contract():
    q = ['a','b']
    row = dict(independent={'SINGLE_320':[dict(p=.18,vision=100),dict(p=.8,vision=100)]},
               joint={'PAIR_224':[dict(logits=np.log([.2,.4,.2,.2]).tolist(),vision=98)]},tail=[],swapped=[False])
    values = Evidence(np.zeros((2,2)),[2,5],q,[row]*2)
    values.survey(0,[0,1],98)
    values.survey(1,[0,1],98)
    old = values.estimate(0,True)[0].copy()
    assert values.next(296,True) and not values.next(296,True)
    out = values.output(296,True)
    assert out['vision']==296 and out['actions'][-1]['columns']==[1]
    assert values.estimate(0,True)[0][0]==old[0]
    np.testing.assert_allclose(values.fine[0,1],.8)
    assert values.estimate(1,True)[0][1]!=values.estimate(1,False)[0][1]
    print('PASS exact budget, deterministic next glance, causal update and leave-query-out calibration',flush=True)


def generate():
    contract()
    guard = paired.bank.generation_guard()
    seed = budget.OUT/'before_GT.json'
    tape = paired.OUT/'before_GT.json'
    sweep = read(seed)
    seal = read(tape)
    plan = paired.OUT/'plan.json'
    assert sweep['origin']==sha(tape) and not sweep['GT_open_attempts'] and not seal['GT_open_attempts']
    assert sweep['plan']==seal['plan']==sha(plan)
    sources = read(paired.isolate.foil.depth.ROSTER/'sealed.json')['sources']
    assert all(sweep['score_sha'][d]==sha(Path(sources[d]['path'])) for d in paired.DIRECTIONS)
    units = {}
    for v,u in sorted(read(plan)['cases'].items()):
        f = paired.OUT/'videos'/f'{v}.json'
        assert seal['files'][str(f)]==sha(f)
        rows = read(f)['rows']
        queries = [x['query_id'] for x in u['queries']]
        assert queries == [z['query'] for z in rows]
        md = paired.live.subset_metadata('Dance',v)
        units[v] = {}
        for d in paired.DIRECTIONS:
            reference = sweep['units'][v]
            cap = reference[f'{d}/25/PAIR_224']['cap']
            margin = paired.isolate.foil.depth.native_scores(d,v,md)[:,u['columns']]
            for arm in ARMS:
                state = Evidence(margin,u['tracks'],queries,rows)
                prefix = reference[f'{d}/{25 if arm=="SWEEP_MAX" else 15}/PAIR_224']
                for q,cols,price in prefix['tape']:
                    state.survey(q,cols,price)
                assert state.cost==prefix['vision']
                recursive = arm=='INTERLEAVE_RECURSIVE'
                if arm!='SWEEP_MAX':
                    while state.next(cap, recursive):
                        pass
                units[v][f'{d}/{arm}'] = state.output(cap,recursive)
    assert len(units)==25 and not guard
    report = PUBLIC/(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,base=sha(seed),tape=sha(tape),plan=sha(plan),prereg=sha(report),
                                 GT_open_attempts=0))
    print('SEALED', len(units),flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    from scripts.diag_pf_query_information import average_precision

    f = OUT/'before_GT.json'
    p = read(f)
    archived = budget.OUT/'before_GT.json'
    fixed = parent.OUT/'before_GT.json'
    old, previous = read(archived), read(fixed)
    assert p['base']==sha(archived)==previous['source']
    assert p['tape']==previous['pair']==sha(paired.OUT/'before_GT.json')
    manifest = paired.OUT/'plan.json'
    assert p['plan']==old['plan']==sha(manifest)
    assert not p['GT_open_attempts'] and not previous['GT_open_attempts']
    group = defaultdict(list)
    for v,u in sorted(read(manifest)['cases'].items()):
        y = truth(paired.live.subset_metadata('Dance',v),'Dance',v)[:,u['columns']]
        for d in paired.DIRECTIONS:
            variants = {m:p['units'][v][f'{d}/{m}'] for m in ARMS}
            variants.update({m:old['units'][v][f'{d}/25/{m}'] for m in REFERENCES[:3]})
            variants['PAIR_REFINE'] = previous['units'][v][f'{d}/PAIR_REFINE']
            for m,r in variants.items():
                covers = r['coverage']
                actions = [a for a in r.get('actions',[]) if a['kind']=='confirm']
                target = sum(bool(y[q,c].any()) for q,c in enumerate(covers))
                group[d,m].append(dict(y=y.any(1), p=r['presence'], vision=r['vision'], target=target,
                    candidates=sum(map(len,covers)), unknown=sum(not c for c in covers),
                    confirms=len(actions) if m in ARMS else sum(map(len,r.get('refocused',[]))),
                    calibration=actions))
    result = {}
    ci = {}
    draws = np.random.RandomState(0).randint(25,size=(2000,25))
    for d in paired.DIRECTIONS:
        result[d], ci[d] = {}, {}
        y = np.stack([r['y'] for r in group[d,'SWEEP_MAX']])
        proposed = np.stack([r['p'] for r in group[d,'INTERLEAVE_RECURSIVE']])
        for m in (*ARMS,*REFERENCES):
            unit = group[d,m]
            p = np.stack([a['p'] for a in unit])
            numbers = paired.classification(y.ravel(),p.ravel(),always=True)
            numbers.update({k:sum(t[k] for t in unit) for k in ('vision','target','candidates','unknown','confirms')})
            calibration = [a for t in unit for a in t['calibration']]
            if calibration:
                pred, old, real = (np.array([a[k] for a in calibration]) for k in ('forecast','raw','answer'))
                for k,sc in (('forecast',pred),('raw',old)):
                    numbers[k+'_Brier'] = float(np.square(sc-real).mean())
                    numbers[k+'_MAE'] = float(np.abs(sc-real).mean())
            result[d][m] = numbers
            if m!='INTERLEAVE_RECURSIVE':
                diffs = []
                for ix in draws:
                    cur = y[ix].ravel()
                    diffs.append(average_precision(proposed[ix].ravel(),cur)-average_precision(p[ix].ravel(),cur))
                ci[d][m] = np.quantile(diffs,[.025,.975]).tolist()
    gate = True
    for d,current in result.items():
        x = current['INTERLEAVE_RECURSIVE']
        a,b = (current[m] for m in REFERENCES[:2])
        gate &= x['AP']-max(a['AP'],b['AP'])>=.03 and min(ci[d][m][0] for m in REFERENCES[:2])>0
        gate &= x['FP']<=a['FP']+5 and x['FN']<=a['FN']+2
    write(PUBLIC/(NAME+'.json'),dict(metrics=result,CI=ci,passed=gate,before_GT=sha(f),fixed_reference=sha(fixed),
          GPU_calls=0,teacher_calls=0))
    body = [
        '# 同费交替扫视、复核与留句校准',
        f'晋级 **{gate}**。两向各 25 视频、425 个查询，全为同一个早期帧。'
        '使用真实封存问答，按实费选择新扫视或原分辨率复核。预测封存后独立匹配。',
        table(['方向','方案','AP','AUROC','Brier','TP','FP','FN','曾触及真匹配的查询','未知查询',
               '粗看覆盖候选','复核次数','视觉 token'],
               [[d,m,t['AP'],t['AUROC'],t['Brier'],t['TP'],t['FP'],t['FN'],t['target'],t['unknown'],
                 t['candidates'],t['confirms'],t['vision']] for d,s in result.items() for m,t in s.items()]),
        table(['方向','递归减对照','AP 差','原视频配对 95% CI'],
              [[d,m,result[d]['INTERLEAVE_RECURSIVE']['AP']-result[d][m]['AP'],c]
               for d,s in ci.items() for m,c in s.items()]),
        table(['方向','方案','事前原 Brier','校准 Brier','事前原 MAE','校准 MAE','复核数'],
              [[d,m,t['raw_Brier'],t['forecast_Brier'],t['raw_MAE'],t['forecast_MAE'],t['confirms']]
               for d,s in result.items() for m,t in s.items() if 'forecast_Brier' in t]),
        'Brier 和 MAE 以原分辨率软回答为参照，只计算付费动作发生前的预报。'
        '固定匹配的 AP 是独立 DEV 诊断。生成 GT 打开 0，新增教师调用和 GPU 0。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print('GATE',gate,{d:{m:[a['AP'],a['FP'],a['FN']] for m,a in s.items()} for d,s in result.items()},flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
