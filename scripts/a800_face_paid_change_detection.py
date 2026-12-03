"""Test whether causal score changes invalidate already-paid observations."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_cardinality_containment as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_paid_change_detection_20261203'
OUT = prior.OUT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
common,gaze,archive = prior.common,prior.gaze,prior.archive
read,write,sha,compact = prior.read,prior.write,prior.sha,prior.compact
ARMS = ('CUSUM','AGE_MATCHED','NOW_MATCHED','RECURRENT')


def advance(state,residual):
    return max(0.,min(8.,state+residual-.75))


def anchors(obs,base,score,tape):
    tracks = defaultdict(list)
    for i,(_,t) in enumerate(obs):
        tracks[int(t)].append(i)
    events = defaultdict(list)
    for f,q,t,_,y in tape:
        events[q,t].append((f,y))
    options, repeats = defaultdict(list),defaultdict(list)
    stats = Counter()
    for (q,t), paid in events.items():
        rows = np.asarray(tracks[t])
        frames = obs[rows,0]
        index = {int(f):i for i,f in enumerate(frames)}
        values = score[q,rows]
        for i,(f,p) in enumerate(paid):
            cut = index[f]
            start = cut
            while start>max(0,cut-9) and frames[start]-frames[start-1]==1:
                start -= 1
            reference = values[start:cut+1]
            centre = np.median(reference)
            scale = max(.5,1.4826*np.median(np.abs(reference-centre)))
            fired = 0.
            direction = 1 if p<.5 else -1
            strong = abs(p-.5)>=.25
            stats['strong_anchors'] += int(strong)
            if not strong:
                continue
            next_paid = paid[i+1] if i+1<len(paid) else None
            stop = index[next_paid[0]] if next_paid else len(rows)-1
            for at in range(cut+1,stop+1):
                frame = int(frames[at])
                if frames[at]-frames[at-1]!=1:
                    stats['broken_runs'] += 1
                    break
                col = int(rows[at])
                raw = float(values[at])
                residual = float(np.clip(direction*(raw-centre)/scale,-3.,3.))
                fired = advance(fired,residual)
                supported = direction*raw>0.
                crossed = fired>=5. and residual>=.75 and supported
                if next_paid and at==stop:
                    repeats[frame].append((q,t,col,direction,float(p),float(expit(raw)),float(next_paid[1]),crossed))
                    continue
                stats['strong_history_rows'] += 1
                if supported and base[q,col]==(direction<0):
                    options[frame].append((q,t,col,direction,frame-f,residual,crossed))
    return options,repeats,stats


class PastAudits:
    def __init__(self):
        self.own = {-1:{},1:{}}
        self.total = Counter()

    def allow(self,t,direction):
        own = self.own[direction]
        n = len(own)-int(t in own)
        return n>=8 and self.total[direction]-own.get(t,0.)>=.02*n

    def update(self,t,direction,gain):
        own = self.own[direction]
        if t not in own:
            own[t] = gain
            self.total[direction] += gain


def decode(obs,base,score,tape):
    options,repeats,stats = anchors(obs,base,score,tape)
    state = PastAudits()
    result = {a:base.copy() for a in ARMS}
    audits = []
    for f in sorted(options.keys()|repeats.keys()):
        groups = defaultdict(list)
        for e in options[f]:
            groups[e[0],e[3]].append(e)
        for (q,direction),candidates in groups.items():
            full = [e for e in candidates if e[-1]]
            chosen = len(full)
            if not chosen:
                continue
            selected = dict(CUSUM=full,
                            AGE_MATCHED=sorted(candidates,key=lambda e:(-e[4],e[1]))[:chosen],
                            NOW_MATCHED=sorted(candidates,key=lambda e:(-e[5],e[1]))[:chosen],
                            RECURRENT=[e for e in full if state.allow(e[1],direction)])
            for name,edges in selected.items():
                result[name][q,[e[2] for e in edges]] = direction>0
                stats[name+('_add' if direction>0 else '_drop')] += len(edges)
        for q,t,col,direction,p,source,next_p,crossed in sorted(repeats[f]):
            audits.append([f,q,t,col,direction,p,source,next_p,crossed,state.allow(t,direction)])
            if crossed:
                state.update(t,direction,(p-next_p)**2-(source-next_p)**2)
    return result,dict(stats),audits


def contract():
    obs = np.array([(f,t) for f in range(6) for t in (7,9)])
    score = np.array([[-2.,-2.,1.,-2.,1.,1.,1.,1.,1.,1.,1.,1.]])
    base = np.zeros_like(score,bool)
    tape = [(0,0,7,'front',.1),(0,0,9,'front',.1),(4,0,7,'front',.7)]
    out,stats,audits = decode(obs,base,score,tape)
    assert not out['CUSUM'][0,4] and out['CUSUM'][0,6] and not out['CUSUM'][0,8]
    assert not out['CUSUM'][0,10] and not out['RECURRENT'].any()
    assert stats['CUSUM_add']==stats['NOW_MATCHED_add']==stats['AGE_MATCHED_add']
    assert len(audits)==1 and audits[0][8]
    for name,mask in out.items():
        np.testing.assert_array_equal(mask[:,:8],decode(obs[:8],base[:,:8],score[:,:8],tape[:2])[0][name])
    s = PastAudits()
    for track in range(8):
        s.update(track,1,.1)
    assert s.allow(10,1) and not s.allow(5,1) and not s.allow(10,-1)
    print('PASS causal CUSUM drift, paid-frame protection, quota controls and held-out validation',flush=True)


def unit(item):
    path,pin = item
    guard = gaze.generation_guard()
    clock = perf_counter()
    p = Path(path)
    r = read(p)
    assert sha(p)==pin and not r['GT_open_attempts']
    old = r['unit']
    d,v,_,_,md,obs,base,raw = archive.bank(old)
    tape = r['paid']
    output,stats,audits = decode(obs,base,raw,tape)
    ix_by_anchor = {tuple(k):i for i,k in enumerate(obs)}
    for f,q,t,_,_ in tape:
        j = ix_by_anchor[f,t]
        assert all(base[q,j]==x[q,j] for x in output.values())
    middle = (int(obs[0,0])+int(obs[-1,0]))//2
    early = obs[:,0]<=middle
    head,_,historical = decode(obs[early],base[:,early],raw[:,early],[a for a in tape if a[0]<=middle])
    assert historical==[a for a in audits if a[0]<=middle]
    root = OUT/'units'/d/v
    ref = old['task']
    known = {sha256(np.packbits(base)).digest():ref}
    tasks = {'BASE':ref}
    card = dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    for a,x in output.items():
        np.testing.assert_array_equal(x[:,early],head[a])
        for event in ('add','drop'):
            if a in ('AGE_MATCHED','NOW_MATCHED'):
                assert stats.get(a+'_'+event,0)==stats.get('CUSUM_'+event,0)
        h = sha256(np.packbits(x)).digest()
        if h not in known:
            known[h] = compact.save_mask(root/a,md,x.ravel(),card,a,ref)
        tasks[a] = known[h]
    assert not guard
    return common.seal(root,dict(key=f'{d}/{v}',tasks=tasks,source={path:pin},audit=dict(
        queries=len(base),calls=old['calls'],tokens=old['tokens'],scope=stats,repeats=audits,seconds=perf_counter()-clock)))


def generate():
    contract()
    guard = gaze.generation_guard()
    clock = perf_counter()
    src = common.oracle_archive.OUT/'before_GT.json'
    old = read(src)
    assert not old['GT_open_attempts'] and len(old['plans'])==148
    with ProcessPoolExecutor(12) as pool:
        units = dict(pool.map(unit,sorted(old['plans'].items())))
    totals = Counter()
    for p in units:
        audit = read(Path(p))['audit']
        totals.update({k:audit[k] for k in ('queries','calls','tokens')})
    assert totals==dict(queries=3506,calls=14038,tokens=2422554) and not guard
    reg = REPORT.with_name(NAME+'_PROTOCOL.md')
    write(OUT/'before_GT.json',dict(units=units,sources={str(src):sha(src),str(reg):sha(reg)},
          totals=dict(totals),seconds=perf_counter()-clock,GT_open_attempts=0))
    print('SEALED',len(units),dict(totals),flush=True)


def diagnostics(item):
    from scripts.a800_face_proxy_risk import truth

    path,h = item
    p = Path(path)
    assert sha(p)==h
    r = read(p)
    d,v = r['key'].split('/')
    target = gaze.PAIRS[d][1]
    md = gaze.subset_metadata(target,v)
    y = truth(md,target,v)
    masks = {a:common.fair.source_mask(t,r['pins'][a],md) for a,t in r['tasks'].items()}
    base = masks['BASE']
    diag = {}
    for a,x in masks.items():
        add,drop = x&~base,base&~x
        diag[a] = [int(a.sum()) for a in (add&y,add&~y,drop&y,drop&~y)]
    obs = []
    for f,q,t,c,s,p,student,actual,alarm,agreed in r['audit']['repeats']:
        val = float(y[q,c])
        obs.append([alarm,agreed,p,student,actual,val])
    return r['key'],dict(rows=diag,repeat_scores=obs,scope=r['audit']['scope'])


def evaluate():
    comparisons = [(a,'BASE') for a in ARMS]+[(a,n) for a in ('CUSUM','RECURRENT')
                                               for n in ('AGE_MATCHED','NOW_MATCHED')]
    result = common.evaluate(OUT,methods=ARMS,expected_units=148,comparisons=comparisons)
    p = OUT/'before_GT.json'
    master = read(p)
    with ProcessPoolExecutor(12) as pool:
        dx = dict(pool.map(diagnostics,master['units'].items()))
    stats = result['metrics']['native']
    arms = ('BASE',*ARMS)
    macro = {a:mean(v[a]['HOTA'] for v in stats.values()) for a in arms}
    gates = {a:(macro[a]-macro['BASE']>=.25 and all(macro[a]>macro[n] for n in ('AGE_MATCHED','NOW_MATCHED'))
               and sum(s[a]['HOTA']>s['BASE']['HOTA'] for s in stats.values())>=4
               and all(stats[d][a]['HOTA']>stats[d]['BASE']['HOTA'] for d in ('C2','C5')))
             for a in ('CUSUM','RECURRENT')}
    outcome,answers = [],[]
    for d,s in stats.items():
        units = [r for k,r in dx.items() if k.startswith(d+'/')]
        for arm,m in s.items():
            edits = np.asarray([r['rows'][arm] for r in units]).sum(0)
            outcome.append([d,arm,m['HOTA'],m['HOTA']-s['BASE']['HOTA'],m['DetA'],m['AssA'],m['IDF1'],m['rows'],*edits])
        scored = [row for r in units for row in r['repeat_scores']]
        for flag in ('全部','累计告警','可信告警'):
            chosen = [x for x in scored if flag=='全部' or (x[0] and (flag=='累计告警' or x[1]))]
            if chosen:
                _,_,old,student,reply,y = np.asarray(chosen).T
                errors = [float(np.square(pred-tgt).mean()) for tgt in (reply,y) for pred in (old,student)]
                answers.append([d,flag,len(chosen),int(y.sum()),*errors])
            else:
                answers.append([d,flag,0,0,None,None,None,None])
    write(REPORT.with_suffix('.json'),dict(result,macros=macro,gates=gates,diagnostics=dx))
    msg = [
        '# 六向已购答复的顺序变点检测',
        f'148 个方向–视频，共 3,506 条方向–表达。门槛 {gates}。'
        f'成本沿用 14,038 次实际问答和 2,422,554 视觉位置。生成与因果复核 {result["generated_seconds"]:.2f} 秒。'
        '新增模型、教师、GPU 和生成 GT 打开均为 0。封存后官评复算误差 0.0。',
        table(['配置','六向 HOTA','对正式差','较满预算单框差'],
              [[n,m,m-macro['BASE'],m-33.81981876959461] for n,m in macro.items()]),
        table(['方向','方案','HOTA','差','DetA','AssA','IDF1','行数','添真','添假','撤真','撤假'],outcome),
        table(['方向','复问范围','次数','其中真匹配','旧答对复问 Brier','学生对复问 Brier','旧答对 GT Brier','学生对 GT Brier'],answers),
        '机器文件包含 Dance/SportsMOT 的 2,000 次视频聚类区间及逐视频范围。KITTI 只给点估计。'
        '这是开发集封存回放，尚无原图端到端新测速。',
        f'[预登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(msg)+'\n',encoding='utf-8')
    print(gates,macro,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
