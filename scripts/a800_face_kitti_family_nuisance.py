"""Hold present roster, class counts and paid locks while testing score nuisance."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import re

import numpy as np

from scripts import a800_face_kitti_covisible_order as previous
from scripts.a800_face_kitti_entailment_scope import predicate
from scripts.a800_face_kitti_tracker_type import intent
from scripts.a800_face_road_motion import DIRECTION, MOTION, STILL
from scripts.a800_face_spatial_factor import parse
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_family_nuisance_20261203'
OUT = previous.OUT.with_name(NAME)
REPORT = previous.REPORT.with_name(NAME)
gaze, read, write, sha = previous.gaze, previous.read, previous.write, previous.sha
common, fair, compact, prior = previous.common, previous.fair, previous.compact, previous.prior
MODES = ('NOW','CLASS_NULL','LEAVE_FAMILY','SHAM','ADAPT')
PAIRS = ('MAIN_AT_POOL','POOL_AT_MAIN')
ARMS = ('POOL',*(m+'__'+p for m in MODES for p in PAIRS))
FACTORS = ('MOTION','HEADING','SIDE','APPEARANCE')
RELATIVE = re.compile(r'\b(?:relative|between|closest|farthest|nearest|ahead|behind|in front of|'
                      r'(?:left|right)\s+of|each other|compared|while|unless|neither|or)\b',re.I)


def semantics(text):
    kind, plain = intent(text)
    flags = 0
    if kind and not plain and not RELATIVE.search(text):
        text=text.lower()
        if bool(MOTION.search(text)) != bool(STILL.search(text)):
            flags |= 1
        if DIRECTION.search(text):
            flags |= 2
        side = parse(text)
        if side and side[1]=='location':
            flags |= 4
        tags = predicate(text)
        if tags and (tags & {'male','female'} or any(':' in t and not t.startswith('position:') for t in tags)):
            flags |= 8
    return kind, flags


def donor_rows(types, flags):
    groups = {}
    for k in (1,2):
        same,other = (types==k)&(flags>0),(types==3-k)&(flags>0)
        for g in np.unique(flags[same]):
            group = same & (flags==g)
            holdout = same & ((flags&g)==0)
            groups[k,int(g)] = (np.flatnonzero(group), np.flatnonzero(holdout), np.flatnonzero(other))
    return groups


def residual(raw, scene):
    a,b = np.quantile(raw,[.25,.75],axis=1)
    z = (raw-np.median(raw,axis=1,keepdims=True))/np.maximum(b-a,1.)[:,None]
    same = np.zeros_like(z)
    other = np.zeros_like(z)
    for _,(target,excluded,opposite) in scene.items():
        if len(excluded)>=3:
            same[target] = np.clip(np.median(z[excluded],axis=0),-1.,1.)
        if len(opposite)>=3:
            other[target] = np.clip(np.median(z[opposite],axis=0),-1.,1.)
    return z,same,other


def decode(obs, types, query_types, flags, raw, base, locked, tapes):
    pred = {m+'__'+p:base[p.split('_AT_')[1]].copy() for m in MODES for p in PAIRS}
    groups = donor_rows(query_types,flags)
    by_type = {k:{g:x for g,x in groups.items() if g[0]==k} for k in (1,2)}
    events = {s:defaultdict(list) for s in raw}
    for s, book in tapes.items():
        for f,q,t,p in book:
            events[s][f].append((q,t,p))
    feedback = {s:{g:prior.Reliability() for g in groups} for s in raw}
    audits = {s:Counter() for s in raw}
    prospective = {s:[] for s in raw}
    for frame, cols in gaze.by_frame(obs).items():
        frame_notes = {}
        for k in (1,2):
            ix = cols[types[cols]==k]
            if not len(ix):
                continue
            # Stable rank and sham mapping use the physical ID, not row position.
            ix=ix[np.argsort(obs[ix,1],kind='stable')]
            ids=obs[ix,1]
            freeze=locked[:,ix]
            selected={s:z[:,ix] for s,z in base.items()}
            for s in raw:
                z, same, other = residual(raw[s][:,ix],by_type[k])
                before = prior.frame_ranks(z)
                context = prior.frame_ranks(z-same)
                w=np.zeros_like(z)
                for g,(row,donors,_) in by_type[k].items():
                    if len(donors)>=3:
                        w[row]=[feedback[s][g].weight(t) for t in ids]
                adjusted = before + w*(context-before)
                named = dict(NOW=before,CLASS_NULL=prior.frame_ranks(z-other),LEAVE_FAMILY=context,
                             SHAM=prior.frame_ranks(z-np.roll(same,1,axis=1)),ADAPT=adjusted)
                donor='POOL' if s=='MAIN' else 'MAIN'
                for m, rank in named.items():
                    score=2.*selected[s]+rank
                    x=prior.pick(score,selected[donor],freeze)
                    np.testing.assert_array_equal(x.sum(1),selected[donor].sum(1))
                    np.testing.assert_array_equal(x[freeze],selected[donor][freeze])
                    np.testing.assert_array_equal(prior.pick(score,selected[s],freeze),selected[s])
                    pred[f'{m}__{s}_AT_{donor}'][:,ix]=x
                frame_notes[s,k]=({int(t):j for j,t in enumerate(ids)},before,context,adjusted,same,w)
                audits[s].update(
                    comparable_type_frames=int(len(ids)>1),
                    nonconstant_cells=int(np.broadcast_to(np.ptp(same,axis=1)[:,None]>0,same.shape).sum()),
                    changed_rank=int((before!=context).sum()),
                    learned_fraction=int(((w!=.5)&(w>0)).sum()))
        lookup={int(obs[i,1]):int(types[i]) for i in cols}
        for s,book in events.items():
            for q,t,y in book.get(frame,[]):
                assert t in lookup
                k=lookup[t]
                key=k,int(flags[q])
                if k!=query_types[q] or key not in groups or len(groups[key][1])<3:
                    continue
                position, raw_scores, corrected, mixed, signal, _=frame_notes[s,k]
                ix=position[t]
                if np.ptp(signal[q])<=0:
                    continue
                a,b,c=raw_scores[q,ix],corrected[q,ix],mixed[q,ix]
                if feedback[s][key].update(t,a,b,y):
                    audits[s].update(used=1,raw_brier=float((a-y)**2),held_brier=float((b-y)**2),adapt_brier=float((c-y)**2))
                    prospective[s].append([int(frame),int(q),int(t),float(a),float(b),float(c),float(y)])
    return pred, {s:dict(c,forecasts=prospective[s]) for s,c in audits.items()}


def contract():
    assert semantics('cars moving on the left')==(1,5)
    assert semantics('vehicles')==(1,0)
    assert semantics('vehicles behind pedestrians')==(0,0)
    assert semantics('the vehicle facing the same direction')[1]&2
    groups = donor_rows(np.array([1,1,1,1,1,2,2,2]),np.array([1,5,8,8,2,4,4,4]))
    assert groups[1,1][1].tolist()==[2,3,4]
    assert groups[1,5][1].tolist()==[2,3,4]
    assert groups[1,8][1].tolist()==[0,1,4]
    src=np.array([[1.,3.],[-1.,1.],[2.,0.],[3.,1.],[50.,-50.],[2.,0.],[2.,0.],[2.,0.]])
    a,b,c=residual(src,{g:x for g,x in groups.items() if g[0]==1})
    assert a[0,0]-b[0,0]<a[0,1]-b[0,1]
    np.testing.assert_array_equal(b[0],b[1])
    np.testing.assert_array_equal(c[5],0)
    print('PASS compatible category controls, overlapping factor holdout and robust same-frame residuals',flush=True)


def generate_unit(item):
    guard=gaze.generation_guard()
    start=perf_counter()
    file, pin=item
    old,d,v,md,obs,types,_,raw,base,lock,tapes=previous.phase_inputs(file,pin)
    parsed=[semantics(q['query_text']) for q in md['episodes']]
    cls,flags=np.asarray(parsed).T
    result,audit=decode(obs,types,cls,flags,raw,base,lock,tapes)
    mid=(int(obs[0,0])+int(obs[-1,0]))//2
    prev=obs[:,0]<=mid
    portion,forecast=decode(obs[prev],types[prev],cls,flags,{k:v[:,prev] for k,v in raw.items()},
             {k:v[:,prev] for k,v in base.items()},lock[:,prev],
             {s:[a for a in r if a[0]<=mid] for s,r in tapes.items()})
    for s in raw:
        assert forecast[s]['forecasts']==[f for f in audit[s]['forecasts'] if f[0]<=mid]
    tasks={a:old['tasks'][a] for a in ('BASE','POOL')}
    path=OUT/'units'/d/v
    path.mkdir(parents=True,exist_ok=True)
    card=dict(unit=dict(case=dict(pair=d,evaluated_video=v)),baseline_sha=pin)
    cache={sha256(np.packbits(z).tobytes()).digest(): tasks[k] for k,z in (('BASE',base['MAIN']),('POOL',base['POOL']))}
    for m,z in result.items():
        np.testing.assert_array_equal(z[:,prev],portion[m])
        h=sha256(np.packbits(z).tobytes()).digest()
        if h not in cache:
            cache[h]=compact.save_mask(path/m,md,z.ravel(),card,m,tasks['BASE'])
        tasks[m]=cache[h]
    assert not guard
    return common.seal(path,dict(key=f'{d}/{v}',tasks=tasks,source={file:pin},audit=dict(
        support=Counter(f'{a}/{b}' for a,b in parsed),ranks=audit,cost=old['audit']['cost'],
        seconds=perf_counter()-start)))


def generate():
    guard=gaze.generation_guard()
    contract()
    start=perf_counter()
    source=prior.OUT/'before_GT.json'
    registered=REPORT.with_name(NAME+'_PROTOCOL.md')
    s=read(source)
    assert len(s['units'])==8 and not s['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(generate_unit,sorted(s['units'].items())))
    assert len(units)==8 and not guard
    write(OUT/'before_GT.json',dict(units=units,sources={str(s):sha(s) for s in (source,registered)},
        totals=dict(units=8,episodes=1724),seconds=perf_counter()-start,GT_open_attempts=0))
    print('SEALED',len(units),flush=True)


def comparison(unit):
    from scripts.a800_face_proxy_risk import truth

    p,h=unit
    f=Path(p)
    assert sha(f)==h
    u=read(f)
    d,v=u['key'].split('/')
    md=gaze.subset_metadata('KITTI-V2',v)
    gold=truth(md,'KITTI-V2',v)
    flags=np.asarray([semantics(q['query_text'])[1] for q in md['episodes']])
    scopes={'ALL':np.ones(len(flags),bool),**{n:(flags&(1<<j))!=0 for j,n in enumerate(FACTORS)}}
    masks={m:fair.source_mask(t,u['pins'][m],md) for m,t in u['tasks'].items()}
    rows={}
    for p in PAIRS:
        for m in MODES[1:]:
            label=m+'__'+p
            a,b=masks[label],masks['NOW__'+p]
            gain,drop=a&~b,b&~a
            rows[label]={n:[int(x[q].sum()) for x in (gain&gold, drop&gold,gain&~gold,drop&~gold)]
                         for n,q in scopes.items()}
    return u['key'],rows


def single_video(unit):
    file,h=unit
    p=Path(file)
    assert sha(p)==h
    u=read(p)
    result={}
    with TemporaryDirectory(dir='/dev/shm',prefix='tta-family-') as root:
        for method, task in u['tasks'].items():
            path=Path(task['folder'])
            assert sha(common.stamp_for(task))==u['pins'][method]
            staged=compact.rehydrate(task,Path(root)/method)
            if common.stamp_for(task).name=='packed.json':
                assert common.context.balance.restore_official(task,staged)
            score,_,err=fair.result([staged])
            assert not err
            result[method]=score['HOTA']
    return u['key'],result


def evaluate():
    r=common.evaluate(OUT,methods=ARMS,expected_units=8)
    with ProcessPoolExecutor(8) as pool:
        units=list(read(OUT/'before_GT.json')['units'].items())
        edits=dict(pool.map(comparison,units))
        by_video=dict(pool.map(single_video,units))
    by_dir=r['metrics']['native']
    gate={}
    rows, matched, delta, cuts, soft=[],[],[],[],[]
    for name,s in by_dir.items():
        h=lambda a:s[a]['HOTA']
        for a,x in s.items():
            rows.append([name,a,*[x[k] for k in ('HOTA','DetA','AssA','IDF1','TP50','FP50','rows')]])
            for k,v in x['slices'].items():
                cuts.append([name,a,k,v['HOTA']])
        for m in MODES:
            f=m+'__MAIN_AT_POOL'
            b=m+'__POOL_AT_MAIN'
            adv, rev = h(f)-h('POOL'), h('BASE')-h(b)
            benefit=h(f)-h('NOW__MAIN_AT_POOL')
            sham=h(f)-h('SHAM__MAIN_AT_POOL')
            null=h(f)-h('CLASS_NULL__MAIN_AT_POOL')
            matched.append([name,m,adv,rev,benefit,sham,null])
            if m in ('LEAVE_FAMILY','ADAPT'):
                gate[f'{name}/{m}']=adv>0 and rev>0 and benefit>=.15 and min(sham,null)>0
        for mode in MODES[1:]:
            for direction in PAIRS:
                label=mode+'__'+direction
                for scope in ('ALL',*FACTORS):
                    xs=np.sum([e[label][scope] for v,e in edits.items() if v.startswith(name+'/')],axis=0)
                    delta.append([name,label,scope,*xs.tolist()])
    for key,label in r['audits'].items():
        for s,a in label['ranks'].items():
            n=a.get('used',0)
            soft.append([key,s,a['changed_rank'],n,*[a.get(m,0)/n if n else None
                        for m in ('raw_brier','held_brier','adapt_brier')],*label['cost'][s]])
    for unit in r["audits"].values():
        for forecast in unit["ranks"].values():
            forecast.pop("forecasts")
    r.update(gate=gate,by_video=by_video,matched=matched,same_count_edits=edits)
    write(REPORT.with_suffix('.json'),r)
    body=[
        '# KITTI 留语义族候选偏置与双向固定人数',
        f'晋级判定 {gate}。两向各 4 个完整视频、各 862 表达。框、人数及付费保护保持。'
        '因果前缀重放逐位一致，生成 GT 打开为 0。旧冻结教师答案全部复用。完整预测封存后官方 TrackEval，复算误差 0.0。',
        table(['方向','配置','HOTA','DetA','AssA','IDF1','TP50','FP50','行数'],rows),
        table(['方向','排名','固定 pooled 人数主优势','固定主人数主优势','对 NOW','对错配','对跨类反证'],matched),
        table(['视频',*by_video[next(iter(by_video))].keys()],[[k,*v.values()] for k,v in by_video.items()]),
        table(['方向','配置','正式切面','HOTA'],cuts),
        table(['方向','配置','因子范围','增真','减真','增假','减假'],delta),
        table(['单元','排序来源','改序候选位','软答支持轨迹','NOW Brier','留语义族 Brier','递归 Brier','原教师调用','视觉 token'],soft),
        f'生成阶段 {r["generated_seconds"]:.2f} 秒，正式评测与真值归因 {r["eval_seconds"]:.2f} 秒。'
        'KITTI 只有四个 DEV 视频。保持该设置的正式切面基准。',
        f'[预登记]({NAME}_PROTOCOL.md)',
    ]
    REPORT.with_suffix('.md').write_text('\n\n'.join(body)+'\n',encoding='utf-8')
    print(gate,matched,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
