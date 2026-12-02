"""Causal ordinal memory for generic SportsMOT player descriptions."""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from scripts import a800_face_sports_uniform_affinity as ancestry
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_observable_clock import blocks

MODES = ('ALIAS','TEMPORAL','RECURSIVE','SHAM')
NAME = 'face_sports_generic_persistence_20261202'
PATTERN = re.compile(r'(?:(?:basketball|football|soccer|volleyball) )?players?')


def expressions(texts):
    ids, generic, named, sports = [], [], [], set()
    for i,text in enumerate(texts):
        value = text.lower().strip(' .')
        if not PATTERN.fullmatch(value):
            continue
        ids.append(i)
        if ' ' in value:
            named.append(i)
            sports.add(value.split()[0])
        else:
            generic.append(i)
    return ids, generic+named if generic and len(sports)==1 else []


def order(obs,source,mask,signs,locked,texts,events):
    gaze, fair = ancestry.gaze,ancestry.fair
    original = fair.score_order(source,mask,signs,obs)
    outputs = {arm:original.copy() for arm in MODES}
    ids, aliases = expressions(texts)
    if not ids:
        return original,outputs,Counter()
    paid = set()
    mix = ancestry.Mixing()
    _,run,_ = blocks(obs)
    by_query = np.array(ids,dtype=int)
    aliases = [ids.index(q) for q in aliases]
    local = {q:i for i,q in enumerate(ids)}
    previous, last = {},None
    cost = Counter()
    for frame,cols in gaze.by_frame(obs).items():
        tracks = obs[cols,1]
        loc = {int(track):i for i,track in enumerate(tracks)}
        last_state = previous if last==frame-1 else {}
        last = frame
        current = (rankdata(source[by_query[:,None],cols],axis=1)-.5)/len(cols)
        if aliases:
            current[aliases] = current[aliases].mean(axis=0)
        aged = np.array([t in last_state for t in tracks])
        stored = np.column_stack([last_state.get(t,current[:,j]) for j,t in enumerate(tracks)])
        memory = .75*stored + .25*current
        previous = dict(zip(tracks,memory.T,strict=True))
        if aged.any():
            weight = np.array([mix.coefficient('generic',t) for t in tracks])
            sham = memory.copy()
            sham[:,aged] = .75*np.roll(stored[:,aged],1,axis=1) + .25*current[:,aged]
        else:
            weight = np.full(len(tracks),.5)
            sham = memory
        for i,q in enumerate(ids):
            for keep in (False,True):
                pos = np.flatnonzero(~locked[q,cols] & (mask[q,cols]==keep))
                if len(pos)<2:
                    continue
                slots = np.sort(original[q,cols[pos]])[::-1]
                x,y,bogus = current[i,pos],memory[i,pos],sham[i,pos]
                values = (x,(x+y)*.5,x+weight[pos]*(y-x),(x+bogus)*.5)
                for arm,s in zip(MODES,values,strict=True):
                    j = pos[np.argsort(-s,kind='stable')]
                    outputs[arm][q,cols[j]] = slots
        for q,t,y in events.get(frame,()):
            if q not in local:
                continue
            i,j = local[q],loc[t]
            key = q,run[cols[j]]
            if key in paid:
                continue
            paid.add(key)
            if not aged[j]:
                continue
            a,b = current[i,j],memory[i,j]
            p = a+weight[j]*(b-a)
            cost.update(audits=1,source_brier=(a-y)**2,visual_brier=(b-y)**2,
                        half_brier=((a+b)/2-y)**2,adaptive_brier=(p-y)**2)
            mix.add('generic',t,a,b,y)
    return original,outputs,cost


def contract():
    obs = np.array([[1,11],[1,7],[2,11],[2,7],[3,11],[4,11],[4,7]])
    source = np.array([[1.,2.,3.,1.,1.,1.,2.],[1.,2.,3.,1.,1.,1.,2.],[2.,1.,1.,2.,1.,2.,1.]])
    mask = np.ones_like(source,dtype=bool)
    lock = np.zeros_like(mask)
    lock[:,[1,3]] = True
    sign = np.zeros_like(source,dtype=np.int8)
    texts = ['player','soccer player','goalkeeper']
    events = {1:[(0,11,1.)],2:[(0,7,0.)]}
    before, predicted, seen = order(obs,source,mask,sign,lock,texts,events)
    _, prefix,_ = order(obs[:4],source[:,:4],mask[:,:4],sign[:,:4],lock[:,:4],texts,events)
    assert seen['audits']==1
    for arm,plot in predicted.items():
        np.testing.assert_array_equal(plot[lock],before[lock])
        np.testing.assert_array_equal(plot[:,:4],prefix[arm])
        np.testing.assert_array_equal(plot[2],before[2])
    assert expressions(['player','soccer player','basketball player'])[1]==[]
    print('PASS alias scope, paid ordering, identity gaps and causal prefixes',flush=True)


def audit_paid():
    """Count eligible history and distinguish detection from association without opening GT."""
    gaze, fair = ancestry.gaze,ancestry.fair
    read, write, sha = ancestry.read,ancestry.write,ancestry.sha
    report = ancestry.REPORT.with_name(NAME+'_AUDIT')
    publication = ancestry.REPORT.with_name(NAME).with_suffix('.json')
    outcome = read(publication)
    guard = gaze.generation_guard()
    parent = fair.OUT/'before_GT.json'
    master = read(parent)
    assert len(master['units'])==90 and not master['GT_open_attempts']
    arms = ('FACE_POOLED','P_AT_FACE_POOLED')
    counts, stats = defaultdict(Counter),defaultdict(lambda:np.zeros((4,19)))
    for name,digest in master['units'].items():
        root = Path(name)
        seal = root/'sealed.json'
        assert sha(seal)==digest
        row = read(seal)
        d,v = root.parts[-2:]
        md = gaze.subset_metadata(fair.partition.TARGET,v)
        episodes = md['episodes']
        obs = np.asarray(md['videos'][v]['observations'])
        ids, _ = expressions([e['query_text'] for e in episodes])
        active = {e['expression_id'] for i,e in enumerate(episodes) if i in ids}
        seqs = {v+'+'+e for e in active}
        counts[d]['generic_queries'] += len(active)
        ref = fair.budget.independent.OUT/'units'/d/v/'sealed.json'
        data = read(ref)
        assert not data['GT_open_attempts']
        book = Path(data['book'])
        assert sha(book)==data['answers_sha']
        live = set(map(tuple,obs))
        for record in read(book):
            counts[d]['all_calls'] += 1
            if record['query_id'] in active:
                counts[d]['generic_calls'] += 1
                when,track = record['frame_id'],record['track_id']
                counts[d]['generic_with_previous'] += (when-1,track) in live
        tasks = {t['method']:Path(t['folder']) for t in row['reference']+row['tasks']}
        for arm in arms:
            folder = tasks[arm]
            receipt = read(folder/'official_completion.json')
            detail = folder/'results/pedestrian_detailed.csv'
            assert sha(detail)==receipt['detailed_sha256']
            with detail.open() as fp:
                selected = [x for x in csv.DictReader(fp) if x['seq'] in seqs]
            assert len(selected)==len(seqs)
            for line in selected:
                tp,fp,fn,a = np.array([[float(line[f'{k}___{j}']) for j in range(5,100,5)]
                                        for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
                stats[d,arm] += (tp,fp,fn,a*tp)
    assert not guard
    rows, costs = [],[]
    for d,count in sorted(counts.items()):
        assert count['generic_queries']==105
        observed = next(r[2] for r in outcome['feedback'] if r[0]==d)
        costs.append([d,count['generic_queries'],count['all_calls'],count['generic_calls'],
                      count['generic_with_previous'],observed])
        for arm in arms:
            tp,fp,fn,atp = stats[d,arm]
            found = tp/np.maximum(tp+fp+fn,1)
            association = atp/np.maximum(tp,1)
            rows.append([d,arm,100*np.sqrt(found*association).mean(),100*found.mean(),
                         100*association.mean(),int(tp[9]),int(fp[9])])
    write(report.with_suffix('.json'),dict(parent_sha256=sha(parent),persistence_sha256=sha(publication),
          calls=costs,metrics=rows,GT_open_attempts=0))
    report.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 泛称的老师反馈覆盖与固定人数误差',
        '复用 F25 封存账本和 105 条泛称的官方充分统计量。新增教师、模型、GPU 和 GT 文件打开为零。',
        table(['方向','泛称表达','全部调用','泛称调用','有连续上一帧','进入递归反馈'],costs),
        table(['方向','排序','泛称 HOTA','泛称 DetA','泛称 AssA','TP50','FP50'],rows),
        '反馈样本为零时，递归权重始终保持 .5。Brier 未定义。'
        '该诊断只核对原账本在哪些表达实际购买过信号。'
        ' [泛称排序](face_sports_generic_persistence_20261202.md)'
    ))+'\n',encoding='utf-8')
    print(costs,rows,flush=True)


if __name__=='__main__':
    audit_paid()
