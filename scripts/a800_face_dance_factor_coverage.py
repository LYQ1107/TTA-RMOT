"""Audit whether independently stated garments can offer causal evidence across queries."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re

import numpy as np
from scipy.special import softmax

from scripts import a800_face_dance_garment_live as live
from scripts.a800_face_measurement_tables import table

NAME = 'face_dance_factor_coverage_20261203'
OUT = live.OUT.with_name(NAME)
parts, gaze, read, sha, write = live.parts, live.gaze, live.read, live.sha, live.write
TARGET = 'Dance'


def alias(garment):
    return re.sub(r'\bt[ -]?shirt\b', 't-shirt', garment.lower())


def shared_parts(texts):
    knowledge = [parts.description(x) for x in texts]
    shared = []
    for side in range(2):
        values = [alias(k[side]) if k is not None else None for k in knowledge]
        shared.append([np.array([j for j,v in enumerate(values) if v is not None and i!=j and v==u],dtype=int)
                       for i,u in enumerate(values)])
    return shared


def recent(p, timestamp, allowed, tracks):
    if not len(allowed):
        return np.full(len(tracks),np.nan)
    valid = timestamp[np.ix_(allowed,tracks)]
    j = valid.argmax(axis=0)
    found = p[allowed[j],tracks]
    return np.where(valid.max(axis=0)>=0,found,np.nan)


def overlap(a,b):
    """Fréchet bounds for a conjunction. Missing part evidence stays missing."""
    return np.maximum(0,a+b-1),np.minimum(a,b)


def contract():
    shared = shared_parts(['white Tshirt and black pants','white T-shirt and blue pants',
                           'yellow T-shirt and black pants','woman all in white'])
    assert shared[0][0].tolist() == [1] and shared[1][0].tolist() == [2]
    assert not len(shared[1][3]) and not len(shared[0][2])
    values = np.array([[.7,.8],[.99,.1],[.4,.6]])
    time = np.array([[2,3],[-1,2],[5,-1]])
    np.testing.assert_array_equal(recent(values,time,np.array([1,2]),np.array([0,1])),[.4,.1])
    lo,hi = overlap(.9,np.array([.7,.2,np.nan]))
    np.testing.assert_allclose(lo,[.6,.1,np.nan])
    np.testing.assert_allclose(hi,[.7,.2,np.nan])
    print('PASS exact part identity, newest shared evidence, missing values and conjunction bounds',flush=True)


def audit_unit(entry):
    guard = gaze.generation_guard()
    filename,digest = entry
    path = Path(filename)
    assert sha(path) == digest
    run = read(path)
    assert not run['GT_open_attempts'] and run['task']['method']=='TEXT'
    for file in ('actions.json','batches.json'):
        assert sha(path.parent/file)==run['files'][file]
    role,v = run['task']['pair'],run['task']['video']
    md = gaze.subset_metadata(TARGET,v)
    queries = md['episodes']
    naming = {q['expression_id']:i for i,q in enumerate(queries)}
    obs = np.asarray(md['videos'][v]['observations'])
    tracks,columns = np.unique(obs[:,1],return_inverse=True)
    knowledge = shared_parts([q['query_text'] for q in queries])
    marginal = np.full((2,len(queries),len(tracks)),np.nan)
    timestamps = np.full((len(queries),len(tracks)),-1,dtype=int)
    last = np.full(len(tracks),-2,dtype=int)
    gate = [dict() for _ in queries]
    events = defaultdict(list)
    answers = {a['request_id']:a for b in read(path.parent/'batches.json') for a in b['answers']}
    assert len(answers)==run['calls']
    for r in read(path.parent/'actions.json'):
        assert r['causal_frames']==[r['frame_id']] and not r['cache_hit']
        a = answers[r['key']]
        assert a['yes_probability']==r['probability']
        events[r['frame_id']].append((naming[r['query_id']],r['track_id'],a))
    counts = Counter()
    prospects, forecast = {}, []
    for f,rows in live.parent.gaze.by_frame(obs).items():
        cols = columns[rows]
        ts = obs[rows,1]
        timestamps[:,cols[last[cols]!=f-1]] = -1
        positions = {t:i for i,t in enumerate(ts)}
        counts['frames'] += 1
        opened = np.array([any(p>.5 for p in cue.values()) for cue in gate])
        if (timestamps[:,cols]>=0).any():
            for q in range(len(queries)):
                pu,pl = (recent(marginal[side],timestamps,knowledge[side][q],cols) for side in range(2))
                low,upper = overlap(pu,pl)
                both = np.isfinite(low)
                if not opened[q]:
                    counts.update(single=int((np.isfinite(pu)^np.isfinite(pl)).sum()),
                                  complete=int(both.sum()), strong=int((low>.5).sum()))
                    if (low>.5).any() and q not in prospects:
                        rank = np.lexsort((ts,-np.nan_to_num(low,nan=-1.)))[0]
                        prospects[q] = dict(q=q,t=int(f),track=int(ts[rank]),
                                            lower=float(low[rank]),upper=float(upper[rank]))
                for asked,track,a in events[f]:
                    if asked!=q or 'state_logits' not in a:
                        continue
                    n = positions[track]
                    counts.update(asked_factored=int('state_logits' in a),heldout_complete=int(both[n]))
                    if both[n]:
                        forecast.append(dict(q=q,t=int(f),track=int(track),y=a['yes_probability'],
                                             lower=float(low[n]),upper=float(upper[n]),
                                             product=float(pu[n]*pl[n])))
        else:
            counts['asked_factored'] += sum('state_logits' in a for _,_,a in events[f])
        for q,track,a in events[f]:
            p = a['yes_probability']
            gate[q][track] = p
            if 'state_logits' in a:
                k = cols[positions[track]]
                probs = softmax(a['state_logits'])
                assert abs(probs[3]-p)<1e-12
                marginal[:,q,k] = [probs[1]+probs[3],probs[2]+probs[3]]
                timestamps[q,k] = f
        last[cols] = f
    assert not guard
    counts['prospect_episodes'] = len(prospects)
    out = OUT/role/(v+'.json')
    write(out,dict(pair=role,video=v,source=filename,source_sha=digest, counts=dict(counts),
                   prospects=list(prospects.values()),forecast=forecast,GT_open_attempts=0))
    return str(out),sha(out)


def generate():
    guard = gaze.generation_guard()
    contract()
    source = live.OUT/'before_GT.json'
    old = read(source)
    assert not old['GT_open_attempts']
    selected = [x for x in old['sets'].items() if Path(x[0]).parent.name=='TEXT']
    assert len(selected)==50
    with ProcessPoolExecutor(10) as pool:
        units = dict(pool.map(audit_unit,selected))
    assert len(units)==50 and not guard
    write(OUT/'before_GT.json',dict(units=units,source=sha(source),GT_open_attempts=0))
    print('SEALED factor transfer support on',len(units),'streams',flush=True)


def evaluate():
    from scripts.a800_face_dance_scene_switch_report import label_presence

    source = OUT/'before_GT.json'
    seal = read(source)
    assert not seal['GT_open_attempts'] and seal['source']==sha(live.OUT/'before_GT.json')
    counts, forecasts = defaultdict(Counter),defaultdict(list)
    for item,h in seal['units'].items():
        assert sha(Path(item))==h
        unit = read(Path(item))
        assert not unit['GT_open_attempts'] and sha(Path(unit['source']))==unit['source_sha']
        d,v = unit['pair'],unit['video']
        counts[d].update(unit['counts'])
        probes = unit['prospects']
        if not probes and not unit['forecast']:
            continue
        md = gaze.subset_metadata(TARGET,v)
        _,_,truth = label_presence(md,v)
        where = {tuple(i):j for j,i in enumerate(md['videos'][v]['observations'])}
        for r in probes:
            counts[d]['true_prospects'] += bool(truth[r['q'],where[r['t'],r['track']]])
        for r in unit['forecast']:
            forecasts[d].append(dict(r,target=bool(truth[r['q'],where[r['t'],r['track']]])))
    assert set(counts)==set(live.parent.DIRECTIONS)
    result = {d:dict(counts[d]) for d in live.parent.DIRECTIONS}
    extra = {d:{'truth':sum(x['target'] for x in forecasts[d]),'count':len(forecasts[d])}
             for d in live.parent.DIRECTIONS}
    write(parts.PUBLIC/(NAME+'.json'),dict(counts=result,held_out=extra,source=sha(source),GT_open_attempts=0))
    names = ('frames','asked_factored','single','complete','strong','prospect_episodes','true_prospects','heldout_complete')
    bullets = [
        '# 四态服装观测的跨句证据覆盖',
        '在已封存的 50 个真实分部件流中，只用同一连续可见物理轨迹过往的分部件边缘概率。'
        '另一表达具有完全相同的服装及类型词时，继承该部位最近一次已观测证据。两个部位都得到证据才取联合 Fréchet 下界。'
        '在原证据门尚关闭时，下界超过 .5 可以形成潜在核验线索。每个表达只计最早的线索。',
        table(['方向','帧','实测分部件答复','单侧候选行','双侧行','强证据行','潜在提前表达',
               '第一处匹配真值','实付答复的双侧预测覆盖'],
              [[d,*[z.get(k,0) for k in names]] for d,z in result.items()]),
        '部件继承严格排除当前帧及同句原答复。GT 只在地址和预测封存后用于归因。'
        '这是现有问答对部件覆盖的测量，牵涉哪些候选能靠共享证据提前获得支持。没有更改追踪预测、门槛或 VLM 次数。'
        '范围为满足精确同部件条件的显式上下装表达。',
        f'逐流封存在 `{OUT}`。',
    ]
    (parts.PUBLIC/(NAME+'.md')).write_text('\n\n'.join(bullets)+'\n')
    print('SUPPORT',result,extra,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('stage',choices=('contract','generate','evaluate'))
    globals()[parser.parse_args().stage]()
