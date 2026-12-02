"""Verify relocated asks with previous pixels and prospective leave-track-out feedback."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from scripts import a800_face_colour_constancy as colour
from scripts import a800_face_kitti_clause_acquisition as acq
from scripts.a800_face_kitti_entailment_scope import predicate

NAME = 'face_kitti_clause_witness_20261203'
OUT = acq.OUT.with_name(NAME)
gaze,read,sha,write = acq.gaze,acq.read,acq.sha,acq.write
TARGET = acq.TARGET
ARMS = ('RANK','PIXEL','HISTORY','UNION','ADAPT')
GROUPS = ('colour','motion','history','union')


class TrackExcludedTrust:
    """Brier projection from evidence collected outside the candidate's own track."""
    def __init__(self):
        self.total = np.zeros(2)
        self.per_track = {}
        self.error = np.zeros(3)

    def weight(self, track):
        own = self.per_track.get(track)
        num, den = self.total if own is None else self.total-own
        return float(np.clip((.5+num)/(1+den),0,1))

    def consume(self, track, baseline, answer, forecast_weight):
        if track in self.per_track:
            return
        value = np.array([baseline*(baseline-answer), baseline*baseline])
        self.total += value
        self.per_track[track] = value
        self.error += (np.array([baseline,0.,(1-forecast_weight)*baseline])-answer)**2

    def receipt(self):
        total = len(self.per_track)
        return dict(tracks=total,weight=self.weight(None),squared_error=self.error.tolist())


def preceding(obs):
    previous = np.full(len(obs),-1,int)
    latest = {}
    for i,(frame,track) in enumerate(obs):
        if track in latest and obs[latest[track],0]==frame-1:
            previous[i] = latest[track]
        latest[track] = i
    return previous


def eligible_antecedents(tags, route):
    result = {}
    for q in route:
        target = tags[q]
        body = target-{'position:left','position:right'}
        colours = {k.split(':',1)[1] for k in body if k.startswith(('body:','worn:'))}
        if len(colours)!=1 or {'stationary','moving'} & body:
            continue
        result[q] = [i for i,t in enumerate(tags) if t and t<=target]
    return result


def optical(col, q, previous, rules, pdf, moving, motion_query):
    j = previous[col]
    if j<0:
        return False,False
    dark = False
    for zone,k in rules[q]:
        x = pdf[j,zone]
        if np.isfinite(x).all() and x[k]<=.12 and np.delete(x,k).max()>=.55:
            dark = True
            break
    return dark,bool(motion_query and moving[j])


def peer_negative(track, t, dependents, history, fps):
    by_frame = {}
    for q in dependents:
        for frame,p in reversed(history[track].get(q,())):
            if frame<t-fps:
                break
            by_frame[frame] = max(p,by_frame.get(frame,0.))
    latest = sorted(by_frame,reverse=True)[:2]
    return len(latest)==2 and max(by_frame[f] for f in latest)<=.25


def ordered(rows):
    return sorted(rows,key=lambda a:(a['frame_id'],a['query_id'],a['track_id']))


def stream(events, columns, qids, route, tags, obs, pixels, moving, side, kind, raw, texts, cutoff=None):
    observers = {g:TrackExcludedTrust() for g in GROUPS}
    answer_history = defaultdict(lambda:defaultdict(list))
    prev = preceding(obs)
    rules = [colour.parse(q)[0] for q in texts]
    keys = eligible_antecedents(tags,route)
    fps = colour.FPS[TARGET]
    steps = []
    by_frame = defaultdict(list)
    for r in ordered(events):
        if cutoff is None or r['frame_id']<=cutoff:
            by_frame[r['frame_id']].append(r)
    for frame,rows in by_frame.items():
        stage = []
        for row in rows:
            q,t = qids[row['query_id']],row['track_id']
            if q not in route:
                continue
            col = columns[frame,t]
            entity,direction,_,stationary,_ = route[q]
            if kind[col]!=entity or side[col]==-direction:
                c,m,h = False,False,False
            else:
                c,m = optical(col,q,prev,rules,pixels,moving,stationary)
                h = peer_negative(t,frame,keys.get(q,()),answer_history,fps)
            yes = row['probability']
            proposed = row['relocated']
            status = dict(zip(GROUPS,(c,m,h,c or m or h),strict=True))
            w = {g:observers[g].weight(t) for g in GROUPS}
            scores = (yes, 0. if c or m else yes, 0. if h else yes,
                      0. if c or m or h else yes, yes*(1-w['union']) if c or m or h else yes)
            if not proposed:
                scores = (yes,)*len(ARMS)
                source = float(expit(raw[q,col]))
                if status['union']:
                    stage.append((t,source,yes,status,w))
            steps.append(dict(row,witness=status,calibration=w,scores=dict(zip(ARMS,scores,strict=True))))
        for t,source,yes,status,w in stage:
            for g,supported in status.items():
                if supported:
                    observers[g].consume(t,source,yes,w[g])
        # Current answers cannot enter history until every current decision has been made.
        for row in rows:
            q,t = qids[row['query_id']],row['track_id']
            tag = tags[q]
            if not tag or {'moving','stationary'} & tag:
                continue
            if max(row['causal_frames'])>frame:
                raise AssertionError('future image in the paid ledger')
            place = [x for x in ('left','right') if 'position:'+x in tag]
            if place:
                col = columns[frame,t]
                if side[col]!=(1 if place[0]=='right' else -1):
                    continue
            answer_history[t][q].append((frame,row['probability']))
    return steps,{g:a.receipt() for g,a in observers.items()}


def contract():
    trust=TrackExcludedTrust()
    trust.consume(2,.8,.05,.5)
    assert trust.weight(2)==.5 and trust.weight(1)>.5
    trust.consume(2,.8,.9,.5)
    assert trust.receipt()['tracks']==1
    assert peer_negative(3,8,[0],{3:{0:[(1,.1),(4,.2)]}},10)
    assert not peer_negative(3,18,[0],{3:{0:[(1,.1),(4,.2)]}},10)
    assert not peer_negative(3,5,[0,1],{3:{0:[(3,.1)],1:[(3,.2)]}},10)
    assert not peer_negative(3,5,[0,1],{3:{0:[(2,.1),(3,.2)],1:[(3,.6)]}},10)
    np.testing.assert_array_equal(preceding(np.array([[0,3],[1,3],[1,2],[3,3]])),[-1,0,-1,-1])
    print('PASS prior-frame, unique-identity Brier projection, disjoint identity, repeated and conflicting replies',flush=True)


def one(v,case,pin):
    t0=perf_counter()
    guard=gaze.generation_guard()
    root=OUT/v
    md=gaze.subset_metadata(TARGET,v)
    obs=np.asarray(md['videos'][v]['observations'])
    bank=md['videos'][v]
    cut=int((obs[:,0].min()+obs[:,0].max())//2)
    data,_,pixel_pin = colour.read_features(TARGET,v,obs,cut)
    side,kind,moving,geom_pin=acq.compound.witnesses(v,bank,obs)
    cols={(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    texts=[e['query_text'] for e in md['episodes']]
    tags=list(map(predicate,texts))
    route=acq.compound.clauses(texts)
    src=acq.OUT/v/'sealed.json'
    assert sha(src)==pin
    r=read(src)
    scores=src.with_name('scores.json')
    assert not r['GT_open_attempts'] and sha(scores)==r['scores_sha']
    new={(a['frame_id'],a['query_id'],a['track_id']):a for a in read(scores)}
    by={}
    receipt={}
    for d,(p,h,total) in case['original'].items():
        path=Path(p)
        assert sha(path)==h
        archived=read(path)
        assert len(archived)==total and all(max(a['causal_frames'])<=a['frame_id'] for a in archived)
        addresses={(a['frame_id'],a['query_id'],a['track_id']):a for a in archived}
        assert len(addresses)==len(archived)
        scoped=set()
        replacement=set()
        old_addresses=set()
        for item in case['comparison'][d]:
            t,q=item['frame'],item['query']['query_id']
            previous={(t,q,k) for k in item['old']}
            current={(t,q,k) for k in item['RANK']}
            assert len(previous)==len(current)
            old_addresses.update(previous)
            scoped.update(current)
            replacement.update(current-previous)
        rows=[]
        for key in sorted((addresses.keys()-old_addresses)|scoped):
            old=key in addresses
            if old:
                row=addresses[key]
            else:
                z=new[key]
                row={k:z[k] for k in ('target','video_id','frame_id','track_id','query_id','query_text','key','view','causal_frames')}
                row.update(probability=z['arms']['JOINT']['prob'],cache_hit=False)
            assert (not old)==(key in replacement)
            rows.append(dict(row,relocated=not old,scoped=key in scoped))
        assert len(rows)==total
        assert Counter(r['frame_id'] for r in rows)==Counter(r['frame_id'] for r in archived)
        raw=gaze.margin_bank(TARGET,gaze.PAIRS[d][0])
        matrix=np.stack([raw[e['start']:e['stop']] for e in gaze.metadata(TARGET)['episodes'] if e['video_id']==v])
        args=(cols,ids,route,tags,obs,data[-1],moving,side,kind,matrix,texts)
        z,stats=stream(rows,*args)
        half,_=stream(rows,*args,cutoff=cut)
        assert half==[x for x in z if x['frame_id']<=cut]
        assert len([a for a in z if a['relocated']])==len(replacement)
        by[d]=z
        receipt[d]=dict(after_events=len(z),moved=len(replacement),fits=stats,calls=total)
    assert not guard
    write(root/'events.json',by)
    write(root/'sealed.json',dict(events=sha(root/'events.json'),inputs=pin,pixels=pixel_pin,geometry=geom_pin,
          GT_open_attempts=0,units=receipt,seconds=perf_counter()-t0))
    print(v,receipt,flush=True)
    return v,sha(root/'sealed.json')


def generate():
    guard=gaze.generation_guard()
    contract()
    p,b=acq.OUT/'plan.json',acq.OUT/'before_GT.json'
    plan,book=read(p),read(b)
    assert not (plan['GT_open_attempts'] or book['GT_open_attempts']) and book['plan']==sha(p)
    with ProcessPoolExecutor(4) as pool:
        jobs=[pool.submit(one,v,c,book['pins'][v]) for v,c in plan['cases'].items()]
        pins=dict(f.result() for f in jobs)
    assert len(pins)==4 and not guard
    write(OUT/'before_GT.json',dict(inputs={str(f):sha(f) for f in (p,b)},pins=pins,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    p=OUT/'before_GT.json'
    seal=read(p)
    assert not seal['GT_open_attempts'] and all(sha(Path(f))==h for f,h in seal['inputs'].items())
    source=read(acq.full.run.PUBLIC/(acq.NAME+'.json'))
    scores=defaultdict(lambda:defaultdict(Counter))
    changes=defaultdict(lambda:defaultdict(Counter))
    stats={}
    videos=[]
    for v,h in seal['pins'].items():
        f=OUT/v/'sealed.json'
        assert sha(f)==h
        run=read(f)
        events=OUT/v/'events.json'
        assert sha(events)==run['events'] and not run['GT_open_attempts']
        stats[v]=run
        md=gaze.subset_metadata(TARGET,v)
        y=truth(md,TARGET,v)
        columns={tuple(o):i for i,o in enumerate(md['videos'][v]['observations'])}
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        for d,rows in read(events).items():
            local=defaultdict(Counter)
            for a in rows:
                if not a['scoped']:
                    continue
                k=columns[a['frame_id'],a['track_id']]
                label=bool(y[ids[a['query_id']],k])
                p0=a['scores']['RANK']
                for arm,policy in a['scores'].items():
                    hit=policy>=.5
                    local[arm].update(calls=1,GT=int(label),TP=int(hit and label),FP=int(hit and not label))
                    if a['relocated'] and p0>=.5 and not hit:
                        changes[d][arm].update(true_rejected=int(label),false_rejected=int(not label))
                if a['relocated'] and p0>=.5:
                    for group,active in a['witness'].items():
                        if active:
                            changes[d][group].update(true_positive=int(label),false_positive=int(not label))
            for arm,value in local.items():
                videos.append([d,v,arm,*[value[k] for k in ('calls','GT','TP','FP')]])
                scores[d][arm].update(value)
    passed={}
    summary=[]
    for d,arms in scores.items():
        orig,rank=source['summary'][d]['old_JOINT'],source['summary'][d]['RANK_JOINT']
        assert all(arms['RANK'][k]==rank[k] for k in ('calls','GT','TP','FP'))
        for a,c in arms.items():
            summary.append([d,a,rank['tokens'],c['calls'],c['GT'],c['TP'],c['FP'],c['TP']-rank['TP'],c['FP']-rank['FP']])
        summary.append([d,'ORIGINAL',orig['tokens'],orig['calls'],orig['GT'],orig['TP'],orig['FP'],'',''])
        a=arms['ADAPT']
        passed[d]=a['TP']>orig['TP'] and a['FP']<=orig['FP'] and a['TP']-orig['TP']>=(rank['TP']-orig['TP'])/2
    q=acq.full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(before_GT=sha(p),scores=scores,passed=passed,calibration=stats,
                                      changes=changes,per_video=videos))
    table=acq.replay.fair.table
    rows=[[d,v,g,r['tracks'],r['weight'],*r['squared_error']]
          for v,x in stats.items() for d,u in x['units'].items() for g,r in u['fits'].items()]
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 原预算新增注视的独立历史见证',
        '覆盖 KITTI 四视频、两方向。保留逐帧逐句的选址与开销。只改新增地址的肯定判据。'
        '因果前缀通过逐事件等价。生成打开 GT 为零。新增 VLM 与 GPU 为零。',
        table(['方向','判据','视觉 token','调用','候选真匹配','教师真肯定','教师误肯定','较 RANK 真肯定','较 RANK 误肯定'],summary),
        table(['方向','视频','判据','调用','候选真匹配','真肯定','误肯定'],videos),
        table(['方向','视频','证据','校准物理轨迹','终值权重','冻结源平方损失和','固定零损失和','前序混合损失和'],rows),
        '见证拟合的监督为过去原答复。前序损失在当前帧更新之前入账，每个轨迹至多一次，当前轨迹不参加自身权重。'
        f'预登记主臂两向结果为 {passed}。本轮为 DEV 的问答诊断。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(dict(scores),passed,flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[cli.parse_args().phase]()
