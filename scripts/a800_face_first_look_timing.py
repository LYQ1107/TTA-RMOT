"""Evaluate causal timing rules on paired archived teacher measurements."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_delayed_panel import OUT as PANEL
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import (
    PAIRS, atomic_json, cohort, file_sha, generation_guard, read, subset_metadata,
)

NAME = 'face_first_look_timing_20261202'
OUT = PANEL.parent / NAME
ARMS = ('SOURCE','FIRST','FIXED_QUARTER','VISIBLE')
REPLACED = ('FIXED_QUARTER','VISIBLE')


def visibility(box,others):
    area = float(np.prod(box[2:]))
    maxfrac = 0.
    if len(others):
        lo = np.maximum(box[:2],others[:,:2])
        hi = np.minimum(box[:2]+box[2:],others[:,:2]+others[:,2:])
        maxfrac = float(np.clip(np.prod(np.maximum(0.,hi-lo),axis=1).max()/area,0,1))
    return maxfrac,np.sqrt(area)*(1-maxfrac)


def when(m,times,features,t0,quarter,second):
    if m=='SOURCE':
        return None
    if m=='FIRST':
        return t0
    if m=='FIXED_QUARTER':
        return quarter if quarter in times else None
    occlusion,area = features[t0]
    if occlusion<=.20:
        return t0
    if quarter in times:
        fraction,new = features[quarter]
        if fraction<=.20 or (new>0. and new>=1.25*area):
            return quarter
    return second if second in times else None


def suffix_rows(start,track,observation_index,fps):
    length = int(np.floor(2*fps+.5))
    chosen = []
    for t in range(start,start+length+1):
        rr = observation_index.get((t,track))
        if rr is None:
            break
        chosen.append(rr)
    assert chosen
    return np.asarray(chosen)


def decisions(times,native,features,oracle_archive,quarter,second):
    result = {}
    for m in ARMS:
        chosen = when(m,set(times),features,int(times[0]),quarter,second)
        y = native.copy()
        paid = None
        if chosen is not None:
            paid = oracle_archive[chosen]
            assert max(paid['causal_frames'])<=chosen
            if paid['p']!=.5:
                y[times>=chosen]=paid['p']>.5
        result[m] = dict(chosen=chosen,prob=paid['p'] if paid else None,tokens=paid['tokens'] if paid else 0,
                         predicted=y.tolist())
    return result


def contract():
    box = np.array([0.,0.,8.,8.])
    assert visibility(box,np.array([[4.,0.,8.,8.]]))==(.5,4.)
    assert visibility(box,np.zeros((0,4)))==(0.,8.)
    geometry = {0:(.5,4.),2:(.4,5.1),8:(.7,3.)}
    answers = {0:dict(p=.91,tokens=100,causal_frames=[0]),2:dict(p=.2,tokens=100,causal_frames=[1,2]),
               8:dict(p=.9,tokens=100,causal_frames=[8])}
    times = np.arange(9)
    base = np.ones(9,dtype=bool)
    z = decisions(times,base,geometry,answers,2,8)
    assert z['VISIBLE']['predicted']==[True,True,*[False]*7] and z['VISIBLE']['chosen']==2
    short = decisions(times[:2],base[:2],{0:geometry[0]},{0:answers[0]},2,8)
    assert short['VISIBLE']['chosen'] is None
    assert all(r['predicted']==z[m]['predicted'][:2] for m,r in short.items())
    other = when('VISIBLE',set(range(9)),{0:(.5,4.),2:(.4,4.2),8:(.7,3.)},0,2,8)
    assert other==8


def one(case):
    guard = generation_guard()
    d,v,tgt = case['pair'],case['evaluated_video'],case['target']
    root = PANEL/'panel'/d/v
    idx = read(PANEL/'panel_before_GT.json')
    assert file_sha(root/'sealed.json')==idx['units'][str(root)]
    s = read(root/'sealed.json')
    assert not s['GT_open_attempts'] and not s['cache_hits']
    assert all(file_sha(root/f)==h for f,h in s['files'].items())
    p = read(root/'panel.json')
    m = metadata(tgt)
    bank = m['videos'][v]
    eps = [a for a in m['episodes'] if a['video_id']==v]
    assert len(eps)==s['queries']
    obs = np.asarray(bank['observations'],dtype=int)
    by_frame = defaultdict(list)
    by_track = {}
    for j,(f,k) in enumerate(obs):
        by_frame[int(f)].append(j)
        by_track[int(f),int(k)] = j
    assert len(by_track)==len(obs)
    boxes = np.array([row.split(',')[2:6] for row in bank['lines']],dtype=float)
    native = margin_bank(tgt,PAIRS[d][0])
    q_idx = {a['expression_id']:i for i,a in enumerate(eps)}
    all_ = defaultdict(dict)
    keys = {}
    for r in p['events']:
        all_[r['anchor'],r['role']][r['frame']] = r
        if r['frame'] not in keys:
            groups = read(root/f"answers_{r['frame']}.json")
            keys[r['frame']] = {a['key']:a for group in groups for a in group}
    fps = FPS[tgt]
    dt,ds = (int(np.floor(fps*h+.5)) for h in (.25,1))
    output = []
    for (owner,role),rows in all_.items():
        a = p['anchors'][owner]
        start,q = a['frame'],a['q']
        assert q==q_idx[a['query']]
        track = rows[start]['track']
        assert rows[start]['h']==-1 and all(x['track']==track and x['q']==q for x in rows.values())
        ix = suffix_rows(start,track,by_track,fps)
        ts = obs[ix,0]
        base = np.asarray(native[eps[q]['start']+ix])>0.
        quarter,second = start+dt,start+ds
        symbols = {}
        for t in (start,quarter,second):
            if t in ts:
                me = by_track[t,track]
                sizes = [j for j in by_frame[t] if j!=me]
                symbols[t] = visibility(boxes[me],boxes[sizes])
        archive = {}
        for t in symbols:
            row = rows[t]
            y = keys[t][row['key']]
            assert row['answer']==y['p']
            archive[t] = dict(p=y['p'],tokens=y['tokens'],causal_frames=y['clip']['causal_frames'])
        z = decisions(ts,base,symbols,archive,quarter,second)
        for end in (start,quarter,second):
            use = ts<=end
            stub = decisions(ts[use],base[use],{t:r for t,r in symbols.items() if t<=end},
                             {t:r for t,r in archive.items() if t<=end},quarter,second)
            for name,event in stub.items():
                curr = z[name]
                assert event['predicted']==np.asarray(curr['predicted'])[use].tolist()
                if event['chosen'] is not None:
                    assert event['chosen']==curr['chosen']
        output.append(dict(query=a['query'],q=q,track=track,owner=owner,role=role,
                   indices=ix.tolist(),start=start,end=int(ts[-1]),initial=archive[start]['p'],
                   initial_overlap=symbols[start][0],initial_area=symbols[start][1],strategies=z))
    assert len(output)==2*len(p['anchors']) and not guard
    dst = OUT/d/(v+'.json')
    atomic_json(dst,dict(pair=d,video=v,target=tgt,choices=output,source=idx['units'][str(root)],
                   old_calls=s['calls'],old_tokens=s['tokens'],gt=0))
    return str(dst),file_sha(dst)


def generate():
    guard = generation_guard()
    contract()
    with ProcessPoolExecutor(12) as pool:
        sections = dict(pool.map(one,cohort('full')))
    assert len(sections)==148 and not guard
    atomic_json(OUT/'before_GT.json',dict(units=sections,gt=0,source=file_sha(PANEL/'panel_before_GT.json')))
    print('Sealed timing on',len(sections),'units',flush=True)


def score(task):
    from scripts.a800_face_proxy_risk import truth

    (target,video),datasets = task
    md = subset_metadata(target,video)
    labels = truth(md,target,video)
    output = []
    for d,data in datasets:
        vals = defaultdict(Counter)
        for a in data['choices']:
            y = labels[a['q'],a['indices']]
            for m,v in a['strategies'].items():
                mask = np.asarray(v['predicted'],bool)
                assert len(mask)==len(y)
                msk = (a['start']<=v['chosen']<=a['end']) if v['chosen'] is not None else False
                assert msk==(v['prob'] is not None)
                values = dict(anchors=1,rows=len(y),buy=int(msk),tokens=v['tokens'],
                          tp=int((mask&y).sum()),tn=int((~mask&~y).sum()),
                          fp=int((mask&~y).sum()),fn=int((~mask&y).sum()),
                          bought_t=int(v['chosen']-a['start']) if msk else 0)
                if msk:
                    at = v['chosen']-a['start']
                    assert 0<=at<len(y)
                    yhat = (v['prob']>.5) if v['prob']!=.5 else mask[at]
                    values.update(answers_correct=int(yhat==y[at]),answers_yes=int(yhat),answers_true=int(y[at]))
                for mode in ('ALL',a['role'],'LOW_VIS' if a['initial_overlap']>.20 else 'CLEAR'):
                    vals[m,mode].update(values)
        output.append(dict(pair=d,video=video,target=target,old_calls=data['old_calls'],old_tokens=data['old_tokens'],
                           rows=[[name,kind,z] for (name,kind),z in sorted(vals.items())]))
    return output


def report():
    seal = OUT/'before_GT.json'
    pin = read(seal)
    assert not pin['gt'] and pin['source']==file_sha(PANEL/'panel_before_GT.json')
    grouped = defaultdict(list)
    for url,h in pin['units'].items():
        p = Path(url)
        assert file_sha(p)==h
        r = read(p)
        assert not r['gt']
        grouped[r['target'],r['video']].append((r['pair'],r))
    assert len(grouped)==74 and all(len(z)==2 for z in grouped.values())
    with ProcessPoolExecutor(10) as pool:
        all_ = [x for z in pool.map(score,grouped.items()) for x in z]
    assert len(all_)==148
    totals = defaultdict(Counter)
    scores = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for z in all_:
        d = z['pair']
        v = z['video'].rsplit('_c',1)[0] if z['target']=='SportsMOT' else z['video']
        for m,kind,x in z['rows']:
            totals[d,m,kind].update(x)
            scores[d,kind][v][m].update(x)
    rows, gains, observed, details = [],[],[],[]
    for (d,m,k),z in sorted(totals.items()):
        assert z['rows']==sum(z[f] for f in ('tp','tn','fp','fn'))
        row = [d,k,m,*[z[n] for n in ('anchors','rows','buy','tokens','tp','tn','fp','fn',
                                       'answers_yes','answers_true','answers_correct')]]
        rows.append(row)
        if m not in REPLACED:
            continue
        b = totals[d,'FIRST',k]
        assert (b['anchors'],b['rows'])==(z['anchors'],z['rows'])
        net = z['tp']+z['tn']-b['tp']-b['tn']
        by = scores[d,k]
        val = np.array([[x[m]['tp']+x[m]['tn']-x['FIRST']['tp']-x['FIRST']['tn'],x[m]['rows']]
                         for _,x in sorted(by.items())])
        assert val.sum(0).tolist()==[net,z['rows']]
        ci95 = None
        if PAIRS[d][1]!='KITTI-V2' and len(val)>1:
            draw = np.random.RandomState(0).randint(len(val),size=(2000,len(val)))
            y = val[draw].sum(1)
            ci95 = np.quantile(y[y[:,1]>0,0]/y[y[:,1]>0,1]*100,[.025,.975]).tolist()
        delta = 100*net/z['rows']
        gains.append([d,k,m,net,delta,ci(ci95)])
        details.append(dict(pair=d,role=k,method=m,net=net,percentage_points=delta,CI=ci95))
        if k=='ALL':
            observed.append([d,m,delta,z['buy'],b['buy'],z['tokens']-b['tokens']])
    c = {(z['pair'],z['method']):z['percentage_points'] for z in details if z['role']=='ALL'}
    positive = [d for d in PAIRS if c[d,'VISIBLE']>0]
    advance = (len(positive)>=3 and any(PAIRS[d][1]=='KITTI-V2' for d in positive) and
                any(PAIRS[d][1]!='KITTI-V2' for d in positive) and
                np.mean([c[d,'VISIBLE'] for d in PAIRS])>max(0,np.mean([c[d,'FIXED_QUARTER'] for d in PAIRS])))
    lines = [
        '# 只改变首次核验时机的配对回放',
        '148 个方向–视频、两个归档身份同等纳入。阅读真实旧答的选择只由当前或过去的连续轨迹与框重叠决定。'
        '各臂共同评分范围从第一时刻到 +2 秒或连续性中断。晚问前的预测仍计分，失去候选则回退源分数。'
        'GT 在全部选择和掩码封存后独立读取，生成 GT 打开数、未来画面、当前新模型调用均为零。这里报告成员误差，不是 HOTA。',
        table(['方向','策略','相对立即看正确率增量/百分点','保留的实际回答数','立即看回答数','视觉 token 差'],observed),
        table(['方向','分组','策略','净改对行','正确率增量/百分点','95%视频聚类区间'],gains),
        table(['方向','分组','策略','归档身份锚点','评分行','保留的回答','视觉 token','TP','TN','FP','FN',
               '查询时答 Yes','查询时真阳性','查询时回答正确'],rows),
        f"此前为配对诊断所付真实成本共 {sum(a['old_calls'] for a in all_):,} 样本，{sum(a['old_tokens'] for a in all_):,} 视觉 token。"
        '同一策略的收到答复数下降时仍给所有锚点相同的共同评分行。',
        'VISIBLE 通过优先做实时预算时钟的门槛。' if advance else 'VISIBLE 未通过实时预算时钟的门槛。',
        '[预登记](face_first_look_timing_protocol_20261202.md) · [原配对视觉档案](face_delayed_panel_20261201.md)',
    ]
    record = OUT/'per_video_metrics.json'
    atomic_json(record,all_)
    atomic_json(PUBLIC/(NAME+'.json'),dict(stage=advance,positive=positive,all=observed,details=details,
                        counts=rows,per_video_file=str(record),per_video_sha=file_sha(record),
                        source=file_sha(seal),new_calls=0,gt_during_generation=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(lines)+'\n')
    print(observed,'proceed',advance,'positive',positive,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','report'))
    globals()[p.parse_args().phase]()
