"""Seal the real first-identity responses into causal predictions and score them independently."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_first_identity_fresh import ARMS, NAME, OUT
from scripts.a800_face_first_look_timing import suffix_rows
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata


def freeze(d):
    path,h = d
    folder = Path(path)
    assert file_sha(folder/'sealed.json')==h
    cost = read(folder/'sealed.json')
    d,v = folder.parts[-2:]
    target = PAIRS[d][1]
    schedule = OUT/'schedule'/d/(v+'.json')
    assert file_sha(schedule)==cost['plan']==read(OUT/'registered.json')['units'][str(schedule)]
    assert file_sha(folder/'answers.json')==cost['output'] and not cost['gt']
    md = metadata(target)
    observations = np.asarray(md['videos'][v]['observations'],dtype=int)
    ix = {tuple(r):i for i,r in enumerate(observations)}
    base = margin_bank(target,PAIRS[d][0])
    eps = [q for q in md['episodes'] if q['video_id']==v]
    probes = []
    for plan,replies in zip(read(schedule)['schedule'],read(folder/'answers.json'),strict=True):
        f,q = plan['frame'],plan['q']
        assert f==replies['frame'] and eps[q]['expression_id']==plan['query']
        assert set(replies['tracks'])=={str(v) for v in plan['chosen'].values()}
        refs = []
        for track,response in sorted(replies['tracks'].items()):
            house = suffix_rows(f,int(track),ix,FPS[target])
            assert max(response['clip']['causal_frames'])<=f and not response['cache_hit']
            source = base[eps[q]['start']+house]>0.
            mask = (source.copy() if response['yes_probability']==.5
                    else np.full(source.shape,response['yes_probability']>.5))
            refs.append(dict(track=int(track),indices=house.tolist(),source=source.tolist(),pred=mask.tolist(),
                       q=q,prob=response['yes_probability'],tokens=response['visual_tokens']))
        probes.append(dict(frame=f,tracks=refs,paid=plan['chosen'],
                           equal_tokens=len(set(x['tokens'] for x in refs))==1))
    assert len(probes)==cost['anchors']
    dst = OUT/'predictions'/d/(v+'.json')
    atomic_json(dst,dict(pair=d,video=v,target=target,receipt=h,examples=probes,gt=0,
                 cost=cost['cost'],wall=cost['wall']))
    return str(dst),file_sha(dst)


def predict():
    guard = generation_guard()
    seal = OUT/'before_GT.json'
    master = read(seal)
    assert not master['gt'] and master['registry']==file_sha(OUT/'registered.json')
    with ProcessPoolExecutor(8) as pool:
        data = dict(pool.map(freeze,master['units'].items()))
    assert not guard and len(data)==12
    atomic_json(OUT/'predictions_before_GT.json',dict(gt=0,units=data,source=file_sha(seal)))
    print('Sealed twelve GT-free prediction books',flush=True)


def score(item):
    from scripts.a800_face_proxy_risk import truth

    (target,video),cases = item
    md = subset_metadata(target,video)
    y = truth(md,target,video)
    result = []
    for row in cases:
        measure = defaultdict(Counter)
        for a in row['examples']:
            for m,k in a['paid'].items():
                for r in a['tracks']:
                    bought = r['track']==k
                    ref = y[r['q'],r['indices']]
                    z = np.asarray(r['pred' if bought else 'source'],bool)
                    v = Counter(rows=len(ref),tp=int((z&ref).sum()),tn=int((~z&~ref).sum()),
                                fp=int((z&~ref).sum()),fn=int((~z&ref).sum()))
                    if bought:
                        v.update(calls=1,tokens=r['tokens'],positives=int(ref[0]),
                                 yes=int(r['prob']>.5),correct=int(z[0]==ref[0]),brier=(r['prob']-float(ref[0]))**2)
                    for mode in ('ALL','EQUAL' if a['equal_tokens'] else 'UNEQUAL'):
                        measure[m,mode].update(v)
        result.append(dict(pair=row['pair'],video=video,target=target,cost=row['cost'],wall=row['wall'],
                           data=[[m,k,x] for (m,k),x in sorted(measure.items())]))
    return result


def report():
    sealed = OUT/'predictions_before_GT.json'
    z = read(sealed)
    assert not z['gt'] and z['source']==file_sha(OUT/'before_GT.json')
    packs = defaultdict(list)
    for path,h in z['units'].items():
        p = Path(path)
        assert file_sha(p)==h
        rr = read(p)
        assert not rr['gt']
        packs[rr['target'],rr['video']].append(rr)
    with ProcessPoolExecutor(8) as pool:
        data = [a for gr in pool.map(score,packs.items()) for a in gr]
    assert len(data)==12
    costs = defaultdict(Counter)
    total = defaultdict(Counter)
    by = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for v in data:
        d,clip = v['pair'],v['video']
        for a,s,x in v['data']:
            total[d,s,a].update(x)
            by[d,s][clip][a].update(x)
        coverage = costs[d]
        coverage.update(trials=1,wall=v['wall'],**{k:x for k,x in v['cost'].items() if k!='peak'})
        coverage['peak'] = max(coverage['peak'],v['cost']['peak'])
    rows,claims,effects = [],[],{}
    for (d,s,a),r in sorted(total.items()):
        rows.append([d,s,a,*[r[x] for x in ('calls','rows','tokens','tp','tn','fp','fn','positives','yes','correct')],
                     r['brier']/r['calls']])
        b = total[d,s,'ORIGINAL']
        assert (r['calls'],r['rows'])==(b['calls'],b['rows'])
        if s=='EQUAL':
            assert r['tokens']==b['tokens']
        if a!='PREFIX' or s!='EQUAL':
            continue
        for baseline in ('ORIGINAL','RANDOM'):
            compare = total[d,s,baseline]
            delta = r['tp']+r['tn']-compare['tp']-compare['tn']
            m = np.asarray([[x['PREFIX']['tp']+x['PREFIX']['tn']-x[baseline]['tp']-x[baseline]['tn'],x[a]['rows']]
                            for x in by[d,s].values()])
            assert (m.sum(0)==[delta,r['rows']]).all()
            low = None
            if PAIRS[d][1]!='KITTI-V2':
                resample = m[np.random.RandomState(0).randint(len(m),size=(2000,len(m)))].sum(1)
                low = np.quantile(100*resample[:,0]/resample[:,1],[.025,.975]).tolist()
            gain = 100*delta/r['rows']
            claims.append([d,baseline,delta,gain,ci(low)])
            effects[d,baseline]=gain
    advance = (all(effects[d,ref]>0 for d in ('C2','C5') for ref in ('ORIGINAL','RANDOM')) and
               not all(effects[d,'ORIGINAL']<0 for d in ('C1','C3')))
    source = OUT/'before_GT.json'
    launch = read(source)
    assert not launch['gt']
    assert all(t['proof']['frozen_parameters_unchanged'] for t in launch['workers'] if t['proof'])
    bills = [[d,*[c[k] for k in ('trials','calls','tokens','seconds','wall')],c['peak']/2**30]
             for d,c in sorted(costs.items())]
    per_unit = [[a['pair'],a['video'],next(r[2]['calls'] for r in a['data'] if r[:2]==['ORIGINAL','ALL']),
                 a['cost']['calls']] for a in sorted(data,key=lambda x:(x['pair'],x['video']))]
    details = OUT/'per_video_gt.json'
    atomic_json(details,data)
    text = [
        '# 新买真实教师答检验固定首次身份选择',
        '覆盖 C2/C5 各四个完整视频里的注册时刻，以及 C1/C3 各两个注册视频。已排除前一批配对归档中真正购过的请求地址。'
        '三臂分别计一个逻辑局部或双视野观察，相同身份共用一笔新的真实前向。GT 在新名单和实测开销封存后独立评估。'
        '评价共用提名轨迹行，无法换算 HOTA。所有视频仍是 DEV。',
        table(['方向','视频','三臂各自逻辑问数','实际独立新样本'],per_unit),
        table(['方向','组','提名','逻辑问数','共同行','逻辑视觉 token','TP','TN','FP','FN','提名真匹配','新答 Yes','身份答对','Brier'],rows),
        table(['方向','PREFIX 参照','净改对行','正确率增量/百分点','探针原视频区间'],claims),
        table(['方向','受控视频','独立前向样本','实际合计 token','真实模型秒','各视频墙钟','峰值 GiB'],bills),
        f"启动到完成的共享 A800 并行墙钟为 {launch['wall']:.2f} 秒。C1/C3 各仅两个原视频，区间只描述本组时刻。",
        '达到预先固定的独立选址门槛。' if advance else '固定历史选择未达到此次独立检验门槛。',
        '[固定协议](face_first_identity_fresh_protocol_20261202.md) · [历史配对](face_first_identity_prefix_20261202.md)',
    ]
    atomic_json(PUBLIC/(NAME+'.json'),dict(summary=rows,contrasts=claims,proceed=advance,bills=bills,
                    per_video_file=str(details),per_video_sha=file_sha(details),seal=file_sha(sealed),
                    GT_open_attempts=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print(claims,bills,advance,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('predict','report'))
    globals()[p.parse_args().phase]()
