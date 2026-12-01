"""Compare first-identity selection while holding the query and acquisition time fixed."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.a800_face_chromatic import FPS
from scripts.a800_face_first_look_timing import OUT as TIMING
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_roster_choice import margin_bank, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME = 'face_first_identity_prefix_20261202'
OUT = TIMING.parent / NAME
CHOICES = ('ORIGINAL','UNIFORM','INSTANT','PREFIX','FEEDBACK')
REFS = ('ORIGINAL','UNIFORM','PREFIX')


def regret(p,r):
    return p*(1-r)+(1-p)*r


def decisions(candidates,video,frame,weight):
    instant = [c['p_now'] for c in candidates]
    histories = [c['p_history'] for c in candidates]
    membership = [c['r_history'] for c in candidates]
    blended = [(1-weight)*a+weight*b for a,b in zip(instant,histories,strict=True)]
    random_seed = int(sha256(f'0/{video}/{frame}'.encode()).hexdigest()[:8],16)
    return {
        'ORIGINAL':0,
        'UNIFORM':int(np.random.RandomState(random_seed).randint(2)),
        'INSTANT':int(np.argmax([a*(1-a) for a in instant])),
        'PREFIX':int(np.argmax([regret(a,b) for a,b in zip(histories,membership,strict=True)])),
        'FEEDBACK':int(np.argmax([regret(a,b) for a,b in zip(blended,membership,strict=True)])),
    }


def observe(c,answer):
    a,delta = c['p_now'],c['p_history']-c['p_now']
    return delta*(answer-a),delta**2


def contract():
    x = [dict(p_now=.4,p_history=.65,r_history=.25),dict(p_now=.49,p_history=.49,r_history=1.)]
    s = decisions(x,'v',5,1.)
    assert s['INSTANT']==1 and s['PREFIX']==s['FEEDBACK']==0
    same = decisions([x[0],x[0]],'v',5,.5)
    assert same['INSTANT']==same['PREFIX']==same['FEEDBACK']==0
    n,d = observe(x[0],.9)
    assert n>0 and d>0


def build(folder):
    guard = generation_guard()
    f,h = folder
    path = Path(f)
    assert file_sha(path)==h
    s = read(path)
    assert not s['gt']
    target,d,v = s['target'],s['pair'],s['video']
    md = metadata(target)
    src = md['videos'][v]
    eps = [z for z in md['episodes'] if z['video_id']==v]
    marg = margin_bank(target,PAIRS[d][0])
    lookback = int(np.floor(.5*FPS[target]+.5))
    obs = {tuple(x):i for i,x in enumerate(src['observations'])}
    pending = defaultdict(dict)
    for a in s['choices']:
        q,t,track = a['q'],a['start'],a['track']
        assert eps[q]['expression_id']==a['query']
        idx = []
        for f0 in range(t,t-lookback,-1):
            k = obs.get((f0,track))
            if k is None:
                break
            idx.append(k)
        assert idx and idx[0]==a['indices'][0]
        p = expit(marg[eps[q]['start']+np.array(idx)].astype(float))
        old = a['strategies']['FIRST']
        assert old['chosen']==t and old['prob']==a['initial']
        pending[a['owner']][a['role']] = dict(p_now=float(p[0]),p_history=float(p.mean()),
            r_history=float((p>.5).mean()),lookback=len(idx),role=a['role'],track=track,query=q,frame=t,
            first=old,source=a['strategies']['SOURCE'],indices=a['indices'])
    records = []
    for _,r in sorted(pending.items()):
        assert set(r)=={'original','alternative'}
        l,k = r['original'],r['alternative']
        assert (l['query'],l['frame'])==(k['query'],k['frame']) and l['track']!=k['track']
        records.append([l,k])
    assert not guard
    return dict(pair=d,video=v,target=target,records=records,gt=0,root=str(path),sha=h)


def play(data,prior,cut=None):
    num,den = prior
    trace = []
    for two in data['records']:
        t = two[0]['frame']
        if cut is not None and t>cut:
            continue
        w = float(np.clip(num/den,0,1))
        q = decisions(two,data['video'],t,w)
        item = dict(frame=t,choice=q,w=w,same_tokens=two[0]['first']['tokens']==two[1]['first']['tokens'])
        # This is the only outcome allowed to enter the recursive policy's state.
        obs = two[q['FEEDBACK']]
        slope,squared = observe(obs,obs['first']['prob'])
        num+=slope
        den+=squared
        trace.append(dict(item,num_after=num,den_after=den))
    return trace,(num,den)


def generate():
    guard = generation_guard()
    contract()
    base = TIMING/'before_GT.json'
    seal = read(base)
    assert not seal['gt'] and len(seal['units'])==148
    with ProcessPoolExecutor(12) as pool:
        videos = list(pool.map(build,seal['units'].items()))
    groups = defaultdict(list)
    for a in videos:
        dataset,v,d = a['target'],a['video'],a['pair']
        origin = v.rsplit('_c',1)[0] if dataset=='SportsMOT' else v
        groups[d,origin].append(a)
    by_pair, result = defaultdict(lambda:np.array([.5,1.])),{}
    for (d,o),batch in sorted(groups.items()):
        prior = by_pair[d]
        after = np.zeros(2)
        for data in sorted(batch,key=lambda a:a['video']):
            z,tail = play(data,prior)
            after += np.asarray(tail)-prior
            if z:
                cut = (z[0]['frame']+z[-1]['frame'])//2
                early,_ = play(data,prior,cut=cut)
                assert early==[a for a in z if a['frame']<=cut]
            dst = OUT/d/(data['video']+'.json')
            atomic_json(dst,dict(data,prior=prior.tolist(),decisions=z,raw_origin=o))
            result[str(dst)] = file_sha(dst)
        by_pair[d] += after
    assert not guard and len(result)==148
    atomic_json(OUT/'before_GT.json',dict(units=result,gt=0,source=file_sha(base)))
    print('Sealed',len(result),'first-identity units',flush=True)


def annotate(group):
    from scripts.a800_face_proxy_risk import truth

    (target,video),materials = group
    md = subset_metadata(target,video)
    labels = truth(md,target,video)
    book = []
    for z in materials:
        total = defaultdict(Counter)
        for pair,num in zip(z['records'],z['decisions'],strict=True):
            assert pair[0]['frame']==num['frame']
            for a,k in num['choice'].items():
                ans = pair[k]['first']['prob']
                for i,c in enumerate(pair):
                    y = labels[c['query'],c['indices']]
                    mask = np.asarray(c['first' if i==k else 'source']['predicted'],dtype=bool)
                    v = Counter(rows=len(y),tp=int((mask&y).sum()),tn=int((~mask&~y).sum()),
                                fp=int((mask&~y).sum()),fn=int((~mask&y).sum()))
                    if i==k:
                        v.update(buy=1,true_bought=int(y[0]),positive_bought=int(ans>.5),
                                 correct_bought=int(mask[0]==y[0]),alternative=int(k==1),tokens=c['first']['tokens'])
                        if a=='FEEDBACK':
                            w = num['w']
                            p=c['p_now']+w*(c['p_history']-c['p_now'])
                            v.update(weight=w,squared=(p-ans)**2,prefix_squared=(c['p_history']-ans)**2,
                                     now_squared=(c['p_now']-ans)**2)
                    total[a,'ALL'].update(v)
                    total[a,'EQUAL' if num['same_tokens'] else 'UNEQUAL'].update(v)
        book.append(dict(pair=z['pair'],video=video,origin=z['raw_origin'],
                         counts=[[a,b,c] for (a,b),c in sorted(total.items())]))
    return book


def report():
    f = OUT/'before_GT.json'
    evidence = read(f)
    assert not evidence['gt'] and evidence['source']==file_sha(TIMING/'before_GT.json')
    units = defaultdict(list)
    for path,h in evidence['units'].items():
        file = Path(path)
        assert file_sha(file)==h
        data = read(file)
        assert not data['gt']
        units[data['target'],data['video']].append(data)
    assert len(units)==74
    with ProcessPoolExecutor(10) as pool:
        scored = [i for t in pool.map(annotate,units.items()) for i in t]
    assert len(scored)==148
    metrics = defaultdict(Counter)
    series = defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))
    for z in scored:
        d,v = z['pair'],z['origin']
        for arm,scope,n in z['counts']:
            metrics[d,scope,arm].update(n)
            series[d,scope][v][arm].update(n)
    rows,stats,all_effects = [],[],{}
    for (d,scope,arm),n in sorted(metrics.items()):
        rows.append([d,scope,arm,*[n[k] for k in ('buy','rows','tokens','alternative','tp','tn','fp','fn','true_bought',
                                                 'positive_bought','correct_bought')]])
        for base in REFS:
            if arm==base:
                continue
            a = metrics[d,scope,base]
            assert (n['rows'],n['buy'])==(a['rows'],a['buy'])
            if scope=='EQUAL':
                assert n['tokens']==a['tokens']
            elif scope!='ALL':
                continue
            delta = n['tp']+n['tn']-a['tp']-a['tn']
            rs = np.array([[x[arm]['tp']+x[arm]['tn']-x[base]['tp']-x[base]['tn'],x[arm]['rows']]
                           for x in series[d,scope].values()])
            assert (rs.sum(0)==[delta,n['rows']]).all()
            interval = None
            if PAIRS[d][1]!='KITTI-V2' and len(rs)>1:
                v = rs[np.random.RandomState(0).randint(len(rs),size=(2000,len(rs)))].sum(1)
                interval = np.quantile(100*v[:,0]/v[:,1],[.025,.975]).tolist()
            pp = 100*delta/n['rows']
            stats.append([d,scope,arm,base,delta,pp,ci(interval)])
            if scope=='EQUAL' and arm=='FEEDBACK':
                all_effects[d,base] = pp
    pass_ = [d for d in PAIRS if all_effects[d,'ORIGINAL']>0 and all_effects[d,'UNIFORM']>0]
    macro = {b:float(np.mean([all_effects[d,b] for d in PAIRS])) for b in REFS}
    proceed = len(pass_)>=3 and macro['PREFIX']>0
    calibration = []
    for d in sorted(PAIRS):
        n = metrics[d,'EQUAL','FEEDBACK']
        calibration.append([d,n['buy'],*[n[k]/n['buy'] for k in ('weight','now_squared','prefix_squared','squared')]])
    text = [
        '# 同一帧同一句的首次身份选择',
        '两个身份都来自已支付的配对归档。只改变按规则真正给当前派生策略的一个已购答案。'
        '未选身份继续使用原源。新增教师推理与生成期 GT 打开都是零。逐视频的前半段独立复现。'
        'EQUAL 表示该锚点任一身份的实际视觉 token 相同。各分组始终评价两条轨迹共同行，不能换算为 HOTA。',
        table(['方向','组','选择','实际输入答','共同评分行','视觉 token','选备选','TP','TN','FP','FN','买到的真身份','买到肯定答','付费身份答对'],rows),
        table(['方向','组','选择','参照','净纠正行','正确率增加/百分点','95%原视频区间'],stats),
        table(['方向','同费馈入的真实买答','平均历史权','当前分数 Brier','纯历史 Brier','递归 Brier'],calibration),
        '历史与当前的 Brier 只在被递归选中的身份上用老师软答评估。GT 只进入封存后的独立误差评分。',
        '递归在等费行上的六方向平均百分点差，' + '、'.join(f'较 {b} {v:+.3f}' for b,v in macro.items())+
        '。同时超过原提名及随机的方向为 '+('、'.join(pass_) or '无')+'。',
        '通过实时复核前置条件。' if proceed else '未通过下一轮实跑的前置条件。',
        '[固定协议](face_first_identity_prefix_protocol_20261202.md) · [时机控制](face_first_look_timing_20261202.md)',
    ]
    details = OUT/'per_video_metrics.json'
    atomic_json(details,scored)
    atomic_json(PUBLIC/(NAME+'.json'),dict(rows=rows,comparisons=stats,recursive=calibration,proceed=proceed,
                            pass_pairs=pass_,macro=macro,per_video_file=str(details),per_video_sha=file_sha(details),
                            seal=file_sha(f),GT_open_attempts=0,new_teacher_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print({f'{d}-{m}':v for (d,m),v in all_effects.items()},macro,pass_,proceed,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('contract','generate','report'))
    globals()[p.parse_args().phase]()
