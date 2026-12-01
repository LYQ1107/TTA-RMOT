"""Post-seal discrimination of physical foveal resolution controls."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scripts.analyze_pf_full_offline import auroc

from scripts.a800_face_foveal_bandwidth import OUT,MODES,PAIRS,PUBLIC,read,file_sha,verify,atomic_json,table
from scripts.a800_face_delayed_diagnose import Truth


def scores(rows):
    labels = np.array([r['gt'] for r in rows],bool)
    out = {}
    for name in MODES:
        prob = np.array([r['scores'][name] for r in rows])
        pred = prob>=.5
        out[name] = dict(brier=float(np.mean((prob-labels)**2)),
                         AUC=float(auroc(prob,labels)) if len(set(labels))==2 else None,
                         sensitivity=float(pred[labels].mean()) if labels.any() else None,
                         specificity=float((~pred[~labels]).mean()) if (~labels).any() else None,
                         yes=int(pred.sum()))
    return out


def fmt(v):
    return '—' if v is None else v


def report():
    master = read(OUT/'full_before_GT.json')
    assert len(master['units'])==148
    grouped = defaultdict(list)
    costs = defaultdict(Counter)
    events = defaultdict(list)
    sources = {}
    for path,h in master['units'].items():
        d = Path(path)
        p,v = d.parts[-2:]
        assert file_sha(d/'sealed.json')==h
        s = verify(d)
        truth = Truth(PAIRS[p][1],v)
        costs[p].update(units=1,probes=s['n'],calls=2*s['n'],paid=s['paid'],revisits=s['feedback'])
        feedback = read(d/'feedback.json')
        hashes = s['files']
        for name in hashes:
            if name=='feedback.json':
                continue
            r = read(d/name)
            frame = r['frame']
            assert max(r['history'])<=frame
            label = int(r['track'] in truth.matches(r['q'],frame))
            previous = next((a for a in feedback if a['q']==r['q'] and a['track']==r['track'] and a['source_frame']==frame),None)
            row = dict(r,gt=label,video=v)
            grouped[p].append(row)
            grouped[p+'/'+r['route']].append(row)
            costs[p].update(tokens=2*r['tokens'],forward_s=r['forward_s'],
                            pixels_changed=int(r['pixels'][0]!=r['pixels'][1]),
                            class_flip=int((r['scores']['RAW']>=.5)!=(r['scores']['LOW']>=.5)))
            if previous:
                assert previous['at']>frame
                later_label = int(r['track'] in truth.matches(r['q'],previous['at']))
                def gain(y):
                    return (r['scores']['RAW']-y)**2-(r['scores']['CONTRAST']-y)**2
                events[p].append([gain(previous['answer']),gain(later_label)])
        sources[path] = h
    by_group = {}
    per = []
    effects = []
    costs_table = []
    reliability = []
    for key,rs in grouped.items():
        by_group[key] = scores(rs)
        for m,z in by_group[key].items():
            per.append([key,len(rs),sum(r['gt'] for r in rs),m,z['brier'],fmt(z['AUC']),fmt(z['sensitivity']),fmt(z['specificity'])])
        def dist(label):
            group = [r for r in rs if r['gt']==label]
            return float(np.mean([r['scores']['RAW']-r['scores']['LOW'] for r in group])) if group else '—'
        effects.append([key,len(rs),dist(1),dist(0),by_group[key]['LOW']['brier']-by_group[key]['RAW']['brier'],
                        by_group[key]['RAW']['brier']-by_group[key]['CONTRAST']['brier'],
                        by_group[key]['HALF']['brier']-by_group[key]['FEEDBACK']['brier']])
    assert sum(by_group[p]['RAW']['brier']<by_group[p]['LOW']['brier'] for p in PAIRS)==sum(row[4]>0 for row in effects if row[0] in PAIRS)
    ci = {}
    for p in PAIRS:
        n = costs[p]
        rs = grouped[p]
        costs_table.append([p,*[n[k] for k in ('units','paid','probes','calls','tokens','forward_s','pixels_changed','class_flip','revisits')]])
        ev = np.asarray(events[p]).reshape(-1,2)
        reliability.append([p,len(ev),*(ev.mean(0) if len(ev) else ('—','—')),int((ev.prod(1)>0).sum()),int((ev.prod(1)!=0).sum())])
        if p in ('C2','C5'):
            continue
        by_video = defaultdict(list)
        for r in rs:
            vals = r['scores']
            loss = [(vals[m]-r['gt'])**2 for m in ('RAW','LOW','CONTRAST','HALF','FEEDBACK')]
            by_video[r['video'].rsplit('_c',1)[0]].append([loss[1]-loss[0],loss[0]-loss[2],loss[3]-loss[4],1])
        video_sum = np.stack([np.sum(by_video[g],axis=0) for g in sorted(by_video)])
        idx = np.random.RandomState(0).randint(len(video_sum),size=(2000,len(video_sum)))
        sampled = video_sum[idx].sum(1)
        ci[p] = np.percentile(sampled[:,:3]/sampled[:,3:],(2.5,97.5),axis=0).T.tolist()
    name = 'face_foveal_bandwidth_20261201'
    n = sum(z['probes'] for z in costs.values())
    headline = sum(by_group[p]['RAW']['brier']<by_group[p]['LOW']['brier'] for p in PAIRS)
    win = sum(by_group[p]['CONTRAST']['brier']<by_group[p]['RAW']['brier'] for p in PAIRS)
    atomic_json(PUBLIC/(name+'.json'),dict(metrics=by_group,effects=effects,cost=costs,coverage=reliability,intervals=ci,
              probes=n,seal=file_sha(OUT/'full_before_GT.json'),root=str(OUT)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 哪些真实问答依赖中央凹的高清细节',
        f'六方向共 {n:,} 对同帧同问、{2*n:,} 次实际冻结教师推理。高清比保留 4×4 粗色的低分辨率对照改善 Brier 的方向为 {headline}/6。将细节对数几率再加到原回答，改善 {win}/6。以下均为开发集教师测量，单位是已经付费并抽中的问答。',
        table(['方向/视路','样本','GT 正例的高清−低清概率','GT 负例的高清−低清概率','高清较低清 Brier 改善','CONTRAST 较高清改善','反馈较固定半权改善'],effects),
        '## 逐方法表现',table(['方向/视路','样本','GT 正例','读出','Brier','AUROC','召回','特异度'],per),
        '## 后继复核',table(['方向','复核','对后继教师的对比增益','对后继 GT 的对比增益','同号','可辨'],reliability),
        '后继目标必须是同题、同一连续可见物理身份。新回答到来后才能改变以后的权重；若复核稀少，递归学习的证据随之变弱。',
        '## 调用与图像预算',table(['方向','方向–视频','原流逻辑数','高/低对数','新样本调用','视觉token','累计批前向秒','确实改变像素','改变分类','后来获复测'],costs_table),
        '## 配对视频区间',table(['方向','高清较低清','CONTRAST 较高清','学权较固定'],[[p,*[str(np.round(v,4).tolist()) for v in values]] for p,values in ci.items()]),
        '评测在所有方向的教师输出封存后开始。固定划分、无新目标训练、生成 GT 打开为零。先前付费较早的时刻被优先抽到；同方向不同问题相关，KITTI 仅给点估计。两次物理调用及其视觉 token 全计入，未测端到端部署收益。',
        '[预注册](face_foveal_bandwidth_protocol_20261201.md) · [机器结果](face_foveal_bandwidth_20261201.json)'])+'\n')
    print(dict(probes=n,raw_over_low=headline,contrast_over_raw=win),flush=True)


if __name__=='__main__':
    report()
