"""Deploy appearance-based transfer on a fixed, paid causal gaze and score full trajectories."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import sys
import time

import numpy as np

from scripts.a800_face_foveal_transfer import DEST as EVIDENCE,MODES as PROB
from scripts.a800_face_query_allocation import EDGE, INPUT, PAIRS, cases, read,file_sha,atomic_json,subset_metadata,generation_guard,seal_mask,verify_predictions
from scripts.a800_face_identity_edge import panel
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_shared_scene_report import PUBLIC,metrics,task,KD,KD100,CONTROLS
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_report import official,hota

OUT = INPUT.parent/'face_peer_memory_20261201'
MODES = ('MEAN','COARSE','FINE','SHAM','HALF','DIRECT_COARSE','LEARN')


def decision(base,opinions,w):
    prior = np.where(base,.75,.25)
    fixed = .5*(prior[:,None]+opinions)
    direct = opinions[:,1]
    learned = prior+w*(opinions[:,4]-prior)
    return np.column_stack([fixed,direct,learned])>.5


def contract():
    opts = np.array([[.85]*5,[.3]*5])
    b = np.array([False,True])
    out = decision(b,opts,0)
    assert out[:,0].tolist()==[True,True] and out[:,5].tolist()==[True,False]
    np.testing.assert_array_equal(out[:,-1],b)
    np.testing.assert_array_equal(decision(b,opts,.5)[:,-1],out[:,4])


def generate(c):
    guard = generation_guard()
    start = time.perf_counter()
    p,v = c['pair'],c['evaluated_video']
    d = OUT/p/v
    d.mkdir(parents=True,exist_ok=True)
    ev = EVIDENCE/p/v
    src = EDGE/'RSI'/p/v/'LEARNED'
    if (d/'sealed.json').exists():
        s = read(d/'sealed.json')
        assert s['source']==file_sha(src/'predictions_seal.json') and s['evidence']==file_sha(ev/'sealed.json') and not s['GT_open_attempts']
        for r in s['tasks']:
            verify_predictions(Path(r['folder']))
        return str(d),file_sha(d/'sealed.json')
    md = subset_metadata(c['target'],v)
    base = mask_from_seal(src,md)
    z = read(ev/'sealed.json')
    assert z['gt']==0 and file_sha(ev/'predictions.npz')==z['sha']
    with np.load(ev/'predictions.npz') as data:
        keys,probs,flags,ans = (data[k] for k in ('keys','scores','flags','answer'))
    obs = np.array(md['videos'][v]['observations'])
    assert np.all(np.diff(obs[:,0])>=0)
    np.testing.assert_array_equal(obs[keys[:,2]],keys[:,[1,3]])
    clock = {t:np.array(list(items),int) for t,items in groupby(range(len(keys)),key=lambda i:keys[i,1])}
    out = np.repeat(base[None],len(MODES),axis=0)
    memory = {}
    old_ids = {}
    last = None
    numerator,denominator = .5,1.
    count = Counter()
    for frame,items in groupby(range(len(obs)),key=lambda j:obs[j,0]):
        ix = np.fromiter(items,int)
        ids = {int(obs[i,1]):i for i in ix}
        if last is not None and frame!=last+1:
            old_ids = {}
        memory = {k:o for k,o in memory.items() if k[1] in old_ids and k[1] in ids}
        w = float(np.clip(numerator/denominator,0,1))
        inc_num,inc_den = 0.,0.
        for i in clock.get(frame,()):
            q,t,col,tr = keys[i]
            asked,new,n_peer,_ = flags[i]
            if asked:
                memory.pop((q,tr),None)
                if n_peer>=2 and tr in old_ids:
                    before = .75 if base[q,old_ids[tr]] else .25
                    delta = probs[i,PROB.index('HALF')]-before
                    inc_num += delta*(ans[i]-before)
                    inc_den += delta**2
                    count['fit_checks'] += 1
            elif n_peer>=2:
                memory[q,tr] = (frame,probs[i,[PROB.index(m) for m in MODES[:5]]])
                count['new_forecasts'] += 1
            else:
                memory.pop((q,tr),None)
        if memory:
            rows = np.array([q for q,tr in memory],int)
            cols = np.array([ids[tr] for q,tr in memory],int)
            age = np.array([frame-t for t,x in memory.values()])
            values = np.stack([x for t,x in memory.values()])
            selected = decision(base[rows,cols],values,w).T
            out[:,rows,cols] = selected
            changed = selected[-1]!=base[rows,cols]
            for tag,active in [('same',age==0),('1_to_5',(age>0)&(age<=5)),('later',age>5)]:
                count[tag+'_eligible'] += int(active.sum())
                count[tag+'_changed'] += int((changed&active).sum())
        numerator+=inc_num
        denominator+=inc_den
        last,old_ids = frame,ids
    tasks = []
    for j,m in enumerate(MODES):
        folder = d/m
        folder.mkdir(exist_ok=True)
        seal_mask(folder,md,out[j].ravel(),target=c['target'],model=PAIRS[p][0],method=m,GT_open_attempts=len(guard))
        verify_predictions(folder)
        tasks.append(dict(pair=p,video=v,method=m,folder=str(folder)))
    assert not guard
    atomic_json(d/'sealed.json',dict(tasks=tasks,source=file_sha(src/'predictions_seal.json'),evidence=file_sha(ev/'sealed.json'),
        GT_open_attempts=0,calls=z['calls'],weight=np.clip(numerator/denominator,0.,1.),counts=dict(count),candidate_rows=base.size,
        wall=time.perf_counter()-start))
    return str(d),file_sha(d/'sealed.json')


def run(scope):
    contract()
    cohort = panel() if scope=='panel' else cases()
    with ProcessPoolExecutor(10) as pool:
        seals = dict(pool.map(generate,cohort))
    tasks = [t for folder in seals for t in read(Path(folder)/'sealed.json')['tasks']]
    assert len(seals)==len(cohort) and len(tasks)==len(MODES)*len(cohort)
    atomic_json(OUT/(scope+'_seal.json'),dict(units=seals,tasks=tasks))


def audit(c):
    from scripts.a800_face_stay_switch_analysis import labels
    p,v = c['pair'],c['evaluated_video']
    md = subset_metadata(c['target'],v)
    base = mask_from_seal(EDGE/'RSI'/p/v/'LEARNED',md)
    _,truth = labels(md,c['target'],v)
    counts = {}
    for m in MODES:
        bits = mask_from_seal(OUT/p/v/m,md)
        insert = ~base & bits
        remove = base & ~bits
        counts[m] = dict(recovered=int((insert&truth).sum()),lost=int((remove&truth).sum()),new_wrong=int((insert&~truth).sum()),removed_wrong=int((remove&~truth).sum()))
    return (p,v),counts


def report(scope):
    source = OUT/(scope+'_seal.json')
    official_part(source,OUT/(scope+'_official.json'))
    cohort = panel() if scope=='panel' else cases()
    with ProcessPoolExecutor(8) as pool:
        changes = dict(pool.map(audit,cohort))
    by_dir = {}
    primary,details,counts_table,cirows,costs = [],[],[],[],[]
    for p in PAIRS:
        vids = [c['evaluated_video'] for c in cohort if c['pair']==p]
        tasks = {m:[task(OUT/p/v,m) for v in vids] for m in MODES}
        tasks['BASE'] = [task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for tag,k in CONTROLS.items():
            tasks['25_'+tag] = [task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                tasks['100_'+tag] = [task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        vals = {m:metrics(ts) for m,ts in tasks.items()}
        h = {m:z['HOTA'] for m,z in vals.items()}
        primary.append([p,len(vids),h['BASE'],*[h[m] for m in MODES],h['LEARN']-h['BASE'],h['LEARN']-h['HALF'],
            h['LEARN']-max(h['25_'+tag] for tag in CONTROLS),h['LEARN']-h['100_SINGLE'],h['LEARN']-h['100_FACE']])
        for m in tasks:
            details.append([p,m,*[vals[m][key] for key in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        costs_p = Counter()
        for v in vids:
            s = read(OUT/p/v/'sealed.json')
            costs_p.update(s['counts'])
            costs_p.update(calls=s['calls'],candidate_rows=s['candidate_rows'],wall=s['wall'])
        costs.append([p,*[costs_p[k] for k in ('calls','fit_checks','new_forecasts','candidate_rows','same_eligible','same_changed','1_to_5_eligible','1_to_5_changed','later_eligible','later_changed','wall')]])
        edits = {}
        for m in MODES:
            ct = sum((Counter(changes[p,v][m]) for v in vids),Counter())
            edits[m] = dict(ct)
            counts_table.append([p,m,*[ct[k] for k in ('recovered','lost','new_wrong','removed_wrong')]])
        ci = {}
        if p not in ('C2','C5'):
            differ = [(m,'BASE') for m in MODES]+[('FINE','SHAM'),('LEARN','HALF'),('COARSE','MEAN')]
            groups = sorted({v.rsplit('_c',1)[0] for v in vids})
            idx = np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            def draws(m):
                sufficient = np.stack([sum(official([t]) for t in tasks[m] if t['video'].rsplit('_c',1)[0]==g) for g in groups])
                return hota(sufficient[idx].sum(1))
            stored = {m:draws(m) for m in ('BASE',*MODES)}
            for l,r in differ:
                it = np.percentile(stored[l]-stored[r],(2.5,97.5)).tolist()
                ci[l+'-'+r] = it
                cirows.append([p,l+' − '+r,*it])
        by_dir[p] = dict(metrics=vals,counts=dict(costs_p),edits=edits,paired=ci)
    mean = np.mean([r[2:] for r in primary],axis=0).tolist()
    gate = bool(mean[-5]>0 and mean[-4]>0 and any(by_dir[p]['metrics']['LEARN']['HOTA']>by_dir[p]['metrics']['BASE']['HOTA'] for p in ('C3','C4')))
    name = 'face_peer_memory_'+scope+'_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=by_dir,means=mean,gate=gate,archive=str(OUT),seal=file_sha(source)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 从已问的人向其它在场身份转移外观证据',
        f'{len(cohort)} 个方向–视频。固定真实问题与候选，递归融合较既有主动方案 {mean[-5]:+.3f} HOTA，较相同意见的固定半权 {mean[-4]:+.3f}。预定扩展条件{"满足" if gate else "未达到"}。',
        table(['方向','视频','既有主动',*MODES,'相对既有','相对半权','较强同费','较满单框','较满双视野'],primary+[['宏平均',len(cohort),*mean]]),
        '## 指标与改动',table(['方向','方法','HOTA','DetA','AssA','IDF1','IDSW'],details),
        table(['方向','方法','恢复 GT 匹配行','丢失 GT 匹配行','新增错误行','删除错误行'],counts_table),
        '改动按固定候选上与 GT 的一对一 IoU≥0.5 匹配计数。官方 HOTA 对所有匹配阈值作 TP 加权聚合。两者单位不同。',
        '## 生效时间跨度',table(['方向','原问题','拟合样本','新外观预报','候选行','当帧可改','实际改','1–5 帧可改','实际改','>5 帧可改','实际改','增量各单元墙秒和'],costs),
        '## 配对区间',table(['方向','比较','2.5%','97.5%'],cirows),
        '原付费记录、原构件预测以及外观概率均逐帧消费。生成打开 GT 为零，正式评测在所有单元封存后开始。此处保留同一策略的提问，用于归因读出；还没有重测原图到结果的同机冷启动时延。',
        '[预注册](face_peer_memory_protocol_20261201.md) · [机器结果](%s.json)'%name])+'\n')
    print(dict(mean=mean,gate=gate),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='generate':
        run(sys.argv[2])
    else:
        report(sys.argv[2])
