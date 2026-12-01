"""GT-only upper bound on choosing among existing complete query outputs."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

from scripts.a800_face_identity_edge import OUT, PAIRS, cases, file_sha, read, atomic_json
from scripts.a800_face_shared_scene_report import PUBLIC, KD, KD100, CONTROLS, task
from scripts.a800_face_stream25_report import official, hota
from scripts.a800_face_measurement_tables import table


def stats(ref):
    folder = Path(ref['folder'])
    csvfile = folder/'results/pedestrian_detailed.csv'
    result = {}
    with csvfile.open() as fp:
        for r in csv.DictReader(fp):
            if r['seq']=='COMBINED':
                continue
            tp,fp_,fn,ass = np.array([[float(r[f'{k}___{a}']) for a in range(5,100,5)] for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
            result[r['seq']] = np.stack([tp*ass,tp+fp_+fn])
    np.testing.assert_allclose(sum(result.values()),official([ref]),atol=1e-7)
    return result,file_sha(csvfile)


def interval(x):
    # x[unit, action, numerator/denominator, alpha]. Relax the common action across alphas.
    n,d = x[:,:,0],x[:,:,1]
    assert (d.min(axis=1).sum(axis=0)>0).all()
    lo,hi = np.zeros(n.shape[-1]),np.ones(n.shape[-1])
    for _ in range(50):
        mid = (lo+hi)/2
        above = (n-mid*d).max(axis=1).sum(axis=0)>0
        lo,hi = np.where(above,mid,lo),np.where(above,hi,mid)
    upper = 100*np.sqrt(hi).mean()
    choices = (n - (lo+hi)/2*d).argmax(1)
    idx = np.arange(len(x))
    lower = max([hota(x[:,a].sum(0)) for a in range(x.shape[1])]+[hota(x[idx,c].sum(0)) for c in choices.T])
    assert lower<=upper+1e-9
    return float(lower),float(upper)


def contract():
    rng = np.random.RandomState(12)
    denominator = rng.randint(1,40,size=(5,3,3))
    numerator = denominator*rng.uniform(size=denominator.shape)
    x = np.stack((numerator,denominator),axis=2)
    lo,hi = interval(x)
    feasible = np.array([x[np.arange(len(x)),list(c)].sum(0) for c in product(range(3),repeat=5)])
    opt = max(hota(feasible))
    relaxed = np.sqrt((feasible[:,0]/feasible[:,1]).max(0)).mean()*100
    assert lo<=opt+1e-9 and opt<=hi+1e-9 and abs(relaxed-hi)<1e-9


def report():
    contract()
    detail = {}; sources = {}; rows = []
    for p in PAIRS:
        vids = sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        arrays = []
        full = []
        for v in vids:
            refs = [task(OUT/'PARENT'/p/v,'BASE'),task(OUT/'RSI'/p/v,'LEARNED')]
            refs.extend(task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for k in CONTROLS.values())
            per = []
            for t in refs:
                scores,sha = stats(t)
                if not per:
                    seq = sorted(scores)
                assert seq==sorted(scores)
                per.append([scores[q] for q in seq])
                sources[t['folder']] = sha
            arrays.append(np.swapaxes(np.array(per),0,1))
            full.append(official([task(KD100/'units'/p/v,'FIXED4800_'+CONTROLS['SINGLE']+'_FULL')]))
        full_h = float(hota(sum(full)))
        for tag,k in [('两种注视',2),('再加三种同费 KD',len(refs))]:
            query = np.concatenate(arrays)[:,:k]
            video = np.stack([a[:,:k].sum(0) for a in arrays])
            qlo,qhi = interval(query)
            vlo,vhi = interval(video)
            assert vhi<=qhi+1e-8
            point = max(float(hota(query[:,m].sum(0))) for m in range(k))
            rows.append([p,tag,len(query),full_h,point,vlo,vhi,qlo,qhi,qhi-full_h])
            detail[p+'/'+tag] = dict(complete_queries=len(query),single_full=full_h,best_single=point,video=[vlo,vhi],query=[qlo,qhi])
    avgs = []
    for tag in ('两种注视','再加三种同费 KD'):
        s = [r for r in rows if r[1]==tag]
        avgs.append(['六向均值',tag,sum(r[2] for r in s),*np.mean([r[3:] for r in s],axis=0).tolist()])
    name = 'face_query_menu_bound_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(values=detail,means=avgs,official_inputs=sources))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 在已经封存的几套答案之间，完美地选对策略最多能赚多少',
        '仅用 148 单元的既有官方评测详表。这是 GT 辅助的事后上界。完整视频或完整表达只能选一套已有输出；两个主动策略重新分配提问后产生的全新轨迹不受此界约束。',
        table(['方向','可选输出','查询','满费单框','最好单策略','按视频可达','按视频上界','按句可达','按句上界','按句上界减满费'],rows+avgs),
        '每个 IoU 阈值的 HOTA 平方是可加的关联分子与检测分母之比。给定候选比率 r，各单元独立最大化 分子 − r × 分母，二分至机器精度。允许各阈值独立选策略得到上界；再强制所有阈值用同一方案求可达分数。独立穷举合成样本核对界限，逐视频逐方法复核官方统计。较大的候选集合中同费是调用数相同。实部署同时持有不同问答流还需额外预算。',
        '[逐方向数值与官方输入校验](face_query_menu_bound_20261201.json)'])+'\n')
    print(avgs,flush=True)


if __name__=='__main__':
    report()
