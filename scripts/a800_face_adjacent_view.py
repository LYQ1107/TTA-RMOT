"""Count-preserving adjacent exchanges from sealed historical teacher measurements."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
import numpy as np
from scipy.special import expit

from scripts.a800_face_probability_sampling import (OUT as SAMPLING, PAIRS, PUBLIC, inputs, generation_guard,
    json_rows, checked, read, INVENTORY, atomic_json, file_sha, table)

OUT=SAMPLING.parent/'face_adjacent_view_20261201'
METHODS=('CROP','FRAMEBOX','CLIP','CROP_AND_FRAME','ALL_THREE')
COST=(2,2,2,4,6)
PROTOCOLS=('ALL_CUTS','NATIVE','SOFT_SUM')


def generate():
    guard=generation_guard();data=inputs();OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'quotes.jsonl.gz';unique=set()
    with gzip.open(path,'wt') as f:
        for pair,(model,target) in PAIRS.items():
            for r in data:
                if r['target']!=target:continue
                margin=np.array(r['margins'][model]);order=np.lexsort((r['track_ids'],-margin))
                def votes(name):
                    vals=np.asarray(r['probabilities'][name])[order]
                    return vals[1:]>vals[:-1]
                crop,wide,clip=map(votes,('TEACHER_CROP','TEACHER_FRAMEBOX','TEACHER_CLIP'))
                votes_by_view=np.stack([crop,wide,clip,crop&wide,crop&wide&clip])
                f.write(json.dumps(dict(pair=pair,id=r['list_id'],order=order.tolist(),
                        ids=np.asarray(r['track_ids'])[order].tolist(),swap=votes_by_view.tolist(),
                        native=int(sum(margin>0)),soft=int(np.floor(expit(margin).sum()+.5))))+'\n')
                unique.add((r['list_id'],r['N']))
    assert not guard
    atomic_json(OUT/'before_eval.json',dict(file=file_sha(path),GT_open_attempts=len(guard),new_calls=0,
                original_candidate_view_measurements=sum(3*n for _,n in unique),lists=len(unique)))


def evaluate():
    path=OUT/'quotes.jsonl.gz';seal=read(OUT/'before_eval.json');assert file_sha(path)==seal['file']
    labs={r['list_id']:r for r in json_rows(checked(read(checked(read(INVENTORY)['post_search_GT_labels_seal']))['labels']))}
    agg=defaultdict(Counter);units=defaultdict(lambda:defaultdict(Counter))
    for row in json_rows(path):
        p=row['pair'];l=labs[row['id']];n=l['N'];v=l['video']
        y=np.asarray(l['labels'],int)[row['order']]
        assert sorted(row['order'])==list(range(n))
        g=int(y.sum());a=y[1:]-y[:-1];ks=np.arange(1,n)
        f1change=2*a/(ks+g)
        for group,k in zip(PROTOCOLS,(None,row['native'],row['soft'])):
            possible=np.ones(n-1,dtype=bool) if k is None else ks==k
            for method,cost,swap in zip(METHODS,COST,row['swap']):
                idx=possible&np.asarray(swap);delta=a[idx]
                # Each list has equal weight, including those with trivial deployable counts.
                scale=n-1 if k is None else 1
                c=Counter(lists=1,eligible=int(possible.sum()),swaps=int(idx.sum()),logical_if_isolated=cost*int(possible.sum()),
                    correct=int((delta>0).sum()),harm=int((delta<0).sum()),neutral=int((delta==0).sum()),
                    net_members=float(2*delta.sum()/scale),delta_f1=float(f1change[idx].sum()/scale))
                agg[p,group,method].update(c)
                units[p,group,method][v].update(c)
    rows=[];machine={}
    for (p,g,m),c in agg.items():
        vset=units[p,g,m];clusters=defaultdict(Counter)
        for v,counts in vset.items():clusters[v.split('_c')[0] if p in ('C3','C4') else v].update(counts)
        ci=None
        if p not in ('C2','C5'):
            a=np.array([[x['delta_f1'],x['lists']] for x in clusters.values()])
            draws=a[np.random.RandomState(0).randint(len(a),size=(2000,len(a)))].sum(1)
            ci=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
        diff=c['delta_f1']/c['lists']
        rows.append([p,g,m,c['lists'],c['eligible'],c['swaps'],c['correct'],c['harm'],c['neutral'],c['net_members'],diff,
                     '点估计' if ci is None else '[%.4f, %.4f]'%tuple(ci)])
        machine['/'.join([p,g,m])]=dict(**c,avg_F1_change=diff,CI=ci,original_videos=len(clusters))
    name='face_adjacent_view_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=machine,archive=str(OUT),seal=file_sha(OUT/'before_eval.json'),
                                           per_exchange_logical_calls=dict(zip(METHODS,COST))))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 只交换两个人，哪种视觉证据能使名单更准',
        '候选排序和输出人数都在读取 GT 前封存。每种方法只准交换当前人数截点上的两个相邻身份。表中“换对”表示让名单增加一个正确身份且少一个错人；二人标签相同记为无差。所有名单平均 F1 的差包括完全不动的名单。',
        table(['方向','人数口径','教师读法','名单','可换位置','实换','换对','换错','无差','成员净正确合计','名单 ΔF1','聚类 95% 区间'],rows),
        '全截点时每名单先除以 N−1，因此成员净正确合计可以是小数；在部署口径下，净正确数等于两倍的换对减换错。单视角每次两个冻结教师判断，双视角四个，三视角六个。全截点是探针诊断，真实单次开销与相邻位置复用区分记录。Sports 按原视频聚类，KITTI 只给点估计。教师一致不保证判断正确。\n\n[预注册](face_adjacent_view_protocol_20261201.md) · [全部开销与指标](face_adjacent_view_20261201.json)'])+'\n')
    print([x for x in rows if x[0] in ('C3','C4') and x[1]=='NATIVE'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['generate','evaluate'])
    if parser.parse_args().step=='generate':generate()
    else:evaluate()
