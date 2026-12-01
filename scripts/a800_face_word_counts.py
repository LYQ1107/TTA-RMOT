"""Fixed-count selection on real probe frames with the sealed active student as donor."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a800_face_word_evidence import ROOT,PUBLIC,MODES,VIEWS,PAIRS,inputs,read,file_sha,atomic_json,generation_guard,table
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_identity_edge import OUT as EDGE


def top(values,ids,k):
    chosen=np.zeros(len(ids),bool)
    chosen[np.lexsort((ids,-np.asarray(values)))[:k]]=True
    return chosen


def predict():
    guard=generation_guard()
    pseal=read(ROOT/'prediction_seal.json')
    frames=read(ROOT/'forecast_input.json')['frames']
    lists={r['id']:(f,r) for f in frames for r in f['queries']}
    seals={}
    for k,sha in pseal['pred'].items():
        p,v=k.split('/')
        target=PAIRS[p][1]
        md=subset_metadata(target,v)
        obs=np.asarray(md['videos'][v]['observations'])
        pos={(int(t),int(tr)):i for i,(t,tr) in enumerate(obs)}
        qi={ep['expression_id']:i for i,ep in enumerate(md['episodes'])}
        orig=EDGE/'RSI'/p/v/'LEARNED'
        mask=mask_from_seal(orig,md)
        scores=ROOT/'pred'/(k+'.json')
        assert file_sha(scores)==sha
        rows=[]
        for item in read(scores):
            if item.get('probe'):
                continue
            f,q=lists[item['key']]
            ids=np.asarray(f['track_ids'])
            held=mask[qi[q['query']],[pos[f['t'],tr] for tr in ids]]
            outputs=[held,*[top(a,ids,int(held.sum())) for a in np.array(item['scores']).T]]
            assert all(x.sum()==held.sum() for x in outputs)
            rows.append(dict(key=item['key'],view=item['view'],indices=[np.flatnonzero(x).tolist() for x in outputs]))
        dst=ROOT/'count'/p/(v+'.json')
        dst.parent.mkdir(exist_ok=True,parents=True)
        atomic_json(dst,rows)
        seals[k]=file_sha(dst)
    assert not guard
    atomic_json(ROOT/'count_seal.json',dict(seals=seals,parent=file_sha(ROOT/'prediction_seal.json'),gt=len(guard)))


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps
    frames,bank=inputs()
    seal=read(ROOT/'count_seal.json')
    assert seal['parent']==file_sha(ROOT/'prediction_seal.json')
    keys=['PARENT',*MODES,'DENSE_CROP','GT_CEILING']
    truth={}
    units={}
    for k,digest in seal['seals'].items():
        p,v=k.split('/')
        path=ROOT/'count'/(k+'.json')
        assert file_sha(path)==digest
        results={view:np.zeros((len(keys),6),int) for view in VIEWS}
        for item in read(path):
            r=bank[item['key']]
            gtkey=(PAIRS[p][1],v,r['query'])
            if gtkey not in truth:
                truth[gtkey]=load_eval_gt(gt_root(gtkey[0]),v,r['query'])
            gt=truth[gtkey].get(r['frame'],[])
            boxes=np.array(r['boxes'],float)
            boxes[:,2:]+=boxes[:,:2]
            pos=set(matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes)))))
            outputs=[set(x) for x in item['indices']]
            parent=outputs[0]
            ids=np.asarray(r['track_ids'])
            dense=top(r['probabilities']['TEACHER_CROP'],ids,len(parent))
            oracle=top(np.isin(np.arange(len(ids)),list(pos)).astype(int),ids,len(parent))
            for j,sel in enumerate([*outputs,set(np.flatnonzero(dense)),set(np.flatnonzero(oracle))]):
                assert len(sel)==len(parent)
                results[item['view']][j]+=[len(sel),len(sel&pos),len((sel-parent)&pos),len((parent-sel)&pos),len(sel-parent),len(pos)]
        units[k]={view:s.tolist() for view,s in results.items()}
    rows=[]
    for p in PAIRS:
        for view in VIEWS:
            group=defaultdict(list)
            for k,t in units.items():
                pair,v=k.split('/')
                if pair==p:
                    group[v.rsplit('_c',1)[0]].append(np.asarray(t[view]))
            x=np.stack([sum(v) for v in group.values()])
            ix=np.random.RandomState(0).randint(len(x),size=(2000,len(x)))
            for j,m in enumerate(keys):
                n,tp,added,dropped,swaps,gt=x[:,j].sum(0)
                delta=x[:,j,1]-x[:,0,1]
                assert delta.sum()==added-dropped
                den=x[:,j,0]
                lo=hi=None
                if p not in ('C2','C5'):
                    nn=den[ix].sum(1)
                    lo,hi=np.percentile(100*delta[ix].sum(1)[nn>0]/nn[nn>0],[2.5,97.5]).tolist()
                rows.append([p,view,m,int(n),int(tp),int(added),int(dropped),int(swaps),int(gt),100*delta.sum()/den.sum(),lo,hi])
    name='face_word_counts_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,units=units,seal=file_sha(ROOT/'count_seal.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 固定强学生人数后，重排换回了哪些真目标',
        '人数来自原跟踪学生同一表达同一帧的已封存结果。差值的单位为所选行中正确匹配比例的百分点。全部方向、两个视路的抽样结果如下。',
        table(['方向','视路','排序','选择行','真匹配','新增真匹配','丢失真匹配','换入总数','可匹配总数','较父学生 pp','2.5%','97.5%'],[[x if x is not None else '—' for x in row] for row in rows]),
        'DENSE_CROP 是全量整句教师成本参照。GT_CEILING 是同人数的事后上界。区间按原视频聚类，2,000 次、seed 0；KITTI 仅报告点估计。抽样不计跨帧关联。生成 GT 打开尝试为零。',
        '[方案](face_word_count_protocol_20261201.md) · [机器明细]('+name+'.json)'])+'\n')


if __name__=='__main__':
    {'predict':predict,'report':evaluate}[sys.argv[1]]()
