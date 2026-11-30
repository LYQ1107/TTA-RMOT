"""Test distractor overlap on all 14,038 paid focal observations without rerunning the teacher."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from scripts.a800_face_pair_decision import LIVE,PILOT,SEEN,cases,generation_guard,subset_metadata,read,file_sha,atomic_json,PUBLIC
from scripts.a800_face_measurement_tables import table
OUT=LIVE.parent/'face_focal_crowding_20261201'


def boxes(md,v):
    bank=md['videos'][v]
    xy=np.array([x.split(',')[2:6] for x in bank['lines']],float)
    xy[:,2:]+=xy[:,:2]
    times=defaultdict(list)
    for j,(t,tr) in enumerate(bank['observations']):times[int(t)].append((int(tr),j))
    return xy,times


def extract(c):
    guard=generation_guard();p,v,tgt=c['pair'],c['evaluated_video'],c['target']
    folder=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v
    src=folder/'answers.jsonl';receipt=read(folder/'sealed.json');assert file_sha(src)==receipt['files'][src.name] and not receipt['GT_open_attempts']
    xy,frames=boxes(subset_metadata(tgt,v),v);rows=[]
    for line in src.read_text().splitlines():
        a=json.loads(line);t=a['frame_id'];tr=a['track_id'];assert max(a['causal_frames'])<=t
        peers=dict(frames[t]);box=xy[peers.pop(tr)]
        fraction=0.
        if peers:
            others=xy[list(peers.values())]
            inter=np.maximum(0,np.minimum(box[2:],others[:,2:])-np.maximum(box[:2],others[:,:2])).prod(1)
            fraction=float(np.max(inter)/(box[2:]-box[:2]).prod())
        assert 0<=fraction<=1.0000001
        rows.append(dict(frame=t,track=tr,query=a['query_id'],view=a['view'],p=a['probability'],overlap=fraction))
    f=OUT/p/(v+'.json');f.parent.mkdir(parents=True,exist_ok=True)
    assert not guard
    atomic_json(f,dict(pair=p,video=v,target=tgt,rows=rows,source=str(src),source_sha=file_sha(src),GT_open_attempts=0))
    return str(f),file_sha(f),len(rows)


def generate():
    with ProcessPoolExecutor(6) as pool:receipts=list(pool.map(extract,cases()))
    assert len(receipts)==148 and sum(n for f,h,n in receipts)==14038
    atomic_json(OUT/'before_GT.json',dict(files={f:h for f,h,n in receipts},GT_open_attempts=0))


def label(args):
    from scripts.a800_face_stay_switch_analysis import gt_root,load_eval_gt,overlaps,matched_pairs
    name,h=args;f=Path(name);assert file_sha(f)==h
    d=read(f);tgt,v=d['target'],d['video'];xy,frames=boxes(subset_metadata(tgt,v),v)
    gt={};matched={}
    for r in d['rows']:
        q,t=r['query'],r['frame']
        if q not in gt:gt[q]=load_eval_gt(gt_root(tgt),v,q)
        if (q,t) not in matched:
            ids,ix=zip(*frames[t]);actual=[box for _,box in gt[q].get(t,[])]
            matched[q,t]={ids[j] for j in matched_pairs(overlaps(xy[list(ix)],actual),list(range(len(ids))))} if actual else set()
        r['y']=int(r['track'] in matched[q,t])
    return d['pair'],v,d['rows']


def ratio(x,y):
    return x/y if y else None


def evaluate():
    seal=read(OUT/'before_GT.json');stats=defaultdict(Counter);by_video=defaultdict(lambda:defaultdict(lambda:np.zeros(4,int)));within=defaultdict(lambda:defaultdict(list))
    with ProcessPoolExecutor(6) as pool:
        for p,v,rows in pool.map(label,seal['files'].items()):
            independent=v.split('_c')[0] if p in ('C3','C4') else v
            by_video[p][independent]
            for r in rows:
                o=r['overlap'];k=0 if o==0 else 1 if o<.25 else 2 if o<.5 else 3
                y=r['y'];pred=r['p']>.5
                for view in ('ALL',r['view']):
                    stats[p,view,k].update(n=1,pos=y,neg=1-y,fp=int(not y and pred),tp=int(y and pred),sse=(r['p']-y)**2)
                if not y and (k==0 or k>=2):
                    high=int(k!=0);by_video[p][independent][2*high:2*high+2]+=[pred,1]
                    within[p,v,r['query'],r['track']][high].append(int(pred))
    summ=[];dist=[];machine={}
    for (p,view,k),z in sorted(stats.items()):
        rec=dict(n=z['n'],pos=z['pos'],neg=z['neg'],FPR=ratio(z['fp'],z['neg']),TPR=ratio(z['tp'],z['pos']),Brier=z['sse']/z['n'])
        machine[f'{p}/{view}/{k}']=rec
        if view=='ALL':dist.append([p,k,*rec.values()])
    paired=defaultdict(lambda:defaultdict(list))
    for (p,v,q,i),rec in within.items():
        if rec[0] and rec[1]:
            independent=v.split('_c')[0] if p in ('C3','C4') else v
            paired[p][independent].append(np.mean(rec[1])-np.mean(rec[0]))
    for p,vs in sorted(by_video.items()):
        videos=sorted(vs);vals=np.array([vs[v] for v in videos]);tot=vals.sum(0)
        change=tot[2]/tot[3]-tot[0]/tot[1] if tot[3] and tot[1] else None
        pairs=[paired[p][v] for v in videos]
        dn=np.array([len(x) for x in pairs]);ds=np.array([sum(x) for x in pairs]);mean=ratio(ds.sum(),dn.sum());ci1=ci2=None
        if p not in ('C2','C5'):
            ix=np.random.RandomState(0).randint(len(videos),size=(2000,len(videos)))
            h=vals[ix].sum(1);ok=(h[:,3]>0)&(h[:,1]>0)
            if ok.any():ci1=np.percentile(h[ok,2]/h[ok,3]-h[ok,0]/h[ok,1],[2.5,97.5]).tolist()
            cnt=dn[ix].sum(1);ok=cnt>0
            if ok.any():ci2=np.percentile(ds[ix].sum(1)[ok]/cnt[ok],[2.5,97.5]).tolist()
        summ.append([p,int(tot[1]),int(tot[3]),change,ci1,int(dn.sum()),mean,ci2])
    atomic_json(PUBLIC/'face_focal_crowding_20261201.json',dict(tables=machine,summary=summ,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),
        observations=sum(z['n'] for (p,v,k),z in stats.items() if v=='ALL')))
    (PUBLIC/'face_focal_crowding_report_20261201.md').write_text('\n\n'.join(['# 原始付费观察中的邻框与误报',
        table(['方向','零交叠负样本','高交叠负样本','高减零 FPR','视频区间','同句同 ID 有效组','组内 FPR 差','视频区间'],summ),
        table(['方向','交叠档','样本','正','负','FPR','TPR','Brier'],dist),
        '四档的交叠分数为零、(0,.25)、[.25,.5)、[.5,1]。付款选人原本就有偏好，同组比较也可能受尺度、视角和时间影响。None 表示样本或区间不足。原始视图分层见机器表。[预注册](face_focal_crowding_protocol_20261201.md) · [数据](face_focal_crowding_20261201.json)'])+'\n')
    print(summ,flush=True)


if __name__=='__main__':
    {'generate':generate,'eval':evaluate}[sys.argv[1]]()

