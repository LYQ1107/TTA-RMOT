"""Separate selective-sampling error from frozen teacher error with known observation probabilities."""
import argparse
from collections import defaultdict
from itertools import groupby
from pathlib import Path
import numpy as np

from scripts.a800_face_rank_calibration import OUT as INPUT, PUBLIC, runtime, read, atomic_json, file_sha, generation_guard, table

OUT=INPUT.parent/'face_random_audit_20261201'
POLICIES=('uniform','disagreement','maximum')
FORECASTS=('RAW','BOTH','HALF',*POLICIES)


def proposals(a,b,ids):
    delta=abs(a-b);n=len(a)
    unif=np.ones(n)/n
    weights=unif if not delta.any() else .5*unif+.5*delta/delta.sum()
    point=np.zeros(n);point[np.lexsort((ids,-delta))[0]]=1
    return (unif,weights,point)


def generate():
    guard=generation_guard()
    bank={r['list_id']:r for r in runtime()}
    source=read(INPUT/'before_GT.json')['files']
    files={}
    OUT.mkdir(parents=True,exist_ok=True)
    for loc,h in sorted(source.items()):
        path=Path(loc);assert file_sha(path)==h
        data=sorted(read(path)['probes'],key=lambda r:(bank[r['id']]['video'],bank[r['id']]['frame'],r['id']))
        records=[]
        for video,group in groupby(data,key=lambda r:bank[r['id']]['video']):
            num=np.full(3,.5);den=np.ones(3)
            for frame,batch in groupby(group,key=lambda r:bank[r['id']]['frame']):
                locked=[]
                for e in batch:
                    r=bank[e['id']];ids=np.asarray(r['track_ids'])
                    a,b=np.array(e['probs'])[[0,4]]
                    u=np.random.RandomState(r['subseed']).uniform()
                    modes=[]
                    for j,dist in enumerate(proposals(a,b,ids)):
                        i=min(len(ids)-1,int(np.searchsorted(dist.cumsum(),u,side='right')))
                        assert dist[i]>0
                        modes.append(dict(i=i,weight=float(np.clip(num[j]/den[j],0,1)),pi=float(dist[i])))
                    locked.append((r,a,b,modes))
                for r,a,b,modes in locked:
                    for j,m in enumerate(modes):
                        i=m['i'];y=r['probabilities']['TEACHER_CROP'][i]
                        factor=1. if j==2 else 1/(len(a)*m['pi'])
                        num[j]+=factor*(b[i]-a[i])*(y-a[i])
                        den[j]+=factor*(b[i]-a[i])**2
                        m['observed_teacher']=y
                    records.append(dict(id=r['list_id'],modes=modes))
        f=OUT/path.name
        atomic_json(f,dict(records=records,source=h,GT_open_attempts=len(guard)))
        assert not guard
        files[str(f)]=file_sha(f)
    atomic_json(OUT/'before_GT.json',dict(files=files,source_seal=file_sha(INPUT/'before_GT.json')))


def report():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import matched_pairs, overlaps, load_eval_gt
    master=read(OUT/'before_GT.json')
    assert master['source_seal']==file_sha(INPUT/'before_GT.json')
    bank={r['list_id']:r for r in runtime()}
    truth={}
    rows=[];checks=[];all_results={}
    for loc,h in sorted(master['files'].items()):
        f=Path(loc);p=f.stem;assert file_sha(f)==h
        raw=read(f);assert raw['source']==file_sha(INPUT/f.name) and not raw['GT_open_attempts']
        src={r['id']:r for r in read(INPUT/f.name)['probes']}
        results=[];acc=[]
        for rec in raw['records']:
            e=src[rec['id']];r=bank[rec['id']]
            a,b=np.asarray(e['probs'])[[0,4]]
            y=np.array(r['probabilities']['TEACHER_CROP'])
            d=(a-y)**2-(b-y)**2
            mu=d.mean()
            key=(r['target'],r['video'],r['query'])
            if key not in truth:truth[key]=load_eval_gt(gt_root(key[0]),*key[1:])
            gt=[box for _,box in truth[key].get(r['frame'],[])]
            bb=np.array(r['boxes'],float);bb[:,2:]+=bb[:,:2]
            actual=np.zeros(len(a))
            actual[list(matched_pairs(overlaps(bb,gt),list(range(len(a)))))]=1
            preds=[a,b,(a+b)/2];audit=[]
            for j,(m,prob) in enumerate(zip(rec['modes'],proposals(a,b,np.array(r['track_ids'])))):
                i=m['i']
                assert m['pi']==prob[i] and y[i]==m['observed_teacher']
                valid=prob>0
                forecast=d[valid] if j==2 else d[valid]/(len(a)*prob[valid])
                realised=d[i] if j==2 else d[i]/(len(a)*prob[i])
                bias=prob[valid]@forecast-mu
                if j<2:assert abs(bias)<1e-10
                audit.append([bias,prob[valid]@((forecast-mu)**2),realised-mu])
                preds.append(a+m['weight']*(b-a))
            z=np.array(preds)
            results.append((len(a),((z-y)**2).sum(1),((z-actual)**2).sum(1),abs(z.sum(1)-len(gt))))
            acc.append(audit)
        n=sum(r[0] for r in results)
        metrics=np.array([sum(r[k] for r in results)/(n if k<3 else len(results)) for k in (1,2,3)]).T
        errors=np.mean(acc,axis=0)
        for name,data in zip(FORECASTS,metrics):rows.append([p,name,len(results),n,*data])
        for name,v in zip(POLICIES,errors):checks.append([p,name,*v])
        all_results[p]=dict(forecasts=dict(zip(FORECASTS,metrics.tolist())),audit=dict(zip(POLICIES,errors.tolist())),lists=len(results),candidates=n)
    atomic_json(PUBLIC/'face_random_audit_20261201.json',dict(results=all_results,root=str(OUT),seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_random_audit_report_20261201.md').write_text('\n\n'.join([
        '# 真实封存视觉答复上的随机核查',
        '单列表单问、同一随机分位点、按帧顺序更新。CROP 全量答复只在独立诊断中用于算设计误差。下表按候选评价软教师和官方匹配的平方误差，另一列以完整列表的官方 GT 数评价人数。新增教师调用零。',
        table(['方向','混合或选题','列表','候选','教师 Brier','GT Brier','人数 MAE'],rows),
        table(['方向','核查设计','理论偏差','列表差值估计的均方误差','本次抽样平均偏差'],checks),
        '理论无偏只涉及对本列表冻结教师损失差的估计。真实教师仍会认错人，稀疏观测也有方差。这是探针池中按已知概率选择观察点的回放，付费时钟、列表密度与部署不同。不能把风险估计的改善计作跟踪或速度收益。[预注册](face_random_audit_protocol_20261201.md) · [机器结果](face_random_audit_20261201.json)'])+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['generate','report']);globals()[parser.parse_args().phase]()

