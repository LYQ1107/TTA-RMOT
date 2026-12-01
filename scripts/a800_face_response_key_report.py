"""Independently assess counterbalanced response codes after all measurements are sealed."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.a800_face_response_key import ROOT, MENU, PAIRS, read, file_sha, atomic_json, subset_metadata
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_measurement_tables import PUBLIC, table, ci
from scripts.a800_face_count_threshold_report import query_gt


def unit(arg):
    key,events,digest=arg
    d,v=key.split('/');t=PAIRS[d][1]
    f=ROOT/'measured'/d/(v+'.json');assert file_sha(f)==digest
    results=read(f);assert not results['gt'] and results['plan']==file_sha(ROOT/'plan.json')
    md=subset_metadata(t,v);y=truth(md,t,v)
    ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
    obs=np.array(md['videos'][v]['observations'])
    roi=MENU/'proposals'/d/v/'masks.npz'
    assert file_sha(roi)==read(roi.parent/'seal.json')['sha']
    with np.load(roi) as z:parent=z['a']
    rows=[];cost=Counter(wall=results['seconds'])
    for e,r in zip(events,results['records'],strict=True):
        a=e['action'];fi=a['frame_id'];ix=np.flatnonzero(obs[:,0]==fi);qi=ids[a['query_id']]
        jj=[obs[ix,1].tolist().index(i) for i in (a['track_id'],e['second'])]
        labels=y[qi,ix];sub=labels[jj];orig=parent[qi,ix];keep=orig[jj]
        np.testing.assert_array_equal(keep,e['keep'])
        gt=query_gt(t,v,a['query_id']).get(fi+int(t=='KITTI-V2'),[])
        assert len(gt)>=int(labels.sum())
        evaluation={}
        for method,values in dict(PARENT=expit(e['prior']),**r['values']).items():
            values=np.asarray(values);selected=orig.copy()
            selected[jj]=np.where(values==.5,keep,values>.5)
            added=selected & ~orig;deleted=orig & ~selected
            hit=int((selected & labels).sum());den=len(gt)+int(selected.sum())
            evaluation[method]=[float(((sub-values)**2).mean()),2*hit/den if den else 1.,
                        int((added&labels).sum()),int((deleted&labels).sum()),int((added&~labels).sum()),int((deleted&~labels).sum())]
        cells=[]
        for j,o in enumerate(r['observations']):
            b=bool(sub[j]);z0,z1,z2=[o[k]['d'] for k in ('original','plus','minus')]
            raw=[float(expit(z)) for z in (z0,z1,-z2,(z1-z2)/2)]
            cells.append(dict(person=j,truth=b,scores=raw,agreement=bool((z1>0)==(z2<0)),center=(z1+z2)/2,
                center_error=(r['bias']-(z1+z2)/2)**2,zero_error=((z1+z2)/2)**2))
            for k in ('original','plus','minus'):cost['tokens']+=o[k]['tokens'];cost['physical']+=1
        cost['forward']+=r['seconds'];cost['anchors']+=int(r['anchor'])
        rows.append(dict(metrics=evaluation,cells=cells,anchor=r['anchor']))
    return d,v,rows,cost


def main():
    sealed=read(ROOT/'before_GT.json');plan=read(ROOT/'plan.json')
    assert not sealed['gt'] and file_sha(ROOT/'plan.json')==sealed['plan']
    args=[(k,es,sealed['files'][str(ROOT/'measured'/(k+'.json'))]) for k,es in plan['units'].items()]
    with ProcessPoolExecutor(10) as pool:measures=list(pool.map(unit,args))
    report=[];quality=[];keydata={};gates={};physical=Counter();pairs={}
    for d,(_,t) in PAIRS.items():
        data=[u for u in measures if u[0]==d]
        events=[row for _,_,rows,_ in data for row in rows]
        fields=['brier','frame_f1','recovered_gt','lost_gt','new_fp','removed_fp']
        def metrics(arm):
            matrix=np.array([e['metrics'][arm] for e in events])
            return dict(zip(fields,[*matrix[:,:2].mean(0).tolist(),*matrix[:,2:].sum(0).astype(int).tolist()]))
        byarm={m:metrics(m) for m in events[0]['metrics']}
        grouped=defaultdict(lambda:np.zeros(3))
        for _,v,rows,_ in data:
            g=grouped[v.rsplit('_c',1)[0]]
            for row in rows:
                g[0]+=1;g[1:]+=np.subtract(row['metrics']['INTERLEAVED'][:2],row['metrics']['DIRECT'][:2])
        groups=np.stack(list(grouped.values()));diff=groups.sum(0)[1:]/len(events)
        interval=None
        if t!='KITTI-V2':
            ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            sums=groups[ix].sum(1);interval=np.quantile(sums[:,1:]/sums[:,:1],[.025,.975],axis=0).T.tolist()
        gates[d]=bool(diff[0]<0 and diff[1]>0);pairs[d]=dict(diff=diff.tolist(),ci=interval)
        costs=sum([c for *_,c in data],Counter());physical.update(costs)
        calls=len(events)
        for m,x in byarm.items():
            report.append([d,m,calls,calls*(0 if m=='PARENT' else 4 if m=='FOUR' else 2),x['brier'],x['frame_f1'],
                           *[x[f] for f in fields[2:]]])
        signs={}
        for j,role in enumerate(['原策略所问','同句随机他人']):
            cells=[r['cells'][j] for r in events];y=np.array([c['truth'] for c in cells],bool)
            ps=np.array([c['scores'] for c in cells]);ag=np.mean([c['agreement'] for c in cells])
            valid=[r['cells'][j] for r in events if not r['anchor']]
            series={}
            for k,method in enumerate(('原问','正码','反码还原','双码消偏')):
                p=ps[:,k];sen=float(np.mean(p[y]>.5)) if y.any() else None
                spec=float(np.mean(p[~y]<=.5)) if (~y).any() else None
                series[method]=dict(sensitivity=sen,specificity=spec,brier=float(((p-y)**2).mean()))
                quality.append([d,role,len(y),int(y.sum()),method,sen,spec,ag])
            signs[role]=dict(scores=series,agreement=float(ag),n=len(y),positive=int(y.sum()),
                  bias_rmse=float(np.sqrt(np.mean([c['center_error'] for c in valid]))) if valid else None,
                  zero_rmse=float(np.sqrt(np.mean([c['zero_error'] for c in valid]))) if valid else None)
        keydata[d]=dict(cost=dict(costs),metrics=byarm,quality=signs)
    target={t:all(gates[d] for d,(_,x) in PAIRS.items() if x==t) for _,t in PAIRS.values()}
    name='face_response_key_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(directions=keydata,paired=pairs,eligible=target,cost=dict(physical),
             receipt=file_sha(ROOT/'before_GT.json'),peaks=sealed['peaks'],cards=read(ROOT/'admission.json')['cards']))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 调换回答编码与分配两次真实核查',
        f'共抽取 {physical["physical"]//6} 个已购时刻的同句配对，完成 {physical["physical"]:,} 次原冻结教师实际样本前向。对每个受询人与同帧均匀抽中的另一人，分别实问原版、正码、反码。主对照的两个逻辑名额相同。按两方向同时改善 Brier 与整帧 F1 的扩展判据：'+ '，'.join(k+('通过' if ok else '未通过') for k,ok in target.items())+'。',
        table(['方向','递归减直接两问 Brier','95% CI','递归减直接两问名单 F1','95% CI'],[
               [d,r['diff'][0],ci(r['ci'][0] if r['ci'] else None),r['diff'][1],ci(r['ci'][1] if r['ci'] else None)] for d,r in pairs.items()]),
        table(['方向','观测规则','时刻','逻辑问数','两人 Brier','整帧名单 F1','恢复 GT','损失 GT','新增 FP','删除 FP'],report),
        table(['方向','候选','时刻','GT 阳性','提问','灵敏度','特异度','正反码硬答一致'],quality),
        table(['方向','候选','非校准帧：过去估计偏置 RMSE','固定零偏置 RMSE'],[[d,k,r['bias_rmse'],r['zero_rmse']] for d,dd in keydata.items() for k,r in dd['quality'].items()]),
        f'实测前向合计 {physical["forward"]:.2f} 秒、视觉 token {int(physical["tokens"]):,}，峰值分卡记录于 JSON。当前帧二人名单之外维持原严格父方法，父方法 14,038 个付费结果仍计入完整系统成本。各两问臂使用同一组已物理测量的回答，两种问法所用文字不同；同前向数与同端到端墙钟需分别检验。聚类以原视频为单位，KITTI 只给点估计。生成阶段 GT 打开零次，冻结与因果收据在独立 GT 评测前封存。属于开发集抽样帧，[机器表](face_response_key_20261201.json) · [事前协议](face_response_key_protocol_20261201.md)。'])+'\n')


if __name__=='__main__':main()
