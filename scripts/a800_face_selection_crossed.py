"""Cross sealed causal rosters and paid evidence to locate the effect of changing gaze."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

from scripts.a800_face_survival_gaze import OUT as LIVE, POLICIES, PAIRS
from scripts.a800_face_track_allocation import live_masks, seal_mask, verify_predictions
from scripts.a800_face_entailment import subset_metadata, mask_from_seal, read, file_sha, atomic_json, generation_guard
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_identity_witness_report import aggregates

OUT=LIVE.parent/'face_selection_crossed_20261201'
NAME='face_selection_crossed_20261201'


def input_data(item):
    pair,video=item
    target=PAIRS[pair][1]
    md=subset_metadata(target,video)
    obs=np.asarray(md['videos'][video]['observations'])
    ids={x['expression_id']:i for i,x in enumerate(md['episodes'])}
    cols={}
    for tr in np.unique(obs[:,1]):
        idx=np.flatnonzero(obs[:,1]==tr)
        cols[int(tr)]=idx[np.argsort(obs[idx,0])]
    manifest=read(LIVE/'before_GT.json')['units']
    base={};paid={};data={}
    for name in POLICIES:
        p=LIVE/name/pair/video
        receipt=read(p/'sealed.json')
        assert receipt['gt']==0 and manifest[str(p)]==file_sha(p/'sealed.json')
        actions=p/'actions.json'
        assert receipt['files']['actions.json']==file_sha(actions)
        d=read(actions)
        assert all(max(r['causal_frames'])<=r['frame_id'] for r in d)
        m=defaultdict(list)
        for r in d:m[ids[r['query_id']],int(r['track_id'])].append((int(r['frame_id']),float(r['probability'])))
        paid[name]=m
        data[name]=d
        base[name]=mask_from_seal(p/'BASE',md)
    clocks=[[r['frame_id'] for r in d] for d in data.values()]
    assert all(x==clocks[0] for x in clocks)
    return md,obs,cols,base,paid,data


def generate(item):
    start=time.perf_counter();guard=generation_guard()
    pair,video=item;target=PAIRS[pair][1]
    md,obs,cols,base,paid,data=input_data(item)
    dest=OUT/'cross'/pair/video
    tasks=[];covers={};addresses={}
    for source in POLICIES:
        addresses[source]={(r['frame_id'],r['query_id'],r['track_id']) for r in data[source]}
        assert len(addresses[source])==len(data[source])
        for parent in POLICIES:
            masks,cover=live_masks(base[parent],obs,paid[source],cols)
            method=parent+'__'+source
            if source==parent:
                previous=LIVE/source/pair/video/'LAST'
                np.testing.assert_array_equal(masks['LAST'],mask_from_seal(previous,md))
                folder=previous
            else:
                folder=dest/method
                seal_mask(folder,md,masks['LAST'].ravel(),target=target,model=PAIRS[pair][0],method=method,GT_open_attempts=len(guard))
                verify_predictions(folder)
            tasks.append(dict(pair=pair,video=video,method=method,folder=str(folder),seal=file_sha(folder/'predictions_seal.json')))
            covers[source]=int(cover.sum())
    assert not guard
    delta={m:len(addresses[m]-addresses['ORIGINAL']) for m in POLICIES}
    dest.mkdir(parents=True,exist_ok=True)
    report=dict(tasks=tasks,covered=covers,replaced=delta,GT_open_attempts=len(guard),
                paid=len(data['ORIGINAL']),candidate_rows=int(base['ORIGINAL'].size),seconds=time.perf_counter()-start)
    atomic_json(dest/'sealed.json',report)
    return str(dest),file_sha(dest/'sealed.json'),tasks


def best_on_paid(base,truth,paid,obs,cols):
    """Find the exact minimum Hamming loss with fixed decisions between paid answers."""
    out=base.copy()
    for (q,t),events in paid.items():
        rows=cols[t]
        breaks=np.searchsorted(obs[rows,0],[f for f,_ in events])
        for a,b in zip(breaks,[*breaks[1:],len(rows)],strict=True):
            ix=rows[a:b];y=truth[q,ix]
            errors=(int(y.sum()),int((~y).sum()))
            e=min(errors)
            if e<int((base[q,ix]!=y).sum()):
                out[q,ix]=bool(errors[1]<errors[0])
    return out


def contract():
    base=np.array([[0,0,0,0,1,1]],bool)
    truth=np.array([[1,1,1,0,0,0]],bool)
    obs=np.column_stack((np.arange(6),np.ones(6,int)))
    cols={1:np.arange(6)}
    out=best_on_paid(base,truth,{(0,1):[(1,.3),(3,.9)]},obs,cols)
    np.testing.assert_equal(out,[[0,1,1,0,0,0]])


def errors(base,new,y):
    added=~base & new
    deleted=base & ~new
    return dict(recovered=int((added&y).sum()),lost=int((deleted&y).sum()),
                removed_fp=int((deleted&~y).sum()),new_fp=int((added&~y).sum()))


def oracle(item):
    from scripts.a800_face_proxy_risk import truth
    pair,video=item;target=PAIRS[pair][1]
    md,obs,cols,masters,paid,_=input_data(item)
    previous=OUT/'cross'/pair/video
    seal=read(previous/'sealed.json')
    assert read(OUT/'before_GT.json')['units'][str(previous)]==file_sha(previous/'sealed.json')
    by_method={t['method']:t for t in seal['tasks']}
    y=truth(md,target,video)
    base=masters['ORIGINAL']
    dest=OUT/'oracle'/pair/video;tasks=[];measures={}
    for source in POLICIES:
        method='ORIGINAL__'+source
        t=by_method[method]
        assert t['seal']==file_sha(Path(t['folder'])/'predictions_seal.json')
        actual=mask_from_seal(Path(t['folder']),md)
        opt=best_on_paid(base,y,paid[source],obs,cols)
        assert int((opt!=y).sum())<=int(min((actual!=y).sum(),(base!=y).sum()))
        method='ORACLE__'+source
        path=dest/method
        seal_mask(path,md,opt.ravel(),target=target,model=PAIRS[pair][0],method=method,GT_open_attempts=len(md['episodes']),
            status='SEALED_ORACLE_AFTER_GT',extra=dict(offline_oracle_uses_GT=True,truth_source='sealed per-query candidate GT matches'))
        tasks.append(dict(pair=pair,video=video,method=method,folder=str(path),seal=file_sha(path/'predictions_seal.json')))
        measures[source]=dict(actual=errors(base,actual,y),oracle=errors(base,opt,y))
    atomic_json(dest/'sealed.json',dict(source=file_sha(previous/'sealed.json'),tasks=tasks,errors=measures))
    return str(dest),file_sha(dest/'sealed.json'),tasks


def items():
    master=read(LIVE/'before_GT.json')
    return sorted((Path(s).parent.name,Path(s).name) for s in master['units'] if Path(s).parents[1].name=='ORIGINAL')


def batch(fn,name):
    contract();samples=items();assert len(samples)==12
    with ProcessPoolExecutor(8) as pool:done=list(pool.map(fn,samples))
    atomic_json(OUT/name,dict(units={k:h for k,h,_ in done},tasks=[t for _,_,ts in done for t in ts]))


def evaluate_oracle():
    from scripts.a800_face_delayed_oracle import oracle_evaluate
    m=read(OUT/'oracle_seal.json')
    assert all(file_sha(Path(k)/'sealed.json')==h for k,h in m['units'].items())
    with ProcessPoolExecutor(8) as pool:done=list(pool.map(oracle_evaluate,m['tasks']))
    atomic_json(OUT/'oracle_official.json',dict(source=file_sha(OUT/'oracle_seal.json'),official={d:file_sha(Path(d)/'official_completion.json') for d in done}))


def run():
    batch(generate,'before_GT.json')
    official_part(OUT/'before_GT.json',OUT/'official.json')
    batch(oracle,'oracle_seal.json')
    evaluate_oracle()
    report()


def report():
    fixed=read(OUT/'official.json');oracle=read(OUT/'oracle_official.json')
    assert fixed['seal']==file_sha(OUT/'before_GT.json') and oracle['source']==file_sha(OUT/'oracle_seal.json')
    masters=[read(OUT/k) for k in ('before_GT.json','oracle_seal.json')]
    rows=[];errs=[];results={};largest=0.
    for p in PAIRS:
        measures=defaultdict(lambda:defaultdict(Counter));cost=defaultdict(Counter);tasks=defaultdict(list)
        for _,v in (x for x in items() if x[0]==p):
            for source,master in zip(('cross','oracle'),masters,strict=True):
                d=OUT/source/p/v
                assert master['units'][str(d)]==file_sha(d/'sealed.json')
                s=read(d/'sealed.json')
                for t in s['tasks']:tasks[t['method']].append(t)
                if source=='cross':
                    for name in POLICIES:cost[name].update(covered=s['covered'][name],replaced=s['replaced'][name],
                                 paid=s['paid'],candidate_rows=s['candidate_rows'],seconds=s['seconds'])
                else:
                    for name,m in s['errors'].items():
                        for term,deltas in m.items():measures[name][term].update(deltas)
        metrics={m:full_metrics(ts) for m,ts in tasks.items()}
        for m,ts in tasks.items():
            difference=abs(metrics[m]['HOTA']-aggregates(ts));largest=max(largest,difference)
            assert difference<1e-7
        h={m:val['HOTA'] for m,val in metrics.items()}
        root=h['ORIGINAL__ORIGINAL']
        for n in POLICIES[1:]:
            direct=h['ORIGINAL__'+n]-root
            kernel=h[n+'__ORIGINAL']-root
            total=h[n+'__'+n]-root
            rows.append([p,n,root,total,direct,kernel,total-direct-kernel,h['ORACLE__'+n]-h['ORACLE__ORIGINAL']])
        for n in POLICIES:
            vals=measures[n]
            for arm,t in vals.items():
                net=t['recovered']+t['removed_fp']-t['lost']-t['new_fp']
                errs.append([p,n,arm,cost[n]['paid'],cost[n]['replaced'],cost[n]['covered']/cost[n]['candidate_rows'],
                             *[t[k] for k in ('recovered','lost','removed_fp','new_fp')],net])
        results[p]=dict(metrics=metrics,errors=measures,coverage=cost)
    byarm={n:np.mean([r[2:] for r in rows if r[1]==n],axis=0).tolist() for n in POLICIES[1:]}
    for n,values in byarm.items():rows.append(['六方向均值',n,*values])
    atomic_json(PUBLIC/(NAME+'.json'),dict(directions=results,rows=rows,maximum_recompute_error=largest,
                    manifest=file_sha(OUT/'before_GT.json'),oracle=file_sha(OUT/'oracle_seal.json'),new_teacher_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 真实选题与核名单的交叉回放',
        '既有 36 条真实流、12 个方向–视频、每臂 2,990 次已支付原教师回答。交叉回放中同一流的对角线逐候选复现部署成绩。跨流行同时有两条真实流的历史，供诊断使用。新教师调用为零。',
        table(['方向','选题','原 HOTA','实际总差','仅换答案','仅换核名单','交互','最优常数修正差'],rows),
        table(['方向','选题','修正','名额','原地址以外','首问后覆盖率','恢复正例','损失正例','删误选','增误选','净减成员错'],errs),
        f'最后一列的最优修正使用事后 GT，范围限真实付费地址及其后到下次刷新之前的观测。核和答案的交互包含过去的传播改变以及它与直接回填之间的关系。每种选择的真实和诊断预测均以官方 TrackEval 评价，独立复算误差 {largest:.3g}。用于生成的过程 GT 打开次数为零。固定候选与官方开发集设置一致。[预注册](face_selection_crossed_protocol_20261201.md) · [机器表](face_selection_crossed_20261201.json)'
    ])+'\n')


if __name__=='__main__':run()
