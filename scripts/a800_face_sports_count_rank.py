"""GT-only matched-count versus matched-order counterfactuals after real ranks are sealed."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np

from scripts.a800_face_count_ceiling import OUT as RANK, VIS
from scripts.a800_face_count_gaze import PAIRS,read,file_sha,atomic_json,seal_mask
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_delayed_oracle import oracle_evaluate
from scripts.a800_face_membership_value import mask_from_seal,cases
from scripts.a800_face_shared_scene_report import task,PUBLIC
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_report import hota

OUT=RANK.parent/'face_sports_count_rank_20261201'
METHODS=('COUNT','RANK','BOTH')


def video(v):
    truth=Truth('SportsMOT',v)
    md=truth.md
    obs=truth.obs
    y=np.zeros((len(md['episodes']),len(obs)),bool)
    for q in range(len(y)):
        for f in truth.seq(q):
            frame=int(f-truth.offset)
            if frame in truth.ix:
                idx=truth.ix[frame]
                y[q,idx]=np.isin(obs[idx,1],list(truth.matches(q,frame)))
    assert len(truth.labels)==len(y)
    tasks=[]
    for pair in ('C3','C4'):
        d=OUT/pair/v;receipt=d/'sealed.json'
        if receipt.exists():
            tasks.extend(read(receipt)['tasks'])
            continue
        rankfile=RANK/'rank'/pair/v/'order.npy'
        assert file_sha(rankfile)==read(rankfile.parent/'sealed.json')['sha']
        order=np.load(rankfile,mmap_mode='r')
        mask=mask_from_seal(VIS/pair/v/'VISUAL',md)
        outputs={k:np.zeros_like(y) for k in METHODS}
        outputs['BOTH']=y
        c=Counter()
        for idx in truth.ix.values():
            label=y[:,idx];selected=mask[:,idx]
            k=selected.sum(1);g=label.sum(1)
            total=len(idx)
            ordered=np.argsort(-order[:,idx],axis=1,kind='stable')
            by_gt=np.argsort(-(order[:,idx]+(total*3+1)*label),axis=1,kind='stable')
            prefix=np.argsort(ordered,axis=1)
            assert np.array_equal(selected,prefix<k[:,None])
            outputs['COUNT'][:,idx]=prefix<g[:,None]
            outputs['RANK'][:,idx]=np.argsort(by_gt,axis=1)<k[:,None]
            current=(selected&label).sum(1)
            recoverable=np.minimum(k,g)-current
            c['max_swaps']+=int(recoverable.sum())
            c['frame_queries_needing_swap']+=int((recoverable>0).sum())
            c['frame_queries']+=len(g)
            c['wrong_count']+=int((k!=g).sum())
            sorted_gt=np.take_along_axis(label,ordered,axis=1)
            eligible=np.flatnonzero((k>0)&(k<total))
            c['boundary_swaps']+=int((~sorted_gt[eligible,k[eligible]-1]&sorted_gt[eligible,k[eligible]]).sum())
        assert outputs['RANK'].sum()==mask.sum() and outputs['COUNT'].sum()==y.sum()
        assert int((outputs['RANK']&y).sum()-(mask&y).sum())==c['max_swaps']
        unit=[]
        for name in METHODS:
            dest=d/name;dest.mkdir(parents=True,exist_ok=True)
            seal_mask(dest,md,outputs[name].ravel(),target='SportsMOT',model=PAIRS[pair][0],method='ORACLE_'+name,
                GT_open_attempts=len(truth.labels),status='SEALED_ORACLE_AFTER_GT',
                extra=dict(offline_oracle_uses_GT=True,source_generation_GT_open_attempts=0,rank_sha=file_sha(rankfile)))
            unit.append(dict(pair=pair,video=v,method='ORACLE_'+name,folder=str(dest)))
        atomic_json(receipt,dict(tasks=unit,diagnosis=dict(c),offline_oracle_uses_GT=True))
        tasks.extend(unit)
    return tasks


def official_sums(t):
    folder=Path(t['folder'])
    done=read(folder/'official_completion.json')
    f=folder/'results/pedestrian_detailed.csv'
    assert file_sha(f)==done['detailed_sha256']
    acc=np.zeros((2,19))
    with f.open() as stream:
        for row in csv.DictReader(stream):
            if row['seq']=='COMBINED':
                continue
            tp,fp,fn,ass=np.asarray([[float(row[f'{k}___{n}']) for n in range(5,100,5)] for k in ('HOTA_TP','HOTA_FP','HOTA_FN','AssA')])
            acc[0]+=tp*ass;acc[1]+=tp+fp+fn
    assert abs(hota(acc)-done['HOTA_unrounded'])<1e-7
    return acc


def main():
    seal=RANK/'before_GT.json'
    assert len(read(seal)['units'])==148 and all(file_sha(Path(f))==h for f,h in read(seal)['units'].items())
    vids=sorted({c['evaluated_video'] for c in cases() if c['pair']=='C3'})
    assert len(vids)==45
    with ProcessPoolExecutor(12) as pool:
        tasks=[t for ts in pool.map(video,vids) for t in ts]
    assert len(tasks)==270
    atomic_json(OUT/'oracle_manifest.json',dict(tasks=tasks,rank_seal=file_sha(seal),offline_oracle_uses_GT=True))
    with ProcessPoolExecutor(12) as pool:list(pool.map(oracle_evaluate,tasks,chunksize=1))
    labels,ids=np.unique([v.rsplit('_c',1)[0] for v in vids],return_inverse=True)
    weights=np.eye(len(labels))[np.random.RandomState(0).randint(len(labels),size=(2000,len(labels)))].sum(1)[:,ids]
    rows=[];cirows=[];ops=[];data={}
    for pair in ('C3','C4'):
        groups={'VISUAL':[task(VIS/pair/v,'VISUAL') for v in vids]}
        for key in METHODS:
            groups[key]=[task(OUT/pair/v,'ORACLE_'+key) for v in vids]
        m={k:full_metrics(t) for k,t in groups.items()}
        boots={}
        for key,ts in groups.items():
            s=np.stack([official_sums(t) for t in ts])
            assert abs(hota(s.sum(0))-m[key]['HOTA'])<1e-7
            boots[key]=hota(np.einsum('ij,jkl->ikl',weights,s))
            rows.append([pair,key,*[m[key][metric] for metric in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        terms={'人数':{'COUNT':1,'VISUAL':-1},'排序':{'RANK':1,'VISUAL':-1},
               '排序和人数':{'BOTH':1,'VISUAL':-1},'交互项':{'BOTH':1,'VISUAL':1,'COUNT':-1,'RANK':-1}}
        diffs={}
        for label,coeff in terms.items():
            diff=sum(w*m[k]['HOTA'] for k,w in coeff.items())
            lo,hi=np.percentile(sum(w*boots[k] for k,w in coeff.items()),[2.5,97.5])
            diffs[label]=[diff,lo,hi];cirows.append([pair,label,diff,lo,hi])
        c=Counter()
        for v in vids:c.update(read(OUT/pair/v/'sealed.json')['diagnosis'])
        ops.append([pair,c['frame_queries'],c['wrong_count'],c['frame_queries_needing_swap'],c['max_swaps'],c['boundary_swaps'],100*c['boundary_swaps']/max(1,c['max_swaps'])])
        data[pair]=dict(metrics=m,effects=diffs,diagnosis=dict(c))
    stem=PUBLIC/'face_sports_count_rank_20261201'
    atomic_json(stem.with_suffix('.json'),dict(results=data,oracle_manifest=file_sha(OUT/'oracle_manifest.json'),videos=vids,source_clusters=len(labels)))
    stem.with_suffix('.md').write_text('\n\n'.join(['# SportsMOT 上的成员识别与人数错误',
        '【ORACLE，仅诊断】两个方向分别覆盖 45 个视频、466 条表达序列，固定同一组候选。VISUAL 为实测；COUNT 只提供可匹配人数，RANK 只提供成员排序，BOTH 提供匹配集合。',table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','理想干预','HOTA 差','95%下限','95%上限'],cirows),
        table(['方向','有候选的帧–句','人数错','需换人的帧–句','等人数可换回成员','仅交换紧邻边界可换回','占比 %'],ops),
        f'区间按 {len(labels)} 个不同来源视频聚类，配对抽样 2,000 次，seed 0。成员匹配依 IoU≥0.5，结果以完整官方十九阈值 HOTA 计算。这些理想干预依赖真实标签，不能部署。交互为 BOTH−COUNT−RANK+VISUAL。',
        '[预注册](face_sports_count_rank_protocol_20261201.md) · [可达上界](face_count_ceiling_20261201.md)'])+'\n')
    print(rows,ops)


if __name__=='__main__':main()

