"""Bound switching among sealed, officially evaluated prediction policies."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts import a800_face_dance_roster_ceiling as ratio
from scripts import a800_face_formal_reader_crossed as study
from scripts.a800_face_measurement_tables import table

NAME='face_formal_policy_ceiling_20261204'
PUBLIC=study.run.PUBLIC
PROTOCOL=PUBLIC/(NAME+'_PROTOCOL.md')
HISTORIC=PUBLIC/'face_route1_fair_synthesis_20261202.json'
MENU=tuple(f'{a}_HOLD' for a in study.POLICIES)+('WIDE',)
read,write,sha,pinned,verified=study.read,study.write,study.sha,study.pinned,study.verified


def collect(job):
    signature, query_counts, local_metrics = job
    row=verified(signature)
    assert not row['GT_open_attempts']
    key=row['key']
    stats={}
    receipts={}
    for name in MENU:
        task=row['tasks'][name]
        data,receipt=ratio.matrices(task,row['pins'][name],expected_sequences=query_counts[key])
        if Path(receipt[0]).is_relative_to(study.OUT):
            assert local_metrics[receipt[0]]==receipt[1]
        receipts[receipt[0]]=receipt[1]
        stats[name]=data
    queries=sorted(stats[MENU[0]])
    assert all(sorted(x)==queries for x in stats.values())
    return key,np.stack([[stats[arm][q] for arm in MENU] for q in queries]),receipts


def envelope(videos, queries, arms):
    videos, queries = videos[:,:len(arms)],queries[:,:len(arms)]
    def best_local(data):
        local=np.sqrt(data[:,:,0]/np.maximum(data[:,:,1],1)).mean(2)
        chosen=np.argmax(local,axis=1)
        return ratio.hota(data[np.arange(len(data)),chosen].sum(0)),chosen
    witness,choice=best_local(videos)
    query_witness,_=best_local(queries)
    vid, selected=ratio.maximise(videos)
    per_query,_=ratio.maximise(queries)
    a,b=ratio.hota(vid),ratio.hota(per_query)
    assert witness<=a+1e-9 and a<=b+1e-9 and query_witness<=b+1e-9
    return dict(witness=witness,video_bound=a,query_witness=query_witness,query_bound=b,
                selected_videos={arms[k]:v for k,v in Counter(choice).items()},
                selected_video_alpha={arms[k]:v for k,v in Counter(selected.ravel()).items()})


def main():
    ratio.contract()
    predictions=study.OUT/'before_GT.json'
    receipt=study.OUT/'official_receipts.json'
    study_report=PUBLIC/(study.NAME+'.json')
    seal=read(predictions)
    official=read(receipt)
    report=read(study_report)
    assert not seal['GT_open_attempts'] and len(seal['units'])==148
    assert official['predictions']==sha(predictions) and official['exact_recompute_error']==0
    assert report['scores']['receipt']==sha(receipt)
    counts={k:u['pin']['queries'] for k,u in study.pilot.inputs().items()}
    assert sum(counts.values())==3506
    with ProcessPoolExecutor(8) as pool:
        rows=list(pool.map(collect,((x,counts,official['files']) for x in seal['units'].items())))
    history=read(HISTORIC)['results']['F25']
    old={d:history[d]['full']['SINGLE_SOFT_KD']['HOTA'] for d in history}
    result={}
    proof={}
    for key,_,sources in rows:
        proof.update(sources)
    for d in old:
        group=[array for key,array,_ in rows if key.startswith(d+'/')]
        videos=np.stack([a.sum(0) for a in group])
        for i,m in enumerate(MENU):
            point=ratio.hota(videos[:,i].sum(0))
            assert abs(point-report['scores']['metrics']['native'][d][m]['HOTA'])<1e-7
        queries=np.concatenate(group)
        result[d]={label:envelope(videos,queries,arms) for label,arms in
                   (('four',MENU[:-1]),('with_wide',MENU))}
    macro={label:{k:float(np.mean([v[label][k] for v in result.values()])) for k in
                  ('witness','video_bound','query_witness','query_bound')} for label in ('four','with_wide')}
    reference=float(np.mean(list(old.values())))
    threshold=reference+15
    dest=PUBLIC/(NAME+'.json')
    write(dest,dict(source=pinned(study_report),official=pinned(receipt),prior=pinned(HISTORIC),
                    protocol=pinned(PROTOCOL),receipts=proof,directions=result,macro=macro,
                    reference=reference,threshold=threshold))
    lines=[]
    for d,proposals in (*result.items(),('六向宏',macro)):
        standard=old.get(d,reference)
        for label,x in proposals.items():
            lines.append([d,label,standard,x['witness'],x['video_bound'],x['query_witness'],x['query_bound'],
                          x['video_bound']-standard,standard+15-x['video_bound']])
    doc=['# 只切换已测预测臂的容量',
         '标记为 ORACLE。本表从已有官方独立序列和 19 个 IoU 阈值的充分统计精确计算。'
         '按视频取该段最高 HOTA 是可行离线见证。两个上界允许在不同 IoU 阈值重新选择。'
         '逐查询见证是查看上界后补算的诊断，为整条表达固定一臂，按该表达的局部 HOTA 选择。',
         table(['方向','选项集','历史满额单框','逐视频见证','逐视频上界','逐查询见证','逐查询上界','视频上界距基线','视频上界距 +15'],lines),
         f'[登记]({PROTOCOL.name}) · [逐项 SHA]({dest.name})']
    dest.with_suffix('.md').write_text('\n\n'.join(doc)+'\n')
    print('FORMAL POLICY CEILINGS',macro,threshold,flush=True)


if __name__=='__main__':
    main()
