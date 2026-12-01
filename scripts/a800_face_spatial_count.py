"""Measure candidate-list information from two disjoint regional counts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.a800_face_dance_early_presence import OUT as DANCE
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_novel_live import OUT as LIVE
from scripts.a800_face_roster_choice import margin_bank, mask_from_seal, metadata
from scripts.a800_face_track_allocation import PAIRS, atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_spatial_count_20261202'
OUT=LIVE.parent/NAME
SCHEDULES=('TARGETED_LOCAL','UNIFORM_LOCAL')
MODES=('GLOBAL','SPATIAL','RANDOM')


def split(tracks,x,keys):
    n=len(tracks)//2
    spatial=np.lexsort((tracks,x))[:n]
    random=np.lexsort((tracks,np.asarray(keys,dtype=np.uint64)))[:n]
    masks=np.zeros((2,len(tracks)),dtype=bool)
    masks[0,spatial]=True
    masks[1,random]=True
    return masks


def arrange(paid,observations,centers,margin,queries):
    frames=defaultdict(list)
    for i,(f,_) in enumerate(observations):
        frames[int(f)].append(i)
    lists=[]
    excluded=0
    for frame,expr in sorted({(a['frame'],a['query']) for a in paid}):
        indices=np.asarray(frames[frame],dtype=int)
        if len(indices)<4:
            excluded+=1
            continue
        q=queries[expr]
        order=np.lexsort((observations[indices,1],-margin[q,indices]))
        indices=indices[order]
        tracks=observations[indices,1]
        hashes=[int.from_bytes(sha256(f'0/{frame}/{tr}'.encode()).digest()[:8],'big') for tr in tracks]
        spatial,random=split(tracks,centers[indices],hashes)
        lists.append([frame,expr,q,indices.tolist(),spatial.tolist(),random.tolist()])
    return lists,excluded


def adopted():
    info=read(PUBLIC/'face_team_six_direction_20261202.json')['six_direction_sources']
    live=read(PUBLIC/'face_dance_early_presence_20261202.json')
    f=DANCE/'before_GT.json'
    doc=read(f)
    assert live['seal']==file_sha(f) and not doc['gt'] and all(live['gate'].values())
    parents={(d,a['video']):a for d,rows in info.items() if PAIRS[d][1]!='Dance' for a in rows}
    parents.update({(a['pair'],a['video']):a for a in doc['tasks'] if a['method']=='AFFIRMATIVE'})
    assert len(parents)==148
    return parents


def generation_unit(args):
    guard=generation_guard()
    name,pin,parent=args
    file=Path(name)/'sealed.json'
    assert file_sha(file)==pin
    r=read(file)
    assert not r['GT_open_attempts']
    d,v=file.parts[-3:-1]
    model,target=PAIRS[d]
    result={}
    if r['changes']:
        md=subset_metadata(target,v)
        data=md['videos'][v]
        obs=np.asarray(data['observations'],dtype=int)
        boxes=np.array([x.split(',')[2:6] for x in data['lines']],dtype=float)
        centers=boxes[:,0]+boxes[:,2]*.5
        master=margin_bank(target,model)
        group=[q for q in metadata(target)['episodes'] if q['video_id']==v]
        queries={q['expression_id']:i for i,q in enumerate(md['episodes'])}
        assert [q['expression_id'] for q in group]==list(queries)
        native=np.stack([master[q['start']:q['stop']] for q in group])
        cut=int((obs[:,0].min()+obs[:,0].max())//2)
        prefix=obs[:,0]<=cut
        assert prefix[:prefix.sum()].all()
        for arm in SCHEDULES:
            paid=r['changes'][arm]['actions']
            lists,excluded=arrange(paid,obs,centers,native,queries)
            pre,_=arrange([a for a in paid if a['frame']<=cut],obs[prefix],centers[prefix],native[:,prefix],queries)
            assert pre==[a for a in lists if a[0]<=cut]
            result[arm]=dict(lists=lists,excluded=excluded,slots=len(paid))
    dest=OUT/d/(v+'.json')
    assert not guard and d==parent['pair'] and v==parent['video']
    atomic_json(dest,dict(pair=d,video=v,adopted=parent,adopted_sha=file_sha(Path(parent['folder'])/'predictions_seal.json'),
                           parent=name,parent_sha=pin,rows=result,GT_open_attempts=0))
    return str(dest),file_sha(dest)


def generate():
    guard=generation_guard()
    source=LIVE/'before_GT.json'
    meta=read(source)
    assert not meta['gt'] and meta['episodes']==3506
    at=perf_counter()
    parents=adopted()
    args=[(p,h,parents[tuple(Path(p).parts[-2:])]) for p,h in meta['units'].items()]
    with ProcessPoolExecutor(10) as pool:
        result=dict(pool.map(generation_unit,args))
    assert not guard and len(result)==148
    atomic_json(OUT/'before_GT.json',dict(units=result,input=file_sha(source),GT_open_attempts=0,wall=perf_counter()-at))
    print('count plans sealed for 148 direction-videos; generation opened zero GT',flush=True)


def hit_count(labels,group):
    n=int(labels.sum())
    if group is None:
        return int(labels[:n].sum())
    return sum(int(local[:local.sum()].sum()) for local in (labels[group],labels[~group]))


def score_unit(item):
    from scripts.a800_face_proxy_risk import truth

    path,pin=item
    assert file_sha(Path(path))==pin
    row=read(Path(path))
    d,v=row['pair'],row['video']
    stats={}
    if row['rows']:
        target=PAIRS[d][1]
        md=subset_metadata(target,v)
        gt=truth(md,target,v)
        official=Path(row['adopted']['folder'])
        assert file_sha(official/'predictions_seal.json')==row['adopted_sha']
        mask=mask_from_seal(official,md)
        for arm,z in row['rows'].items():
            tally=Counter(slots=z['slots'],excluded=z['excluded'])
            for _,_,q,indices,spatial,random in z['lists']:
                labels=gt[q,indices]
                n=int(labels.sum())
                tally.update(lists=1,positive_lists=int(n>0),truth=n,
                             abs_error=abs(int(mask[q,indices].sum())-n))
                for mode,group in zip(MODES,(None,np.asarray(spatial),np.asarray(random)),strict=True):
                    hit=hit_count(labels,group)
                    tally.update({mode+'_hits':hit,mode+'_f1_sum':hit/n if n else 0})
            stats[arm]=tally
    return d,v,stats


def evaluate():
    pre=OUT/'before_GT.json'
    receipt=read(pre)
    assert not receipt['GT_open_attempts'] and receipt['input']==file_sha(LIVE/'before_GT.json')
    at=perf_counter()
    with ProcessPoolExecutor(10) as pool:
        rows=list(pool.map(score_unit,receipt['units'].items()))
    combined=defaultdict(Counter)
    for d,v,stats in rows:
        for a,q in stats.items():
            combined[d,a].update(q)
    results=[]
    for (d,a),z in sorted(combined.items()):
        assert z['positive_lists'] and all(z[m+'_hits']<=z['truth'] for m in MODES)
        f1=[z[m+'_f1_sum']/z['positive_lists'] for m in MODES]
        f1_all=[(z[m+'_f1_sum']+z['lists']-z['positive_lists'])/z['lists'] for m in MODES]
        hits=[z[m+'_hits'] for m in MODES]
        results.append([d,a,z['slots'],z['lists'],z['excluded'],z['positive_lists'],z['truth'],
                        z['abs_error']/z['lists'],*f1,*f1_all,*hits,f1[1]-f1[0],f1[1]-f1[2]])
    targets=[z[-2:] for z in results if z[1]=='TARGETED_LOCAL']
    assert len(targets)==6
    means=np.mean(targets,axis=0)
    positive=sum(min(z)>0 for z in targets)
    passed=bool(means[0]>=.05 and means[1]>=.02 and positive>=4)
    columns=['方向','提问分配','槽数','列表数','排除','有目标列表','匹配真行','当前名单数量MAE',
             '有目标GLOBAL F1','有目标SPATIAL F1','有目标RANDOM F1','全GLOBAL F1','全SPATIAL F1','全RANDOM F1',
             'GLOBAL命中','SPATIAL命中','RANDOM命中','有目标SPATIAL−GLOBAL','有目标SPATIAL−RANDOM']
    stats=dict(columns=columns,rows=results,by_video=rows,hash=file_sha(pre),n_both_positive=positive,
               mean_delta=means.tolist(),passed=passed,GT_open_attempts_generation=0,
               generation_seconds=receipt['wall'],evaluation_seconds=perf_counter()-at)
    atomic_json(PUBLIC/(NAME+'.json'),stats)
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 一样的人数，知道每个区域的人数能否选对更多人',
        f'独立 ORACLE 诊断。主分配六向等权相对全局 {means[0]:+.4f}、相对随机分区 {means[1]:+.4f}，'
        f'{positive}/6 同时为正。事先固定的晋升门槛{"达到" if passed else "未达到"}。',
        '候选数小于四的列表排除。其余按当前像面横坐标和固定打散分成同大小的左右半组。'
        '独立离线评测为三臂提供真实计数，总输出人数相同。按冻结源 margin 逐区域选人。'
        '同一组名下重复帧–句子去除，输出前缀逐行等价。当前真实采用的掩码数量误差单列作背景。',
        table(columns,results),
        '对固定匹配标签，每个臂的排序误选就是匹配真行减对应命中数。有目标列表按列表等权。'
        '这里多取一份区域人数信息，所有成绩都属于诊断，不是等预算教师实测或正式 HOTA。生成 GT 打开、训练、GPU 和 VLM 调用均为 0。',
        '[登记及参考论文](face_spatial_count_protocol_20261202.md) · [逐录像机器表](face_spatial_count_20261202.json)',
    ])+'\n')
    print('regional deltas, strict wins and pass:',means,positive,passed,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
