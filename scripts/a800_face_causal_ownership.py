"""Find strictly past, unoccluded views of the actual identities on the paid candidate stream."""
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.a800_face_focal_crowding import OUT as CROWD,boxes,read,file_sha,atomic_json,generation_guard,subset_metadata,PUBLIC,table
OUT=CROWD.parent/'face_causal_ownership_20261201'
AGE={'KITTI-V2':20,'Dance':40,'SportsMOT':50}


def run(arg):
    name,h=arg;guard=generation_guard();src=Path(name);assert file_sha(src)==h
    original=read(src);p,v,tgt=(original[k] for k in ('pair','video','target'))
    md=subset_metadata(tgt,v);xy,frames=boxes(md,v);last={};calls=defaultdict(list)
    for r in original['rows']:calls[r['frame']].append(r)
    count=Counter();accepted=[]
    for t,entries in sorted(frames.items()):
        tids,ix=zip(*entries);at=xy[list(ix)]
        corners=np.maximum(0.,np.minimum(at[:,None,2:],at[None,:,2:])-np.maximum(at[:,None,:2],at[None,:,:2]))
        cover=corners.prod(2)/(at[:,2:]-at[:,:2]).prod(1)[:,None]
        np.fill_diagonal(cover,0);index={i:j for j,i in enumerate(tids)}
        for r in calls[t]:
            count['all']+=1;tr=r['track'];j=index[tr];fraction=cover[j].max()
            assert np.isclose(fraction,r['overlap'])
            if fraction<.25:continue
            count['crowded']+=1
            peer=min(tids[k] for k in np.flatnonzero(cover[j]==fraction))
            def recent(id_):
                previous=last.get(id_)
                return previous if previous is not None and 0<t-previous['frame']<=AGE[tgt] else None
            first,other=recent(tr),recent(peer)
            count['target_only_or_both']+=int(first is not None)
            if first is None or other is None:continue
            count['both']+=1
            accepted.append(dict(pair=p,video=v,target=tgt,frame=t,query=r['query'],track=tr,peer=peer,box=at[j].tolist(),
                peer_box=at[index[peer]].tolist(),last_target=first,last_peer=other))
        for k,i in enumerate(tids):
            if cover[k].max()==0:last[i]=dict(frame=t,box=at[k].tolist())
    assert count['all']==len(original['rows']) and not guard
    accepted.sort(key=lambda r:(r['frame'],r['query'],r['track']))
    folder=OUT/p;folder.mkdir(parents=True,exist_ok=True);f=folder/(v+'.json')
    atomic_json(f,dict(counts=count,physical_pairs=len({tuple(sorted((r['track'],r['peer']))) for r in accepted}),
        first=accepted[:1],source_sha=h,GT_open_attempts=0))
    return str(f),file_sha(f)


def main():
    source=CROWD/'before_GT.json';s=read(source);assert not s['GT_open_attempts']
    with ProcessPoolExecutor(6) as pool:files=dict(pool.map(run,s['files'].items()))
    totals=defaultdict(Counter);manifest=[]
    for f,h in sorted(files.items()):
        path=Path(f);assert file_sha(path)==h
        r=read(path);z=totals[path.parent.name];z.update(r['counts']);z.update(videos=len(r['first']),physical_pairs=r['physical_pairs'])
        manifest+=r['first']
    assert len(files)==148 and sum(c['all'] for c in totals.values())==14038
    f=OUT/'next_images.json';atomic_json(f,manifest);files[str(f)]=file_sha(f)
    atomic_json(OUT/'before_GT.json',dict(files=files,source=file_sha(source),GT_open_attempts=0))
    rows=[[p,*[c[k] for k in ('all','crowded','target_only_or_both','both','videos','physical_pairs')]] for p,c in sorted(totals.items())]
    atomic_json(PUBLIC/'face_causal_ownership_20261201.json',dict(totals=totals,root=str(OUT),source=file_sha(source),
        seal=file_sha(OUT/'before_GT.json'),manifest=file_sha(f),selected=len(manifest)))
    (PUBLIC/'face_causal_ownership_report_20261201.md').write_text('\n\n'.join(['# 实际付款中有多少次可追溯到两条无遮挡轨迹',
        table(['方向','全部问答','高交叠','目标有过去清晰图','两人都有','覆盖视频','物理对数（视频内去重）'],rows),
        '每个有覆盖的方向–视频单元固定第一个合格样本。时间先后按物理帧号核对，参考图都在过去两秒内。表中统计的是输入可用性。图割能否改善语义识别与之后的跟踪仍待独立验证。[固定规则](face_causal_ownership_protocol_20261201.md) · [清单位置与散列](face_causal_ownership_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':main()

