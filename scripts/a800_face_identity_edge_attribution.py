"""Where did changed decisions land after changing the foveal questions? Offline only."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scripts.a800_face_identity_edge import OUT,PAIRS,cases,read,file_sha,atomic_json
from scripts.a800_face_set_online import mask_from_seal
from scripts.a800_face_delayed_diagnose import Truth
from scripts.a800_face_shared_scene_report import PUBLIC,task
from scripts.a800_face_measurement_tables import table

GROUPS=('both','new_only','parent_only','track_other_query','query_other_track','neither')
NAME='face_identity_edge_attribution_20261201'


def video(group):
    c=group[0]
    v=c['evaluated_video']
    truth=Truth(c['target'],v)
    obs=truth.obs
    ids,tr=np.unique(obs[:,1],return_inverse=True)
    nq=len(truth.md['episodes'])
    query={q['expression_id']:i for i,q in enumerate(truth.md['episodes'])}
    track={int(t):i for i,t in enumerate(ids)}
    later=int(obs[:,0].max())+1
    def first(rows):
        fst=np.full((nq,len(ids)),later,dtype=np.int32)
        for a in rows:
            q,j=query[a['query_id']],track[a['track_id']]
            fst[q,j]=min(fst[q,j],a['frame_id'])
        return fst
    ground={}
    def label(i,f,t):
        key=(i,f)
        if key not in ground:
            ground[key]=set(truth.matches(i,f)) if truth.seq(i).get(int(f+truth.offset)) else set()
        return t in ground[key]
    result={}
    for item in group:
        p=item['pair']
        new=OUT/'RSI'/p/v
        old=OUT/'PARENT'/p/v
        ref=read(old/'sealed.json')
        parent=mask_from_seal(Path(task(old,'BASE')['folder']),truth.md)
        base=mask_from_seal(new/'BASE',truth.md)
        final=mask_from_seal(new/'LEARNED',truth.md)
        journals=[read(Path(ref.get('reference',old))/'actions.json'),read(new/'actions.json')]
        a,b=map(first,journals)
        bought=defaultdict(Counter)
        per_frame=[]
        for journal in journals:
            groups=defaultdict(dict)
            for r in journal:
                groups[r['frame_id']][(query[r['query_id']],r['track_id'])]=r
            per_frame.append(groups)
        for f,old_rows in per_frame[0].items():
            new_rows=per_frame[1][f]
            same=old_rows.keys() & new_rows.keys()
            remaining=[sorted(set(rows)-same) for rows in (old_rows,new_rows)]
            purchases=[[],[]]
            for side in (0,1):
                purchases[side].extend(('same_stimulus',k) for k in sorted(same))
            for q in sorted({k[0] for keys in remaining for k in keys}):
                by_query=[[k for k in keys if k[0]==q] for keys in remaining]
                num=min(map(len,by_query))
                for side,keys in enumerate(by_query):
                    purchases[side].extend(('same_query_other_id' if idx<num else 'other_query',k) for idx,k in enumerate(keys))
            for side,rows in enumerate((old_rows,new_rows)):
                assert len(purchases[side])==len(rows)
                for group,(q,tr_id) in purchases[side]:
                    tag=('old/' if side==0 else 'new/')+group
                    ok=int(label(q,f,tr_id))
                    yes=int(rows[q,tr_id]['probability']>.5)
                    bought[tag].update(n=1,GT_positive=ok,teacher_yes=yes,correct=int(yes==ok))
        for g in ('same_stimulus','same_query_other_id','other_query'):
            assert bought['old/'+g]['n']==bought['new/'+g]['n']
        first_track=np.minimum(a.min(0),b.min(0))
        first_query=np.minimum(a.min(1),b.min(1))
        outcomes={}
        for stage,left,right in [('acquisition',parent,base),('readout',base,final),('joint',parent,final)]:
            rows,j=np.nonzero(left!=right)
            f,t=obs[j].T
            k=tr[j]
            old_paid=a[rows,k]<=f
            new_paid=b[rows,k]<=f
            groups=np.select([old_paid&new_paid,new_paid,old_paid,first_track[k]<=f,first_query[rows]<=f],
                             [0,1,2,3,4],default=5)
            y=np.fromiter((label(int(q),int(fr),int(tid)) for q,fr,tid in zip(rows,f,t)),bool,count=len(j))
            add=right[rows,j]
            # Column order is recovered, lost, removed false, new false.
            code=np.select([add&y,~add&y,~add&~y],[0,1,2],default=3)
            counted=np.bincount(4*groups+code,minlength=4*len(GROUPS)).reshape(-1,4)
            assert counted.sum()==len(j)
            outcomes[stage]=counted.tolist()
        net=lambda stage:int(np.sum(np.asarray(outcomes[stage]) @ np.array([1,-1,1,-1])))
        assert net('joint')==net('acquisition')+net('readout')
        outcomes['purchases']={k:dict(vals) for k,vals in bought.items()}
        result[p+'/'+v]=outcomes
    return result


def main():
    master=read(OUT/'full_before_eval.json')
    parent=read(OUT/'parent_before_eval.json')
    assert all(file_sha(Path(d)/'sealed.json')==h for m in (master,parent) for d,h in m['units'].items())
    groups=defaultdict(list)
    for c in cases():
        groups[c['target'],c['evaluated_video']].append(c)
    units={}
    with ProcessPoolExecutor(12) as pool:
        for batch in pool.map(video,groups.values()):
            units.update(batch)
    rows=[]
    buyers=[]
    summary=[]
    for p in PAIRS:
        summed=defaultdict(Counter)
        for key,unit in units.items():
            if key.startswith(p+'/'):
                for label,c in unit['purchases'].items():
                    summed[label].update(c)
        for g in ('same_stimulus','same_query_other_id','other_query'):
            old,new=summed['old/'+g],summed['new/'+g]
            buyers.append([p,g,new['n'],old['GT_positive'],new['GT_positive'],old['teacher_yes'],new['teacher_yes'],old['correct'],new['correct']])
        for stage in ('acquisition','readout','joint'):
            matrix=np.sum([u[stage] for key,u in units.items() if key.startswith(p+'/')],axis=0)
            gain=matrix @ np.array([1,-1,1,-1])
            summary.append([p,stage,int(gain[:3].sum()),int(gain[3:].sum()),int(gain.sum()),int(matrix.sum())])
            rows.extend([p,stage,g,*map(int,v),int(net)] for g,v,net in zip(GROUPS,matrix,gain))
    atomic_json(PUBLIC/(NAME+'.json'),dict(groups=GROUPS,summary=summary,purchases=buyers,units=units,seal=file_sha(OUT/'full_before_eval.json')))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(['# 改变中央凹注视以后，谁的成员决定真的改善',
        table(['方向','改变环节','任一流问过该对的净正确行','两流均未问过该对的净正确行','净正确行','改动行'],summary),
        'acquisition 保持原视觉读出，只换问答流；readout 在同一新问答流上换读出；joint 为两次结果的端点差。后者的全体净正确行逐单元等于前两者之和。跟踪 HOTA 还依赖 IoU、身份连续性、误检与目标数量。',
        '实际发问再按帧拆开：先匹配同句同 ID，其次在同句内按 ID 升序配对，再将剩余数给换句。两臂每类名额数严格相等。该拆分是见到先导结果后的描述，不能将策略差独立归因于换句或换人。',
        table(['方向','付费变化','名额','旧真目标','新真目标','旧答Yes','新答Yes','旧答正确','新答正确'],buyers),
        table(['方向','环节','截至此帧的真实观察','恢复正例','错删正例','删除误选','新增误选','净正确行'],rows),
        'both/new_only/parent_only 指同一句和同一 ID；其余三类互斥，分别为该 ID 曾为别句付费、仅该句已在别人处付费、二者皆无。每个改变行只计一次。风险集受选题本身影响，组内差值只作描述。',
        '[计算约定](face_identity_edge_attribution_plan_20261201.md) · [逐视频数据与 SHA](face_identity_edge_attribution_20261201.json)'])+'\n')


if __name__=='__main__':
    main()
