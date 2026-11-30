"""Independently score the lifespan of a peripheral observation and its later focal checks."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_conditional_transfer import PUBLIC, subset_metadata, file_sha, read, atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_dual_question import OUT, jobs


def audit():
    master=read(OUT/'before_GT.json')
    groups=defaultdict(Counter)
    checks=[]
    for policy,c in jobs():
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        d=OUT/policy/p/v
        assert file_sha(d/'sealed.json')==master['units'][str(d)]
        s=read(d/'sealed.json')
        assert not s['GT_open_attempts'] and all(file_sha(d/f)==h for f,h in s['files'].items())
        md=subset_metadata(t,v)
        obs,y=labels(md,t,v)
        ids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        frames=md['videos'][v]['lines']
        official={int(row[0]):int(float(line.split(',')[0])) for row,line in zip(obs,frames)}
        true_frames={i:{f for f,gt in load_eval_gt(gt_root(t),v,expr).items() if gt} for expr,i in ids.items()}
        addr={tuple(x):j for j,x in enumerate(obs)}
        scans=defaultdict(list)
        answers=read(d/'actions.json')
        by_frame=defaultdict(list)
        for a in answers:
            by_frame[a['frame_id']].append(a)
        for f,batch in by_frame.items():
            info=read(d/'batches'/f'{f}.json')
            assert list(map(lambda a:a['key'],batch))==info['keys']
            for a,wide in zip(batch,info['wide']):
                if wide:
                    q=ids[a['query_id']]
                    for tr in info['tracks']:
                        scans[q,tr].append(f)
        masks={k:mask_from_seal(d/k,md) for k in ('LOCAL','GATE','RSI')}
        for base,new in (('LOCAL','GATE'),('GATE','RSI')):
            qx,jx=np.where(masks[base]!=masks[new])
            for q,j in zip(qx,jx):
                f,tr=map(int,obs[j])
                times=scans[q,tr]
                pos=np.searchsorted(times,f,side='right')-1
                assert pos>=0
                prior=times[pos]
                age=f-prior
                age_bin='same_frame' if age==0 else 'within_1s' if age<={'Dance':20,'KITTI-V2':10,'SportsMOT':25}[t] else 'over_1s'
                action='added' if masks[new][q,j] else 'removed'
                transition=str(int(official[prior] in true_frames[q]))+'→'+str(int(official[f] in true_frames[q]))
                result='corrected' if masks[new][q,j]==y[q,j] else 'broken'
                for bucket,kind in [(age_bin,'age'),(transition,'presence'),('all','all')]:
                    groups[(p,policy,new,kind,bucket,action)][result]+=1
        z=Counter()
        for a in read(d/'feedback.json'):
            j=addr[a['frame'],a['id']]
            actual=bool(y[a['q'],j])
            z['n']+=1
            z['teacher_matches_GT']+=int((a['y']>=.5)==actual)
            z['prior_local_matches_current_GT']+=int(bool(a['base'])==actual)
            z['prior_gate_matches_current_GT']+=int(bool(a['gate'])==actual)
        checks.append([p,policy,*[z[k] for k in ('n','teacher_matches_GT','prior_local_matches_current_GT','prior_gate_matches_current_GT')]])
    rows=[[*key,c['corrected'],c['broken']] for key,c in sorted(groups.items())]
    def compact(kind):
        agg=defaultdict(Counter)
        for (p,policy,new,k,b,act),counter in groups.items():
            if k==kind:agg[policy,new,b,act].update(counter)
        return [[*key,c['corrected'],c['broken'],c['corrected']-c['broken']] for key,c in sorted(agg.items())]
    atomic_json(PUBLIC/'face_scene_memory_20261201.json',dict(rows=rows,checks=checks,seal=file_sha(OUT/'before_GT.json')))
    header=['选题','读出','分组','动作','改对','改错','净改对']
    (PUBLIC/'face_scene_memory_report_20261201.md').write_text('\n\n'.join([
        '# 全景扫描在后续帧的收益与代价',
        '官方匹配仅用于事后评分。每次改动追溯到同一物理 ID 最近的一次同句扫描。下列计数按输出行汇总，六方向涉及三个物理视频。GATE 与 LOCAL 比，RSI 与 GATE 比。',
        table(header,compact('age')),table(header,compact('presence')),
        table(['方向','选题','后续核查','中央答与当前 GT 相符','此前局部与当前 GT 相符','此前门控与当前 GT 相符'],checks),
        '扫描时到当前帧的存在状态变化按官方 GT 统计。即便两帧都有目标，该物理人也可能不符合。中央复核的分布由选题机制决定。逐行净改对不能直接换算为 HOTA。[固定口径](face_scene_memory_protocol_20261201.md) · [逐方向数据](face_scene_memory_20261201.json)'])+'\n')


if __name__=='__main__':
    audit()

