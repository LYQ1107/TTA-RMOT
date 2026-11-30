"""Quantify the independent scene/focal trial on all six preregistered source/target settings."""
from pathlib import Path
import numpy as np
from scripts.a800_face_verified_gaze import OUT, jobs, READOUTS, POLICIES
from scripts.a800_face_shared_scene_report import task, metrics, KD, KD100, CONTROLS, COMPLETE
from scripts.a800_face_conditional_transfer import PUBLIC, subset_metadata, file_sha, read, atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels


def main(*,sports=False):
    if sports:
        from scripts.a800_face_verified_gaze_sports import OUT as root, jobs as selected_jobs
    else:
        root,selected_jobs=OUT,jobs
    experiment='face_verified_gaze_sports' if sports else 'face_verified_gaze'
    seal=read(root/'before_GT.json')
    assert read(root/'official_eval.json')['total_tasks']==len(selected_jobs())*len(READOUTS)
    rows=[];science=[];results={}
    for a,c in selected_jobs():
        p,v=c['pair'],c['evaluated_video']
        d=root/a/p/v
        assert file_sha(d/'sealed.json')==seal['units'][str(d)]
        receipt=read(d/'sealed.json')
        assert not receipt['GT_open_attempts']
        for f,h in receipt['files'].items():assert file_sha(d/f)==h
        old=metrics([task(COMPLETE/p/v,'VISUAL')])['HOTA']
        historic={}
        for tag,kind in CONTROLS.items():
            for label,control_root,part in [('match',KD,'MATCH25'),('full',KD100,'FULL')]:
                name='FIXED4800_'+kind+'_'+part
                historic[label+'/'+tag]=metrics([task(control_root/'units'/p/v,name)])['HOTA']
        matched=max(x for k,x in historic.items() if k.startswith('match'))
        full=max(x for k,x in historic.items() if k.startswith('full'))
        per={k:metrics([task(d,k)]) for k in READOUTS}
        hs=[x['HOTA'] for x in per.values()]
        rows.append([p,a,old,matched,full,*hs,hs[-1]-old,hs[-1]-matched,hs[-1]-full])
        md=subset_metadata(c['target'],v)
        _,truth=labels(md,c['target'],v)
        masks={k:mask_from_seal(d/k,md) for k in READOUTS}
        patterns={}
        for name,base in [('DROP','LOCAL'),('CERT','DROP'),('RSI','CERT')]:
            changed=masks[name]!=masks[base]
            better=int(np.sum(changed & (masks[name]==truth)))
            patterns[name]=[better,int(changed.sum())-better]
        cv=receipt['coverage'];checks=read(d/'feedback.json')
        science.append([p,a,v,cv['global_calls'],cv['focal_calls'],len(checks),cv['nominated'],cv['added'],
                        *patterns['DROP'],*patterns['CERT'],*patterns['RSI']])
        costs={k:receipt[k] for k in ('calls','new_calls','replayed','forward_seconds','seconds','images','visual_tokens','peak','GT_open_attempts')}
        results[p+'/'+a]=dict(metrics=per,controls=historic,original=old,video=v,coverage=cv,flips=patterns,cost=costs)
    for a in POLICIES:
        vals=[r[2:] for r in rows if r[1]==a];rows.append(['两向 Sports' if sports else '六向先导',a,*np.mean(vals,0).tolist()])
    atomic_json(PUBLIC/(experiment+'_20261201.json'),dict(cases=results,seal=file_sha(root/'before_GT.json'),root=str(root)))
    (PUBLIC/(experiment+'_report_20261201.md')).write_text('\n\n'.join([
        '# 场景提名经真实单人核查后的第二视频结果',
        ('首个不同比赛录像的 SportsMOT 片段。C3/C4 各两种真实选题。[补充注册](face_verified_gaze_sports_protocol_20261201.md)' if sports else
        '三域预先指定的第二个视频，六个跨域源方向，各两种选题。Sports c003 与先前 c001 属于同一比赛录像。另行报告不同比赛录像的结果。这些视频均属于已开发的官方验证集。'),
        table(['方向','选题','原固定视觉','普通同费最强','普通满费最强',*READOUTS,'RSI 减原视觉','RSI 减同费','RSI 减满费'],rows),
        table(['方向','选题','视频','全景','单人','独立复核','未证实提名行','经两次证据新增行','删改对','删改错','确认添加改对','确认添加改错','递归改对','递归改错'],science),
        '每行只计当次确实改变的名单，标签按同帧全候选一对一匹配。确认添加要求同一物理人于全景扫描后获得新的单人 Yes。递归改动相对同一动作流的 CERT。累计图数、token、前向秒数与拟合开销见机器文件；共享卡时间不能证明同机独占加速。每组预测封存后运行官方 TrackEval 的两条聚合路径一致。[固定方案与论文](face_verified_gaze_protocol_20261201.md) · [全量先导指标]('+experiment+'_20261201.json)'])+'\n')


if __name__=='__main__':
    import sys
    main(sports='--sports' in sys.argv[1:])

