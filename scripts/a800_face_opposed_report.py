"""Official post-seal evaluation of two-sided evidence and its acquisition cost."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
from scripts.a800_face_opposed_exchange import (ROOT,EDGE,PRIOR,ARMS,MODES,PAIRS,cohort,master,
    verify,read,file_sha,atomic_json,subset_metadata,mask_from_seal,teacher_files)
from scripts.a800_face_identity_edge_report import visual_cost
from scripts.a800_face_binding_tracking_report import edits
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_shared_scene_report import KD,KD100,CONTROLS,PUBLIC,task,metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table


def audit(job):
    c,arm=job
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    d=ROOT/arm/p/v
    s=verify(d)
    md=subset_metadata(t,v)
    obs,gt=labels(md,t,v)
    base=mask_from_seal(d/'BASE',md)
    rr={}
    for m in MODES[1:]:
        new=mask_from_seal(d/m,md)
        rr[m]=edits(base,new,gt,True)
    src=EDGE/'RSI'/p/v
    parentmask=mask_from_seal(src/'LEARNED',md)
    rr['action_edits']=edits(parentmask,base,gt,True)
    vals=read(d/'nominations.json')
    complete=[r for r in vals if r['status']=='complete']
    matches={(int(f),int(tr)):i for i,(f,tr) in enumerate(obs)}
    pos=0
    for r in complete:
        q=r['key'][0]
        pos+=int(gt[q,matches[r['end'],r['add']]] and not gt[q,matches[r['end'],r['remove']]])
    if arm=='CONTROL':
        tok,peak,seconds=visual_cost(src,with_time=True)
    else:
        parent=EDGE/'PARENT'/p/v
        origin=PRIOR/'ORIGINAL'/p/v
        fallback=teacher_files(origin)[0] if (origin/'sealed.json').exists() else parent/'fresh/batches'
        actions=read(d/'actions.json')
        tok=peak=0
        seconds=0.
        from itertools import groupby
        for f,group in groupby(actions,key=lambda a:a['frame_id']):
            path=d/'fresh/batches'/(str(f)+'.json')
            b=read(path if path.exists() else fallback/(str(f)+'.json'))
            assert [(a['query_id'],a['track_id']) for a in group]==[(r['query_id'],r['track_id']) for r in b['reqs']]
            tok+=sum(b['tokens'])
            peak=max(peak,b['peak'])
            seconds+=b['seconds']
    return arm+'/'+p+'/'+v,dict(edits=rr,cost=s['cost'],metrics={k:s[k] for k in ('calls','wall','fit','adaptive_changes','changes',
        'completed','repeat_updates','repeat_weight','policy_weight','episodes')},proposed=len(vals),completed=len(complete),
        teacher_yesno=sum(r['observed'] for r in complete),gt_yesno_at_end=pos,visual_tokens=tok,peak=peak,teacher_seconds=seconds)


def report(scope,kind):
    arms=['CONTROL'] if kind=='control' else list(ARMS)
    if kind!='control':
        master(scope,arms)
    name=scope+'_'+'_'.join(arms)
    seal=ROOT/(name+'_seal.json')
    receipt=official_part(seal,ROOT/(name+'_official.json'))
    data=cohort(scope)
    with ProcessPoolExecutor(8) as pool:
        units=dict(pool.map(audit,[(c,a) for c in data for a in arms]))
    perf,detail,cost,changes,ci=[],[],[],[],[]
    main='CONTROL/ADAPT' if kind=='control' else 'FEEDBACK/ADAPT'
    per={}
    for p in PAIRS:
        vids=[c['evaluated_video'] for c in data if c['pair']==p]
        tasks={a+'/'+m:[task(ROOT/a/p/v,m) for v in vids] for a in arms for m in MODES}
        tasks['PARENT']=[task(EDGE/'RSI'/p/v,'LEARNED') for v in vids]
        for tag,k in CONTROLS.items():
            tasks['25_'+tag]=[task(KD/'units'/p/v,'FIXED4800_'+k+'_MATCH25') for v in vids]
            if tag!='POOLED':
                tasks['100_'+tag]=[task(KD100/'units'/p/v,'FIXED4800_'+k+'_FULL') for v in vids]
        results={m:metrics(ts) for m,ts in tasks.items()}
        h={k:z['HOTA'] for k,z in results.items()}
        assert abs(h['CONTROL/BASE']-h['PARENT'])<1e-10
        perf.append([p,len(vids),h['PARENT'],*[h[a+'/ADAPT'] for a in arms],h[main]-h['PARENT'],
                     h[main]-max(h['25_'+m] for m in CONTROLS),h[main]-h['100_SINGLE'],h[main]-h['100_FACE']])
        for a,ss in results.items():
            detail.append([p,a,*[ss[m] for m in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        for a in arms:
            us=[units[a+'/'+p+'/'+v] for v in vids]
            sums=Counter()
            for u in us:
                sums.update(u['metrics'])
                sums.update(u['cost'])
                sums.update({k:u[k] for k in ('proposed','teacher_yesno','gt_yesno_at_end','visual_tokens','teacher_seconds')})
            cost.append([p,a,*[sums[k] for k in ('calls','new_physical','borrowed_full_batch','restored','replay','visual_tokens',
                 'teacher_seconds','wall','fit','changes','proposed','completed','teacher_yesno','gt_yesno_at_end','adaptive_changes','repeat_updates')]])
            for m in (*MODES[1:],'action_edits'):
                changes.append([p,a,m,*np.sum([u['edits'][m] for u in us],axis=0).tolist()])
        pairs=[(a+'/'+m,a+'/BASE') for a in arms for m in MODES[1:]]+[(main,'PARENT')]
        if kind!='control':
            pairs+=[(main,'FIXED/ADAPT'),('FEEDBACK/BASE','PARENT'),(main,'FEEDBACK/HALF')]
        groups=sorted({v.rsplit('_c',1)[0] for v in vids})
        intervals={}
        if p not in ('C2','C5') and len(groups)>1:
            ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
            draws={}
            for m in {m for pair in pairs for m in pair}:
                raw=np.stack([sum(official([z]) for z in tasks[m] if z['video'].rsplit('_c',1)[0]==g) for g in groups])
                draws[m]=hota(raw[ix].sum(1))
            for a,b in pairs:
                intervals[a+' minus '+b]=np.percentile(draws[a]-draws[b],[2.5,97.5]).tolist()
                ci.append([p,len(groups),a,b,*intervals[a+' minus '+b]])
        per[p]=dict(metrics=results,intervals=intervals,original_video_groups=len(groups))
    mean=np.mean([r[2:] for r in perf],axis=0).tolist()
    delta=lambda p,a,b:per[p]['metrics'][a]['HOTA']-per[p]['metrics'][b]['HOTA']
    gate=None if kind=='control' else bool(np.mean([delta(p,main,'PARENT') for p in PAIRS])>0 and
                np.mean([delta(p,main,'FIXED/ADAPT') for p in PAIRS])>0 and max(delta(p,main,'PARENT') for p in ('C3','C4'))>0)
    out='face_opposed_'+scope+'_'+kind+'_20261201'
    atomic_json(PUBLIC/(out+'.json'),dict(units=units,directions=per,mean=mean,gate=gate,official=receipt,seal=file_sha(seal)))
    (PUBLIC/(out+'.md')).write_text('\n\n'.join(['# 连续跟踪中的整句核查与同人数交换',
        f'覆盖 {len(data)} 个方向–视频、{sum(units[arms[0]+"/"+c["pair"]+"/"+c["evaluated_video"]]["metrics"]["episodes"] for c in data)} 个视频–表达。六方向等权，{main} 较原强学生 {mean[-4]:+.3f} HOTA。新增选题臂的扩展门槛为 {gate if gate is not None else "本表为独立全量固定流"}。',
        table(['方向','视频','原强学生',*[a+' ADAPT' for a in arms],'主要差值','减最强同费 KD','减满费单框','减满费双视野'],perf+[['宏平均',len(data),*mean]]),
        table(['方向','选题/读出','HOTA','DetA','AssA','IDF1','IDSW'],detail),
        table(['方向','选题','逻辑问','新实测','整批复用','缓存命中','重放','视觉 token','含原费用的教师秒','本次各单元墙钟秒和','适应与输出秒','改变的问位','提出新对','完成','教师同意交换','末帧 GT 同意','递归改变提名','历史答案复核'],cost),
        table(['方向','选题','同流比较（action_edits 对原流）','换入 GT','换出 GT','新增未匹配','删除未匹配'],changes),
        table(['方向','原视频群','方法','对照','2.5%','97.5%'],ci),
        '同流比较逐表达、逐帧人数相等。不同选题会改变训练学生的全部后继预测及人数。GT 对提名的描述为完成两问时的末帧；它与教师的两个跨帧回答分别统计。官方评测先封存，按 TP 加权的充分统计量合并。二种计算路径的 HOTA 差异须小于 1e−9。全部数据为开发用验证集。Sports 按原视频而非片段聚类；先导只有一个有效原视频群时只提供点估计。没有在共享卡墙钟上申报冷启动加速。',
        '[预登记](face_opposed_exchange_protocol_20261201.md) · [逐视频与机器结果]('+out+'.json)'])+'\n')
    print(scope,kind,mean,gate,flush=True)


if __name__=='__main__':
    report(*sys.argv[1:3])
