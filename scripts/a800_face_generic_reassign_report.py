"""Separate the value of old generic supervision from newly acquired specific answers."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from scripts.a800_face_generic_reassign import DIRECTIONS, EDGE, MODES, OUT, PAIRS, PRIOR, SCOPE
from scripts.a800_face_full_budget_fixed4800 import OUT as KD100
from scripts.a800_face_local_evidence_report import intervals
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_predicate_ceiling import predicate
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_roster_choice import mask_from_seal
from scripts.a800_face_shared_scene_report import CONTROLS, KD, metrics, task
from scripts.a800_face_stream25_report import official
from scripts.a800_face_track_allocation import atomic_json, cohort, file_sha, read, subset_metadata

NAME='face_generic_reassign_20261201'


def evaluate():
    src=OUT/'before_GT.json'
    g,e=read(src),read(OUT/'official.json')
    assert g['gt']==0 and e['seal']==file_sha(src) and g['panel']==90 and g['total_calls']==7264
    records=defaultdict(dict)
    cost=defaultdict(Counter)
    labels=defaultdict(Counter)
    audit=defaultdict(Counter)
    reproduction=defaultdict(Counter)
    work={(x['pair'],x['evaluated_video']):x for x in cohort('full')}
    for p,h in g['units'].items():
        path=Path(p)
        assert file_sha(path/'sealed.json')==h
        z=read(path/'sealed.json')
        d,v,mode=path.parent.name,path.name,path.parent.parent.name
        assert z['gt']==0 and all(file_sha(path/f)==digest for f,digest in z['files'].items())
        for u in z['tasks']:
            assert file_sha(Path(u['folder'])/'predictions_seal.json')==z['pins'][u['method']]
        k=(d,mode)
        cost[k].update(z['cost'])
        # Peak is neither a per-video average nor a sum.
        old_peak=max(0,cost[k]['peak']-z['cost']['peak'])
        cost[k]['peak']=max(old_peak,z['cost']['peak'])
        cost[k].update(retained=z['retained'],generic=z['generic'],replaced=z['replaced'],stream=z['wall'])
        assert z['retained']==z['cost']['calls']-(z['generic'] if mode=='DROP' else 0)
        records[d][v]=dict(records[d].get(v,{}),**{t['method']:t for t in z['tasks']})
        if mode=='KEEP':
            path_old=EDGE/'RSI'/d/v/'actions.json'
            assert file_sha(path_old)==z['old']
            reference=read(path_old)
            fresh=read(path/'actions.json')
            key=('frame_id','query_id','track_id','view')
            different=sum(tuple(a[k] for k in key)!=tuple(b[k] for k in key)
                          for a,b in zip(fresh,reference,strict=True))
            asks=sum(a['key']!=b['key'] for a,b in zip(fresh,reference,strict=True))
            pairwise=max((abs(a['probability']-b['probability']) for a,b in zip(fresh,reference,strict=True)
                          if a['key']==b['key']),default=0.)
            md=subset_metadata(PAIRS[d][1],v)
            now=mask_from_seal(path/'SCOPE',md)
            old=task(SCOPE/'units'/d/v,'MOT_PROTECT')
            original=mask_from_seal(Path(old['folder']),md)
            dest=reproduction[d]
            dest.update(videos=1,changed_videos=int(different>0),requests=len(fresh),
                        input_key_differences=asks,scheduled_differences=different,
                        prediction_differences=int(np.count_nonzero(now!=original)))
            dest['max_same_key_delta']=max(dest['max_same_key_delta'],pairwise)
        q=Path(work[d,v]['temporal_queries'])
        assert file_sha(q)==work[d,v]['temporal_queries_sha256']
        texts=[e['query_text'] for e in read(q)['queries']]
        if z['replaced']:
            t=PAIRS[d][1]
            md=subset_metadata(t,v)
            obs=md['videos'][v]['observations']
            index={tuple(a):i for i,a in enumerate(obs)}
            y=truth(md,t,v)
            for a in read(path/'routes.json'):
                i,j=int(a['q']),index[(a['frame'],a['track'])]
                target=bool(y[i,j])
                accepted=a['answer']>.5
                source=a['base']
                decision=a['answer']!=.5 and source!=accepted
                l=labels[d,mode,predicate(texts[i])]
                l.update(n=1,assigned_gt=int(target),potential=int(target!=source),
                         fixed=int(decision and accepted==target),damage=int(decision and accepted!=target))
                if a['audit']:
                    teachers=a['answer'] if not source else 1-a['answer']
                    truth_error=float(source!=target)
                    audit[k].update(n=1,raw_teacher=(a['risk']-teachers)**2,
                                    updated_teacher=(a['forecast']-teachers)**2,
                                    raw_gt=(a['risk']-truth_error)**2,updated_gt=(a['forecast']-truth_error)**2)
    refs={};effects=[];summary=[];counters=[];proof=[];members=[]
    official_old=read(PRIOR/'before_GT.json')
    historical=defaultdict(list)
    for t in official_old['tasks']:
        if t['method']=='LAST':
            historical[t['pair']].append(t)
    candidates={};fullrows=[]
    for d in PAIRS:
        hs=historical[d]
        vids=sorted(t['video'] for t in hs)
        reduced={m:metrics([task(KD/'units'/d/v,'FIXED4800_'+z+'_MATCH25') for v in vids])['HOTA']
                 for m,z in CONTROLS.items()}
        full={m:metrics([task(KD100/'units'/d/v,'FIXED4800_'+z+'_FULL') for v in vids])['HOTA']
              for m,z in CONTROLS.items()}
        if d not in DIRECTIONS:
            hold=metrics(hs)['HOTA']
            refs[d]=dict(old_hold=hold,matched=reduced,full=full)
            fullrows.append([d,hold,*[hold for m in MODES],max(reduced.values()),full['SINGLE'],max(full.values()),
                             hold-max(reduced.values()),hold-full['SINGLE']])
            continue
        per_video=records[d]
        assert len(per_video)==45 and sorted(per_video)==vids
        for v in vids:
            per_video[v]['HIST_SCOPE']=task(SCOPE/'units'/d/v,'MOT_PROTECT')
            per_video[v]['HIST_HOLD']=next(t for t in hs if t['video']==v)
        methods=list(next(iter(per_video.values())).keys())
        current={m:metrics([u[m] for u in per_video.values()]) for m in methods}
        by_record={}
        for v,u in per_video.items():
            prefix=v.rsplit('_c',1)[0]
            aa=by_record.setdefault(prefix,{m:np.zeros((2,19)) for m in methods})
            for m,t in u.items():
                aa[m]+=official([t])
        tests={}
        for a,b in [
            ('KEEP_SCOPE','HIST_SCOPE'),('DROP_SCOPE','KEEP_SCOPE'),('FIXED_SCOPE','DROP_SCOPE'),
            ('FIXED_SCOPE','KEEP_SCOPE'),('FEEDBACK_SCOPE','KEEP_SCOPE'),('FEEDBACK_SCOPE','FIXED_SCOPE'),
            ('DROP_HOLD','KEEP_HOLD'),('FIXED_HOLD','KEEP_HOLD'),('FEEDBACK_HOLD','KEEP_HOLD'),
        ]:
            test=intervals(by_record,a,b,False)
            tests[a+'-'+b]=test
            effects.append([d,a,b,test['delta'],ci(test['ci95'])])
        refs[d]=dict(matched=reduced,full=full,statistics=current,bootstrap=tests,recordings=len(by_record))
        candidates[d]=dict(positive=tests['FEEDBACK_SCOPE-KEEP_SCOPE']['delta']>0,
            confidence=tests['FEEDBACK_SCOPE-KEEP_SCOPE']['ci95'][0]>0,
            above_fixed=tests['FEEDBACK_SCOPE-FIXED_SCOPE']['delta']>=0)
        for m,u in current.items():
            summary.append([d,m,*[u[x] for x in ('HOTA','DetA','AssA','IDF1','IDSW')]])
        for m in MODES:
            k=d,m
            c=cost[k]
            a=audit[k]
            assert c['calls']==908
            counters.append([d,m,*[c[x] for x in ('calls','retained','generic','replaced','tokens','forward','wall','stream')],
                             c['peak']/2**30])
            if m in ('FIXED','FEEDBACK'):
                proof.append([d,m,a['n'],(a['raw_teacher']-a['updated_teacher'])/max(1,a['n']),
                              (a['raw_gt']-a['updated_gt'])/max(1,a['n'])])
                for kind in ('SIDE','MOTION','ROLE','COLOR','OTHER'):
                    v=labels[d,m,kind]
                    members.append([d,m,kind,*[v[x] for x in ('n','assigned_gt','potential','fixed','damage')]])
        z=[current[m+'_SCOPE']['HOTA'] for m in MODES]
        fullrows.append([d,current['HIST_HOLD']['HOTA'],*z,max(reduced.values()),full['SINGLE'],max(full.values()),
                         z[-1]-max(reduced.values()),z[-1]-full['SINGLE']])
    mean=['六方向平均',*np.asarray([row[1:] for row in fullrows]).mean(0).tolist()]
    passed=all(v['positive'] and v['above_fixed'] for v in candidates.values()) and any(v['confidence'] for v in candidates.values())
    # KITTI type-specific predictions were sealed and scored separately. Combine
    # independent directional scores without choosing a Sports arm from labels.
    from scripts.a800_face_kitti_tracker_type import OUT as TYPE, NAME as TYPENAME
    typed=read(PUBLIC/(TYPENAME+'.json'))
    assert typed['gt']==0 and typed['seal']==file_sha(TYPE/'before_GT.json')
    shifts=sum(typed['results'][d]['TYPE_GENERIC']['official']['HOTA']-
               typed['results'][d]['LAST']['official']['HOTA'] for d in ('C2','C5'))/6
    mixed=[[m,mean[j+2]+shifts,mean[j+2]+shifts-mean[6],mean[j+2]+shifts-mean[7]]
           for j,m in enumerate(MODES)]
    atomic_json(PUBLIC/(NAME+'.json'),dict(seal=file_sha(src),results=refs,gates=candidates,approved=passed,
                macro=mean,cost={f'{d}/{m}':cost[d,m] for d in DIRECTIONS for m in MODES},
                labels={f'{d}/{m}/{t}':v for (d,m,t),v in labels.items()},
                audits={f'{d}/{m}':v for (d,m),v in audit.items()},gt=0,total_calls=g['total_calls'],
                interrupted_calls=43,fresh_control_reproduction=reproduction,mixed=mixed))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join((
        '# 同费替换球员泛称的真实视频实验',
        'C3/C4 各 45 个完整视频，四个策略每个方向 908 次真实冻结教师问答。'
        '逐方向逐视频的付款时钟完全相同。KEEP 的历史回放逐行复现旧 HOLD 和范围对照。'
        '下面的 KEEP 指另行实问的运行。其它四方向保持原 HOLD。',
        '主策略准入 '+('通过' if passed else '未通过')+'。',
        '## 六方向宏平均及严格公平参照',
        table(['方向','历史 HOLD','KEEP','DROP','FIXED','FEEDBACK','最强同费','满费单框','最强满费',
               '主减同费','主减满单框'],fullrows+[mean]),
        '附表把已独立封存的 KITTI tracker 类别对照加到 C2/C5。'
        '每个 Sports 策略都汇总，不据此选主方法。该组合使用公开域内先验。',
        table(['Sports 策略','六方向 HOTA','减最强同费','减满费单框'],mixed),
        '## 完整跟踪及成对区间',
        table(['方向','读出','HOTA','DetA','AssA','IDF1','IDSW'],summary),
        table(['方向','读出','参照','HOTA 差','95% 原录像聚类区间'],effects),
        'DROP 的泛称回答实际计算后舍弃。FIXED/FEEDBACK 的新问题参与原有比较以外的正常关系核与身份记忆。'
        '比较 DROP 与 KEEP 测无泛称监督的变化，比较已替换臂与 KEEP 才检验是否保住旧闭环收益。',
        '## 新问题、递归核查与成本',
        table(['方向','策略','问题类别','实际改问','候选真匹配','原判断可纠','改正确','改错'],members),
        table(['方向','策略','审计数','教师 Brier 改善','真实标签 Brier 改善'],proof),
        table(['方向','策略','付费','使用回答','泛称','改问','视觉 tokens','前向秒','教师路径秒',
               '循环全读出秒','峰值 GiB'],counters),
        '以上区间按 SportsMOT 原录像名前缀配对聚类重采样 2,000 次，seed 0。'
        '实际模型冻结，零 cache hit、零生成 GT 打开，所有纯前缀复现完成后才评分。'
        '共享设备累计秒仅用于本次成本比较，未执行冷启动端到端提速证明。数据属于 DEV。',
        table(['方向','视频','新旧选址不同视频','题数','输入键变化','选址变化','预测行变化','同键最大概率差'],
              [[d,*[v[k] for k in ('videos','changed_videos','requests','input_key_differences',
                                   'scheduled_differences','prediction_differences','max_same_key_delta')]]
               for d,v in sorted(reproduction.items())]),
        '两次工程中止合计重复计算 43 问，另计。已完整封存的单元未重跑。'
        '历史回放仍保持等价。对照判定统一使用各臂独立新运行的结果。',
        '[预注册](face_generic_reassign_protocol_20261201.md) · [完整数值](face_generic_reassign_20261201.json)',
    ))+'\n')
    print(dict(passed=passed,gate=candidates,macro=mean),flush=True)


if __name__=='__main__':
    evaluate()
