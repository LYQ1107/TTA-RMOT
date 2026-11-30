"""Post-seal HOTA attribution and prospective correction-type scores."""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from flex_uda.active.pair_decision import corrected,coordinates
from scripts.a800_face_pair_decision import ARMS,OUT,read,file_sha,atomic_json,PUBLIC,CONTROLS,KD,sample,subset_metadata
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import official,hota
from scripts.a800_face_measurement_tables import table,ci


def action(base,pred):
    change=int(pred.sum())-int(base.sum())
    if change>0:return 'ADD'
    if change<0:return 'DROP'
    return 'SWAP' if np.any(base!=pred) else 'KEEP'


def original_values(coord):
    m,d=coord
    return np.array([m+d,m-d])


def check_batch(cases):
    case=cases[0]
    v,target=case['evaluated_video'],case['target']
    obs,gt=labels(subset_metadata(target,v),target,v);index={tuple(o):j for j,o in enumerate(obs)}
    out={}
    for c in cases:
        p=c['pair']
        for arm in ('pair','original'):
            d=OUT/arm/p/v
            s=read(d/'sealed.json')
            assert file_sha(d/'pairs.json')==s['files']['pairs.json']
            stats=Counter()
            for row in read(d/'pairs.json'):
                ids=row['tracks'];q=row['q'];frame=row['frame']
                truth=np.array([gt[q,index[frame,tr]] for tr in ids])
                b=original_values(row['base']).astype(bool)
                a=original_values(row['visual'])
                w=np.array(row['weight']);t=np.array(row['teacher'])
                target_action=action(b,truth)
                stats['tested']+=1
                stats['truth_'+target_action]+=1
                for armname,wgt in [('BASE',[0.,0.]),('HALF',[.5,.5]),('VISUAL',[1.,1.]),('JOINT',w)]:
                    choice=corrected(b[None,:],np.array([[0,1]]),a[None,:],np.array(wgt),np.array(ids))[0]
                    pred_action=action(b,choice)
                    stats[armname+'_exact_type']+=int(pred_action==target_action)
                    stats[armname+'_exact_set']+=int(np.array_equal(choice,truth))
                    stats[armname+'_pred_'+pred_action]+=1
                    stats[armname+'_net_right']+=int((choice==truth).sum())-int((b==truth).sum())
                    stats[armname+'_'+target_action+'_right']+=int(pred_action==target_action)
                    forecast=np.asarray(row['base'])+wgt*(np.asarray(row['visual'])-row['base'])
                    for label,y in [('GT',truth.astype(float)),('teacher',t)]:
                        sq=(forecast-coordinates(y))**2
                        stats[armname+'_'+label+'_count_SE']+=sq[0];stats[armname+'_'+label+'_rank_SE']+=sq[1]
                stats['after_teacher_exact_type']+=int(action(b,t>=.5)==target_action)
                stats['after_teacher_net_right']+=int(((t>=.5)==truth).sum())-int((b==truth).sum())
            assert stats['tested']==s['tested']
            out[p,arm]=stats
    return out


def report():
    master=read(OUT/'before_GT.json');ev=read(OUT/'official_eval.json')
    assert ev['total_tasks']==240
    groups=defaultdict(list)
    for c in sample():groups[c['target'],c['evaluated_video']].append(c)
    audit=defaultdict(Counter)
    with ProcessPoolExecutor(4) as executor:
        for records in executor.map(check_batch,groups.values()):
            for key,value in records.items():audit[key].update(value)
    primary=[];control=[];causes=[];types=[];costs=[];intervals=[];data={}
    full=read(PUBLIC/'face_full_budget_inventory_20261201.json')['units']
    from scripts.a800_face_full_budget_fixed4800 import OUT as FULL
    for p in sorted({c['pair'] for c in sample()}):
        vids=sorted(c['evaluated_video'] for c in sample() if c['pair']==p)
        keys=[v.split('_c')[0] if p in ('C3','C4') else v for v in vids]
        ids,ix=np.unique(keys,return_inverse=True)
        mat=np.eye(len(ids))[np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))].sum(1)[:,ix]
        stats={};info={};cost={}
        def measure(name,tasks):
            metrics=full_metrics(tasks)
            assert abs(metrics['HOTA']-aggregates(tasks))<1e-9
            stats[name]=np.stack([official([t]) for t in tasks]);info[name]=metrics
        for arm in ('original','pair'):
            units=[read(OUT/arm/p/v/'sealed.json') for v in vids]
            cost[arm]={k:sum(s[k] for s in units) for k in ('calls','new_calls','tested','replaced_pairs','seconds','forward_seconds')}
            for k in ARMS:measure(arm+'/'+k,[next(t for t in s['tasks'] if t['method']==k) for s in units])
            control.append([p,arm,*[info[arm+'/'+k]['HOTA'] for k in ARMS]])
        for k,tag in CONTROLS.items():
            for name,dest,part in [('25',KD,'MATCH25'),('100',FULL,'FULL')]:
                tasks=[]
                for v in vids:
                    s=read(dest/'units'/p/v/'sealed.json')
                    tasks.append(next(t for t in s['tasks'] if t['method']=='FIXED4800_'+tag+'_'+part))
                measure(name+'/'+k,tasks)
        H=lambda k:info[k]['HOTA']
        best25=max(('25/'+k for k in CONTROLS),key=H)
        best100=max(('100/'+k for k in CONTROLS),key=H)
        primary.append([p,len(vids),cost['pair']['calls'],H('original/BASE'),H('original/JOINT'),H('pair/BASE'),H('pair/JOINT'),
            H('25/SINGLE'),H(best25),H(best100),H('pair/JOINT')-H(best25)])
        contrasts={}
        for left,right in [('pair/JOINT','original/JOINT'),('pair/JOINT','original/BASE'),('pair/JOINT','pair/BASE'),
                           ('pair/JOINT','pair/HALF'),('pair/JOINT','pair/VISUAL'),('pair/COUNT','pair/BASE'),
                           ('pair/RANK','pair/BASE'),('pair/JOINT',best25),('pair/JOINT',best100)]:
            lohi=None
            if p not in ('C2','C5') and len(ids)>1:
                a,b=[hota(np.einsum('ij,jkl->ikl',mat,stats[k])) for k in (left,right)]
                lohi=np.percentile(a-b,[2.5,97.5]).tolist()
            contrasts[left+' minus '+right]=dict(delta=H(left)-H(right),interval=lohi)
        for arm in ('original','pair'):
            a=audit[p,arm];n=a['tested']
            types.append([p,arm,n,*[a['truth_'+k] for k in ('KEEP','ADD','DROP','SWAP')],
                *[a[k+'_exact_type']/n if n else '—' for k in ('BASE','VISUAL','HALF','JOINT','after_teacher')],
                a['JOINT_net_right'],a['after_teacher_net_right']])
        causes.append([p,*[contrasts['pair/JOINT minus '+k]['delta'] for k in ('original/JOINT','pair/BASE','pair/HALF','pair/VISUAL')],
            *(info['pair/JOINT'][k] for k in ('DetA','AssA','IDF1','IDSW'))])
        intervals.append([p,*[ci(contrasts['pair/JOINT minus '+k]['interval']) for k in ('original/JOINT','pair/BASE','pair/HALF',best25)]])
        costs.append([p,cost['original']['tested'],cost['pair']['tested'],cost['pair']['replaced_pairs'],cost['pair']['new_calls'],
                      cost['pair']['forward_seconds'],cost['pair']['seconds']])
        data[p]=dict(metrics=info,cost=cost,contrasts=contrasts,action_audit={arm:audit[p,arm] for arm in ('original','pair')},videos=vids)
    avg=np.mean([row[3:] for row in primary],axis=0).tolist()
    primary.append(['六方向等权',20,3204,*avg])
    atomic_json(PUBLIC/'face_pair_decision_20261201.json',dict(results=data,master=file_sha(OUT/'before_GT.json'),root=str(OUT),official=ev))
    (PUBLIC/'face_pair_decision_report_20261201.md').write_text('\n\n'.join([
        '# 换人与增减人数分别提问与校准：真实先导',
        f'20 个方向–视频单元上，原选题原读出 {avg[0]:.3f}，成对选题联合读出 {avg[3]:.3f}，同预算最强 KD {avg[5]:.3f}。两个选题策略各实付 3,204 个教师回答；其中新策略全部独立生成，原策略逐批重放并逐行复现原预测。先导属于开发数据。',
        table(['方向','单元','每臂调用','原选题原读出','原选题联合','成对选题原读出','成对选题联合','同费单框','同费最强','满费最强','联合减同费最强'],primary),
        '## 保持问题不动时，各读出独立计分',
        table(['方向','动作',*ARMS],control),
        table(['方向','同读出选题差','同问题读出差','联合减固定半权','联合减固定视觉','DetA','AssA','IDF1','IDSW'],causes),
        table(['方向','选题差 95% CI','读出差 95% CI','相对半权 95% CI','相对同费最强 95% CI'],intervals),
        '## 学生能否在提问前识别纠错类型',
        table(['方向','动作','实核对数','真保持','真增人','真减人','真换人','全保持准确率','视觉事前','固定半权事前','递归事前','教师回答后','事前净纠正候选','教师净纠正候选'],types),
        '同句两人的四种保留/增加/减少/交换由原集合和独立 GT 决定。正确类型不一定代表两个身份均正确；机器表另列完全正确集合、按类命中数、教师与 GT 各自的两维预测平方误差。取 GT 时保持整个原始帧上的一对一匹配。本表评价实际选中的核查对，两种策略的选题人群不同。局部可纠错量与最终逐帧 TrackEval 分开记录。',
        table(['方向','原提问有效对','新提问有效对','改选批次数','新 VLM 调用','教师 forward 秒','各流累计墙钟秒'],costs),
        '均值按方向等权，方向内使用官方 HOTA 充分统计量按 TP 加权合并。Dance 按视频，Sports 按原始视频来源做成对 2,000 次 bootstrap，seed 0；KITTI 为点估计。上游输入已准备，上表墙钟不包含模型冷启动。各臂预测先封存，生成阶段 GT 打开为零。[公开预注册](face_pair_decision_protocol_20261201.md) · [机器结果与封存地址](face_pair_decision_20261201.json)'])+'\n')


if __name__=='__main__':report()

