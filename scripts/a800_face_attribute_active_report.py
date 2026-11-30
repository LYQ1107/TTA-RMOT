"""Account for independent local verification and compare sealed, equal-cost gaze policies."""
from pathlib import Path
import numpy as np
from scripts.a800_face_attribute_active import OUT,jobs,READOUTS,POLICIES
from scripts.a800_face_shared_scene_report import task,metrics,KD,KD100,CONTROLS,COMPLETE
from scripts.a800_face_conditional_transfer import PUBLIC,subset_metadata,file_sha,read,atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_conditional_projection import mask_from_seal
from scripts.a800_face_stay_switch_analysis import labels


def report():
    master=read(OUT/'before_GT.json');official=read(OUT/'official_eval.json')
    assert official['total_tasks']==36 and len(master['units'])==12
    rows=[];science=[];costs=[];data={};means={};comparisons=[]
    for policy,c in jobs():
        p,v=c['pair'],c['evaluated_video'];d=OUT/policy/p/v
        assert file_sha(d/'sealed.json')==master['units'][str(d)]
        s=read(d/'sealed.json');assert not s['GT_open_attempts'] and all(file_sha(d/f)==h for f,h in s['files'].items())
        m={r:metrics([task(d,r)]) for r in READOUTS}
        old=metrics([task(COMPLETE/p/v,'VISUAL')])['HOTA']
        kd={}
        for tag,kind in CONTROLS.items():
            for budget,root,suffix in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
                kd[budget+'/'+tag]=metrics([task(root/'units'/p/v,'FIXED4800_'+kind+'_'+suffix)])['HOTA']
        matched=max(x for k,x in kd.items() if k.startswith('25/'));full=max(x for k,x in kd.items() if k.startswith('100/'))
        vals=[m[k]['HOTA'] for k in READOUTS]
        row=[old,matched,full,*vals,vals[2]-old,vals[2]-matched,vals[2]-kd['25/SINGLE'],vals[2]-full]
        rows.append([p,policy,*row]);means.setdefault(policy,[]).append(row)
        md=subset_metadata(c['target'],v);_,y=labels(md,c['target'],v)
        masks={a:mask_from_seal(d/a,md) for a in READOUTS};changes={}
        for x,z in [('VETO','LOCAL'),('RSI','LOCAL'),('RSI','VETO')]:
            delta=masks[x]!=masks[z]
            changes[x+' minus '+z]=[int((delta&(masks[x]==y)).sum()),int((delta&(masks[x]!=y)).sum())]
        cv=s['coverage'];feedback=read(d/'feedback.json')
        assert len(feedback)==s['temporal_verifications'] and len({(a['q'],a['id']) for a in feedback})==len(feedback)
        audited=sum(1-r['y'] for r in feedback)
        trust=(.5+audited)/(1+len(feedback))
        score=lambda z,y:(z-y)**2
        brier_gain=None if not feedback else float(np.mean([score(1.,r['y'])-score(1.-r['before'],r['y']) for r in feedback]))
        cost={k:s[k] for k in ('calls','new_calls','replayed','visual_tokens','images','seconds','forward_seconds','peak')}
        data[p+'/'+policy]=dict(video=v,metrics=m,original=old,controls=kd,coverage=cv,changes=changes,feedback=len(feedback),final_trust=trust,
                                prequential_teacher_Brier_gain=brier_gain,cost=cost)
        science.append([p,policy,v,cv['global_calls'],cv['focal_calls'],cv.get('attribute_uses',0),len(feedback),trust,brier_gain,
                        *changes['VETO minus LOCAL'],*changes['RSI minus LOCAL']])
        costs.append([p,policy,cost['calls'],cost['new_calls'],cost['replayed'],cost['visual_tokens'],cost['images'],cost['forward_seconds'],cost['seconds'],cost['peak']/2**30])
    for p in sorted({c['pair'] for _,c in jobs()}):
        a,b=[data[p+'/'+policy] for policy in POLICIES]
        comparisons.append([p,*[b['metrics'][r]['HOTA']-a['metrics'][r]['HOTA'] for r in READOUTS],
                            b['metrics']['RSI']['HOTA']-b['metrics']['VETO']['HOTA']])
    means={a:np.mean(xs,axis=0).tolist() for a,xs in means.items()}
    rows += [['六向等权',a,*vals] for a,vals in means.items()]
    a,b=[means[k] for k in POLICIES];num=sum(data[p+'/FEEDBACK']['metrics']['RSI']['HOTA']>data[p+'/FEEDBACK']['original'] for p in ('C1','C2','C3','C4','C5','C6'))
    atomic_json(PUBLIC/'face_attribute_active_20261201.json',dict(results=data,means=means,comparisons=comparisons,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),
                evaluation=official,total_calls=sum(r['cost']['calls'] for r in data.values())))
    (PUBLIC/'face_attribute_active_report_20261201.md').write_text('\n\n'.join([
        '# 真实预算下跨句属性观察与后续整句复核',
        f'原 VISUAL 六向先导 HOTA {b[0]:.3f}。有反馈选题和读出为 {b[5]:.3f}，相对原 VISUAL {b[6]:+.3f}，胜 {num}/6，相对三项同费 KD 最强者 {b[7]:+.3f}。固定选题相同读出为 {a[5]:.3f}。相同反馈动作下，直接以属性剔除为 {b[4]:.3f}，仅使用单人整句为 {b[3]:.3f}。这六个方向共享三个目标视频。',
        table(['方向','动作','原 VISUAL','强同费','强满费','LOCAL','VETO','RSI','RSI−原','RSI−强同费','RSI−同费单框','RSI−强满费'],rows),
        table(['方向','FEEDBACK−FIXED LOCAL','同 VETO','同 RSI','FEEDBACK 内 RSI−VETO'],comparisons),
        table(['方向','动作','视频','分类问','局部整句问','谓词跨帧使用','真实独立复核','最终删信任','后续教师 Brier 增益','直接删对','直接删错','递归删对','递归删错'],science),
        table(['方向','动作','逻辑问数','新问','缓存','视觉token','图数','累计前向秒','视频循环秒','显存GiB'],costs),
        '删除的收益与损失按官方框逐帧一对一匹配计，后续教师 Brier 增益单列，只使用付款前锁定的预报。分类槽记账的标量为类别可判概率，完整概率向量只进入属性规则；分类不作为整句二值训练目标。原时钟、每帧实际付款数和冻结权重均已核实。两个动作独立实际运行，GPU 共享，时间不作独占加速证明。生成 GT 打开 0 次。先导只有三个目标视频，无法据此宣称六方向全量增益。[固定方案](face_attribute_active_protocol_20261201.md) · [机器表](face_attribute_active_20261201.json)'])+'\n')
    print(means,flush=True)


if __name__=='__main__':report()

