"""Summarize registered focal-only, scene-only modifications and online trust on the real clock."""
from collections import Counter
from pathlib import Path
import numpy as np

from scripts.a800_face_dual_question import OUT, jobs, READOUTS, POLICIES
from scripts.a800_face_shared_scene_report import task, metrics
from scripts.a800_face_conditional_transfer import PUBLIC, read, file_sha, atomic_json
from scripts.a800_face_measurement_tables import table


def report():
    m=read(OUT/'before_GT.json')
    assert read(OUT/'official_eval.json')['total_tasks']==72
    previous=read(PUBLIC/'face_shared_scene_20261201.json')
    values={}
    main=[]
    costs=[]
    for policy,c in jobs():
        p,v=c['pair'],c['evaluated_video']
        d=OUT/policy/p/v
        assert file_sha(d/'sealed.json')==m['units'][str(d)]
        s=read(d/'sealed.json')
        assert s['GT_open_attempts']==0 and all(file_sha(d/f)==h for f,h in s['files'].items())
        per={r:metrics([task(d,r)]) for r in READOUTS}
        history=previous['controls']['core/'+p]
        matched=max(x for k,x in history['kd'].items() if k.startswith('25'))
        full=max(x for k,x in history['kd'].items() if k.startswith('100'))
        vals=[per[k]['HOTA'] for k in READOUTS]
        main.append([p,policy,history['original'],matched,full,*vals,vals[-1]-vals[0],vals[-1]-matched,vals[-1]-full])
        cv=s['coverage']
        assert cv['global_calls']+cv['focal_calls']==s['calls']
        batches=sum(read(d/f)['model_batches'] for f in s['files'] if f.startswith('batches/'))
        audits=read(d/'feedback.json')
        err=lambda r,w:(r['base']+w*(r['gate']-r['base'])-r['y'])**2
        gain=float(np.mean([err(r,.5)-err(r,r['before']) for r in audits])) if audits else None
        detail=dict(global_calls=cv['global_calls'],focal_calls=cv['focal_calls'],new_calls=s['new_calls'],
            replayed=s['replayed'],model_batches=batches,images=s['images'],visual_tokens=s['visual_tokens'],
            seconds=s['seconds'],forward_seconds=s['forward_seconds'],peak_GiB=s['peak']/2**30,
            delayed_feedback=len(audits),Brier_gain_over_half=gain,added=cv['added'],removed=cv['removed'],
            accepted=cv['accepted_changes'])
        values[p+'/'+policy]=dict(scores=per,cost=detail,video=v)
        costs.append([p,policy,*detail.values()])
    appendix=[]
    for policy in POLICIES:
        appendix.append(['六向等权',policy,*np.mean([r[2:] for r in main if r[1]==policy],axis=0)])
    atomic_json(PUBLIC/'face_dual_question_20261201.json',dict(results=values,seal=file_sha(OUT/'before_GT.json'),root=str(OUT)))
    (PUBLIC/'face_dual_question_report_20261201.md').write_text('\n\n'.join([
        '# 在同一预算内分别询问场景与身份',
        'Dance 0004、KITTI 0005、Sports 00HRwkvvjtQ c001 三个预定视频，各用两个跨域源模型。两种策略分别运行并在官方评测前封存，共 12 个付费运行、72 项官方评测。六方向均值只描述这三个视频。',
        table(['方向','选题','旧固定视觉','旧同费最强','旧满费最强',*READOUTS,'RSI 减局部','RSI 减同费','RSI 减满费'],main+appendix),
        'LOCAL 只用本臂的局部答案。DROP/ADD 分别只应用删/增，COUNT 把门控人数交还局部排序，GATE 使用固定的全景门控和空间密度。RSI 用同一物理人的后续局部核查校准此前门控提名；同一动作下 GATE 与 RSI 的差值检验读出反馈，两种实际选题在同一读出下的差值包含后续观测变化。',
        table(['方向','选题','全景','局部','新问','恢复','物理批','图','视觉 tokens','循环秒','forward 秒','峰值 GiB','独立复核','Brier 增益','门控添加','移除','实际改动'],costs),
        '表中普通蒸馏沿用原单框及原双视野最强对照；新策略把一部分单人问题换成全景问题。它检验同费新提问的效果。联合前缀的普通 KD 另外报告，联合与分别提问两种接口不同。共享卡计时不能代替同机冷启动。官方指标、GPU 开销与每问的哈希均可复算。[预注册](face_dual_question_protocol_20261201.md) · [机器结果](face_dual_question_20261201.json)'])+'\n')


if __name__=='__main__':
    report()

