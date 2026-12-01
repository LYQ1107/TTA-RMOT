"""Publish measured full precision, controlled interventions, and paired cold costs together."""
from statistics import mean
from scripts.a800_face_membership_value import PAIRS,read
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_membership_reference import selection


def main():
    root=PUBLIC
    full=read(root/'face_membership_value_20261201.json')['results']
    ref=read(root/'face_membership_reference_20261201.json')
    axis=read(root/'face_membership_axis_20261201.json')
    cold=read(root/'face_membership_cold_20261201.json')
    fresh=read(root/'face_membership_cold_answers_20261201.json')
    rows=[];timing=[];net=[];rerouted=0;total=0
    for p in sorted(PAIRS):
        key=p+'/'+','.join(c['evaluated_video'] for c in selection(p))
        exp=ref[key];m=exp['metrics'];a=exp['audit']
        native=m['ORIGINAL/VISUAL']['HOTA'];original=m['ORIGINAL/RSI']['HOTA']
        new=m['REFERENCE/RSI']['HOTA'];delta=new-original
        net.append(delta);rerouted+=a['swaps'];total+=a['calls']
        rows.append([p,native,original,m['VALUE/RSI']['HOTA'],m['REFERENCE/VISUAL']['HOTA'],new,delta,a['swaps'],a['calls']])
    rates=[]
    for p,group in cold.items():
        value=group['VALUE']
        for arm in ('SINGLE','FACE'):
            d=group[arm];speed=d['wall_s']/value['wall_s'];rates.append(speed)
            x=fresh[p+'/'+arm];y=fresh[p+'/VALUE']
            timing.append([p,arm,value['calls'],d['calls'],value['fit_s'],value['wall_s'],d['wall_s'],speed,
                y['fresh_HOTA'],x['fresh_HOTA'],x['changed_predictions']])
    original_source=mean(v['metrics']['ORIGINAL/VISUAL']['HOTA'] for v in full.values())
    combined=mean(v['metrics']['VALUE/RSI']['HOTA'] for v in full.values())
    fixed=mean(v['metrics']['ORIGINAL/RSI']['HOTA'] for v in full.values())
    cold_limits=[f"{p} {d['VALUE']['fit_s']:.2f}s" for p,d in cold.items()]
    verdict=f"12 单元中，修订策略在 {total:,} 次实问中主动更换 {rerouted:,} 个原候选。六个方向各两视频的合并 HOTA 相对原注视同读出等权差 {mean(net):+.3f}，正向 {sum(v>0 for v in net)}/6。"
    interpretation='原注视大范围换人降低了购入正候选的比例；保留原句子并预留校准样本后，2,990 问只换了 9 人。两端都已有实测依据。后续设计值得检验的对象是一次核查带来的持续收益：在看到后续帧前记录两个候选各自的身份和下一次可见时的预测，用后续真实独立画面对同一身份的复核检验哪次注视确实纠正了可持续的错误。只有可以在问前区分高收益替换与低收益替换时，才有依据扩大替换范围。教师可验证一致性与离线真实 GT 收益须分别报告。'
    body=[
        '# 决策价值指导的视觉注视：全量实验与失败后的修正',
        f'25% 时钟下，六方向、148 个方向–视频、3,506 条表达，原 VISUAL {original_source:.3f}，原注视加名单反馈 {fixed:.3f}，同时换注视和读出 {combined:.3f}。相同预算最强 KD 为 38.581，满预算最强 KD 为 44.925。先封存再评测，生成 GT 打开为零。当前证据支持继续使用原注视作为参照。整体及各方向 +15～+20 尚未实现。',
        '![改变注视与改变读出的逐方向效果](face_membership_attribution_20261201.png)',
        '1. 原策略和新策略各付 14,038 次。将问题投向最能区分当前名单的人之后，购入真实正候选的次数从 4,272 减至 3,011。C1/C6 赢过等费最强对照，其他四个方向落后。逐方向、逐视频不确定性和双向固定人数排名见[全量官方报告](face_membership_value_report_20261201.md)。\n2. 三个配对哨点中，保留原人的位置、换句子三次都降低 HOTA。保留原句子、换人得到两升一降。两条诊断臂共 996 次新问。[固定坐标实验](face_membership_axis_20261201.md)\n3. 在修订原型中，保留在线学生建议的句子；只有当替代对象既能降低名单预测风险、又至少保留原对象的预期入选概率时才换人。单独预留奇数付费批次校准反馈，教师固定。这个规则消除了对原注视日志的运行时依赖。人类视觉的局部复核、主动决策的机会成本和双模型的问前预测/问后验证由同一个注视决定连接。[设计与原始论文](face_membership_design_20261201.md)',
        '## 修订后的六方向十二个单元',
        verdict,
        table(['方向','原视觉','原动作+融合','整名单换双坐标','修订动作+视觉','修订动作+融合','修订减原同读出','实际换人','实问'],rows),
        '两视频按官方 TP 加权，方向等权。这一小组与先前开发集重叠，不能外推为 148 单元的收益。[12 个单元明细](face_membership_reference_20261201.md)',
        '## 同卡空问答缓存，三视频九次运行',
        f"计时对应已完成全量评测的整名单换双坐标版本。对两种满费 KD 的六个含加载配对总墙钟比为 {min(rates):.3f}–{max(rates):.3f} 倍。三个新策略的适配与逐帧输出时间分别为 "+'、'.join(cold_limits)+'。墙钟起于共用已封存学生特征，含模型加载及校验。每条普通蒸馏实跑 4,800 步、9,352 维，真实重新询问教师。',
        table(['方向','100%对照','新实问','对照实问','新适配秒','新墙钟秒','对照墙钟秒','墙钟倍率','同次新HOTA','同次对照HOTA','对照与历史不同的行数'],timing),
        '每个新策略单元逐行复现全量结果。部分 KD 冷启动实际重问产生不同软概率和名单，表中时间与同次新预测 HOTA 一一对应。该表仅验收 25% 的三个视频；其余预算与修订原型另需同口径测量。[墙钟收据](face_membership_cold_20261201.md) · [软答案差异与官方 HOTA](face_membership_cold_answers_20261201.md)',
        interpretation,
        '完整原始预测、逐批原始答案及复算由项目 NAS 封存。六方向完整消融及 +20～+35 的第二档仍取决于第一档的全量证据。'
    ]
    (root/'face_membership_summary_20261201.md').write_text('\n\n'.join(body)+'\n')
    print(verdict,flush=True)


if __name__=='__main__':main()

