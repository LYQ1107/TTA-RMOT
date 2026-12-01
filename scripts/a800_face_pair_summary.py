"""Write a summary that distinguishes the 148-unit reference, camera probes and official tracking pilot."""
import json
from pathlib import Path
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pair_findings_figure import dataset,OUT


def write():
    d=dataset('four_state_active');means=d['means']['FEEDBACK'];old=dataset('four_state');crowd=dataset('focal_crowding');compact=dataset('pair_compact')
    code=dataset('pair_codebook');bias=dataset('pair_bias');binary=dataset('pair_cardinality')
    scopes=['core/C'+str(i) for i in range(1,7)]+['KITTI4/C2','KITTI4/C5']
    rows=[];changes=[]
    for key in scopes:
        r=d['results'][key];actions=r['policies'];h=actions['FEEDBACK']['metrics']['RSI']['HOTA']
        ordinary=max(r['input_matched'].values()) if r['input_matched'] else None
        rows.append([key,r['original'],actions['UNIFORM']['metrics']['RSI']['HOTA'],actions['FIXED']['metrics']['RSI']['HOTA'],h,
                     h-r['original'],ordinary,h-ordinary if ordinary is not None else '—'])
        changes.append([key,*actions['FEEDBACK']['correct_wrong'],actions['FEEDBACK']['feedback'],actions['FEEDBACK']['brier_gain']])
    root=Path(d['raw'])
    receipts=[json.loads((Path(k)/'sealed.json').read_text()) for k in json.loads((root/'before_GT.json').read_text())['units']]
    costs=[]
    for name,z in [('正反大面板，6,547 个列表',old),('同图换答案编码，1,907 个列表',code),('人数二值询问，1,907 个列表',binary),('紧凑面板，1,907 个列表',compact)]:
        zz=list(z['cost'].values());costs.append([name,sum(a['calls'] for a in zz),sum(a.get('visual',a.get('tokens',0)) for a in zz),sum(a['seconds'] for a in zz)])
    costs.append(['逐帧三种真实选题',sum(s['new_calls'] for s in receipts),sum(s['visual_tokens'] for s in receipts),sum(s['forward_seconds'] for s in receipts)])
    u=dataset('four_state_kd')['rows']
    costs.append(['25% 均匀问答训练对照',sum(r[2] for r in u),sum(r[8] for r in u),sum(r[9] for r in u)])
    parts=[
        '# 同预算视觉核查能否解决身份歧义',
        f'先前全 148 个方向–视频单元的原 VISUAL 为 39.723 HOTA，经真实后续核查的同人互斥为 39.740。新闭环在三个核心物理视频的六个跨域方向等权 {means[6]:.3f}，同批原 VISUAL {means[0]:.3f}，同面板、同问数的最强均匀离线蒸馏 {means[-2]:.3f}。新闭环对同视野强蒸馏胜 3/6，相对原 VISUAL 胜 2/6。保持反馈选题固定，直接用次候选边际为 45.507，条件读出为 45.491，递归加权读出为 45.421。此次证据不足以认定三个模块均有独立正贡献。完整 KITTI 的 C2 与 C5 相对原方法分别下降 2.432 和 1.899。全量记录和先导的统计范围不同。[全量起点](face_exclusive_witness_report_20261201.md)',
        '![面板顺序、同视觉预算的探针 F1 和正式先导 HOTA](face_pair_findings_20261201.png)',
        table(['范围/方向','原VISUAL','随机选第二人','固定选第二人','反馈选题与读出','反馈−原','同视野均匀最强','反馈−同视野均匀'],rows),
        'CORE 每个方向用一个完整视频。另独立汇总 KITTI 验证集四视频 C2、C5，计算时先合并 19 个匹配阈值下的充分统计。每单位有 LOCAL、边际、条件和 RSI 四种封存预测。均匀对照接受教师给的两个软边际，使用原始 9,352 维表示、完整 4,800 步和整视频数据。两种普通蒸馏输出都在对照表中。新面板槽使用当前帧全景和两个局部裁剪，普通付款槽继续走原单人/运动视图。其速度还没有独占同卡整视频测量。[全部官方结果与成本](face_four_state_active_report_20261201.md)',
        'KITTI 四视频两方向逐视频回放，让每个可操作的次候选获得完美行标签，最多只能触及 LOCAL 现有行错的 0.34% 至 0.90%。这给出了固定注视动作下次候选修正的覆盖边界。它以 IoU .5 的行错误为单位，不能直接换算为多阈值 HOTA。',
        table(['范围/方向','反馈相对LOCAL改对','改错','真实后续复核','对未来教师Brier的改善'],changes),
        '**观察。** 比较注视能让人把两个物体逐项核对。这里保持物理 ID 固定、交换两个裁剪的位置，并对同图重新编码答案。当换位就会改变身份判断时，面板本身的作用能被单独测量。C3/C4 原四态的真实换位一致率为 47.5%/44.3%。做四次观察后，KITTI C2/C5 在确有一个正例时的身份排名正确率为 86.9%/85.9%，在全部名单上的数量正确率仍为 50.7%/52.3%。[2026 人类比较搜索实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC13581982/) · [Ref-Adv](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac37a79cc303ca982703f14caa033d8b-Abstract-Conference.html) · [换位与改码](face_pair_codebook_report_20261201.md)',
        '**推断。** 学生可以通过最小 KL 投影将主身份的概率与教师的四态联合概率相结合。该运算需要教师先提供有用的联合证据。两个二值软问给出了另一个检验：C4 真实两人都符合的 65 对中，直接问 BOTH 识别了 60 对；C5 只有 7/27。Dance 的两个方向在超过半数的列表上出现 P(都符合)>P(至少一人符合)。序约束能修复数字之间的矛盾，语义准确性要单独验证。[信息投影原文](https://doi.org/10.1214/aop/1176996454) · [二值观测](face_pair_cardinality_report_20261201.md)',
        '**递归更新。** 学生锁定其预报，之后为相同物理身份支付一次单人观察。其软答可用于在线 Brier 更新；之后的 GT 单独检验这种反馈是否有利于跟踪。另一个固定总问数的对照只用旧帧预测哪些画面值得再看。在 1,907 个列表里，这项权重仅改变了两个列表的选题。仅有更新公式不足以归因主动注视的贡献。[语言模型自纠的原始实验](https://arxiv.org/abs/2310.01798) · [固定问数的事前预报与选择](face_pair_bias_report_20261201.md)',
        '**公平性。** 6,547 个真实列表逐身份核对，原大面板一次用 420 个视觉 token，两次单人裁剪共用 200 个。另做 3,570 次紧凑面板问答，使两次联合观察也恰好使用 200 个视觉 token。紧凑面板未通过合成的双正例，真实名单 F1 六方向全部落后。总语义调用数和图像 token 应同时匹配。[真实 token 账单](face_pair_token_cost_20261201.md) · [匹配后所有方向的结果](face_pair_compact_report_20261201.md)',
        table(['测量','物理教师样本','视觉token','各批前向累计秒'],costs),
        '上表不计合成功能测试；GPU 共享，批时是累计耗时。跨方向相同的探针图片和问题只计算一次。离线重放没有新增教师调用。正式试验从预测封存到官方评测的收据、每个单位选题日志以及 GT 打开次数均可定位。[先导机器表](face_four_state_active_20261201.json)',
        '**接续依据。** 对最初全量的 14,038 次真实付款做新审计。六向中，高框重叠组的负候选误报率都高于零重叠组。锁定同一视频、同一句、同一物理轨迹后，六向有效配对组数为 2/11/0/0/7/1。拥挤与误报的相关性有记录，仍缺同一目标在受控条件下的独立证据。P1 已尝试过配对遮挡。据此登记了保持单目标 320 原分辨率的受控干预，在原图上对可归属于邻人的区域降权，与未修改和同面积对照比较；选题应受后续真实付款证据检验。[全量拥挤审计](face_focal_crowding_report_20261201.md) · [三项机制及论文依据](face_four_state_design_20261201.md)']
    pilot=dataset('ownership_pilot');summary={r[1]:r for r in pilot['results'] if r[0]=='ALL'}
    raw,cut,control=[summary[k] for k in ('RAW','CUT','CONTROL')]
    parts.append(f'**单目标保真试验。** 3,957 次高交叠付款中，390 次可在过去两秒同时找到目标与邻人的无遮挡外观。逐方向–视频固定首个合格样本，得到 64 个单元。以两条真实历史轨迹的颜色作一元代价，用 s-t 最小割定位当前交集内可能属于邻人的像素，只对该区域模糊，并将同一掩码旋转 180° 作等面积对照。每种呈现支付 64 个问题，每问 100 个视觉 token。原图、归属图割和等面积对照的 Brier 为 {raw[7]:.4f}、{cut[7]:.4f}、{control[7]:.4f}，图割相对原图改对 {cut[8]}、改错 {cut[9]}。等面积对照改对 5、改错 2。数据不支持特定像素归属优于一般性图像改动，当前版本未进入整视频闭环。这一试验回答候选语义问题，没有像素真值。[经典最小割原文](https://cs.uwaterloo.ca/~yboykov/Abstracts/iccv01-abs.html) · [实际输入支持](face_causal_ownership_report_20261201.md) · [受控问答与逐项结果](face_ownership_pilot_report_20261201.md)')
    (OUT/'face_pair_findings_20261201.md').write_text('\n\n'.join(parts)+'\n')


if __name__=='__main__':write()

