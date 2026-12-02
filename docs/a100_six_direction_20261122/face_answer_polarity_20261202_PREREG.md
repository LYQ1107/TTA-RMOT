# 首次核验的互补问法与等成本对照

固定全景路由的 1,934 个 FULL 首问地址。长记忆评测显示，新增晚段误选的 94.2% 源于核验当帧就未匹配。因此直接测量冻结 2B 的肯定偏置是否可由互补问法识别并抵消。已发表的视觉问答研究显示，互补表述也可能破坏原正确答复，且模型可能对原命题和反命题同答。两种结果都保留。 [NegVQA](https://aclanthology.org/2025.findings-acl.191/) · [Unveiling the Ignorance of MLLMs](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Unveiling_the_Ignorance_of_MLLMs_Seeing_Clearly_Answering_Incorrectly_CVPR_2025_paper.pdf)

人类视觉部分固定全景、中央凹与因果尾迹。用同一次注视显式检查相反的判断，区分看错身份和倾向于答肯定。经典分解以 s 正号代表 MATCH，负号代表 MISMATCH，共同的 Yes 偏置在两个方向同号。若 z_match=s+b、z_mismatch=−s+b，则同位置 (z_match−z_mismatch)/2 消去 b。对照另外检验持续发生的共同偏置，递归仅用更早的实际答复更新 b。该试验不训练教师，不改跟踪器，不假设极性处理给出了正确的独立传感。

- 复用 148 单元、3,506 表达、上一轮原始 14,038 问和 FULL 的所有地址。每个地址独立计算三个新问题。ORIGINAL 逐字复现提示，MATCH 和 MISMATCH 仅在同一问句模板中改变 match/mismatch，原整句、对象、先前尾迹和两个像素 SHA 完全相同。三问题同一批，分别统计输入文本和视觉 token。用重新实测 ORIGINAL 作为内部参照。先前全景路由计算保持为三臂同有的选题成本。
- 对单次预算报告 ORIGINAL、MATCH、REVERSE，后者用 MISMATCH 的 No 表示匹配。两次预算下 PARAPHRASE 是 ORIGINAL、MATCH 的平均 logit，ANTISYMMETRIC 是 MATCH 和反转 MISMATCH 的平均，BOTH_AGREE 用两者中较保守的 logit。ONLINE 只用 MATCH 和 MISMATCH，先从当帧 MATCH 原 logit 扣除截至前一帧的共同偏置估计，再用新来的两个原 logit 的均值更新该估计。均值输入截在 ±2，先验 4 个零计数，每视频重置。所有分支用 FP32 映射后 ≥.8 的既有门槛、原 SHORT 的 2.4 秒物理持有、原答复接管及空名单条件。
- 报告两种原始回答都 Yes 或都 No、两个极性差分、首次核验高置信 TP/FP、GT Brier、追加匹配与误选行。完整因果前缀复算。CPU 公式先验证，再做冻结教师实测。输出封存后才由隔离进程作官方 TrackEval 和候选匹配。宏平均按六方向等权，Dance 逐视频和 SportsMOT 按原录像做 seed 0 的 2,000 次配对 bootstrap，KITTI 保持点值。
- ANTISYMMETRIC 只有相对同两问 PARAPHRASE 至少 +0.30 HOTA、差值区间下界为正、四方向为正，同时相对 PARENT 的差值区间下界为正，才进入完全等原总预算的验证。单次读出与动态估计作对照，所有结果都报告。共有 5,802 次新前向样本，单次读出消费 1,934 次、双次读出 3,868 次。相对正式 PARENT 均多付费，配对延迟不代替独立冷启动评测。
