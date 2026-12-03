# 新增误选的匹配归因与因果重复框控制

延迟随机复核中，KITTI 两向新增的加权教师成功率接近 .87，固定候选匹配的实际成功率仅约 .46 和 .51。本实验检验是不是一个物体的多个跟踪框竞争同一个官方目标，并把它和定位偏差、其他目标混淆、空时刻分开。既有候选、ID、帧、原版冻结教师与 14,038 个付费注视均保持。本轮不新增 VLM 和 GPU 调用。参考跟踪感知非极大值抑制，但本实验只改指代名单，邻框接近不会合并 MOT ID。 [Soft-NMS](https://arxiv.org/abs/1704.04503) · [Focusing on Tracks](https://openaccess.thecvf.com/content/CVPR2025/html/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.html)

全 148 单元、3,506 条表达，使用实际联合主动 ACTIVE_HOLD 及其封存答复和原排序。FRAME 对同类候选在输出中重叠 IoU≥.75 的冲突，用原名单的因果排序保留最前者。PERSIST 只处理最近连续 ceil(0.25×fps) 帧均高重叠且每帧相对框心变化不超过两框平均短边 .10 的候选对。检测类别使用原 tracker 分流，Dance 与 SportsMOT 为同一玩家候选类。断帧清空。仅在同句两项已被原方法选中时建边，优先保留原名单中连续入选更长的 ID，之后用原排序和 ID。对每条边按优先次序拒绝后到的冲突 ID，避免传递闭包合并仅间接重叠的两人。原视觉预算不变。

PERSIST_AT_ACTIVE 固定原人数。优先保留已清理的名单，之后从原未入选候选按原排序添加无持续冲突的项。名额不足时原名单回退。ACTIVE_AT_PERSIST 沿用原排序，只使用 PERSIST 人数。所有预测先封存。逐视频核对半程前缀、实际改动与原 tracker 文件，检查同人数和零生成 GT。官方验收报告 HOTA/DetA/AssA/IDF1，真实增删、Dance 逐视频与 SportsMOT 原录像聚类 2,000 次 seed 0，KITTI 点估计。PERSIST 须相对 ACTIVE 和 FRAME 的全六向平均 HOTA 均至少 +.15，至少四向非负、两个固定人数比较均为正，才推进同预算闭环。重复框覆盖低只限制本机制。

独立进程对上轮封存的随机复核 ADD 全部地址做一对一官方匹配与最大 IoU 归因，包含 p≥.85 的切面。每个样本首先核对原缓存的候选匹配。匹配为真时计 MATCH。否则依次划分：对该句 GT 存在 IoU≥.5 的 ALTERNATE；与同帧其他表达的非该句身份 IoU≥.5 的 OTHER；与该句 GT 最高 IoU 在 [.1,.5) 的 NEAR；该句当前帧无 GT 且未匹配别人的 EMPTY；其余 FAR。另报告 EMPTY 是时间上的空帧还是全录像空表达。各类报原样本数和采样率校正份额。按照同一地址核对封存的框冲突及排名，GT 只用于诊断，不能进入规则或决定调参。HOTA 以官方评测为准。 [HOTA](https://arxiv.org/abs/2009.07736)
