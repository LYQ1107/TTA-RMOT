# 因果可见性回访与独立成员修正

前一轮未能用同一教师的具名反证可靠区分正确与错误。此轮复用六方向 148 个单元、3,506 条表达的原完整固定候选、源专用模型分数和联合主动 ACTIVE_HOLD 预测。冻结已支付问答，不增加教师或模型调用。借鉴 MOT 中区分受遮挡预测与可用观测的做法，此处只校准指代名单，框及物理 ID 保持。 [OC-SORT](https://openaccess.thecvf.com/content/CVPR2023/html/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.html) · [Dual-level Adaptation](https://openaccess.thecvf.com/content/CVPR2026/html/Guo_Dual-level_Adaptation_for_Multi-Object_Tracking_Building_Test-Time_Calibration_from_Experience_CVPR_2026_paper.html)

- 可见性代理只由真实候选组成。分数为 `clip(sqrt(框面积)/(0.12 × 图像高度), 0, 1) × (1−最大前景重叠占比)`。前景按当前框底边更靠下定义，只在 KITTI 同检测类型比较。触及图像 2 像素边界时乘 .5。连续 ID 可见度 ≥.75 时记为清晰，≤.50 时记为降质。断帧立即清理记忆。至多使用一秒历史。对象位置只参与量测，不能直接决定句子成员。
- 仅处理明确包含衣物、身体外观或颜色词的表达，并剔除含动作、朝向、相对方位或明确时间条件的表达。当前冻结 margin 经 sigmoid 成 p。只改当前 p 在 [.25,.75] 且时序融合使 p 跨过 .5 的地址，按新侧更新联合主动名单。不能改动所有已付费根与匹配附加答复的同句同轨一秒有效保护期。
- SMOOTH 在真实降质且已见清晰参考的同一地址，以 .6 权重混合本轨迹上一帧 p。VISIBLE 改读最近一次清晰 p，权重仍 .6。ADAPT 在真实清晰返场时用当前冻结 p 检验先前的降质预报。对候选同一清晰→降质→清晰段的最后一次降质预报，累计 `(p_clear−p_low)×(p_return−p_low)` 与 `(p_clear−p_low)^2`，按该视频所有适用查询取均值。同帧预测完成后才更新。预测权重使用其它物理身份的统计，单位岭、先验 .5，边界 [0,1]。不足四个其它已经回访的物理身份时沿用 .6。SHAM 在同帧同类别按 ID 循环置换可见性代理，其余与 VISIBLE 相同。保留原联合主动和旧正式参照。
- 双向 CountMatched 保持现有 paid lock 和每帧每句人数，以候选所属名单优先、冻结分数其次作排序。报告全量原生、ADAPT_AT_ACTIVE 与 ACTIVE_AT_ADAPT、HOTA／DetA／AssA／IDF1，固定 IoU .5 真误增删、触发覆盖、反馈统计和原视频聚类区间。另算封存后同一清晰返场样本上原冻结估计和适应预报各自的 GT Brier，检查清晰伪监督在物理返场时是否与 GT 一致。
- 首档仍按原研究目标。此轮进入较大联合观察方案的工程门槛为 ADAPT 相对 ACTIVE_HOLD 六向平均至少 +.3 HOTA、至少四向严格提升，且两个固定人数排序比较的六向宏差均严格为正。每个单元验证从中间截断与实际前半段逐行一致，生成 GT 打开次数为零，独立官评读取标签。
