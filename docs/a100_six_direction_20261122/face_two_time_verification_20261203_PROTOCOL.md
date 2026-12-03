# 同轨两时刻联合裁决与现时证据

上一轮全量复评表明，跨视频单调校准对正式 HOTA 的影响为 −4.141，主要失败是把概率修正直接转为大量误删。这个试验改问可直接核验的当前状态与过去状态。两项工作提示，时序建模需要单独明确当前观测，且应对换序和相邻边界做对照。本试验只借鉴诊断机制，模型和训练方法维持本项目红线。 [WeaveTime](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_WeaveTime_Streaming_from_Earlier_Frames_into_Emergent_Memory_in_VideoLLMs_CVPR_2026_paper.html) · [CVA](https://openaccess.thecvf.com/content/CVPR2026/html/Moon_CVA_Context-aware_Video-text_Alignment_for_Video_Temporal_Grounding_CVPR_2026_paper.html)

- 使用正式 148 方向–视频的原付费时刻、原图和固定 MOT。每个地址必须有同轨连续 .6 秒历史。只纳入现有 family 判定的 KITTI 动静／方向／方位、Sports 守门员／自由人和 Dance 服装。按原时间先后，每个视频遇到的候选首次达到条件时取样，同句同轨一次。对冻结 margin 在 .6 秒前后是否变号两组分别取前四，最多八个地址。各细分覆盖如实报告。完整流与截断流应有相同计划前缀。
- 每臂同一候选、同两帧，冻结模型权重 SHA 沿用，batch size 4。每时刻的 336×336 画面包含有框周边与中央凹裁剪。NOW 是原意的二值核验，只询问当前；PAIR 以单次前向的 A/B/C/D 表示先前符合、现在符合、均符合、均不符合；REVERSE 交换两张图片，保持选项语义，显式指明当前帧在前，以检验位置顺序偏差。四态概率从原生首 token logits 归一化获得，当前符合概率为 B+C。各臂独立前向，实际视觉 token 必须逐地址相同。记录语言 token、计时、显存、非选项首 token 率，无缓存复用。
- 独立评估只在全部答复封存后读取 GT。用固定候选 IoU≥.5 一对一真匹配，评价当前 Brier、当前 AUROC 与正召回。另按真实状态维持/改变、margin 变号/不变号、语义组比较。反序一致性报告当前二值结论一致率和 Brier。动态查询历史和当前都依据同样的 GT 匹配定义。聚类按物理录像，Sports 同原录像的片段归同组，2,000 次 seed 0，KITTI 仅点估计。
- 进入跟踪写回需要 KITTI 和 Sports 当前 Brier 均下降 ≥.02，两个目标的真召回均未下降，且状态改变子集 Brier 均降低，Dance Brier 上升不超过 .01。最终跟踪仍须同预算全量官评，首档与正式目标保持。本轮新增调用独立核算，这个局部传感器试验不作为完整端到端提速或 RMOT 提升。
