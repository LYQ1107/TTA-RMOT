# 一次周边观察里的双候选中央凹隔离

前轮把同一目标的多个整句装入一次前向后，真实选题的一秒范围最多只触及约 0.9%–4.3% 的原漏选。旧多候选画布的整体问答会跨人串读。此轮把完整周边场景保留为公共输入，在同一语言模型前向里给两名物理候选各自的视觉 crop 和独立答案。每条分支只读公共场景、自己的 crop 和自己的因果文字。独立模型输入所用的三维旋转位置逐 token 保留，两个 crop 的视觉编码仍按不同图像计算。整个 Qwen3-VL-2B 保持冻结，无新模型。设计参考冻结视觉模型的区域特异注意力研究。[视觉定位头](https://openaccess.thecvf.com/content/CVPR2025/papers/Kang_Your_Large_Vision-Language_Model_Only_Needs_A_Few_Attention_Heads_For_Visual_Grounding_CVPR_2025_paper.pdf) · [引导视觉注意力](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhao_Tell_Model_Where_to_Look_Mitigating_Hallucinations_in_MLLMs_by_Vision-Guided_Attention_CVPR_2026_paper.pdf)

六方向原时钟上每隔 11 个问题取一个原地址。在同一帧、同一句、同检测大类挑选一位未被原时钟在这一帧选中的候选，优先与原目标名单位相反，其次源排序较高，最后按 track ID。选址只读取当前已有名单、候选和源分；画面中只有当帧及此前至多四帧的尾迹。无合法同帧候选时记录。用哈希决定两人的 A/B 与内部顺序，保留原地址作为参照。两份中央凹裁剪同等处理，保持长宽比、不添加背景目标。官方 MOT 不改。

- TWO_SINGLE 为同地址上两个原 320 crop 的独立原问法。LARGE 为共享 256×128 场景及两个 288×288 crop，预期 194 个视觉 token。SMALL 为共享 256×96 场景及两个 192×192 crop，预期 96 个。逐地址使用处理器实际计价。两臂须分别不高于两次单问预算、一次 320 单问预算。
- OPEN 在 LARGE 的同像素、位置、提示和答案位上开放另一候选 crop 的读权限。SWAP 仅交换各答案着重读取的 crop。两臂用于定位错误归因。每个实际产生候选组的视频，在第一个样本额外做两张图独立重算，LARGE 对其概率平均绝对差 ≤.015 且 p99 ≤.075。CPU 验证任何视觉或文本分支不会向另一候选提供间接路径，以及各分支位置坐标精确对齐。
- 先封存全部模型概率，GT 仅进入独立离线评价。报告各方向真阳性、假阳性、Brier、固定该对原人数时的真匹配和单正例排序、空组误报、真实视觉费用、墙钟和峰值显存。用原录像或 Dance 视频分组给配对区间，KITTI 仅点估计。对两个候选都符合同句的组保留两个正例的可能性。
- 进入同预算全量回放的门槛为 LARGE 或 SMALL 的六方向 Brier 相对 TWO_SINGLE 均值退化不超过 .005，在 KITTI 两向均无超过 .015 的退化，且单正例命中率两向至少不低于 TWO_SINGLE。还要求真实预算通过、LARGE 对 SWAP 的六向 Brier 至少低 .01。两臂与未通过结果均完整报告，先导不替代官方 TrackEval。后续跟踪回放在独立登记的预算、RTMOT 匹配和严格因果约束下进行。

早期 ROI 候选隔离干预仅改变高清视觉塔可读范围，实测 KITTI 去除环境后排序变差。这轮在语言侧保持完整场景共享，改变候选特写的注意力权限。两套程序和结果按不同文件存放。 [旧视觉塔实验](face_region_isolation_20261202.md)
