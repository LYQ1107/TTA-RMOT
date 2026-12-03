# 持续可见候选的裁决编码试验

此前在一致区按条件拆问未提高 KITTI-V2 和 SportsMOT 的识别。固定同一批 685 个无 GT 提名且通过生产输入检查的持续可见地址，测试二值决策中的回答词偏差。研究隔离画面和指代语义，借鉴有关视觉语言模型正反问法差异的工作。先核对原封存中的地址、视觉输入 SHA、原提示 SHA、可见帧前缀和视觉 token。

在同卡、同批四地址、同一冻结 Qwen3-VL-2B-Instruct 上，各做一次真实前向：
- JOINT 使用原生产问法。
- MATCH_CODE 保留原生产运动、坐标、方位前缀和原始完整表达。两个陈述固定按「候选符合」「候选不符合」列出，分别编码为 Yes、No。
- REVERSE_CODE 输入与 MATCH_CODE 相同，仅互换两个答案词的编码。解码时反转，使用 P(No) 作为匹配概率。

批次按与标签无关的方式轮换三臂执行顺序。只使用最后一个位置原生 Yes/No 两个 logits，统一以 FP32 以上精度计算 softmax。两臂代码的平均半差作为消除共同回答词偏置的诊断，计两次语言前向和两份视觉 token。另报告以地址 SHA 奇偶唯一指定 MATCH_CODE 或 REVERSE_CODE 的单次前向臂，固定完整样本范围。计实际缓存、GPU 显存、图像和语言 token、墙钟、延迟。每臂仅一张图像组，最大可见帧不超过当前帧，所有权重不变。

所有概率封存后，独立读入官方候选真匹配。按目标与各个方向报告 Brier、正确／错误删选、正召回、FP 及真假答案编码一致率。每一方向的原入选／未入选分层保留。Dance 与 SportsMOT 按录像成对抽样，KITTI 只报点估计。衡量 MATCH_CODE 相对 JOINT 进入下一轮闭环的条件为：KITTI 与 SportsMOT 两者正确率均至少增加 3 个百分点，正召回不降，Brier 不升，SportsMOT 成对区间下限大于零，每目标前向时间不超过 JOINT 的 1.05 倍。其他读出只用于归因。这里的准确率仅针对事先被提名的持续可见候选。

[Unveiling the Ignorance of MLLMs](https://openaccess.thecvf.com/content/CVPR2025/html/Liu_Unveiling_the_Ignorance_of_MLLMs_Seeing_Clearly_Answering_Incorrectly_CVPR_2025_paper.html) · [NegVQA](https://aclanthology.org/2025.findings-acl.191/)
