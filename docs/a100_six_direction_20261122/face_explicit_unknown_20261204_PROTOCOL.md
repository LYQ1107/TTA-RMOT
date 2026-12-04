# 原双视野的显式证据不足

已付费整句覆盖内，57.56% 的错误来自教师没有产生高置信答案。再次询问同一二分类未带来全量收益。近期 VOS 工作将诊断和写入的可靠性分开处理，并在证据不足时保留原记忆。这里检验冻结 2B 的语言头在原图、同一付费地址上能否识别自身不足。 [已付费误差分解](face_causal_occlusion_repair_20261204.md) · [Evidence-Driven Failure Diagnosis and Recovery](https://arxiv.org/abs/2611.38601)

用原场景路由封存的 1,934 个双视野 FULL 初问，保留物理焦点、448 全景、特写、因果尾迹、表达、帧、原预算和短记忆接管规则。对每个地址单独计算三个臂，交错运行，逐项核对图像 SHA 和尾迹帧。ORIGINAL 完全复现原提示。BINARY 在原问题后要求以 Yes 或 No 回答，并说明肯定须有足够可观察证据。EXPLICIT 使用相同证据说明并允许在无法判断时回答 Unknown。每个臂每地址只调用一次。三个备选词按冻结 tokenizer 的首 token 输出 logits，从词表归一化质量另列。原模型、权重、图像 token 及一次调用的视觉预算完全相同，逐臂报告实际语言 token、缓存和耗时。

读出按原 .8 门槛保持短记忆方案。ORIGINAL 与 BINARY 使用各自 Yes/No 归一概率。CONDITIONAL 使用 EXPLICIT 的 Yes/No 条件概率。UNKNOWN_GATE 使用 EXPLICIT 的三分类全归一 Yes 概率。未达门槛沿用原读出，保持原名单及更早实际证据，单个位置不会引入额外核查。新读出仍仅作 FIRST 肯定写入。比较每个臂的真实肯定、错误肯定、Brier、完整标签下的 AUROC，以及在和 BINARY 相同覆盖时的错误率。匹配覆盖是离线诊断，不进入阈值。单独报告双向 KITTI 和原有低置信区域中的实测信号。

四个读出都在 148 个方向–视频、3,506 条表达上复放。CPU 检查归一化、未观察三类、半段前缀和原短记忆接管。所有新名单先封存，再独立 TrackEval；官方聚合误差须为 0.0。Dance 按视频、SportsMOT 按原录像双向配对 bootstrap 2,000 次，KITTI 只报点估计。主要比较 UNKNOWN_GATE 对 BINARY、ORIGINAL、PARENT，以及 CONDITIONAL 对 BINARY。UNKNOWN_GATE 晋级须比 BINARY 至少 +0.15 HOTA，宏配对区间下界为正，至少四方向为正，且两 KITTI 合计正确新增行保留率至少 95%。晋级后才在现行更强 F25 上验证同实际视觉与文本成本的前瞻性读出。当前比较是锁定已发生选题的条件回放，所有结果均为 DEV。
