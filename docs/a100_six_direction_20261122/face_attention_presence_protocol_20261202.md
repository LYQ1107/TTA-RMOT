# 同一次全图观察的局部注意证据能否校验整句存在

2026-12-02。此前真实单框复核难以恢复高置信门控错拒。VisER 把对象局部视觉证据与语言依赖分开。CORAL 用对称视觉扰动检查支持，但其误发现保证依赖自己的扰动和模型假设。SpatialCF 对实际视觉信息与先验得分使用成对反事实。这个离线试验不修改中性视觉基线，也不宣称统计控制。 [VisER](https://arxiv.org/abs/2608.30480) · [CORAL](https://arxiv.org/abs/2609.38979) · [SpatialCF](https://arxiv.org/abs/2611.38120)

- 全局使用上一轮已封存 198 图像时刻、3,706 帧–句子列表和同样的固定候选。从同一次无框全图前向读出 Yes、No logits 和各候选的短语区域平均注意密度。原定选头及同图中性文本完全不变。全部领域、全部列表一并报告。冻结教师与 FlexHook 不再运行。
- A 为该句各候选相对同候选同图中性描述的 log 密度比。REL 使用 max A，WRONG 用帧内按唯一 list ID 循环重排后的句子对应注意力，SALIENCE 直接用原始最大注意密度；WHOLE 仅用当前全图原 logits 差。
- PRIMARY 为 WHOLE + max A，SHAM 为 WHOLE + max A_wrong；另报 WHOLE−NEUTRAL（全图原 logits 减同图中性问 logits）和 CROP（同一次探针中所有付费局部答的最大概率）。固定组合系数 1，所有定义在结果前确定。本轮不按 GT、注意力支持或 Yes 选择样本。
- 生成端先逐个核验 SHA，记录数和分数封存后才可跑独立 GT 诊断。主要真值为该时刻官方过滤后的目标存在；附带同帧固定候选是否至少有一条 IoU≥.5 的一对一匹配。Dance 额外将同录像的同一句子取已观测最大分，标签为全段有无目标。这项聚合只作 DEV 诊断。
- 报告每目标、每原视频等权 AUROC 和 average precision，并给出有效视频数和同帧有目标数。同一物理 Sports 视频的片段使用同一原视频簇。所有单类视频的 AUROC 未定义，不纳入。跟踪端无权据此直接放行。若 Dance 与另外至少一目标的 PRIMARY 在同真值下同时高于 WHOLE、SHAM 及 WHOLE−NEUTRAL，才优先精测这个通道；三段抽样的 Dance 和纯分数不构成 HOTA 或可靠性确认。
