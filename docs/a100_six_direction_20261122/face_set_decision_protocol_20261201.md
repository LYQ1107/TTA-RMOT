# 用预期集合 F1 同时决定核查谁、输出几人

SportsMOT 的完整反事实表明只有同时给对人数与成员才能在两方向取得 80.224 HOTA；人数方差先导的 644 个错误付费批中 409 个超出正负一人。以下是依据这两项开发结果制定的新原型。

周边线索取此前最近一个已观测帧中同一物理 ID 的 VISUAL 成员判断（0.8/0.2），新出现者用当前源模型概率。另一种解释用全部当前候选的冻结 sigmoid(margin)。每种解释内成员是独立伯努利，两种解释的混合允许身份与总人数相关，人数覆盖从 0 到全部候选。用多项式卷积求 P(i 属于目标, K=k)，按 General F-measure Maximizer 同时决定成员和人数，包括空集。该目标是可检验的帧内代理，官方 HOTA 仍是最终验收指标。[经典集合决策](https://www.jmlr.org/papers/v15/waegeman14a.html) · [生物启发的视野采样，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Debnath_LLMind_Bio-inspired_Training-free_Adaptive_Visual_Representations_for_Vision-Language_Models_CVPR_2026_paper.pdf)

CPU 机制检验沿用封存的 148 单元 25% 原付费流，用相同查询、相同帧的互不重叠双人对，按原支付顺序配对。比较先核查哪一个人的预期集合 F1 增量。教师 Yes/No 通道 0.8/0.2。固定臂两种解释各占一半；递归臂从相同初值起，在此前独立验证过的另一人上对两解释的付费软回答预报拟合有界 Brier 权重，岭项 (w−0.5)^2，每视频重置，每个验证身份–句子最多更新一次。同批所有预报先锁定，再交付回答；第一人的软回答用两种硬回答后验的概率加权（Jeffrey 更新），预测另一名留出者。两种臂各自报告实际先看谁、问后对留出教师回答及事后 GT 的误差，并在同一留出对象上与问前无条件预测比较。真实双人问答已付费，回放使用了这两个回答，不记作单问可部署成绩。选择与递归进程 GT 打开必须为零，输出封存后另行读取 GT。闭式推断与逐子集、逐回答枚举核对。[验证者反馈与在线学习，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/592729d610953abb6d16065773316d00-Abstract-Conference.html)
