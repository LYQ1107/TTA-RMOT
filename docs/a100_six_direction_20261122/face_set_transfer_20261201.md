# 稀疏注视怎样影响整份名单

上一轮计数注视先导中，递归策略在 1,465 个留出身份上更准确地预测了教师下一次会怎么答，Brier 从 0.1874 降到 0.1449，最终官方 HOTA 却比固定策略低 0.131。另有 409 次人数误差的绝对值超过 1，而当时的动作每次最多修正一人。Sports 的独立理想干预表明，C3/C4 同时修复排序和人数时有 +8.575/+10.876 HOTA 的交互项。这支持把一次注视的价值定义在整份名单上。[计数与注视先导](face_count_findings_20261201.md) · [Sports 的交叉干预](face_sports_count_rank_20261201.md)

| 来源 | 从论文中借鉴的思想 | 在当前实验中可以推翻的假设 |
|---|---|---|
| 人类视觉 | 识别可在注视区集中视觉分辨率；人类实验中的 object file 把相继观测绑定到同一物体。 | 给两个可能改变名单的对象比较注视价值。纠错仅沿同一物理 ID 保持到证据或视觉状态改变；对比相同回答的当前帧和持续纠错读出。 |
| 经典决策算法 | Bayes 最优 F1 依赖成员身份与集合大小的联合概率。 | 从当前源分数、上一帧物理成员判断构造两种解释；对每次可能的回答算期望集合 F1 以分配下一次注视。集合 F1 与官方 HOTA 的差距需实测。 |
| 递归自我改进 / 双模型协作 | 验证反馈可以支持测试时对多个专家作在线选择。 | 固定未受干预的付费位置，先预测再对照冻结教师，以 Brier 误差调整下一次注视的位置；名单推断权重固定。比较固定和递归策略的真实在线轨迹。 |

同一个成员—人数后验给出注视位置，教师回答修正该句的名单，有独立来源的核查再更新下一轮注视。LLMind 在其采样对照中把焦点固定在中心，本文的跟踪选点是基于本任务提出的新假设。Huang 等在推理任务中的结果提供了理论动机，是否适用于带噪软回答要看本实验。[LLMind，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Debnath_LLMind_Bio-inspired_Training-free_Adaptive_Visual_Representations_for_Vision-Language_Models_CVPR_2026_paper.html) · [Object files，Cognitive Psychology](https://pubmed.ncbi.nlm.nih.gov/1582172/) · [Bayes 最优 F1，JMLR](https://www.jmlr.org/papers/v15/waegeman14a.html) · [Verifier feedback，ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/592729d610953abb6d16065773316d00-Abstract-Conference.html)

## 外观输入的独立核验

历史方法及本轮全量对照沿用冻结 DINOv2 ViT-B/14 的逐帧外观特征，含 86,580,480 个参数。冻结教师只有 Qwen3-VL-2B。这种输入依赖和从预计算特征开始的耗时须分别披露。[模型与权重核验](query_independent_DINO_asset_verification_20261125.json)

在看到本轮官方结果之前固定一个三视频检查。在 C1/dancetrack0004、C2/0005 和 C3/v_00HRwkvvjtQ_c001 上，替换外观核的输入为 FlexHook 同一帧、同一物理候选在已给定全部句子上的 PCD 平均向量，沿句子按 float64 求均值后转换为 float32。其余部分复用 RECURSIVE/MEMORY，包括冻结 Qwen、支付规则和因果历史。每臂使用独立真实问答。比较各视频的原方法与替换后 HOTA、DetA、AssA、IDF1、问数、动作差异和双向行数变化。该检验考察去掉独立外观 backbone 后的可运行性和实测代价。三视频不用于宣布六方向达标。

对原全量臂单独补做三视频同卡运行。记录从已准备的公用输入到输出的含教师加载墙钟、与 100% 单框及双视野 4,800 步对照的倍率、实批大小、缓存命中和预测重现。原始图像到公用学生特征的时间单独列出可验证范围。
