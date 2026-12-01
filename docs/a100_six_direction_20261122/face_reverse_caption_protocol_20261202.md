# 从同一幅候选双视野反向验证原指代句

之前的全景坐标和已封存历史在 KITTI 的明确动静/方位上无法稳定增加真命中。此处换读出机制。借鉴 BLiM 的反向描述似然和语言先验分析，检验冻结 Qwen 的同一候选视觉前缀能否服务多条完整指代句。它不使用 BLiM 的 LoRA 或检索模型。现有属性/单词重用丢掉句子条件，此处保留完整原文。 [BLiM §2–3](https://openaccess.thecvf.com/content/ICCV2025/papers/Ko_Bidirectional_Likelihood_Estimation_with_Multi-Modal_Large_Language_Models_for_Text-Video_ICCV_2025_paper.pdf) · [语言先验研究](https://proceedings.mlr.press/v235/lin24c.html)

- 用完整 74 个目标视频，折成固定 C1–C6 的 148 个方向–视频。Dance 与 SportsMOT 取每视频一个中部采样帧，KITTI 取每视频 20%/40%/60%/80% 四个采样帧。按登记位置向近处找拥有至少三个候选的候选帧。优先唯一帧，排除已用于旧三轮坐标探针的完全相同地址（视频及帧）。每帧最多四个真实表达。KITTI 优先从 moving/still/direction/other 各取一个；SportsMOT 优先纳入可用的 goalkeeper/libero，再加入其他；Dance 按固定摘要取四个。优先该句至少一个方向的封存父方法输出人数在 (0,N)，完全并列按固定摘要，类别无匹配记录并从其它表达补齐。使用全部原 MOT 候选，共用同一时点。像素仅当前时点。按方向沿用父方法人数 k，包括 0、N。
- 每个物理候选只渲染一对图片，最长边 448 的当前全景含该候选橙框，另一个 320 正方扩边裁剪为当前中央凹。同一像素用于两臂。YESNO 在视觉前缀后分支向原句询问 Yes/No，使用该两词原始 logit 差。REVERSE 在视觉前缀后一次性并行读取原句各 token 的条件 log-prob 均值，不生成文本，不调用新的模型。每种评分独立只做一次共同视觉前缀，各自对全部句子分支。进行共享与不共享数值核对；报告两法累计模型秒、从调度到封存墙钟、视觉次数、token、峰值显存，额外对照不列作部署成本。
- CENTERED 从每个候选的 REVERSE 减掉它在同一帧四句上的均值，用来去除总是容易描述的候选倾向。FUSED 取同帧 CENTERED 与 YESNO 的并列中秩百分位平均。SHAM 以固定循环挪动 CENTERED 的查询列，其余不动。按原物理 ID 升序打破相同分数，输出严格 k 条。保留父名单、YESNO、REVERSE、CENTERED、FUSED 与 SHAM。所有读出先封存，官方匹配代理标签只在独立评估读取。全部 DEV，主要指标为可实际换人列表的 F1、真匹配及分组，全部列表/行数另列。
- 推进条件为 FUSED F1 相对 YESNO 与 SHAM 的六向等权提升均至少 .02，C2 与 C5 均正且方向中至少 4/6 严格优于 YESNO，REVERSE 模型秒不超过共享前缀 YESNO 的 1.20 倍。若未达标，报告真实语义低于何种对照。多句反向评分先检验是否有独立证据，后续才可能经独立复核作为主动选择和递归信号。禁 GT、禁未来帧、禁改固定权重及候选。
