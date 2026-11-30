# 带已知选择概率的视觉核查

已付费样本与独立候选的改善方向常不一致。固定 reciprocal-rank 试验所得 RAW 与 BOTH 两份预报，采用 search_feasibility 已封存的完整列表与原 CROP 答案；每个探针列表只揭示一个答案，另以全部候选答案作离线教师参照。该探针的每列表一问预算与部署视频的时钟不同，实际新增调用为零。比较 (i) 均匀抽取；(ii) 已知概率 a_i=0.5/N+0.5|BOTH_i−RAW_i|/Σ|BOTH−RAW|，全相等时均匀；(iii) 最大分歧确定性核查（并列取较小 track ID，仅描述偏差）。每个列表使用清单中预先给出的 subseed 对两个随机臂生成同一个 U[0,1) 分位点。

当前局部核查的 Brier 改善 d_i=(RAW_i−y_i)²−(BOTH_i−y_i)²，随机臂估计列表均值 d_i/(Na_i)。先锁定动作与预报，再读取选中位置的封存教师回答。按视频复位，当前帧全部列表同时选题，再统一更新一个 [0,1] 信任权重 w。初始单位岭精度、均值 0.5，后续分子累加 (BOTH_i−RAW_i)(y_i−RAW_i)/(Na_i)，分母累加 (BOTH_i−RAW_i)²/(Na_i)；确定性臂只使用原样本、权重 1。下一帧预报采用 RAW+w(BOTH−RAW)。这个递归估计针对教师的候选平均平方误差，不能消除教师概念误差。与固定各半、RAW、BOTH 同时报出。在逐列表的独立评测中由全量 CROP 计算估计的偏差与设计均方误差，再用真实 GT 比较各读出的候选 Brier 和数量 MAE。说明抽样导致的误差能否与教师对真值的误差区分。固定全部口径后计算；无 HOTA 推断。[Kossen 等，ICML](https://proceedings.mlr.press/v139/kossen21a.html) · [Zrnic 与 Candès，ICML](https://proceedings.mlr.press/v235/zrnic24a.html)
