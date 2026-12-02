# 同一轨迹按事件更新外观的 CPU 容量检查

逐帧 DINO 是已确认的共同前端成本。流式视觉模型的选择性重算启发本检查。只复用同一物理 ID 的过去 DINO 向量，判断依据是当前已经存在的 MOT 几何。候选、教师、融合、预算均沿用独立冷启动 F25 的三个计时视频。缓存当前外观与跨帧选择是这里的改动。 [Eventful Transformers](https://arxiv.org/abs/2308.13494) · [STC-VLA，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Wang_Accelerating_Streaming_Video_Large_Language_Models_via_Hierarchical_Token_Compression_CVPR_2026_paper.pdf)

- DENSE 使用每帧实际 DINO。FIXED4 对每条轨迹从首次开始每约 1/4 秒更新，最小步长 1 帧，边界向上取整。EVENT 每轨迹首次、距离上次测量达 1/2 秒、框中心相对上次移过上次半个框对角线、框面积变化超过 1.5 倍的任一条件触发重测。原先验证过的 RGB 采样另行维持，所有阈值在任何新结果前固定。
- 报告需要计算的候选数、帧数、特征有效性差异、与当帧实际向量的余弦分位数、首个选题差异前的真实答复比例。截掉最后一半重建时，必须逐项复现所有已发生的刷新。用旧实答按顺序校验请求，首次不同即停止，禁止使用别的问题代答；仅在全程请求一致时比较完整已封存预测。生成进程零 GT、零 GPU、零教师。此阶段只回答能省多少抽取，以及能否原样复用已封存答复。相似度或部分前缀均不作为精度证据。
