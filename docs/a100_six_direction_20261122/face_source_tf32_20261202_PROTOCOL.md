# C2 冻结源 TF32 组件精度与速度

三段共享图池在 C2 只省 1.288 秒。另测内部 TensorFloat32 算术作为候选提速路径。固定 C2/0005 原图、A800 0 和原完整 MOT。两臂共同保留原骨干图、原候选分组、query batch 和近零复判。原 FP32 冻结源先跑，然后仅令 TF32 矩阵乘与卷积可用。参数、模型评估状态、图像与样本均不变。冻结教师保持原版，试验不增加问答。 [PyTorch CUDA TF32](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

原导出逐字节对 archive。TF32 另存完整原图派生资产，允许 margin、PCD、文本向量发生真实漂移。固定候选框和索引等结构文件逐字节对齐。记录分数最大与 p99 误差、符号翻转和多候选帧内首位改变、逐候选 query 平均 PCD 的余弦 p01、源组件墙钟。全程沿用现行 checkpoint、模型内部核查、显存和 GT 约束。

组件阶段只有在至少省 13.2 秒、符号翻转不超过 0.1%、多候选帧首位一致至少 99.5%、PCD 余弦 p01 至少 .999 时才进入原图至官评的配对。通过也不能直接推断 HOTA 或 2 倍端到端。正式流程、基准和原有验收精度门槛保留。
