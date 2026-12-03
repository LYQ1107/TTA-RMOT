# 区分视觉反证与证据不足的读出

在看到裁决编码结果以后登记。复用同一批 685 个持续可见地址，作为同批 DEV 机制试验。在同一冻结教师、图像、生产坐标与运动线索下，比较三种每址一次前向的问法。

- JOINT 使用原生产问法，Yes／No。
- DIRECT2 用具有自然语义的两个单 token，Match 表示候选与整句匹配，Conflict 表示反证支持不匹配。
- DIRECT3 保留 DIRECT2 的两个选项，额外允许 Unknown 表示视觉证据不足。在三个指定 token 取最大值，遇到 Unknown 保留原前缀一致状态，不写入新的正负答复。Brier 使用 p(Match)+p(Unknown)×原状态。

语义、图像和可读前缀逐址对齐旧封存。指定 token 必须分别编码为一个不同 token。三臂相同批量及逐址视觉 token，按照与标签无关的视频哈希加批次序轮换。保存完整 logits、实际语言 token、调用数、显存、耗时及冻结签名。概率封存后，独立 GT 进程统计准确率、Brier、正召回、误检、Unknown 比例和原模型输出是否落在指定词集合。

离线加入同覆盖率的 JOINT 参照：每个目标按距 0.5 最近排序，把与 DIRECT3 同数量的地址保留原前缀一致状态。该参照使用封存后整批分数设置覆盖率，没有在线部署权。晋级 DIRECT3 需同一视觉成本、KITTI 与 SportsMOT 各增加至少 3 个百分点准确率、正召回不降、Brier 不升，且相对同覆盖率参照的准确率更高。SportsMOT 对原问法的配对区间下界须大于 0。GPU 前向时间以本轮配对实测为准，限 JOINT 的 1.05 倍。未达到时保留原问法，报告拒答发生频率和是否主要由词表造成。该探针不能替代整集 RMOT 官评。

[When Visual Evidence Is Insufficient](https://arxiv.org/abs/2610.37430) · [Seeing Isn't Knowing](https://arxiv.org/abs/2605.30557)
