# 同费服饰核验的因果历史裁剪

晋级 False。全 532 对纳入固定人数分析。历史只有更少候选框重叠时才替换，对无支持地址精确复用原分数。

| 方向 | 原配对 | 服饰配对 | 有改动配对 | 实际改动地址 | 两历史选帧不同 |
|---|---|---|---|---|---|
| C1 | 81 | 81 | 47 | 59 | 48 |
| C2 | 32 | 0 | 0 | 0 | 0 |
| C3 | 140 | 126 | 38 | 41 | 34 |
| C4 | 168 | 149 | 34 | 37 | 32 |
| C5 | 32 | 3 | 1 | 1 | 1 |
| C6 | 79 | 79 | 52 | 64 | 56 |

| 方向 | 人数提供者 | 读出 | 固定名额 | 旧提名真确认 | 新提名真确认 | 新提名阈值真 | 新提名阈值假 |
|---|---|---|---|---|---|---|---|
| C1 | prior_count | CURRENT | 25 | 5 | 9 | 9 | 20 |
| C1 | prior_count | RECENT | 25 | 4 | 9 | 9 | 20 |
| C1 | prior_count | OWNED | 25 | 5 | 9 | 9 | 18 |
| C1 | residual_count | CURRENT | 29 | 5 | 9 | 9 | 20 |
| C1 | residual_count | RECENT | 29 | 5 | 9 | 9 | 20 |
| C1 | residual_count | OWNED | 29 | 7 | 9 | 9 | 18 |
| C2 | prior_count | CURRENT | 4 | 1 | 0 | 0 | 4 |
| C2 | prior_count | RECENT | 4 | 1 | 0 | 0 | 4 |
| C2 | prior_count | OWNED | 4 | 1 | 0 | 0 | 4 |
| C2 | residual_count | CURRENT | 4 | 1 | 0 | 0 | 4 |
| C2 | residual_count | RECENT | 4 | 1 | 0 | 0 | 4 |
| C2 | residual_count | OWNED | 4 | 1 | 0 | 0 | 4 |
| C3 | prior_count | CURRENT | 45 | 27 | 33 | 54 | 7 |
| C3 | prior_count | RECENT | 45 | 27 | 33 | 55 | 7 |
| C3 | prior_count | OWNED | 45 | 28 | 33 | 58 | 6 |
| C3 | residual_count | CURRENT | 61 | 26 | 54 | 54 | 7 |
| C3 | residual_count | RECENT | 61 | 26 | 54 | 55 | 7 |
| C3 | residual_count | OWNED | 61 | 26 | 54 | 58 | 6 |
| C4 | prior_count | CURRENT | 45 | 40 | 38 | 73 | 14 |
| C4 | prior_count | RECENT | 45 | 39 | 38 | 74 | 14 |
| C4 | prior_count | OWNED | 45 | 40 | 38 | 75 | 14 |
| C4 | residual_count | CURRENT | 87 | 41 | 73 | 73 | 14 |
| C4 | residual_count | RECENT | 87 | 41 | 73 | 74 | 14 |
| C4 | residual_count | OWNED | 87 | 41 | 73 | 75 | 14 |
| C5 | prior_count | CURRENT | 3 | 0 | 1 | 3 | 5 |
| C5 | prior_count | RECENT | 3 | 0 | 1 | 3 | 5 |
| C5 | prior_count | OWNED | 3 | 0 | 1 | 3 | 5 |
| C5 | residual_count | CURRENT | 8 | 0 | 3 | 3 | 5 |
| C5 | residual_count | RECENT | 8 | 0 | 3 | 3 | 5 |
| C5 | residual_count | OWNED | 8 | 0 | 3 | 3 | 5 |
| C6 | prior_count | CURRENT | 11 | 1 | 2 | 5 | 18 |
| C6 | prior_count | RECENT | 11 | 1 | 2 | 5 | 18 |
| C6 | prior_count | OWNED | 11 | 1 | 2 | 7 | 17 |
| C6 | residual_count | CURRENT | 23 | 4 | 5 | 5 | 18 |
| C6 | residual_count | RECENT | 23 | 3 | 6 | 5 | 18 |
| C6 | residual_count | OWNED | 23 | 3 | 6 | 7 | 17 |

| 方向 | 前向 | 视觉 token | 语言 token | 前向秒 | 峰值字节 |
|---|---|---|---|---|---|
| C1 | 118 | 11800 | 6800 | 5.614 | 4497180672 |
| C3 | 82 | 8200 | 4550 | 3.720 | 4497180672 |
| C4 | 74 | 7400 | 4146 | 2.706 | 4497180672 |
| C5 | 2 | 200 | 116 | 0.080 | 4495050752 |
| C6 | 128 | 12800 | 7402 | 7.729 | 4495391744 |

原当前视图请求 key 与图片哈希逐地址复现。新增答复封存前未读取 GT。历史两臂同图像维度，固定队列调用量和视觉 token。

[预登记](face_paid_clean_history_20261203_PROTOCOL.md) · [完整区间和运行收据](face_paid_clean_history_20261203.json)

## 归因与实测成本

8 张 A800 完成 61 个有可用历史的方向–视频、172 个原配对中的候选替换。202 个候选有历史可替代，171 个候选的最少重叠帧与最近合格帧不同。实际新冻结前向 404 次、40,400 个视觉 token，两个历史臂各占一半，单候选使用一张原尺寸裁剪。并行墙钟 39.41 秒，峰值分配 4.19 GiB。现有 CURRENT 结果按输入哈希逐候选核对。其余候选沿用原封存结果。无额外来源模型或 GT 选择。

C3 衣着榜外候选的阈值真确认从 54 到 58，假从 7 到 6。C4 真确认从 73 到 75，假仍为 14。C4 原有 14 个假确认中只有 3 个在可观察的历史范围，三个都未被新视图纠正。两种共同确认名额中 C3/C4 的榜外真确认总数均与原当前视图相等。过去少遮挡裁剪存在局部效果，联合准入未通过。

封存后进行的容量诊断表明，C4 旧逐剪辑预算 45 个名额时，两种提名的真确认上界都为 40。把名额只在同一原录像内放开，旧／新提名上界为 43／44；把名额汇总到方向级，均为 45。这个差异说明已买到的候选与旧名额分布错位。改进已有分数的排序至多追回 C4 丢掉的两个真确认，超过 40 需要不同的候选支持或名额位置。该上界限于已测候选，不依赖也不替代完整 RMOT 评测。 [容量诊断](face_paid_clean_history_20261203_CAPACITY.md)

相关的在线跟踪研究也通过评估观测可靠性控制外观模板更新。这里保留固定的框与 ID，只更换冻结教师在当前付费时刻看到的服饰图像。 [Wan 与 Ni，2026](https://www.mdpi.com/2079-9292/15/14/3151)
