# 同槽答复的留身份视觉残差校正

准入 False。复用全部 532 个已封存配对及 148 单元因果历史，新增教师调用零。

| 方向 | 固定名额来源 | 方案 | 名额 | 原榜外候选真确认 | 检索候选真确认 |
|---|---|---|---|---|---|
| C1 | prior_count | TEACHER | 25 | 5 | 9 |
| C1 | prior_count | PRIOR | 25 | 7 | 11 |
| C1 | prior_count | FIXED | 25 | 5 | 9 |
| C1 | prior_count | LOCAL | 25 | 5 | 9 |
| C1 | prior_count | PAST | 25 | 5 | 9 |
| C1 | residual_count | TEACHER | 29 | 5 | 9 |
| C1 | residual_count | PRIOR | 29 | 8 | 11 |
| C1 | residual_count | FIXED | 29 | 6 | 9 |
| C1 | residual_count | LOCAL | 29 | 6 | 9 |
| C1 | residual_count | PAST | 29 | 5 | 9 |
| C2 | prior_count | TEACHER | 4 | 1 | 0 |
| C2 | prior_count | PRIOR | 4 | 0 | 0 |
| C2 | prior_count | FIXED | 4 | 1 | 0 |
| C2 | prior_count | LOCAL | 4 | 1 | 0 |
| C2 | prior_count | PAST | 4 | 1 | 0 |
| C2 | residual_count | TEACHER | 4 | 1 | 0 |
| C2 | residual_count | PRIOR | 4 | 0 | 0 |
| C2 | residual_count | FIXED | 4 | 1 | 0 |
| C2 | residual_count | LOCAL | 4 | 1 | 0 |
| C2 | residual_count | PAST | 4 | 1 | 0 |
| C3 | prior_count | TEACHER | 45 | 27 | 33 |
| C3 | prior_count | PRIOR | 45 | 25 | 29 |
| C3 | prior_count | FIXED | 45 | 27 | 33 |
| C3 | prior_count | LOCAL | 45 | 27 | 33 |
| C3 | prior_count | PAST | 45 | 27 | 33 |
| C3 | residual_count | TEACHER | 61 | 26 | 54 |
| C3 | residual_count | PRIOR | 61 | 23 | 46 |
| C3 | residual_count | FIXED | 61 | 26 | 54 |
| C3 | residual_count | LOCAL | 61 | 26 | 54 |
| C3 | residual_count | PAST | 61 | 26 | 54 |
| C4 | prior_count | TEACHER | 45 | 40 | 38 |
| C4 | prior_count | PRIOR | 45 | 35 | 37 |
| C4 | prior_count | FIXED | 45 | 40 | 38 |
| C4 | prior_count | LOCAL | 45 | 40 | 38 |
| C4 | prior_count | PAST | 45 | 40 | 38 |
| C4 | residual_count | TEACHER | 87 | 41 | 73 |
| C4 | residual_count | PRIOR | 87 | 40 | 71 |
| C4 | residual_count | FIXED | 87 | 41 | 73 |
| C4 | residual_count | LOCAL | 87 | 41 | 73 |
| C4 | residual_count | PAST | 87 | 41 | 73 |
| C5 | prior_count | TEACHER | 3 | 0 | 1 |
| C5 | prior_count | PRIOR | 3 | 0 | 1 |
| C5 | prior_count | FIXED | 3 | 0 | 1 |
| C5 | prior_count | LOCAL | 3 | 0 | 1 |
| C5 | prior_count | PAST | 3 | 0 | 1 |
| C5 | residual_count | TEACHER | 8 | 0 | 3 |
| C5 | residual_count | PRIOR | 8 | 0 | 2 |
| C5 | residual_count | FIXED | 8 | 0 | 3 |
| C5 | residual_count | LOCAL | 8 | 0 | 3 |
| C5 | residual_count | PAST | 8 | 0 | 3 |
| C6 | prior_count | TEACHER | 11 | 1 | 2 |
| C6 | prior_count | PRIOR | 11 | 1 | 2 |
| C6 | prior_count | FIXED | 11 | 1 | 2 |
| C6 | prior_count | LOCAL | 11 | 1 | 2 |
| C6 | prior_count | PAST | 11 | 1 | 2 |
| C6 | residual_count | TEACHER | 23 | 4 | 5 |
| C6 | residual_count | PRIOR | 23 | 2 | 3 |
| C6 | residual_count | FIXED | 23 | 4 | 5 |
| C6 | residual_count | LOCAL | 23 | 4 | 5 |
| C6 | residual_count | PAST | 23 | 4 | 5 |

| 方向 | 固定名额来源 | 比较 | 真确认差 | 95% 录像区间 |
|---|---|---|---|---|
| C1 | prior_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C1 | prior_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C1 | prior_count | PAST_1-TEACHER_0 | 4 | [-0.13636363636363635, 0.4359374999999998] |
| C1 | prior_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C1 | prior_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C1 | residual_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C1 | residual_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C1 | residual_count | PAST_1-TEACHER_0 | 4 | [-0.08705533596837944, 0.4] |
| C1 | residual_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C1 | residual_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C2 | prior_count | PAST_1-FIXED_1 | 0 | None |
| C2 | prior_count | PAST_1-TEACHER_1 | 0 | None |
| C2 | prior_count | PAST_1-TEACHER_0 | -1 | None |
| C2 | prior_count | LOCAL_1-FIXED_1 | 0 | None |
| C2 | prior_count | FIXED_1-TEACHER_1 | 0 | None |
| C2 | residual_count | PAST_1-FIXED_1 | 0 | None |
| C2 | residual_count | PAST_1-TEACHER_1 | 0 | None |
| C2 | residual_count | PAST_1-TEACHER_0 | -1 | None |
| C2 | residual_count | LOCAL_1-FIXED_1 | 0 | None |
| C2 | residual_count | FIXED_1-TEACHER_1 | 0 | None |
| C3 | prior_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C3 | prior_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C3 | prior_count | PAST_1-TEACHER_0 | 6 | [-0.13046338672768878, 0.3] |
| C3 | prior_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C3 | prior_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C3 | residual_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C3 | residual_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C3 | residual_count | PAST_1-TEACHER_0 | 28 | [0.18419709989258862, 0.632360444177671] |
| C3 | residual_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C3 | residual_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C4 | prior_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C4 | prior_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C4 | prior_count | PAST_1-TEACHER_0 | -2 | [-0.12121212121212122, 0.0] |
| C4 | prior_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C4 | prior_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C4 | residual_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C4 | residual_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C4 | residual_count | PAST_1-TEACHER_0 | 32 | [0.17851890756302521, 0.48] |
| C4 | residual_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C4 | residual_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C5 | prior_count | PAST_1-FIXED_1 | 0 | None |
| C5 | prior_count | PAST_1-TEACHER_1 | 0 | None |
| C5 | prior_count | PAST_1-TEACHER_0 | 1 | None |
| C5 | prior_count | LOCAL_1-FIXED_1 | 0 | None |
| C5 | prior_count | FIXED_1-TEACHER_1 | 0 | None |
| C5 | residual_count | PAST_1-FIXED_1 | 0 | None |
| C5 | residual_count | PAST_1-TEACHER_1 | 0 | None |
| C5 | residual_count | PAST_1-TEACHER_0 | 3 | None |
| C5 | residual_count | LOCAL_1-FIXED_1 | 0 | None |
| C5 | residual_count | FIXED_1-TEACHER_1 | 0 | None |
| C6 | prior_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C6 | prior_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C6 | prior_count | PAST_1-TEACHER_0 | 1 | [0.0, 0.33409090909090494] |
| C6 | prior_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C6 | prior_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C6 | residual_count | PAST_1-FIXED_1 | 0 | [0.0, 0.0] |
| C6 | residual_count | PAST_1-TEACHER_1 | 0 | [0.0, 0.0] |
| C6 | residual_count | PAST_1-TEACHER_0 | 1 | [0.0, 0.17647058823529413] |
| C6 | residual_count | LOCAL_1-FIXED_1 | 0 | [0.0, 0.0] |
| C6 | residual_count | FIXED_1-TEACHER_1 | 0 | [0.0, 0.0] |

| 方向 | 独立已付费身份／视路 | 源 Brier | 融合 Brier | 固定 Brier | 本视频 Brier | 跨录像 Brier |
|---|---|---|---|---|---|---|
| C1 | 143 | 0.084 | 0.091 | 0.086 | 0.086 | 0.085 |
| C2 | 559 | 0.055 | 0.056 | 0.055 | 0.055 | 0.055 |
| C3 | 124 | 0.076 | 0.070 | 0.071 | 0.071 | 0.071 |
| C4 | 182 | 0.086 | 0.060 | 0.071 | 0.068 | 0.062 |
| C5 | 528 | 0.062 | 0.062 | 0.062 | 0.062 | 0.062 |
| C6 | 71 | 0.077 | 0.082 | 0.078 | 0.078 | 0.078 |

CPU 生成与复核 54.76 秒。先封存预测分数，再以官方过滤匹配独立计数。

[事前规程](face_paid_residual_fusion_20261203_PROTOCOL.md) · [逐录像结果与完整门槛](face_paid_residual_fusion_20261203.json)

## 诊断结论

148 段旧账本上逐行复现 14,038 个原付费问前预报。本次只在已有付费时刻和已封存探针时刻读取冻结 PCD，保持所有候选与原收据。C4 只有 182 个独立身份／视路的有效反馈，训练目标是过去教师的软答案。独立跨录像更新把同类问前的 Brier 从固定混合 0.07077 降到 0.06187。在原低确认名额下，C3 新提名仍为 33 个真确认，对照 27；C4 的各个对教师的混合仍为 38，对照 40。两种共同名额下，跨录像权重没有改变任何方向的真确认总数。现有 PCD 校正没有补上 C4 的排序缺口。

本实验只复评原配对的分数，不生成新的全跟踪输出。正式六向 HOTA 保持 45.169858。对 C4 的 14 个榜外高置信假确认进行事后归因，其中 10 个是颜色外观表述、4 个是自由人提示。颜色外观先检验过去更少重叠的中央凹裁剪，角色另需同帧上下文。
