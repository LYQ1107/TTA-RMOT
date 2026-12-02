# 原账本排序的支撑分解

六方向、148 单元。把已封存的真实 5,818 个换位严格分成同表述有证据和只有跨表述证据两组。组别使用当前帧以前且在被比较两轨迹的留折外的答复。两组并集逐行复现原 RECURSIVE。

按相同最终人数用冻结 margin 排序，419 对中有 137 对呈现教师肯定在外、否定在内；已付费后的 BASE 为 0 对。两个读出的差异是这 419 对上的直接观察，且同处榜内或榜外的对不构成可换位。

只保留同表述支撑的 2,708 次换位，宏 HOTA 降 .010931，真修复 352、真→错 684。仅跨表述的 3,110 次换位只出现在 KITTI 的 C2/C5，宏 HOTA 降 .009202，真修复 434、真→错 726。删掉跨表述支撑的换位仍未恢复原性能。C5 的车辆跨表述切面仅 4 次真修复，同时发生 214 次真→错；方位切面是 8 和 192。C2 的动词运动切面可见局部真修复，这种方向依赖的结果不能外推为全部 KITTI 表述上的排行收益。

| 方法 | 宏 HOTA | 相对 BASE |
|---|---|---|
| BASE | 45.170 | 0.000 |
| RECURSIVE | 45.150 | -0.020 |
| SAME_QUERY | 45.159 | -0.011 |
| CROSS_QUERY_ONLY | 45.161 | -0.009 |

| 方向 | 原配对 | 原人数与冻结排序下可换 |
|---|---|---|
| C1 | 19 | 4 |
| C2 | 189 | 74 |
| C3 | 23 | 2 |
| C4 | 18 | 2 |
| C5 | 155 | 52 |
| C6 | 15 | 3 |

同一最终人数下的冻结 margin 只用于诊断排序，不能还原原模型在提问之前的全部状态。

| 方向 | 支撑 | 切面 | 换位 | 真修复 | 真→错 | 都真 | 都不匹配 |
|---|---|---|---|---|---|---|---|
| C1 | SAME_QUERY | all | 194 | 4 | 3 | 102 | 85 |
| C1 | SAME_QUERY | nonoverlapping | 193 | 4 | 3 | 101 | 85 |
| C1 | SAME_QUERY | overlapping | 1 | 0 | 0 | 1 | 0 |
| C2 | SAME_QUERY | all | 1016 | 137 | 295 | 36 | 548 |
| C2 | SAME_QUERY | vehicle | 729 | 101 | 181 | 32 | 415 |
| C2 | SAME_QUERY | motion_unspecified | 842 | 80 | 289 | 7 | 466 |
| C2 | SAME_QUERY | no_side | 459 | 107 | 98 | 35 | 219 |
| C2 | SAME_QUERY | moving | 174 | 57 | 6 | 29 | 82 |
| C2 | SAME_QUERY | side | 557 | 30 | 197 | 1 | 329 |
| C2 | SAME_QUERY | person | 146 | 2 | 69 | 0 | 75 |
| C2 | SAME_QUERY | other | 141 | 34 | 45 | 4 | 58 |
| C2 | CROSS_QUERY_ONLY | all | 2507 | 409 | 472 | 92 | 1534 |
| C2 | CROSS_QUERY_ONLY | vehicle | 1365 | 187 | 172 | 77 | 929 |
| C2 | CROSS_QUERY_ONLY | motion_unspecified | 1881 | 281 | 461 | 34 | 1105 |
| C2 | CROSS_QUERY_ONLY | side | 982 | 88 | 241 | 40 | 613 |
| C2 | CROSS_QUERY_ONLY | no_side | 1525 | 321 | 231 | 52 | 921 |
| C2 | CROSS_QUERY_ONLY | static | 71 | 30 | 1 | 20 | 20 |
| C2 | CROSS_QUERY_ONLY | moving | 555 | 98 | 10 | 38 | 409 |
| C2 | CROSS_QUERY_ONLY | person | 1112 | 222 | 294 | 15 | 581 |
| C2 | CROSS_QUERY_ONLY | other | 30 | 0 | 6 | 0 | 24 |
| C3 | SAME_QUERY | all | 499 | 91 | 190 | 43 | 175 |
| C3 | SAME_QUERY | other_description | 499 | 91 | 190 | 43 | 175 |
| C4 | SAME_QUERY | all | 264 | 35 | 35 | 9 | 185 |
| C4 | SAME_QUERY | other_description | 264 | 35 | 35 | 9 | 185 |
| C5 | SAME_QUERY | all | 729 | 85 | 161 | 34 | 449 |
| C5 | SAME_QUERY | vehicle | 282 | 10 | 104 | 6 | 162 |
| C5 | SAME_QUERY | moving | 80 | 10 | 25 | 1 | 44 |
| C5 | SAME_QUERY | no_side | 515 | 64 | 82 | 23 | 346 |
| C5 | SAME_QUERY | motion_unspecified | 643 | 75 | 136 | 32 | 400 |
| C5 | SAME_QUERY | side | 214 | 21 | 79 | 11 | 103 |
| C5 | SAME_QUERY | other | 355 | 52 | 40 | 18 | 245 |
| C5 | SAME_QUERY | person | 92 | 23 | 17 | 10 | 42 |
| C5 | SAME_QUERY | static | 6 | 0 | 0 | 1 | 5 |
| C5 | CROSS_QUERY_ONLY | all | 603 | 25 | 254 | 9 | 315 |
| C5 | CROSS_QUERY_ONLY | vehicle | 420 | 4 | 214 | 0 | 202 |
| C5 | CROSS_QUERY_ONLY | motion_unspecified | 537 | 24 | 225 | 9 | 279 |
| C5 | CROSS_QUERY_ONLY | side | 425 | 8 | 192 | 2 | 223 |
| C5 | CROSS_QUERY_ONLY | no_side | 178 | 17 | 62 | 7 | 92 |
| C5 | CROSS_QUERY_ONLY | moving | 65 | 0 | 29 | 0 | 36 |
| C5 | CROSS_QUERY_ONLY | static | 1 | 1 | 0 | 0 | 0 |
| C5 | CROSS_QUERY_ONLY | person | 134 | 19 | 29 | 7 | 79 |
| C5 | CROSS_QUERY_ONLY | other | 49 | 2 | 11 | 2 | 34 |
| C6 | SAME_QUERY | all | 6 | 0 | 0 | 0 | 6 |
| C6 | SAME_QUERY | nonoverlapping | 6 | 0 | 0 | 0 | 6 |

| 方向 | 比较 | HOTA 差 | 95% 原视频配对区间 |
|---|---|---|---|
| C1 | SAME_QUERY-BASE | -0.012 | [-0.038056910217685404, 0.0] |
| C1 | CROSS_QUERY_ONLY-BASE | 0.000 | [0.0, 0.0] |
| C1 | SAME_QUERY-RECURSIVE | 0.000 | [0.0, 0.0] |
| C1 | CROSS_QUERY_ONLY-RECURSIVE | 0.012 | [0.0, 0.03805691021768538] |
| C2 | SAME_QUERY-BASE | -0.034 | None |
| C2 | CROSS_QUERY_ONLY-BASE | -0.023 | None |
| C2 | SAME_QUERY-RECURSIVE | 0.023 | None |
| C2 | CROSS_QUERY_ONLY-RECURSIVE | 0.033 | None |
| C3 | SAME_QUERY-BASE | -0.006 | [-0.018569925894951565, 0.005776443073819414] |
| C3 | CROSS_QUERY_ONLY-BASE | 0.000 | [0.0, 0.0] |
| C3 | SAME_QUERY-RECURSIVE | 0.000 | [0.0, 0.0] |
| C3 | CROSS_QUERY_ONLY-RECURSIVE | 0.006 | [-0.005776443073819415, 0.018569925894951565] |
| C4 | SAME_QUERY-BASE | -0.000 | [-0.003391641180871119, 0.0017439483090122105] |
| C4 | CROSS_QUERY_ONLY-BASE | 0.000 | [0.0, 0.0] |
| C4 | SAME_QUERY-RECURSIVE | 0.000 | [0.0, 0.0] |
| C4 | CROSS_QUERY_ONLY-RECURSIVE | 0.000 | [-0.001743948309012211, 0.0033916411808711092] |
| C5 | SAME_QUERY-BASE | -0.014 | None |
| C5 | CROSS_QUERY_ONLY-BASE | -0.032 | None |
| C5 | SAME_QUERY-RECURSIVE | 0.032 | None |
| C5 | CROSS_QUERY_ONLY-RECURSIVE | 0.014 | None |
| C6 | SAME_QUERY-BASE | 0.000 | [0.0, 0.0] |
| C6 | CROSS_QUERY_ONLY-BASE | 0.000 | [0.0, 0.0] |
| C6 | SAME_QUERY-RECURSIVE | 0.000 | [0.0, 0.0] |
| C6 | CROSS_QUERY_ONLY-RECURSIVE | 0.000 | [0.0, 0.0] |

Dance/SportsMOT 以原视频聚类配对 2,000 次，seed 0。KITTI 报点估计。冻结输入 CPU 生成 5.38 秒，官评 44.58 秒。新增 VLM、GPU、生成 GT 都为 0。296 套新预测先封存后官评，HOTA 复算误差 0.0。切面都在封存之后计算，基准规模和原晋级条件不变。

[预登记](face_paid_contrast_support_20261203_PROTOCOL.md) · [机器指标](face_paid_contrast_support_20261203.json)
