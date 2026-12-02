# KITTI 合取规则的公平验证

四视频、两方向。先封存 128 份新预测，再无缓存调用官方 TrackEval。全部 HOTA 聚合复算误差为 0.0。保持每个方案的完整候选和原始付费账本。最近档每个视频的调用和视觉 token 均不少于主方法。对照软 KD 使用原 9,352 维和 4,800 步。

| 方向 | 方法 | 主 HOTA | 主减该档最强 |
|---|---|---|---|
| C2 | NEAR_SINGLE_POOLED | 33.836 | 2.504 |
| C2 | FULL_FACE_POOLED | 33.836 | 2.332 |
| C5 | NEAR_SINGLE_POOLED | 34.105 | 0.842 |
| C5 | FULL_FACE_POOLED | 34.105 | -0.317 |

| 方向 | 对照 | 之前 HOTA | 相同合取 HOTA | 合取句 HOTA | 主减对照 |
|---|---|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 26.054 | 26.690 | 26.658 | 7.146 |
| C2 | NEAR_FACE_POOLED | 28.733 | 29.304 | 28.896 | 4.532 |
| C2 | NEAR_SINGLE_SOFT_KD | 28.110 | 28.685 | 27.107 | 5.150 |
| C2 | NEAR_SINGLE_POOLED | 30.796 | 31.331 | 29.861 | 2.504 |
| C2 | FULL_FACE_SOFT_KD | 28.931 | 29.341 | 28.314 | 4.494 |
| C2 | FULL_FACE_POOLED | 31.127 | 31.504 | 31.086 | 2.332 |
| C2 | FULL_SINGLE_SOFT_KD | 28.110 | 28.685 | 27.107 | 5.150 |
| C2 | FULL_SINGLE_POOLED | 30.796 | 31.331 | 29.861 | 2.504 |
| C5 | NEAR_FACE_SOFT_KD | 29.518 | 29.932 | 26.969 | 4.173 |
| C5 | NEAR_FACE_POOLED | 32.001 | 32.348 | 31.077 | 1.757 |
| C5 | NEAR_SINGLE_SOFT_KD | 30.273 | 30.900 | 29.766 | 3.205 |
| C5 | NEAR_SINGLE_POOLED | 32.674 | 33.263 | 32.012 | 0.842 |
| C5 | FULL_FACE_SOFT_KD | 31.968 | 32.271 | 30.082 | 1.834 |
| C5 | FULL_FACE_POOLED | 34.154 | 34.423 | 31.360 | -0.317 |
| C5 | FULL_SINGLE_SOFT_KD | 30.273 | 30.900 | 29.766 | 3.205 |
| C5 | FULL_SINGLE_POOLED | 32.674 | 33.263 | 32.012 | 0.842 |

| 方向 | 最近档双视野 | 固定对照人数差 | 固定主人数差 |
|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 2.023 | 6.071 |
| C2 | NEAR_FACE_SOFT_KD_UNION | 0.926 | 3.488 |
| C2 | NEAR_FACE_POOLED | -0.268 | 4.188 |
| C2 | NEAR_FACE_POOLED_UNION | -0.510 | 2.498 |
| C5 | NEAR_FACE_SOFT_KD | 0.837 | 3.879 |
| C5 | NEAR_FACE_SOFT_KD_UNION | 0.321 | 2.205 |
| C5 | NEAR_FACE_POOLED | -1.061 | 2.133 |
| C5 | NEAR_FACE_POOLED_UNION | -0.810 | 1.170 |

带 UNION 的两路固定人数只允许在双方付费保护并集以外更换候选。保护内锁定人数提供方的决策。

| 方向 | 对照 | 原始交换改动的主保护数 | 原始交换改动的对照保护数 |
|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 51248 | 51975 |
| C2 | NEAR_FACE_POOLED | 50723 | 50384 |
| C5 | NEAR_FACE_SOFT_KD | 48283 | 53010 |
| C5 | NEAR_FACE_POOLED | 46125 | 52798 |

| 方向 | 观察流 | 实际调用 | 视觉 token |
|---|---|---|---|
| C2 | MAIN | 5228 | 966166 |
| C2 | NEAR_FACE | 7661 | 1523626 |
| C2 | NEAR_SINGLE | 20955 | 2095500 |
| C2 | FULL_FACE | 20955 | 4301704 |
| C2 | FULL_SINGLE | 20955 | 2095500 |
| C5 | MAIN | 5228 | 961700 |
| C5 | NEAR_FACE | 7661 | 1523626 |
| C5 | NEAR_SINGLE | 20955 | 2095500 |
| C5 | FULL_FACE | 20955 | 4301704 |
| C5 | FULL_SINGLE | 20955 | 2095500 |

CPU 重放。新增教师调用、训练和 GPU 均为 0。本表为 DEV。

[对照登记](face_kitti_compound_fair_20261203_PROTOCOL.md)
