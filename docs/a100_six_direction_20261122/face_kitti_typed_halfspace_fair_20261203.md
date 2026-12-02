# 给满收敛对照相同的类型与半空间信息

八个方向–视频，保持 KD 的 9352 维、4,800 步、固定候选和已封存付费证据。原生同信息结果在 96 份全部新预测封存后无缓存官评，HOTA 复算误差为 0.0。

| 方向 | 对照 | 原对照 HOTA | 同信息对照 HOTA | 主方案减同信息对照 |
|---|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 24.575 | 26.054 | 7.277 |
| C2 | NEAR_FACE_POOLED | 27.336 | 28.733 | 4.598 |
| C2 | NEAR_SINGLE_SOFT_KD | 26.933 | 28.110 | 5.221 |
| C2 | NEAR_SINGLE_POOLED | 29.621 | 30.796 | 2.535 |
| C2 | FULL_FACE_SOFT_KD | 28.023 | 28.931 | 4.400 |
| C2 | FULL_FACE_POOLED | 30.295 | 31.127 | 2.203 |
| C2 | FULL_SINGLE_SOFT_KD | 26.933 | 28.110 | 5.221 |
| C2 | FULL_SINGLE_POOLED | 29.621 | 30.796 | 2.535 |
| C5 | NEAR_FACE_SOFT_KD | 28.294 | 29.518 | 4.170 |
| C5 | NEAR_FACE_POOLED | 30.848 | 32.001 | 1.688 |
| C5 | NEAR_SINGLE_SOFT_KD | 29.238 | 30.273 | 3.415 |
| C5 | NEAR_SINGLE_POOLED | 31.688 | 32.674 | 1.014 |
| C5 | FULL_FACE_SOFT_KD | 31.245 | 31.968 | 1.720 |
| C5 | FULL_FACE_POOLED | 33.517 | 34.154 | -0.466 |
| C5 | FULL_SINGLE_SOFT_KD | 29.238 | 30.273 | 3.415 |
| C5 | FULL_SINGLE_POOLED | 31.688 | 32.674 | 1.014 |

| 方向 | 主 HOTA | 主减最近档最强 | 主减满额最强 |
|---|---|---|---|
| C2 | 33.331 | 2.535 | 2.203 |
| C5 | 33.688 | 1.014 | -0.466 |

| 方向 | 最近双视野对照 | 固定对照人数的排名差 | 固定主方法人数的排名差 |
|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 2.248 | 5.941 |
| C2 | NEAR_FACE_POOLED | -0.067 | 4.039 |
| C5 | NEAR_FACE_SOFT_KD | 1.006 | 3.735 |
| C5 | NEAR_FACE_POOLED | -0.907 | 2.054 |

| 方向 | 对照 | 交换时改动主原付费保护 | 交换时改动对照原付费保护 |
|---|---|---|---|
| C2 | NEAR_FACE_SOFT_KD | 51995 | 53176 |
| C2 | NEAR_FACE_POOLED | 51427 | 51180 |
| C5 | NEAR_FACE_SOFT_KD | 49026 | 53917 |
| C5 | NEAR_FACE_POOLED | 46473 | 53439 |

| 方向 | 观察流 | 调用 | 视觉 token |
|---|---|---|---|
| C2 | MAIN | 5228 | 966166 |
| C2 | FULL_FACE | 20955 | 4301704 |
| C2 | FULL_SINGLE | 20955 | 2095500 |
| C2 | NEAR_FACE | 7661 | 1523626 |
| C2 | NEAR_SINGLE | 20955 | 2095500 |
| C5 | MAIN | 5228 | 961700 |
| C5 | FULL_FACE | 20955 | 4301704 |
| C5 | FULL_SINGLE | 20955 | 2095500 |
| C5 | NEAR_FACE | 7661 | 1523626 |
| C5 | NEAR_SINGLE | 20955 | 2095500 |

人数交换单列为排序诊断。零新增教师、训练或 GPU。

[对照定义](face_kitti_typed_halfspace_fair_20261203_PROTOCOL.md)
