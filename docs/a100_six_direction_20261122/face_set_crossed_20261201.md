# 让所有注视策略对同样的两个人负责

每对的固定和递归选题使用各自原先提交的目标，相同输入重算逐项复现。以下的 GT Brier 同时评分两人，越低越好。列名依次为解释权重 / 注视位置，PRIOR 为两人问前预报。

| 方向 | 双人对 | FIXED/PRIOR | FIXED/FIXED | FIXED/RECURSIVE | RECURSIVE/PRIOR | RECURSIVE/FIXED | RECURSIVE/RECURSIVE |
|---|---|---|---|---|---|---|---|
| C1 | 120 | 0.299 | 0.252 | 0.251 | 0.289 | 0.251 | 0.250 |
| C2 | 448 | 0.238 | 0.227 | 0.220 | 0.317 | 0.289 | 0.289 |
| C3 | 62 | 0.282 | 0.202 | 0.202 | 0.280 | 0.201 | 0.201 |
| C4 | 78 | 0.363 | 0.265 | 0.263 | 0.358 | 0.264 | 0.262 |
| C5 | 520 | 0.278 | 0.250 | 0.250 | 0.314 | 0.285 | 0.289 |
| C6 | 63 | 0.227 | 0.191 | 0.191 | 0.225 | 0.191 | 0.191 |

| 方向 | 比较 | Brier差 | 95%下限 | 95%上限 |
|---|---|---|---|---|
| C1 | FIXED/RECURSIVE − FIXED/FIXED | -0.00152 | -0.00328 | -0.00027 |
| C1 | RECURSIVE/FIXED − FIXED/FIXED | -0.00140 | -0.01595 | +0.01134 |
| C1 | RECURSIVE/RECURSIVE − FIXED/FIXED | -0.00206 | -0.02199 | +0.01421 |
| C2 | FIXED/RECURSIVE − FIXED/FIXED | -0.00620 | — | — |
| C2 | RECURSIVE/FIXED − FIXED/FIXED | +0.06268 | — | — |
| C2 | RECURSIVE/RECURSIVE − FIXED/FIXED | +0.06288 | — | — |
| C3 | FIXED/RECURSIVE − FIXED/FIXED | +0.00000 | +0.00000 | +0.00000 |
| C3 | RECURSIVE/FIXED − FIXED/FIXED | -0.00073 | -0.00348 | +0.00096 |
| C3 | RECURSIVE/RECURSIVE − FIXED/FIXED | -0.00073 | -0.00348 | +0.00096 |
| C4 | FIXED/RECURSIVE − FIXED/FIXED | -0.00172 | -0.00427 | +0.00000 |
| C4 | RECURSIVE/FIXED − FIXED/FIXED | -0.00065 | -0.00665 | +0.00483 |
| C4 | RECURSIVE/RECURSIVE − FIXED/FIXED | -0.00329 | -0.00950 | +0.00165 |
| C5 | FIXED/RECURSIVE − FIXED/FIXED | -0.00001 | — | — |
| C5 | RECURSIVE/FIXED − FIXED/FIXED | +0.03480 | — | — |
| C5 | RECURSIVE/RECURSIVE − FIXED/FIXED | +0.03890 | — | — |
| C6 | FIXED/RECURSIVE − FIXED/FIXED | +0.00000 | +0.00000 | +0.00000 |
| C6 | RECURSIVE/FIXED − FIXED/FIXED | -0.00065 | -0.00397 | +0.00180 |
| C6 | RECURSIVE/RECURSIVE − FIXED/FIXED | -0.00065 | -0.00397 | +0.00180 |

两人均有已付费原答，每个反事实只向推断器透露其中一个回答。置信区间按来源视频聚类 2,000 次，seed 0；仅对有双人对的重采样计算比率，KITTI 仅有四个视频。原时钟回放，全视频闭环和官方 HOTA 需独立检验。

[预注册](face_set_crossed_protocol_20261201.md) · [真实留出回答](face_set_decision_20261201.md)
