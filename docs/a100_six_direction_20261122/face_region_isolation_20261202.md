# 候选区域的视觉塔全场上下文对照

同像素和同位置的全场上下文试验，Sports 救回机制未成立，KITTI 全场依赖机制成立。GLOBAL 与先前标准 ROI 的最大 logit 误差 0.0000。

| 方向 | 读出 | 列表 | 可换列表 | 全部命中 | 可换名单命中 | F1 |
|---|---|---|---|---|---|---|
| C1 | GLOBAL | 100 | 36 | 126 | 73 | 0.317 |
| C1 | ISOLATED | 100 | 36 | 126 | 73 | 0.302 |
| C1 | PIXEL | 100 | 36 | 126 | 73 | 0.316 |
| C2 | GLOBAL | 64 | 52 | 40 | 40 | 0.348 |
| C2 | ISOLATED | 64 | 52 | 35 | 35 | 0.310 |
| C2 | PIXEL | 64 | 52 | 31 | 31 | 0.285 |
| C3 | GLOBAL | 180 | 160 | 423 | 416 | 0.556 |
| C3 | ISOLATED | 180 | 160 | 439 | 432 | 0.567 |
| C3 | PIXEL | 180 | 160 | 521 | 514 | 0.686 |
| C4 | GLOBAL | 180 | 147 | 376 | 376 | 0.523 |
| C4 | ISOLATED | 180 | 147 | 404 | 404 | 0.559 |
| C4 | PIXEL | 180 | 147 | 472 | 472 | 0.662 |
| C5 | GLOBAL | 64 | 54 | 49 | 49 | 0.389 |
| C5 | ISOLATED | 64 | 54 | 43 | 43 | 0.346 |
| C5 | PIXEL | 64 | 54 | 41 | 41 | 0.328 |
| C6 | GLOBAL | 100 | 51 | 117 | 117 | 0.308 |
| C6 | ISOLATED | 100 | 51 | 118 | 118 | 0.308 |
| C6 | PIXEL | 100 | 51 | 119 | 119 | 0.337 |

| 方向 | 表达族 | 读出 | 列表 | 可换列表 | 全部命中 | 可换名单命中 | F1 |
|---|---|---|---|---|---|---|---|
| C1 | clothing | GLOBAL | 100 | 36 | 126 | 73 | 0.317 |
| C1 | clothing | ISOLATED | 100 | 36 | 126 | 73 | 0.302 |
| C1 | clothing | PIXEL | 100 | 36 | 126 | 73 | 0.316 |
| C2 | direction | GLOBAL | 12 | 10 | 6 | 6 | 0.237 |
| C2 | direction | ISOLATED | 12 | 10 | 4 | 4 | 0.187 |
| C2 | direction | PIXEL | 12 | 10 | 3 | 3 | 0.158 |
| C2 | moving | GLOBAL | 16 | 12 | 8 | 8 | 0.361 |
| C2 | moving | ISOLATED | 16 | 12 | 7 | 7 | 0.319 |
| C2 | moving | PIXEL | 16 | 12 | 5 | 5 | 0.208 |
| C2 | other | GLOBAL | 20 | 18 | 14 | 14 | 0.320 |
| C2 | other | ISOLATED | 20 | 18 | 12 | 12 | 0.267 |
| C2 | other | PIXEL | 20 | 18 | 13 | 13 | 0.325 |
| C2 | still | GLOBAL | 16 | 12 | 12 | 12 | 0.469 |
| C2 | still | ISOLATED | 16 | 12 | 12 | 12 | 0.469 |
| C2 | still | PIXEL | 16 | 12 | 10 | 10 | 0.407 |
| C3 | goalkeeper | GLOBAL | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | ISOLATED | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | PIXEL | 13 | 0 | 0 | 0 | None |
| C3 | libero | GLOBAL | 15 | 15 | 8 | 8 | 0.239 |
| C3 | libero | ISOLATED | 15 | 15 | 6 | 6 | 0.165 |
| C3 | libero | PIXEL | 15 | 15 | 7 | 7 | 0.200 |
| C3 | other | GLOBAL | 152 | 145 | 415 | 408 | 0.589 |
| C3 | other | ISOLATED | 152 | 145 | 433 | 426 | 0.608 |
| C3 | other | PIXEL | 152 | 145 | 514 | 507 | 0.736 |
| C4 | goalkeeper | GLOBAL | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | ISOLATED | 13 | 2 | 0 | 0 | 0.000 |
| C4 | goalkeeper | PIXEL | 13 | 2 | 1 | 1 | 0.500 |
| C4 | libero | GLOBAL | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | ISOLATED | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | PIXEL | 15 | 7 | 3 | 3 | 0.103 |
| C4 | other | GLOBAL | 152 | 138 | 373 | 373 | 0.546 |
| C4 | other | ISOLATED | 152 | 138 | 402 | 402 | 0.593 |
| C4 | other | PIXEL | 152 | 138 | 468 | 468 | 0.693 |
| C5 | direction | GLOBAL | 12 | 12 | 8 | 8 | 0.267 |
| C5 | direction | ISOLATED | 12 | 12 | 4 | 4 | 0.142 |
| C5 | direction | PIXEL | 12 | 12 | 4 | 4 | 0.160 |
| C5 | moving | GLOBAL | 16 | 15 | 14 | 14 | 0.480 |
| C5 | moving | ISOLATED | 16 | 15 | 12 | 12 | 0.424 |
| C5 | moving | PIXEL | 16 | 15 | 11 | 11 | 0.353 |
| C5 | other | GLOBAL | 20 | 16 | 14 | 14 | 0.372 |
| C5 | other | ISOLATED | 20 | 16 | 13 | 13 | 0.341 |
| C5 | other | PIXEL | 20 | 16 | 14 | 14 | 0.372 |
| C5 | still | GLOBAL | 16 | 11 | 13 | 13 | 0.423 |
| C5 | still | ISOLATED | 16 | 11 | 14 | 14 | 0.468 |
| C5 | still | PIXEL | 16 | 11 | 12 | 12 | 0.415 |
| C6 | clothing | GLOBAL | 100 | 51 | 117 | 117 | 0.308 |
| C6 | clothing | ISOLATED | 100 | 51 | 118 | 118 | 0.308 |
| C6 | clothing | PIXEL | 100 | 51 | 119 | 119 | 0.337 |

| 方向 | ISOLATED − GLOBAL | ISOLATED − PIXEL |
|---|---|---|
| C1 | -0.015 | -0.014 |
| C2 | -0.038 | 0.025 |
| C3 | 0.011 | -0.119 |
| C4 | 0.037 | -0.102 |
| C5 | -0.043 | 0.017 |
| C6 | -0.000 | -0.030 |
| 六向均值 | -0.008 | -0.037 |

| 目标 | 途径 | 高分辨率影像 patch 总数 | 语言视觉 token | 语言文字 token | 视觉秒 | 带同步总秒 | 工作器峰值 GiB |
|---|---|---|---|---|---|---|---|
| Dance | GLOBAL | 70840 | 155616 | 75001 | 4.368 | 57.140 | 4.239 |
| Dance | ISOLATED | 52240 | 155616 | 75001 | 3.442 | 55.658 | 4.239 |
| KITTI-V2 | GLOBAL | 24640 | 37784 | 32982 | 2.166 | 21.462 | 4.239 |
| KITTI-V2 | ISOLATED | 6884 | 37784 | 32982 | 1.702 | 20.999 | 4.239 |
| SportsMOT | GLOBAL | 126000 | 264352 | 158703 | 7.360 | 103.683 | 4.239 |
| SportsMOT | ISOLATED | 39456 | 264352 | 158703 | 6.069 | 104.468 | 4.239 |

8 张真实图做全矩形核对和独立单块核对，额外诊断不计入子路径秒。从分配到封存 87.08 秒。生成只用当前帧，零 GT 打开，权重 SHA 已验证。固定人数、同提示和同位置的 DEV 机制诊断，不产生新 HOTA。

[约定](face_region_isolation_protocol_20261202.md) · [机器明细](face_region_isolation_20261202.json)
