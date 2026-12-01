# 成组放大保留了什么细节

网格密度机制未达标，真实像素机制未达标，独立录像推进门槛未通过。实测 PIXEL / TILE_NATIVE 教师子路径时间比 1.292，旧 PIXEL 最大 logit 误差 0.0000。

| 方向 | 读出 | 列表 | 可换名单 | 全部命中 | 可换名单命中 | 可换 F1 |
|---|---|---|---|---|---|---|
| C1 | GLOBAL | 100 | 36 | 126 | 73 | 0.317 |
| C1 | ISOLATED | 100 | 36 | 126 | 73 | 0.302 |
| C1 | PARENT | 100 | 36 | 124 | 71 | 0.284 |
| C1 | PIXEL | 100 | 36 | 126 | 73 | 0.316 |
| C1 | TILE_LOW | 100 | 36 | 123 | 70 | 0.291 |
| C1 | TILE_NATIVE | 100 | 36 | 124 | 71 | 0.294 |
| C1 | TILE_UP | 100 | 36 | 126 | 73 | 0.312 |
| C2 | GLOBAL | 64 | 52 | 40 | 40 | 0.348 |
| C2 | ISOLATED | 64 | 52 | 35 | 35 | 0.310 |
| C2 | PARENT | 64 | 52 | 30 | 30 | 0.252 |
| C2 | PIXEL | 64 | 52 | 31 | 31 | 0.285 |
| C2 | TILE_LOW | 64 | 52 | 37 | 37 | 0.314 |
| C2 | TILE_NATIVE | 64 | 52 | 35 | 35 | 0.310 |
| C2 | TILE_UP | 64 | 52 | 37 | 37 | 0.322 |
| C3 | GLOBAL | 180 | 160 | 423 | 416 | 0.556 |
| C3 | ISOLATED | 180 | 160 | 439 | 432 | 0.567 |
| C3 | PARENT | 180 | 160 | 507 | 500 | 0.660 |
| C3 | PIXEL | 180 | 160 | 521 | 514 | 0.686 |
| C3 | TILE_LOW | 180 | 160 | 440 | 433 | 0.571 |
| C3 | TILE_NATIVE | 180 | 160 | 448 | 441 | 0.583 |
| C3 | TILE_UP | 180 | 160 | 455 | 448 | 0.601 |
| C4 | GLOBAL | 180 | 147 | 376 | 376 | 0.523 |
| C4 | ISOLATED | 180 | 147 | 404 | 404 | 0.559 |
| C4 | PARENT | 180 | 147 | 466 | 466 | 0.639 |
| C4 | PIXEL | 180 | 147 | 472 | 472 | 0.662 |
| C4 | TILE_LOW | 180 | 147 | 398 | 398 | 0.556 |
| C4 | TILE_NATIVE | 180 | 147 | 408 | 408 | 0.569 |
| C4 | TILE_UP | 180 | 147 | 409 | 409 | 0.571 |
| C5 | GLOBAL | 64 | 54 | 49 | 49 | 0.389 |
| C5 | ISOLATED | 64 | 54 | 43 | 43 | 0.346 |
| C5 | PARENT | 64 | 54 | 37 | 37 | 0.278 |
| C5 | PIXEL | 64 | 54 | 41 | 41 | 0.328 |
| C5 | TILE_LOW | 64 | 54 | 46 | 46 | 0.365 |
| C5 | TILE_NATIVE | 64 | 54 | 46 | 46 | 0.370 |
| C5 | TILE_UP | 64 | 54 | 44 | 44 | 0.358 |
| C6 | GLOBAL | 100 | 51 | 117 | 117 | 0.308 |
| C6 | ISOLATED | 100 | 51 | 118 | 118 | 0.308 |
| C6 | PARENT | 100 | 51 | 118 | 118 | 0.313 |
| C6 | PIXEL | 100 | 51 | 119 | 119 | 0.337 |
| C6 | TILE_LOW | 100 | 51 | 114 | 114 | 0.290 |
| C6 | TILE_NATIVE | 100 | 51 | 116 | 116 | 0.319 |
| C6 | TILE_UP | 100 | 51 | 118 | 118 | 0.316 |

| 方向 | 表达族 | 读出 | 列表 | 可换名单 | 全部命中 | 可换名单命中 | 可换 F1 |
|---|---|---|---|---|---|---|---|
| C1 | clothing | GLOBAL | 100 | 36 | 126 | 73 | 0.317 |
| C1 | clothing | ISOLATED | 100 | 36 | 126 | 73 | 0.302 |
| C1 | clothing | PARENT | 100 | 36 | 124 | 71 | 0.284 |
| C1 | clothing | PIXEL | 100 | 36 | 126 | 73 | 0.316 |
| C1 | clothing | TILE_LOW | 100 | 36 | 123 | 70 | 0.291 |
| C1 | clothing | TILE_NATIVE | 100 | 36 | 124 | 71 | 0.294 |
| C1 | clothing | TILE_UP | 100 | 36 | 126 | 73 | 0.312 |
| C2 | direction | GLOBAL | 12 | 10 | 6 | 6 | 0.237 |
| C2 | direction | ISOLATED | 12 | 10 | 4 | 4 | 0.187 |
| C2 | direction | PARENT | 12 | 10 | 4 | 4 | 0.145 |
| C2 | direction | PIXEL | 12 | 10 | 3 | 3 | 0.158 |
| C2 | direction | TILE_LOW | 12 | 10 | 6 | 6 | 0.240 |
| C2 | direction | TILE_NATIVE | 12 | 10 | 4 | 4 | 0.187 |
| C2 | direction | TILE_UP | 12 | 10 | 4 | 4 | 0.187 |
| C2 | moving | GLOBAL | 16 | 12 | 8 | 8 | 0.361 |
| C2 | moving | ISOLATED | 16 | 12 | 7 | 7 | 0.319 |
| C2 | moving | PARENT | 16 | 12 | 6 | 6 | 0.292 |
| C2 | moving | PIXEL | 16 | 12 | 5 | 5 | 0.208 |
| C2 | moving | TILE_LOW | 16 | 12 | 8 | 8 | 0.361 |
| C2 | moving | TILE_NATIVE | 16 | 12 | 8 | 8 | 0.361 |
| C2 | moving | TILE_UP | 16 | 12 | 8 | 8 | 0.361 |
| C2 | other | GLOBAL | 20 | 18 | 14 | 14 | 0.320 |
| C2 | other | ISOLATED | 20 | 18 | 12 | 12 | 0.267 |
| C2 | other | PARENT | 20 | 18 | 13 | 13 | 0.316 |
| C2 | other | PIXEL | 20 | 18 | 13 | 13 | 0.325 |
| C2 | other | TILE_LOW | 20 | 18 | 12 | 12 | 0.248 |
| C2 | other | TILE_NATIVE | 20 | 18 | 13 | 13 | 0.285 |
| C2 | other | TILE_UP | 20 | 18 | 14 | 14 | 0.301 |
| C2 | still | GLOBAL | 16 | 12 | 12 | 12 | 0.469 |
| C2 | still | ISOLATED | 16 | 12 | 12 | 12 | 0.469 |
| C2 | still | PARENT | 16 | 12 | 7 | 7 | 0.204 |
| C2 | still | PIXEL | 16 | 12 | 10 | 10 | 0.407 |
| C2 | still | TILE_LOW | 16 | 12 | 11 | 11 | 0.427 |
| C2 | still | TILE_NATIVE | 16 | 12 | 10 | 10 | 0.400 |
| C2 | still | TILE_UP | 16 | 12 | 11 | 11 | 0.427 |
| C3 | goalkeeper | GLOBAL | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | ISOLATED | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | PARENT | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | PIXEL | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | TILE_LOW | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | TILE_NATIVE | 13 | 0 | 0 | 0 | None |
| C3 | goalkeeper | TILE_UP | 13 | 0 | 0 | 0 | None |
| C3 | libero | GLOBAL | 15 | 15 | 8 | 8 | 0.239 |
| C3 | libero | ISOLATED | 15 | 15 | 6 | 6 | 0.165 |
| C3 | libero | PARENT | 15 | 15 | 9 | 9 | 0.216 |
| C3 | libero | PIXEL | 15 | 15 | 7 | 7 | 0.200 |
| C3 | libero | TILE_LOW | 15 | 15 | 6 | 6 | 0.148 |
| C3 | libero | TILE_NATIVE | 15 | 15 | 5 | 5 | 0.126 |
| C3 | libero | TILE_UP | 15 | 15 | 7 | 7 | 0.221 |
| C3 | other | GLOBAL | 152 | 145 | 415 | 408 | 0.589 |
| C3 | other | ISOLATED | 152 | 145 | 433 | 426 | 0.608 |
| C3 | other | PARENT | 152 | 145 | 498 | 491 | 0.706 |
| C3 | other | PIXEL | 152 | 145 | 514 | 507 | 0.736 |
| C3 | other | TILE_LOW | 152 | 145 | 434 | 427 | 0.615 |
| C3 | other | TILE_NATIVE | 152 | 145 | 443 | 436 | 0.630 |
| C3 | other | TILE_UP | 152 | 145 | 448 | 441 | 0.640 |
| C4 | goalkeeper | GLOBAL | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | ISOLATED | 13 | 2 | 0 | 0 | 0.000 |
| C4 | goalkeeper | PARENT | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | PIXEL | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | TILE_LOW | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | TILE_NATIVE | 13 | 2 | 1 | 1 | 0.500 |
| C4 | goalkeeper | TILE_UP | 13 | 2 | 1 | 1 | 0.500 |
| C4 | libero | GLOBAL | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | ISOLATED | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | PARENT | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | PIXEL | 15 | 7 | 3 | 3 | 0.103 |
| C4 | libero | TILE_LOW | 15 | 7 | 3 | 3 | 0.103 |
| C4 | libero | TILE_NATIVE | 15 | 7 | 2 | 2 | 0.067 |
| C4 | libero | TILE_UP | 15 | 7 | 2 | 2 | 0.067 |
| C4 | other | GLOBAL | 152 | 138 | 373 | 373 | 0.546 |
| C4 | other | ISOLATED | 152 | 138 | 402 | 402 | 0.593 |
| C4 | other | PARENT | 152 | 138 | 463 | 463 | 0.670 |
| C4 | other | PIXEL | 152 | 138 | 468 | 468 | 0.693 |
| C4 | other | TILE_LOW | 152 | 138 | 394 | 394 | 0.580 |
| C4 | other | TILE_NATIVE | 152 | 138 | 405 | 405 | 0.595 |
| C4 | other | TILE_UP | 152 | 138 | 406 | 406 | 0.597 |
| C5 | direction | GLOBAL | 12 | 12 | 8 | 8 | 0.267 |
| C5 | direction | ISOLATED | 12 | 12 | 4 | 4 | 0.142 |
| C5 | direction | PARENT | 12 | 12 | 7 | 7 | 0.193 |
| C5 | direction | PIXEL | 12 | 12 | 4 | 4 | 0.160 |
| C5 | direction | TILE_LOW | 12 | 12 | 7 | 7 | 0.228 |
| C5 | direction | TILE_NATIVE | 12 | 12 | 5 | 5 | 0.184 |
| C5 | direction | TILE_UP | 12 | 12 | 5 | 5 | 0.184 |
| C5 | moving | GLOBAL | 16 | 15 | 14 | 14 | 0.480 |
| C5 | moving | ISOLATED | 16 | 15 | 12 | 12 | 0.424 |
| C5 | moving | PARENT | 16 | 15 | 8 | 8 | 0.313 |
| C5 | moving | PIXEL | 16 | 15 | 11 | 11 | 0.353 |
| C5 | moving | TILE_LOW | 16 | 15 | 13 | 13 | 0.458 |
| C5 | moving | TILE_NATIVE | 16 | 15 | 14 | 14 | 0.480 |
| C5 | moving | TILE_UP | 16 | 15 | 13 | 13 | 0.447 |
| C5 | other | GLOBAL | 20 | 16 | 14 | 14 | 0.372 |
| C5 | other | ISOLATED | 20 | 16 | 13 | 13 | 0.341 |
| C5 | other | PARENT | 20 | 16 | 11 | 11 | 0.268 |
| C5 | other | PIXEL | 20 | 16 | 14 | 14 | 0.372 |
| C5 | other | TILE_LOW | 20 | 16 | 14 | 14 | 0.361 |
| C5 | other | TILE_NATIVE | 20 | 16 | 15 | 15 | 0.393 |
| C5 | other | TILE_UP | 20 | 16 | 15 | 15 | 0.393 |
| C5 | still | GLOBAL | 16 | 11 | 13 | 13 | 0.423 |
| C5 | still | ISOLATED | 16 | 11 | 14 | 14 | 0.468 |
| C5 | still | PARENT | 16 | 11 | 11 | 11 | 0.338 |
| C5 | still | PIXEL | 16 | 11 | 12 | 12 | 0.415 |
| C5 | still | TILE_LOW | 16 | 11 | 12 | 12 | 0.392 |
| C5 | still | TILE_NATIVE | 16 | 11 | 12 | 12 | 0.392 |
| C5 | still | TILE_UP | 16 | 11 | 11 | 11 | 0.377 |
| C6 | clothing | GLOBAL | 100 | 51 | 117 | 117 | 0.308 |
| C6 | clothing | ISOLATED | 100 | 51 | 118 | 118 | 0.308 |
| C6 | clothing | PARENT | 100 | 51 | 118 | 118 | 0.313 |
| C6 | clothing | PIXEL | 100 | 51 | 119 | 119 | 0.337 |
| C6 | clothing | TILE_LOW | 100 | 51 | 114 | 114 | 0.290 |
| C6 | clothing | TILE_NATIVE | 100 | 51 | 116 | 116 | 0.319 |
| C6 | clothing | TILE_UP | 100 | 51 | 118 | 118 | 0.316 |

| 方向 | UP − LOW | NATIVE − UP | NATIVE − PIXEL | NATIVE − GLOBAL |
|---|---|---|---|---|
| C1 | 0.021 | -0.017 | -0.022 | -0.022 |
| C2 | 0.008 | -0.012 | 0.025 | -0.038 |
| C3 | 0.030 | -0.018 | -0.103 | 0.027 |
| C4 | 0.014 | -0.002 | -0.093 | 0.046 |
| C5 | -0.007 | 0.012 | 0.042 | -0.019 |
| C6 | 0.027 | 0.003 | -0.018 | 0.011 |
| 六向等权 | 0.015 | -0.006 | -0.028 | 0.001 |

附加的不确定性报告按这些 DEV 中有可换名单的原录像聚类，配对 bootstrap 2000 次，seed 0。KITTI 只给点估计。

| 方向 | 原录像 | UP − LOW | NATIVE − UP | NATIVE − PIXEL | NATIVE − GLOBAL |
|---|---|---|---|---|---|
| C1 | 17 | [+0.0000, +0.0603] | [-0.0547, +0.0000] | [-0.0619, +0.0035] | [-0.0619, +0.0039] |
| C3 | 13 | [+0.0030, +0.0606] | [-0.0521, +0.0104] | [-0.1531, -0.0600] | [-0.0014, +0.0623] |
| C4 | 13 | [-0.0052, +0.0368] | [-0.0113, +0.0060] | [-0.1335, -0.0520] | [+0.0201, +0.0783] |
| C6 | 22 | [+0.0000, +0.0708] | [-0.0167, +0.0283] | [-0.0423, +0.0000] | [-0.0191, +0.0578] |

| 预测域 | 组窗 | 多人组 | 无需源下采样 | 候选 |
|---|---|---|---|---|
| Dance | 58 | 45 | 0 | 227 |
| KITTI-V2 | 36 | 23 | 0 | 103 |
| SportsMOT | 111 | 85 | 0 | 502 |

| 预测域 | 读出 | 局部token p10 | p50 | p90 |
|---|---|---|---|---|
| Dance | PIXEL | 100.000 | 100.000 | 100.000 |
| Dance | TILE_LOW | 24.000 | 40.000 | 99.000 |
| Dance | TILE_NATIVE | 76.200 | 138.000 | 363.200 |
| Dance | TILE_UP | 76.200 | 138.000 | 363.200 |
| KITTI-V2 | PIXEL | 100.000 | 100.000 | 100.000 |
| KITTI-V2 | TILE_LOW | 6.000 | 16.000 | 71.600 |
| KITTI-V2 | TILE_NATIVE | 9.000 | 27.000 | 103.600 |
| KITTI-V2 | TILE_UP | 9.000 | 27.000 | 103.600 |
| SportsMOT | PIXEL | 100.000 | 100.000 | 100.000 |
| SportsMOT | TILE_LOW | 8.000 | 18.000 | 40.000 |
| SportsMOT | TILE_NATIVE | 18.200 | 54.500 | 112.000 |
| SportsMOT | TILE_UP | 18.200 | 54.500 | 112.000 |

| 预测域 | 读出 | 视觉编码图数 | 塔合并token | 语言视觉token | 语言文本token | 子路径秒 | 工作器峰值GiB |
|---|---|---|---|---|---|---|---|
| Dance | PIXEL | 252 | 25528 | 194176 | 75001 | 79.314 | 4.293 |
| Dance | TILE_LOW | 83 | 10482 | 151816 | 75001 | 57.254 | 4.293 |
| Dance | TILE_NATIVE | 83 | 31527 | 272584 | 75001 | 66.990 | 4.293 |
| Dance | TILE_UP | 83 | 31527 | 272584 | 75001 | 67.214 | 4.293 |
| KITTI-V2 | PIXEL | 119 | 11500 | 72100 | 32982 | 29.691 | 4.293 |
| KITTI-V2 | TILE_LOW | 52 | 3894 | 41972 | 32982 | 23.143 | 4.293 |
| KITTI-V2 | TILE_NATIVE | 52 | 6429 | 51384 | 32982 | 23.411 | 4.293 |
| KITTI-V2 | TILE_UP | 52 | 6429 | 51384 | 32982 | 23.705 | 4.293 |
| SportsMOT | PIXEL | 547 | 55240 | 425696 | 158703 | 154.856 | 4.283 |
| SportsMOT | TILE_LOW | 156 | 17268 | 268400 | 158703 | 109.678 | 4.283 |
| SportsMOT | TILE_NATIVE | 156 | 45747 | 343556 | 158703 | 113.787 | 4.283 |
| SportsMOT | TILE_UP | 156 | 45747 | 343556 | 158703 | 114.615 | 4.283 |

86 帧、688 个 DEV 列表，GPU 调度至封存 160.26 秒。两高密度臂相同局部形状、坐标及视觉与文本 token，基线两视野与上轮一致。只看当前帧，Qwen 权重 SHA 相同，生成零 GT。独立评测使用封存预测，不产生全量 HOTA。

[预登记](face_tile_density_protocol_20261202.md) · [机器明细](face_tile_density_20261202.json)
