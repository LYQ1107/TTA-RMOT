# 同轨两时刻联合裁决

共 384 个配对地址，来自 86 个方向–视频。生成 GT 打开 0 次，三臂逐址视觉 token 相同。

三个目标域均未达到晋级门槛。

| 目标 | 地址 | NOW 当前 Brier | PAIR 当前 Brier | Brier 差 | 真实状态改变 | PAIR 判为改变 |
|---|---|---|---|---|---|---|
| Dance | 263 | 0.223 | 0.303 | 0.079 | 3 | 107 |
| KITTI-V2 | 56 | 0.216 | 0.399 | 0.183 | 3 | 55 |
| SportsMOT | 65 | 0.200 | 0.327 | 0.127 | 0 | 46 |

KITTI 有 3 个真实状态改变，PAIR 的 55 个改变判断中有 52 个落在稳定样本上。换序后仍有 51 个改变判断。SportsMOT 中本次抽到的守门员和自由人没有匹配状态变化，因此无法检验该目标的变更恢复。短时间内的角色稳定性和冻结 margin 的变号应分开解释。

| 目标 | 切面 | 方法 | 地址 | 当前真匹配 | Brier | AUROC | 召回 | 首 token 合规率 | 较 NOW Brier 的 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Dance | ALL | NOW | 263 | 43 | 0.223 | 0.875 | 0.907 | 1.000 | 点估计 |
| Dance | ALL | PAIR | 263 | 43 | 0.303 | 0.914 | 1.000 | 1.000 | [+0.038, +0.124] |
| Dance | ALL | REVERSE | 263 | 43 | 0.262 | 0.922 | 1.000 | 1.000 | [-0.008, +0.087] |
| Dance | GT_CHANGED | NOW | 3 | 1 | 0.214 | 0.500 | 1.000 | 1.000 | 点估计 |
| Dance | GT_CHANGED | PAIR | 3 | 1 | 0.326 | 0.500 | 1.000 | 1.000 | [-0.108, +0.221] |
| Dance | GT_CHANGED | REVERSE | 3 | 1 | 0.280 | 0.500 | 1.000 | 1.000 | [-0.069, +0.133] |
| Dance | GT_STABLE | NOW | 260 | 42 | 0.224 | 0.879 | 0.905 | 1.000 | 点估计 |
| Dance | GT_STABLE | PAIR | 260 | 42 | 0.302 | 0.919 | 1.000 | 1.000 | [+0.038, +0.123] |
| Dance | GT_STABLE | REVERSE | 260 | 42 | 0.262 | 0.926 | 1.000 | 1.000 | [-0.009, +0.087] |
| Dance | MARGIN_CHANGED | NOW | 83 | 9 | 0.202 | 0.916 | 0.889 | 1.000 | 点估计 |
| Dance | MARGIN_CHANGED | PAIR | 83 | 9 | 0.291 | 0.982 | 1.000 | 1.000 | [+0.030, +0.147] |
| Dance | MARGIN_CHANGED | REVERSE | 83 | 9 | 0.253 | 0.968 | 1.000 | 1.000 | [-0.006, +0.106] |
| Dance | MARGIN_STABLE | NOW | 180 | 34 | 0.233 | 0.859 | 0.912 | 1.000 | 点估计 |
| Dance | MARGIN_STABLE | PAIR | 180 | 34 | 0.308 | 0.891 | 1.000 | 1.000 | [+0.023, +0.129] |
| Dance | MARGIN_STABLE | REVERSE | 180 | 34 | 0.267 | 0.907 | 1.000 | 1.000 | [-0.026, +0.092] |
| Dance | clothing | NOW | 263 | 43 | 0.223 | 0.875 | 0.907 | 1.000 | 点估计 |
| Dance | clothing | PAIR | 263 | 43 | 0.303 | 0.914 | 1.000 | 1.000 | [+0.038, +0.124] |
| Dance | clothing | REVERSE | 263 | 43 | 0.262 | 0.922 | 1.000 | 1.000 | [-0.008, +0.087] |
| KITTI-V2 | ALL | NOW | 56 | 13 | 0.216 | 0.809 | 0.923 | 1.000 | 点估计 |
| KITTI-V2 | ALL | PAIR | 56 | 13 | 0.399 | 0.707 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | ALL | REVERSE | 56 | 13 | 0.336 | 0.653 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | GT_CHANGED | NOW | 3 | 3 | 0.128 | None | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | GT_CHANGED | PAIR | 3 | 3 | 0.064 | None | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | GT_CHANGED | REVERSE | 3 | 3 | 0.108 | None | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | GT_STABLE | NOW | 53 | 10 | 0.221 | 0.838 | 0.900 | 1.000 | 点估计 |
| KITTI-V2 | GT_STABLE | PAIR | 53 | 10 | 0.418 | 0.714 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | GT_STABLE | REVERSE | 53 | 10 | 0.349 | 0.651 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_CHANGED | NOW | 24 | 5 | 0.309 | 0.689 | 0.800 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_CHANGED | PAIR | 24 | 5 | 0.425 | 0.600 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_CHANGED | REVERSE | 24 | 5 | 0.355 | 0.632 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_STABLE | NOW | 32 | 8 | 0.146 | 0.904 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_STABLE | PAIR | 32 | 8 | 0.379 | 0.776 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | MARGIN_STABLE | REVERSE | 32 | 8 | 0.322 | 0.682 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | direction | NOW | 3 | 1 | 0.332 | 1.000 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | direction | PAIR | 3 | 1 | 0.393 | 1.000 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | direction | REVERSE | 3 | 1 | 0.338 | 1.000 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | moving | NOW | 12 | 1 | 0.371 | 0.909 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | moving | PAIR | 12 | 1 | 0.516 | 1.000 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | moving | REVERSE | 12 | 1 | 0.404 | 0.909 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | side | NOW | 31 | 11 | 0.161 | 0.832 | 0.909 | 1.000 | 点估计 |
| KITTI-V2 | side | PAIR | 31 | 11 | 0.334 | 0.714 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | side | REVERSE | 31 | 11 | 0.296 | 0.655 | 1.000 | 1.000 | 点估计 |
| KITTI-V2 | still | NOW | 10 | 0 | 0.165 | None | None | 1.000 | 点估计 |
| KITTI-V2 | still | PAIR | 10 | 0 | 0.459 | None | None | 1.000 | 点估计 |
| KITTI-V2 | still | REVERSE | 10 | 0 | 0.380 | None | None | 1.000 | 点估计 |
| SportsMOT | ALL | NOW | 65 | 3 | 0.200 | 0.906 | 1.000 | 1.000 | 点估计 |
| SportsMOT | ALL | PAIR | 65 | 3 | 0.327 | 0.685 | 1.000 | 1.000 | [-0.016, +0.218] |
| SportsMOT | ALL | REVERSE | 65 | 3 | 0.295 | 0.734 | 1.000 | 1.000 | [-0.069, +0.189] |
| SportsMOT | GT_CHANGED | NOW | 0 | 0 | None | None | None | None | 点估计 |
| SportsMOT | GT_CHANGED | PAIR | 0 | 0 | None | None | None | None | 点估计 |
| SportsMOT | GT_CHANGED | REVERSE | 0 | 0 | None | None | None | None | 点估计 |
| SportsMOT | GT_STABLE | NOW | 65 | 3 | 0.200 | 0.906 | 1.000 | 1.000 | 点估计 |
| SportsMOT | GT_STABLE | PAIR | 65 | 3 | 0.327 | 0.685 | 1.000 | 1.000 | [-0.016, +0.218] |
| SportsMOT | GT_STABLE | REVERSE | 65 | 3 | 0.295 | 0.734 | 1.000 | 1.000 | [-0.069, +0.189] |
| SportsMOT | MARGIN_CHANGED | NOW | 10 | 0 | 0.358 | None | None | 1.000 | 点估计 |
| SportsMOT | MARGIN_CHANGED | PAIR | 10 | 0 | 0.366 | None | None | 1.000 | [-0.192, +0.263] |
| SportsMOT | MARGIN_CHANGED | REVERSE | 10 | 0 | 0.310 | None | None | 1.000 | [-0.245, +0.208] |
| SportsMOT | MARGIN_STABLE | NOW | 55 | 3 | 0.172 | 0.936 | 1.000 | 1.000 | 点估计 |
| SportsMOT | MARGIN_STABLE | PAIR | 55 | 3 | 0.320 | 0.708 | 1.000 | 1.000 | [+0.019, +0.218] |
| SportsMOT | MARGIN_STABLE | REVERSE | 55 | 3 | 0.292 | 0.740 | 1.000 | 1.000 | [-0.035, +0.191] |
| SportsMOT | goalkeeper | NOW | 50 | 3 | 0.087 | 0.986 | 1.000 | 1.000 | 点估计 |
| SportsMOT | goalkeeper | PAIR | 50 | 3 | 0.304 | 0.770 | 1.000 | 1.000 | [+0.188, +0.265] |
| SportsMOT | goalkeeper | REVERSE | 50 | 3 | 0.282 | 0.784 | 1.000 | 1.000 | [+0.177, +0.225] |
| SportsMOT | libero | NOW | 15 | 0 | 0.580 | None | None | 1.000 | 点估计 |
| SportsMOT | libero | PAIR | 15 | 0 | 0.403 | None | None | 1.000 | [-0.289, -0.100] |
| SportsMOT | libero | REVERSE | 15 | 0 | 0.338 | None | None | 1.000 | [-0.360, -0.193] |

| 目标 | 物理视频 | PAIR 和 REVERSE 当前裁决一致率 | 晋级门槛 |
|---|---|---|---|
| Dance | 25 | 0.886 | False |
| KITTI-V2 | 4 | 0.964 | False |
| SportsMOT | 21 | 0.908 | False |

| 方向 | 地址 | NOW 当前 Brier | PAIR 当前 Brier | REVERSE 当前 Brier |
|---|---|---|---|---|
| C1 | 108 | 0.221 | 0.274 | 0.243 |
| C2 | 24 | 0.082 | 0.385 | 0.335 |
| C3 | 52 | 0.178 | 0.328 | 0.298 |
| C4 | 13 | 0.290 | 0.321 | 0.283 |
| C5 | 32 | 0.316 | 0.409 | 0.337 |
| C6 | 155 | 0.225 | 0.323 | 0.276 |

| 目标 | 方法 | 过去 Brier | 联合正确率 | 状态改变子集联合正确率 | 真实改变 | 预测改变 |
|---|---|---|---|---|---|---|
| Dance | PAIR | 0.253 | 0.316 | 0.000 | 3 | 107 |
| Dance | REVERSE | 0.276 | 0.346 | 0.333 | 3 | 76 |
| KITTI-V2 | PAIR | 0.211 | 0.054 | 1.000 | 3 | 55 |
| KITTI-V2 | REVERSE | 0.248 | 0.071 | 0.667 | 3 | 51 |
| SportsMOT | PAIR | 0.234 | 0.154 | None | 0 | 46 |
| SportsMOT | REVERSE | 0.273 | 0.031 | None | 0 | 49 |

| 方法 | 前向样本 | 视觉 token | 语言 token | GPU 前向秒 | 峰值 GiB |
|---|---|---|---|---|---|
| NOW | 384 | 76800 | 27711 | 16.625 | 4.362 |
| PAIR | 384 | 76800 | 36912 | 17.687 | 4.362 |
| REVERSE | 384 | 76800 | 36912 | 15.546 | 4.362 |

GPU 采集墙钟 40.94 秒。使用 8 张 A800。GT 只用于封存后的匹配。地址来自原主动付费时钟，未覆盖的匹配状态不能从该 DEV 面板推断。实际计时从教师采集启动起算。

[固定协议](face_two_time_verification_20261203_PROTOCOL.md) · [机器结果与封存摘要](face_two_time_verification_20261203.json)
