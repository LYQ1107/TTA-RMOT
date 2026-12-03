# Dance 同场身份排序的变点释放

完整 C1/C6 各 25 个视频、425 条表达。本轮联合晋级未通过。三组输入的原生人数和真实问答均保留，分别评测原生与交叉人数。

| 方向 | 方法 | HOTA | DetA | AssA | IDF1 | 行数 |
|---|---|---|---|---|---|---|
| C1 | RELEASE_P_AT_P | 40.277 | 49.288 | 32.989 | 40.096 | 190470 |
| C1 | H100_P_AT_P | 40.420 | 49.524 | 33.062 | 40.329 | 190470 |
| C1 | HYSTERESIS_P_AT_P | 40.434 | 49.573 | 33.054 | 40.291 | 190470 |
| C1 | RELEASE_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 16.655 | 10.964 | 25.363 | 16.813 | 133459 |
| C1 | H100_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 17.214 | 10.972 | 27.069 | 16.907 | 133459 |
| C1 | HYSTERESIS_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 17.015 | 11.012 | 26.346 | 16.929 | 133459 |
| C1 | RELEASE_POOLED_SIDE_AT_POOLED_SIDE | 15.528 | 9.710 | 24.906 | 15.059 | 65600 |
| C1 | H100_POOLED_SIDE_AT_POOLED_SIDE | 16.421 | 9.696 | 27.887 | 15.438 | 65600 |
| C1 | HYSTERESIS_POOLED_SIDE_AT_POOLED_SIDE | 16.187 | 9.696 | 27.099 | 15.432 | 65600 |
| C1 | RELEASE_P_AT_SOFT_KD_SIDE | 16.574 | 11.542 | 23.876 | 16.709 | 133459 |
| C1 | H100_P_AT_SOFT_KD_SIDE | 16.687 | 11.608 | 24.061 | 16.857 | 133459 |
| C1 | HYSTERESIS_P_AT_SOFT_KD_SIDE | 16.710 | 11.617 | 24.107 | 16.861 | 133459 |
| C1 | RELEASE_SOFT_KD_SIDE_AT_P | 37.537 | 46.379 | 30.455 | 38.041 | 190470 |
| C1 | H100_SOFT_KD_SIDE_AT_P | 37.489 | 46.319 | 30.416 | 37.951 | 190470 |
| C1 | HYSTERESIS_SOFT_KD_SIDE_AT_P | 37.556 | 46.390 | 30.478 | 38.040 | 190470 |
| C1 | RELEASE_P_AT_POOLED_SIDE | 15.859 | 10.028 | 25.178 | 14.998 | 65600 |
| C1 | H100_P_AT_POOLED_SIDE | 15.938 | 10.100 | 25.242 | 15.114 | 65600 |
| C1 | HYSTERESIS_P_AT_POOLED_SIDE | 15.970 | 10.102 | 25.336 | 15.097 | 65600 |
| C1 | RELEASE_POOLED_SIDE_AT_P | 39.235 | 46.918 | 32.882 | 39.504 | 190470 |
| C1 | H100_POOLED_SIDE_AT_P | 39.211 | 46.898 | 32.857 | 39.437 | 190470 |
| C1 | HYSTERESIS_POOLED_SIDE_AT_P | 39.241 | 46.910 | 32.898 | 39.462 | 190470 |
| C6 | RELEASE_P_AT_P | 37.441 | 41.562 | 33.809 | 37.759 | 186884 |
| C6 | H100_P_AT_P | 37.481 | 41.625 | 33.825 | 37.613 | 186884 |
| C6 | HYSTERESIS_P_AT_P | 37.586 | 41.711 | 33.948 | 37.838 | 186884 |
| C6 | RELEASE_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 17.661 | 12.685 | 24.664 | 17.655 | 167305 |
| C6 | H100_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 18.269 | 12.758 | 26.226 | 18.153 | 167305 |
| C6 | HYSTERESIS_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | 17.995 | 12.707 | 25.555 | 17.768 | 167305 |
| C6 | RELEASE_POOLED_SIDE_AT_POOLED_SIDE | 18.904 | 12.924 | 27.716 | 18.848 | 86404 |
| C6 | H100_POOLED_SIDE_AT_POOLED_SIDE | 19.461 | 13.032 | 29.126 | 19.282 | 86404 |
| C6 | HYSTERESIS_POOLED_SIDE_AT_POOLED_SIDE | 19.265 | 13.017 | 28.573 | 18.993 | 86404 |
| C6 | RELEASE_P_AT_SOFT_KD_SIDE | 17.639 | 13.286 | 23.479 | 17.989 | 167305 |
| C6 | H100_P_AT_SOFT_KD_SIDE | 17.633 | 13.267 | 23.493 | 17.996 | 167305 |
| C6 | HYSTERESIS_P_AT_SOFT_KD_SIDE | 17.728 | 13.306 | 23.676 | 18.114 | 167305 |
| C6 | RELEASE_SOFT_KD_SIDE_AT_P | 34.789 | 39.142 | 31.001 | 35.746 | 186884 |
| C6 | H100_SOFT_KD_SIDE_AT_P | 34.860 | 39.159 | 31.114 | 35.872 | 186884 |
| C6 | HYSTERESIS_SOFT_KD_SIDE_AT_P | 34.817 | 39.129 | 31.061 | 35.801 | 186884 |
| C6 | RELEASE_P_AT_POOLED_SIDE | 18.405 | 13.472 | 25.204 | 18.896 | 86404 |
| C6 | H100_P_AT_POOLED_SIDE | 18.534 | 13.478 | 25.543 | 19.035 | 86404 |
| C6 | HYSTERESIS_P_AT_POOLED_SIDE | 18.587 | 13.524 | 25.602 | 19.104 | 86404 |
| C6 | RELEASE_POOLED_SIDE_AT_P | 35.891 | 39.018 | 33.091 | 36.415 | 186884 |
| C6 | H100_POOLED_SIDE_AT_P | 35.976 | 39.111 | 33.170 | 36.459 | 186884 |
| C6 | HYSTERESIS_POOLED_SIDE_AT_P | 35.951 | 39.082 | 33.147 | 36.460 | 186884 |

| 方向 | 比较 | Δ HOTA | 95% 录像区间 | 真匹配中断（新／旧） | 中断差区间 |
|---|---|---|---|---|---|
| C1 | RELEASE_P_AT_P - H100_P_AT_P | -0.143 | [-0.595, +0.278] | — | — |
| C1 | RELEASE_P_AT_P - HYSTERESIS_P_AT_P | -0.157 | [-0.360, +0.002] | — | — |
| C1 | RELEASE_P_AT_SOFT_KD_SIDE - H100_P_AT_SOFT_KD_SIDE | -0.113 | [-0.196, -0.045] | [1486, 1858] | [-665.100, -149.000] |
| C1 | RELEASE_P_AT_SOFT_KD_SIDE - HYSTERESIS_P_AT_SOFT_KD_SIDE | -0.135 | [-0.222, -0.067] | — | — |
| C1 | RELEASE_P_AT_POOLED_SIDE - H100_P_AT_POOLED_SIDE | -0.079 | [-0.137, -0.014] | [835, 1131] | [-538.050, -108.000] |
| C1 | RELEASE_P_AT_POOLED_SIDE - HYSTERESIS_P_AT_POOLED_SIDE | -0.111 | [-0.171, -0.042] | — | — |
| C1 | RELEASE_P_AT_SOFT_KD_SIDE - RELEASE_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | -0.081 | [-1.500, +1.245] | — | — |
| C1 | RELEASE_P_AT_P - RELEASE_SOFT_KD_SIDE_AT_P | +2.740 | [+0.681, +5.251] | — | — |
| C1 | RELEASE_P_AT_POOLED_SIDE - RELEASE_POOLED_SIDE_AT_POOLED_SIDE | +0.331 | [-1.353, +2.036] | — | — |
| C1 | RELEASE_P_AT_P - RELEASE_POOLED_SIDE_AT_P | +1.042 | [-0.361, +2.775] | — | — |
| C6 | RELEASE_P_AT_P - H100_P_AT_P | -0.040 | [-0.384, +0.245] | — | — |
| C6 | RELEASE_P_AT_P - HYSTERESIS_P_AT_P | -0.145 | [-0.346, -0.002] | — | — |
| C6 | RELEASE_P_AT_SOFT_KD_SIDE - H100_P_AT_SOFT_KD_SIDE | +0.006 | [-0.106, +0.109] | [1861, 2594] | [-1287.200, -313.975] |
| C6 | RELEASE_P_AT_SOFT_KD_SIDE - HYSTERESIS_P_AT_SOFT_KD_SIDE | -0.089 | [-0.192, +0.019] | — | — |
| C6 | RELEASE_P_AT_POOLED_SIDE - H100_P_AT_POOLED_SIDE | -0.129 | [-0.225, -0.039] | [996, 1463] | [-779.050, -220.925] |
| C6 | RELEASE_P_AT_POOLED_SIDE - HYSTERESIS_P_AT_POOLED_SIDE | -0.183 | [-0.265, -0.102] | — | — |
| C6 | RELEASE_P_AT_SOFT_KD_SIDE - RELEASE_SOFT_KD_SIDE_AT_SOFT_KD_SIDE | -0.022 | [-1.110, +1.099] | — | — |
| C6 | RELEASE_P_AT_P - RELEASE_SOFT_KD_SIDE_AT_P | +2.652 | [+0.781, +5.142] | — | — |
| C6 | RELEASE_P_AT_POOLED_SIDE - RELEASE_POOLED_SIDE_AT_POOLED_SIDE | -0.499 | [-1.809, +1.137] | — | — |
| C6 | RELEASE_P_AT_P - RELEASE_POOLED_SIDE_AT_P | +1.550 | [-0.083, +3.790] | — | — |

| 方向 | 分数来源 | 继承边 | 累积释放 | 直接答复释放 | 实际换位 |
|---|---|---|---|---|---|
| C1 | P | 15585192 | 96396 | 105 | 81006 |
| C1 | SOFT_KD_SIDE | 15585192 | 58707 | 130 | 49895 |
| C1 | POOLED_SIDE | 15585192 | 26432 | 87 | 22552 |
| C6 | P | 15585192 | 93437 | 139 | 79151 |
| C6 | SOFT_KD_SIDE | 15585192 | 61582 | 154 | 51973 |
| C6 | POOLED_SIDE | 15585192 | 26077 | 83 | 22602 |

以下为封存后归因。连续真匹配中断少可能来自保住下一帧，也可能来自丢掉前一帧的真匹配。新旧中断差等于新增中断数减去修复数与起点丢失数。固定候选的一对一匹配与官方匹配可不同。

| 方向 | 人数来源 | 新增真匹配 | 丢失真匹配 | 中断修复 | 前一帧真匹配丢失 | 新增中断 |
|---|---|---|---|---|---|---|
| C1 | P_AT_P | 8014 | 8449 | 1532 | 857 | 1027 |
| C1 | P_AT_SOFT_KD_SIDE | 2368 | 2577 | 470 | 415 | 513 |
| C1 | P_AT_POOLED_SIDE | 1802 | 1964 | 318 | 287 | 309 |
| C6 | P_AT_P | 12034 | 12172 | 2219 | 1666 | 1590 |
| C6 | P_AT_SOFT_KD_SIDE | 3481 | 3462 | 780 | 780 | 827 |
| C6 | P_AT_POOLED_SIDE | 2561 | 2588 | 534 | 405 | 472 |

| 方向 | 对照 | 新 P 对旧原生对照 ΔHOTA | 对照自身使用新读出 ΔHOTA |
|---|---|---|---|
| C1 | SOFT_KD_SIDE | -0.640 | -0.559 |
| C1 | POOLED_SIDE | -0.562 | -0.893 |
| C6 | SOFT_KD_SIDE | -0.630 | -0.609 |
| C6 | POOLED_SIDE | -1.056 | -0.558 |

328 套有变化的预测先封存后做独立官方 TrackEval，聚合复算误差 0。从首个有效视频收据到总封存 60.46 秒，生成恢复调用 7.90 秒，报表恢复调用 15.40 秒。初次生成遇到一个零旁证视频省略费用字段，改为用真实账本核对零值，只补齐未封存单元。首次报表遇到 NumPy 布尔值无法序列化，改用原生类型后复用已完成官评收据。两方向均沿用原逐录像视觉及语言旁证预算，新增教师调用、GPU 时间、生成 GT 打开次数均为 0。记录各比较的 2,000 次配对录像聚类区间，seed 0。所有录像均为 DEV。

[预登记](face_dance_order_release_20261203_PROTOCOL.md) · [原始统计与封存](face_dance_order_release_20261203.json)

## 对下一轮的约束

主法自身人数下 C1/C6 分别下降 0.143/0.040 HOTA。固定两类对照人数时，四格真匹配中断减少 296–733 次，区间均少于零。四格共有 2,102 个中断得到修复，同时有 1,887 个因为丢掉前一帧的真匹配而消失，新增 2,121 个中断。四格中只有 C6 的 SOFT_KD_SIDE 人数在 HOTA 上微升 +0.006，区间跨零。按官方指标，时间连续性指标的下降不能验证身份排序改善。

C1 在新池化排序上出现 +0.331 的点估计，旧池化原生对照仍高 0.562 HOTA。对称施用读出降低了池化对照的原生分数 0.893，因此保留原强对照。全部可比格均落后未修改的对照。现有录制中，主法 C1/C6 的直接教师证据释放 105/139 次，远少于仅靠模型秩累积的约 9 万次。这个差距支持检查选错的长期身份能否在原预算内得到直接、区分性的校验。这轮不推广到全量 Pareto，正式六向仍为 45.169858 HOTA（相对历史满预算单框 +11.350040），Dance 双读出条件组合保持单列。
