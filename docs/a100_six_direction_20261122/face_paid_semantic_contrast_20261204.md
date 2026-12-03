# 两次实际注视的语义对照诊断

同帧、同槽、同表达组的 ACTIVE 与 RANDOM_TRACK 实测答复。候选对整套先封存，随后独立使用 GT。只计算一对一候选真值上的排序和净真选入，重复候选对没有合并为跟踪输出。聚类区间指当前方法减直接赔率差，覆盖两臂付费问答，新增教师调用为零。

合计 113,681 对。KITTI 具有明确相反问句且恰一真候选的子集，在 C2/C5 分别有 1,337/1,508 对。减去相反句差值后的准确率由 87.70%/87.57% 降到 82.80%/84.91%，正式名单边界的净真选入由 −22/+3 变为 −38/−3。SportsMOT 两方向只有 42/54 对恰一真候选，排序点估计小幅上升，名单边界的净真选入下降。Dance 在登记的关系范围内没有完整相反句对。该修正未通过晋级。

| 方向 | 支持范围 | 方法 | 候选对 | 恰一真 | 排序准确率 | 名单恰一选入 | 净真选入 | 视频聚类区间 |
|---|---|---|---|---|---|---|---|---|
| C1 | all | source | 6496 | 129 | 0.690 | 289 | -2 | None |
| C1 | all | direct | 6496 | 129 | 0.736 | 289 | -2 | None |
| C1 | all | siblings | 6496 | 129 | 0.787 | 289 | -2 | [0.0, 0.11460336538461527] |
| C1 | all | opposite | 6496 | 129 | 0.736 | 289 | -2 | [0.0, 0.0] |
| C1 | all | reverse | 6496 | 129 | 0.736 | 289 | -2 | [0.0, 0.0] |
| C1 | opposite | source | 0 | 0 | None | 0 | 0 | None |
| C1 | opposite | direct | 0 | 0 | None | 0 | 0 | None |
| C1 | opposite | siblings | 0 | 0 | None | 0 | 0 | None |
| C1 | opposite | opposite | 0 | 0 | None | 0 | 0 | None |
| C1 | opposite | reverse | 0 | 0 | None | 0 | 0 | None |
| C2 | all | source | 48265 | 11775 | 0.441 | 14729 | -2058 | None |
| C2 | all | direct | 48265 | 11775 | 0.841 | 14729 | 309 | None |
| C2 | all | siblings | 48265 | 11775 | 0.824 | 14729 | 205 | None |
| C2 | all | opposite | 48265 | 11775 | 0.836 | 14729 | 293 | None |
| C2 | all | reverse | 48265 | 11775 | 0.820 | 14729 | 132 | None |
| C2 | opposite | source | 5963 | 1337 | 0.359 | 1644 | -470 | None |
| C2 | opposite | direct | 5963 | 1337 | 0.877 | 1644 | -22 | None |
| C2 | opposite | siblings | 5963 | 1337 | 0.854 | 1644 | -42 | None |
| C2 | opposite | opposite | 5963 | 1337 | 0.828 | 1644 | -38 | None |
| C2 | opposite | reverse | 5963 | 1337 | 0.690 | 1644 | -199 | None |
| C3 | all | source | 3187 | 901 | 0.629 | 774 | -127 | None |
| C3 | all | direct | 3187 | 901 | 0.910 | 774 | 20 | None |
| C3 | all | siblings | 3187 | 901 | 0.886 | 774 | 14 | [-0.05735352049896885, 0.010889645560889007] |
| C3 | all | opposite | 3187 | 901 | 0.911 | 774 | 19 | [-0.00245761213503149, 0.006188118811881188] |
| C3 | all | reverse | 3187 | 901 | 0.899 | 774 | 13 | [-0.023886743264008636, -0.0031264971910180267] |
| C3 | opposite | source | 80 | 42 | 0.500 | 34 | -10 | None |
| C3 | opposite | direct | 80 | 42 | 0.738 | 34 | -1 | None |
| C3 | opposite | siblings | 80 | 42 | 0.619 | 34 | -6 | [-0.2632456140350877, -0.05555555555555555] |
| C3 | opposite | opposite | 80 | 42 | 0.762 | 34 | -2 | [-0.043494245524296676, 0.14285714285714285] |
| C3 | opposite | reverse | 80 | 42 | 0.500 | 34 | -8 | [-0.3600909090909091, -0.125] |
| C4 | all | source | 3422 | 1066 | 0.571 | 881 | -231 | None |
| C4 | all | direct | 3422 | 1066 | 0.924 | 881 | 24 | None |
| C4 | all | siblings | 3422 | 1066 | 0.876 | 881 | 4 | [-0.07083870232139443, -0.02923399307664711] |
| C4 | all | opposite | 3422 | 1066 | 0.924 | 881 | 23 | [0.0, 0.0036815496478073135] |
| C4 | all | reverse | 3422 | 1066 | 0.906 | 881 | 12 | [-0.03636363636363636, -0.006622030678334219] |
| C4 | opposite | source | 124 | 54 | 0.463 | 49 | -17 | None |
| C4 | opposite | direct | 124 | 54 | 0.833 | 49 | -3 | None |
| C4 | opposite | siblings | 124 | 54 | 0.704 | 49 | -8 | [-0.24615384615384617, 0.0] |
| C4 | opposite | opposite | 124 | 54 | 0.852 | 49 | -4 | [0.0, 0.07142857142857142] |
| C4 | opposite | reverse | 124 | 54 | 0.481 | 49 | -15 | [-0.45454545454545453, -0.24441441441441458] |
| C5 | all | source | 45708 | 11061 | 0.497 | 13018 | -1349 | None |
| C5 | all | direct | 45708 | 11061 | 0.833 | 13018 | 374 | None |
| C5 | all | siblings | 45708 | 11061 | 0.825 | 13018 | 343 | None |
| C5 | all | opposite | 45708 | 11061 | 0.830 | 13018 | 368 | None |
| C5 | all | reverse | 45708 | 11061 | 0.803 | 13018 | 192 | None |
| C5 | opposite | source | 6390 | 1508 | 0.487 | 1465 | -383 | None |
| C5 | opposite | direct | 6390 | 1508 | 0.876 | 1465 | 3 | None |
| C5 | opposite | siblings | 6390 | 1508 | 0.873 | 1465 | 5 | None |
| C5 | opposite | opposite | 6390 | 1508 | 0.849 | 1465 | -3 | None |
| C5 | opposite | reverse | 6390 | 1508 | 0.656 | 1465 | -179 | None |
| C6 | all | source | 6603 | 103 | 0.592 | 300 | -10 | None |
| C6 | all | direct | 6603 | 103 | 0.830 | 300 | -3 | None |
| C6 | all | siblings | 6603 | 103 | 0.835 | 300 | -5 | [-0.0731796987087518, 0.046511627906976744] |
| C6 | all | opposite | 6603 | 103 | 0.830 | 300 | -3 | [0.0, 0.0] |
| C6 | all | reverse | 6603 | 103 | 0.830 | 300 | -3 | [0.0, 0.0] |
| C6 | opposite | source | 0 | 0 | None | 0 | 0 | None |
| C6 | opposite | direct | 0 | 0 | None | 0 | 0 | None |
| C6 | opposite | siblings | 0 | 0 | None | 0 | 0 | None |
| C6 | opposite | opposite | 0 | 0 | None | 0 | 0 | None |
| C6 | opposite | reverse | 0 | 0 | None | 0 | 0 | None |

晋级门槛通过 False。 [预登记](face_paid_semantic_contrast_20261204_PROTOCOL.md) · [逐视频机器表](face_paid_semantic_contrast_20261204.json)
