# 同一帧同一句的首次身份选择

两个身份都来自已支付的配对归档。只改变按规则真正给当前派生策略的一个已购答案。未选身份继续使用原源。新增教师推理与生成期 GT 打开都是零。逐视频的前半段独立复现。EQUAL 表示该锚点任一身份的实际视觉 token 相同。各分组始终评价两条轨迹共同行，不能换算为 HOTA。

| 方向 | 组 | 选择 | 实际输入答 | 共同评分行 | 视觉 token | 选备选 | TP | TN | FP | FN | 买到的真身份 | 买到肯定答 | 付费身份答对 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | ALL | FEEDBACK | 74 | 4892 | 7400 | 24 | 797 | 2671 | 721 | 703 | 22 | 33 | 61 |
| C1 | ALL | INSTANT | 74 | 4892 | 7400 | 27 | 836 | 2684 | 708 | 664 | 22 | 33 | 61 |
| C1 | ALL | ORIGINAL | 74 | 4892 | 7400 | 0 | 636 | 2649 | 743 | 864 | 19 | 32 | 59 |
| C1 | ALL | PREFIX | 74 | 4892 | 7400 | 24 | 797 | 2670 | 722 | 703 | 22 | 33 | 61 |
| C1 | ALL | UNIFORM | 74 | 4892 | 7400 | 33 | 675 | 2561 | 831 | 825 | 21 | 32 | 61 |
| C1 | EQUAL | FEEDBACK | 74 | 4892 | 7400 | 24 | 797 | 2671 | 721 | 703 | 22 | 33 | 61 |
| C1 | EQUAL | INSTANT | 74 | 4892 | 7400 | 27 | 836 | 2684 | 708 | 664 | 22 | 33 | 61 |
| C1 | EQUAL | ORIGINAL | 74 | 4892 | 7400 | 0 | 636 | 2649 | 743 | 864 | 19 | 32 | 59 |
| C1 | EQUAL | PREFIX | 74 | 4892 | 7400 | 24 | 797 | 2670 | 722 | 703 | 22 | 33 | 61 |
| C1 | EQUAL | UNIFORM | 74 | 4892 | 7400 | 33 | 675 | 2561 | 831 | 825 | 21 | 32 | 61 |
| C2 | ALL | FEEDBACK | 12 | 338 | 2740 | 7 | 23 | 214 | 89 | 12 | 2 | 5 | 9 |
| C2 | ALL | INSTANT | 12 | 338 | 2740 | 8 | 23 | 214 | 89 | 12 | 2 | 5 | 9 |
| C2 | ALL | ORIGINAL | 12 | 338 | 2740 | 0 | 9 | 208 | 95 | 26 | 2 | 6 | 8 |
| C2 | ALL | PREFIX | 12 | 338 | 2740 | 6 | 23 | 211 | 92 | 12 | 2 | 5 | 9 |
| C2 | ALL | UNIFORM | 12 | 338 | 2740 | 5 | 11 | 210 | 93 | 24 | 3 | 7 | 8 |
| C2 | EQUAL | FEEDBACK | 12 | 338 | 2740 | 7 | 23 | 214 | 89 | 12 | 2 | 5 | 9 |
| C2 | EQUAL | INSTANT | 12 | 338 | 2740 | 8 | 23 | 214 | 89 | 12 | 2 | 5 | 9 |
| C2 | EQUAL | ORIGINAL | 12 | 338 | 2740 | 0 | 9 | 208 | 95 | 26 | 2 | 6 | 8 |
| C2 | EQUAL | PREFIX | 12 | 338 | 2740 | 6 | 23 | 211 | 92 | 12 | 2 | 5 | 9 |
| C2 | EQUAL | UNIFORM | 12 | 338 | 2740 | 5 | 11 | 210 | 93 | 24 | 3 | 7 | 8 |
| C3 | ALL | FEEDBACK | 128 | 12080 | 19664 | 57 | 5946 | 2386 | 1518 | 2230 | 88 | 97 | 109 |
| C3 | ALL | INSTANT | 128 | 12080 | 19664 | 65 | 5992 | 2623 | 1281 | 2184 | 87 | 95 | 114 |
| C3 | ALL | ORIGINAL | 128 | 12080 | 19664 | 0 | 6254 | 2498 | 1406 | 1922 | 90 | 99 | 109 |
| C3 | ALL | PREFIX | 128 | 12080 | 19664 | 55 | 6006 | 2401 | 1503 | 2170 | 89 | 97 | 110 |
| C3 | ALL | UNIFORM | 128 | 12080 | 19664 | 63 | 5948 | 2209 | 1695 | 2228 | 84 | 97 | 105 |
| C3 | EQUAL | FEEDBACK | 128 | 12080 | 19664 | 57 | 5946 | 2386 | 1518 | 2230 | 88 | 97 | 109 |
| C3 | EQUAL | INSTANT | 128 | 12080 | 19664 | 65 | 5992 | 2623 | 1281 | 2184 | 87 | 95 | 114 |
| C3 | EQUAL | ORIGINAL | 128 | 12080 | 19664 | 0 | 6254 | 2498 | 1406 | 1922 | 90 | 99 | 109 |
| C3 | EQUAL | PREFIX | 128 | 12080 | 19664 | 55 | 6006 | 2401 | 1503 | 2170 | 89 | 97 | 110 |
| C3 | EQUAL | UNIFORM | 128 | 12080 | 19664 | 63 | 5948 | 2209 | 1695 | 2228 | 84 | 97 | 105 |
| C4 | ALL | FEEDBACK | 128 | 11791 | 14912 | 82 | 5385 | 1400 | 512 | 4494 | 107 | 111 | 114 |
| C4 | ALL | INSTANT | 128 | 11791 | 14912 | 83 | 5351 | 1400 | 512 | 4528 | 107 | 111 | 114 |
| C4 | ALL | ORIGINAL | 128 | 11791 | 14912 | 0 | 5367 | 1343 | 569 | 4512 | 106 | 112 | 112 |
| C4 | ALL | PREFIX | 128 | 11791 | 14912 | 81 | 5386 | 1400 | 512 | 4493 | 107 | 111 | 114 |
| C4 | ALL | UNIFORM | 128 | 11791 | 14912 | 63 | 5556 | 1329 | 583 | 4323 | 106 | 112 | 114 |
| C4 | EQUAL | FEEDBACK | 128 | 11791 | 14912 | 82 | 5385 | 1400 | 512 | 4494 | 107 | 111 | 114 |
| C4 | EQUAL | INSTANT | 128 | 11791 | 14912 | 83 | 5351 | 1400 | 512 | 4528 | 107 | 111 | 114 |
| C4 | EQUAL | ORIGINAL | 128 | 11791 | 14912 | 0 | 5367 | 1343 | 569 | 4512 | 106 | 112 | 112 |
| C4 | EQUAL | PREFIX | 128 | 11791 | 14912 | 81 | 5386 | 1400 | 512 | 4493 | 107 | 111 | 114 |
| C4 | EQUAL | UNIFORM | 128 | 11791 | 14912 | 63 | 5556 | 1329 | 583 | 4323 | 106 | 112 | 114 |
| C5 | ALL | FEEDBACK | 12 | 386 | 2894 | 1 | 17 | 214 | 131 | 24 | 1 | 5 | 8 |
| C5 | ALL | INSTANT | 12 | 386 | 2894 | 2 | 17 | 212 | 133 | 24 | 1 | 5 | 8 |
| C5 | ALL | ORIGINAL | 12 | 386 | 2894 | 0 | 20 | 209 | 136 | 21 | 2 | 6 | 8 |
| C5 | ALL | PREFIX | 12 | 386 | 2894 | 2 | 17 | 232 | 113 | 24 | 1 | 5 | 8 |
| C5 | ALL | UNIFORM | 12 | 386 | 2894 | 5 | 17 | 207 | 138 | 24 | 1 | 4 | 9 |
| C5 | EQUAL | FEEDBACK | 12 | 386 | 2894 | 1 | 17 | 214 | 131 | 24 | 1 | 5 | 8 |
| C5 | EQUAL | INSTANT | 12 | 386 | 2894 | 2 | 17 | 212 | 133 | 24 | 1 | 5 | 8 |
| C5 | EQUAL | ORIGINAL | 12 | 386 | 2894 | 0 | 20 | 209 | 136 | 21 | 2 | 6 | 8 |
| C5 | EQUAL | PREFIX | 12 | 386 | 2894 | 2 | 17 | 232 | 113 | 24 | 1 | 5 | 8 |
| C5 | EQUAL | UNIFORM | 12 | 386 | 2894 | 5 | 17 | 207 | 138 | 24 | 1 | 4 | 9 |
| C6 | ALL | FEEDBACK | 74 | 4967 | 7400 | 26 | 510 | 3194 | 958 | 305 | 13 | 22 | 65 |
| C6 | ALL | INSTANT | 74 | 4967 | 7400 | 26 | 557 | 3259 | 893 | 258 | 13 | 21 | 66 |
| C6 | ALL | ORIGINAL | 74 | 4967 | 7400 | 0 | 583 | 3111 | 1041 | 232 | 13 | 22 | 65 |
| C6 | ALL | PREFIX | 74 | 4967 | 7400 | 24 | 537 | 3188 | 964 | 278 | 13 | 22 | 65 |
| C6 | ALL | UNIFORM | 74 | 4967 | 7400 | 33 | 525 | 3220 | 932 | 290 | 12 | 18 | 66 |
| C6 | EQUAL | FEEDBACK | 74 | 4967 | 7400 | 26 | 510 | 3194 | 958 | 305 | 13 | 22 | 65 |
| C6 | EQUAL | INSTANT | 74 | 4967 | 7400 | 26 | 557 | 3259 | 893 | 258 | 13 | 21 | 66 |
| C6 | EQUAL | ORIGINAL | 74 | 4967 | 7400 | 0 | 583 | 3111 | 1041 | 232 | 13 | 22 | 65 |
| C6 | EQUAL | PREFIX | 74 | 4967 | 7400 | 24 | 537 | 3188 | 964 | 278 | 13 | 22 | 65 |
| C6 | EQUAL | UNIFORM | 74 | 4967 | 7400 | 33 | 525 | 3220 | 932 | 290 | 12 | 18 | 66 |

| 方向 | 组 | 选择 | 参照 | 净纠正行 | 正确率增加/百分点 | 95%原视频区间 |
|---|---|---|---|---|---|---|
| C1 | ALL | FEEDBACK | ORIGINAL | 183 | 3.741 | [+0.041, +7.693] |
| C1 | ALL | FEEDBACK | UNIFORM | 232 | 4.742 | [+0.154, +9.166] |
| C1 | ALL | FEEDBACK | PREFIX | 1 | 0.020 | [+0.000, +0.063] |
| C1 | ALL | INSTANT | ORIGINAL | 235 | 4.804 | [+0.854, +8.835] |
| C1 | ALL | INSTANT | UNIFORM | 284 | 5.805 | [+1.662, +9.878] |
| C1 | ALL | INSTANT | PREFIX | 53 | 1.083 | [-0.191, +3.056] |
| C1 | ALL | ORIGINAL | UNIFORM | 49 | 1.002 | [-3.255, +5.150] |
| C1 | ALL | ORIGINAL | PREFIX | -182 | -3.720 | [-7.671, -0.040] |
| C1 | ALL | PREFIX | ORIGINAL | 182 | 3.720 | [+0.040, +7.671] |
| C1 | ALL | PREFIX | UNIFORM | 231 | 4.722 | [+0.104, +9.110] |
| C1 | ALL | UNIFORM | ORIGINAL | -49 | -1.002 | [-5.150, +3.255] |
| C1 | ALL | UNIFORM | PREFIX | -231 | -4.722 | [-9.110, -0.104] |
| C1 | EQUAL | FEEDBACK | ORIGINAL | 183 | 3.741 | [+0.041, +7.693] |
| C1 | EQUAL | FEEDBACK | UNIFORM | 232 | 4.742 | [+0.154, +9.166] |
| C1 | EQUAL | FEEDBACK | PREFIX | 1 | 0.020 | [+0.000, +0.063] |
| C1 | EQUAL | INSTANT | ORIGINAL | 235 | 4.804 | [+0.854, +8.835] |
| C1 | EQUAL | INSTANT | UNIFORM | 284 | 5.805 | [+1.662, +9.878] |
| C1 | EQUAL | INSTANT | PREFIX | 53 | 1.083 | [-0.191, +3.056] |
| C1 | EQUAL | ORIGINAL | UNIFORM | 49 | 1.002 | [-3.255, +5.150] |
| C1 | EQUAL | ORIGINAL | PREFIX | -182 | -3.720 | [-7.671, -0.040] |
| C1 | EQUAL | PREFIX | ORIGINAL | 182 | 3.720 | [+0.040, +7.671] |
| C1 | EQUAL | PREFIX | UNIFORM | 231 | 4.722 | [+0.104, +9.110] |
| C1 | EQUAL | UNIFORM | ORIGINAL | -49 | -1.002 | [-5.150, +3.255] |
| C1 | EQUAL | UNIFORM | PREFIX | -231 | -4.722 | [-9.110, -0.104] |
| C2 | ALL | FEEDBACK | ORIGINAL | 20 | 5.917 | 点估计 |
| C2 | ALL | FEEDBACK | UNIFORM | 16 | 4.734 | 点估计 |
| C2 | ALL | FEEDBACK | PREFIX | 3 | 0.888 | 点估计 |
| C2 | ALL | INSTANT | ORIGINAL | 20 | 5.917 | 点估计 |
| C2 | ALL | INSTANT | UNIFORM | 16 | 4.734 | 点估计 |
| C2 | ALL | INSTANT | PREFIX | 3 | 0.888 | 点估计 |
| C2 | ALL | ORIGINAL | UNIFORM | -4 | -1.183 | 点估计 |
| C2 | ALL | ORIGINAL | PREFIX | -17 | -5.030 | 点估计 |
| C2 | ALL | PREFIX | ORIGINAL | 17 | 5.030 | 点估计 |
| C2 | ALL | PREFIX | UNIFORM | 13 | 3.846 | 点估计 |
| C2 | ALL | UNIFORM | ORIGINAL | 4 | 1.183 | 点估计 |
| C2 | ALL | UNIFORM | PREFIX | -13 | -3.846 | 点估计 |
| C2 | EQUAL | FEEDBACK | ORIGINAL | 20 | 5.917 | 点估计 |
| C2 | EQUAL | FEEDBACK | UNIFORM | 16 | 4.734 | 点估计 |
| C2 | EQUAL | FEEDBACK | PREFIX | 3 | 0.888 | 点估计 |
| C2 | EQUAL | INSTANT | ORIGINAL | 20 | 5.917 | 点估计 |
| C2 | EQUAL | INSTANT | UNIFORM | 16 | 4.734 | 点估计 |
| C2 | EQUAL | INSTANT | PREFIX | 3 | 0.888 | 点估计 |
| C2 | EQUAL | ORIGINAL | UNIFORM | -4 | -1.183 | 点估计 |
| C2 | EQUAL | ORIGINAL | PREFIX | -17 | -5.030 | 点估计 |
| C2 | EQUAL | PREFIX | ORIGINAL | 17 | 5.030 | 点估计 |
| C2 | EQUAL | PREFIX | UNIFORM | 13 | 3.846 | 点估计 |
| C2 | EQUAL | UNIFORM | ORIGINAL | 4 | 1.183 | 点估计 |
| C2 | EQUAL | UNIFORM | PREFIX | -13 | -3.846 | 点估计 |
| C3 | ALL | FEEDBACK | ORIGINAL | -420 | -3.477 | [-7.277, -0.067] |
| C3 | ALL | FEEDBACK | UNIFORM | 175 | 1.449 | [-2.865, +5.063] |
| C3 | ALL | FEEDBACK | PREFIX | -75 | -0.621 | [-1.548, +0.126] |
| C3 | ALL | INSTANT | ORIGINAL | -137 | -1.134 | [-4.566, +1.314] |
| C3 | ALL | INSTANT | UNIFORM | 458 | 3.791 | [-1.050, +7.637] |
| C3 | ALL | INSTANT | PREFIX | 208 | 1.722 | [+0.209, +3.744] |
| C3 | ALL | ORIGINAL | UNIFORM | 595 | 4.925 | [+2.395, +7.361] |
| C3 | ALL | ORIGINAL | PREFIX | 345 | 2.856 | [-0.438, +6.739] |
| C3 | ALL | PREFIX | ORIGINAL | -345 | -2.856 | [-6.739, +0.438] |
| C3 | ALL | PREFIX | UNIFORM | 250 | 2.070 | [-2.434, +5.671] |
| C3 | ALL | UNIFORM | ORIGINAL | -595 | -4.925 | [-7.361, -2.395] |
| C3 | ALL | UNIFORM | PREFIX | -250 | -2.070 | [-5.671, +2.434] |
| C3 | EQUAL | FEEDBACK | ORIGINAL | -420 | -3.477 | [-7.277, -0.067] |
| C3 | EQUAL | FEEDBACK | UNIFORM | 175 | 1.449 | [-2.865, +5.063] |
| C3 | EQUAL | FEEDBACK | PREFIX | -75 | -0.621 | [-1.548, +0.126] |
| C3 | EQUAL | INSTANT | ORIGINAL | -137 | -1.134 | [-4.566, +1.314] |
| C3 | EQUAL | INSTANT | UNIFORM | 458 | 3.791 | [-1.050, +7.637] |
| C3 | EQUAL | INSTANT | PREFIX | 208 | 1.722 | [+0.209, +3.744] |
| C3 | EQUAL | ORIGINAL | UNIFORM | 595 | 4.925 | [+2.395, +7.361] |
| C3 | EQUAL | ORIGINAL | PREFIX | 345 | 2.856 | [-0.438, +6.739] |
| C3 | EQUAL | PREFIX | ORIGINAL | -345 | -2.856 | [-6.739, +0.438] |
| C3 | EQUAL | PREFIX | UNIFORM | 250 | 2.070 | [-2.434, +5.671] |
| C3 | EQUAL | UNIFORM | ORIGINAL | -595 | -4.925 | [-7.361, -2.395] |
| C3 | EQUAL | UNIFORM | PREFIX | -250 | -2.070 | [-5.671, +2.434] |
| C4 | ALL | FEEDBACK | ORIGINAL | 75 | 0.636 | [-4.611, +4.670] |
| C4 | ALL | FEEDBACK | UNIFORM | -100 | -0.848 | [-3.629, +1.937] |
| C4 | ALL | FEEDBACK | PREFIX | -1 | -0.008 | [-0.024, +0.000] |
| C4 | ALL | INSTANT | ORIGINAL | 41 | 0.348 | [-4.779, +4.309] |
| C4 | ALL | INSTANT | UNIFORM | -134 | -1.136 | [-4.144, +1.867] |
| C4 | ALL | INSTANT | PREFIX | -35 | -0.297 | [-0.852, +0.000] |
| C4 | ALL | ORIGINAL | UNIFORM | -175 | -1.484 | [-5.343, +2.841] |
| C4 | ALL | ORIGINAL | PREFIX | -76 | -0.645 | [-4.676, +4.595] |
| C4 | ALL | PREFIX | ORIGINAL | 76 | 0.645 | [-4.595, +4.676] |
| C4 | ALL | PREFIX | UNIFORM | -99 | -0.840 | [-3.621, +1.938] |
| C4 | ALL | UNIFORM | ORIGINAL | 175 | 1.484 | [-2.841, +5.343] |
| C4 | ALL | UNIFORM | PREFIX | 99 | 0.840 | [-1.938, +3.621] |
| C4 | EQUAL | FEEDBACK | ORIGINAL | 75 | 0.636 | [-4.611, +4.670] |
| C4 | EQUAL | FEEDBACK | UNIFORM | -100 | -0.848 | [-3.629, +1.937] |
| C4 | EQUAL | FEEDBACK | PREFIX | -1 | -0.008 | [-0.024, +0.000] |
| C4 | EQUAL | INSTANT | ORIGINAL | 41 | 0.348 | [-4.779, +4.309] |
| C4 | EQUAL | INSTANT | UNIFORM | -134 | -1.136 | [-4.144, +1.867] |
| C4 | EQUAL | INSTANT | PREFIX | -35 | -0.297 | [-0.852, +0.000] |
| C4 | EQUAL | ORIGINAL | UNIFORM | -175 | -1.484 | [-5.343, +2.841] |
| C4 | EQUAL | ORIGINAL | PREFIX | -76 | -0.645 | [-4.676, +4.595] |
| C4 | EQUAL | PREFIX | ORIGINAL | 76 | 0.645 | [-4.595, +4.676] |
| C4 | EQUAL | PREFIX | UNIFORM | -99 | -0.840 | [-3.621, +1.938] |
| C4 | EQUAL | UNIFORM | ORIGINAL | 175 | 1.484 | [-2.841, +5.343] |
| C4 | EQUAL | UNIFORM | PREFIX | 99 | 0.840 | [-1.938, +3.621] |
| C5 | ALL | FEEDBACK | ORIGINAL | 2 | 0.518 | 点估计 |
| C5 | ALL | FEEDBACK | UNIFORM | 7 | 1.813 | 点估计 |
| C5 | ALL | FEEDBACK | PREFIX | -18 | -4.663 | 点估计 |
| C5 | ALL | INSTANT | ORIGINAL | 0 | 0.000 | 点估计 |
| C5 | ALL | INSTANT | UNIFORM | 5 | 1.295 | 点估计 |
| C5 | ALL | INSTANT | PREFIX | -20 | -5.181 | 点估计 |
| C5 | ALL | ORIGINAL | UNIFORM | 5 | 1.295 | 点估计 |
| C5 | ALL | ORIGINAL | PREFIX | -20 | -5.181 | 点估计 |
| C5 | ALL | PREFIX | ORIGINAL | 20 | 5.181 | 点估计 |
| C5 | ALL | PREFIX | UNIFORM | 25 | 6.477 | 点估计 |
| C5 | ALL | UNIFORM | ORIGINAL | -5 | -1.295 | 点估计 |
| C5 | ALL | UNIFORM | PREFIX | -25 | -6.477 | 点估计 |
| C5 | EQUAL | FEEDBACK | ORIGINAL | 2 | 0.518 | 点估计 |
| C5 | EQUAL | FEEDBACK | UNIFORM | 7 | 1.813 | 点估计 |
| C5 | EQUAL | FEEDBACK | PREFIX | -18 | -4.663 | 点估计 |
| C5 | EQUAL | INSTANT | ORIGINAL | 0 | 0.000 | 点估计 |
| C5 | EQUAL | INSTANT | UNIFORM | 5 | 1.295 | 点估计 |
| C5 | EQUAL | INSTANT | PREFIX | -20 | -5.181 | 点估计 |
| C5 | EQUAL | ORIGINAL | UNIFORM | 5 | 1.295 | 点估计 |
| C5 | EQUAL | ORIGINAL | PREFIX | -20 | -5.181 | 点估计 |
| C5 | EQUAL | PREFIX | ORIGINAL | 20 | 5.181 | 点估计 |
| C5 | EQUAL | PREFIX | UNIFORM | 25 | 6.477 | 点估计 |
| C5 | EQUAL | UNIFORM | ORIGINAL | -5 | -1.295 | 点估计 |
| C5 | EQUAL | UNIFORM | PREFIX | -25 | -6.477 | 点估计 |
| C6 | ALL | FEEDBACK | ORIGINAL | 10 | 0.201 | [-4.915, +5.565] |
| C6 | ALL | FEEDBACK | UNIFORM | -41 | -0.825 | [-6.477, +6.047] |
| C6 | ALL | FEEDBACK | PREFIX | -21 | -0.423 | [-1.655, +0.349] |
| C6 | ALL | INSTANT | ORIGINAL | 122 | 2.456 | [-2.001, +7.007] |
| C6 | ALL | INSTANT | UNIFORM | 71 | 1.429 | [-4.190, +7.375] |
| C6 | ALL | INSTANT | PREFIX | 91 | 1.832 | [-0.928, +4.596] |
| C6 | ALL | ORIGINAL | UNIFORM | -51 | -1.027 | [-5.985, +4.127] |
| C6 | ALL | ORIGINAL | PREFIX | -31 | -0.624 | [-5.786, +4.707] |
| C6 | ALL | PREFIX | ORIGINAL | 31 | 0.624 | [-4.707, +5.786] |
| C6 | ALL | PREFIX | UNIFORM | -20 | -0.403 | [-6.572, +6.288] |
| C6 | ALL | UNIFORM | ORIGINAL | 51 | 1.027 | [-4.127, +5.985] |
| C6 | ALL | UNIFORM | PREFIX | 20 | 0.403 | [-6.288, +6.572] |
| C6 | EQUAL | FEEDBACK | ORIGINAL | 10 | 0.201 | [-4.915, +5.565] |
| C6 | EQUAL | FEEDBACK | UNIFORM | -41 | -0.825 | [-6.477, +6.047] |
| C6 | EQUAL | FEEDBACK | PREFIX | -21 | -0.423 | [-1.655, +0.349] |
| C6 | EQUAL | INSTANT | ORIGINAL | 122 | 2.456 | [-2.001, +7.007] |
| C6 | EQUAL | INSTANT | UNIFORM | 71 | 1.429 | [-4.190, +7.375] |
| C6 | EQUAL | INSTANT | PREFIX | 91 | 1.832 | [-0.928, +4.596] |
| C6 | EQUAL | ORIGINAL | UNIFORM | -51 | -1.027 | [-5.985, +4.127] |
| C6 | EQUAL | ORIGINAL | PREFIX | -31 | -0.624 | [-5.786, +4.707] |
| C6 | EQUAL | PREFIX | ORIGINAL | 31 | 0.624 | [-4.707, +5.786] |
| C6 | EQUAL | PREFIX | UNIFORM | -20 | -0.403 | [-6.572, +6.288] |
| C6 | EQUAL | UNIFORM | ORIGINAL | 51 | 1.027 | [-4.127, +5.985] |
| C6 | EQUAL | UNIFORM | PREFIX | 20 | 0.403 | [-6.288, +6.572] |

| 方向 | 同费馈入的真实买答 | 平均历史权 | 当前分数 Brier | 纯历史 Brier | 递归 Brier |
|---|---|---|---|---|---|
| C1 | 74 | 0.382 | 0.398 | 0.403 | 0.399 |
| C2 | 12 | 0.455 | 0.295 | 0.332 | 0.307 |
| C3 | 128 | 0.575 | 0.268 | 0.234 | 0.239 |
| C4 | 128 | 0.393 | 0.560 | 0.571 | 0.563 |
| C5 | 12 | 0.577 | 0.198 | 0.153 | 0.170 |
| C6 | 74 | 0.917 | 0.293 | 0.258 | 0.262 |

历史与当前的 Brier 只在被递归选中的身份上用老师软答评估。GT 只进入封存后的独立误差评分。

递归在等费行上的六方向平均百分点差，较 ORIGINAL +1.256、较 UNIFORM +1.844、较 PREFIX -0.801。同时超过原提名及随机的方向为 C1、C2、C5。

未通过下一轮实跑的前置条件。

[固定协议](face_first_identity_prefix_protocol_20261202.md) · [时机控制](face_first_look_timing_20261202.md)
