# 已付费答复的覆盖与复核

在 148 个交叉预测全部封存之后，独立匹配固定候选与 GT。按根问题和同视野额外问题分别统计。首次指本臂从未问过该轨迹–表达对。同秒含同帧复问与一秒内的复问。原漏选指正式名单没有输出的真匹配候选。同一观测上的重复答复会分别计数，跨臂样本难度与正例比例有差异。

| 地址 | 时序 | 答复 | GT 真 | Brier | 高置信假肯定 | 高置信原漏选 |
|---|---|---|---|---|---|---|
| RANDOM | first | 72132 | 12443 | 0.172 | 4650 | 2058 |
| RANDOM | within_second | 34144 | 6832 | 0.163 | 1893 | 1357 |
| RANDOM | later | 40581 | 8363 | 0.145 | 2191 | 1706 |
| RANDOM_QUERY | first | 83134 | 13659 | 0.183 | 5618 | 2198 |
| RANDOM_QUERY | within_second | 23636 | 4378 | 0.183 | 1377 | 655 |
| RANDOM_QUERY | later | 40087 | 8049 | 0.155 | 2253 | 1446 |
| RANDOM_TRACK | first | 72559 | 12431 | 0.171 | 4631 | 2005 |
| RANDOM_TRACK | within_second | 32027 | 6460 | 0.159 | 1783 | 1158 |
| RANDOM_TRACK | later | 42271 | 8543 | 0.141 | 2181 | 1644 |
| ACTIVE | first | 87293 | 14245 | 0.187 | 6074 | 2226 |
| ACTIVE | within_second | 3013 | 721 | 0.208 | 211 | 0 |
| ACTIVE | later | 56551 | 11231 | 0.155 | 3097 | 2240 |

| 方向 | 地址 | 类型 | 答复 | GT 真 | Brier | 置信≥.9 | 高置信假肯定 | 原漏选的答复 | 高置信原漏选 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | RANDOM | extra/first | 4122 | 210 | 0.066 | 310 | 164 | 92 | 46 |
| C1 | RANDOM | extra/later | 1994 | 127 | 0.058 | 145 | 56 | 37 | 15 |
| C1 | RANDOM | extra/within_second | 357 | 21 | 0.043 | 20 | 6 | 9 | 3 |
| C1 | RANDOM | root/first | 593 | 46 | 0.052 | 48 | 17 | 14 | 4 |
| C1 | RANDOM | root/later | 227 | 12 | 0.062 | 17 | 9 | 4 | 2 |
| C1 | RANDOM | root/within_second | 63 | 5 | 0.008 | 5 | 0 | 1 | 1 |
| C1 | RANDOM_QUERY | extra/first | 4390 | 225 | 0.066 | 313 | 168 | 76 | 33 |
| C1 | RANDOM_QUERY | extra/later | 1958 | 108 | 0.070 | 147 | 78 | 36 | 10 |
| C1 | RANDOM_QUERY | extra/within_second | 125 | 13 | 0.080 | 15 | 7 | 5 | 1 |
| C1 | RANDOM_QUERY | root/first | 585 | 38 | 0.055 | 50 | 19 | 12 | 6 |
| C1 | RANDOM_QUERY | root/later | 218 | 18 | 0.078 | 25 | 12 | 3 | 1 |
| C1 | RANDOM_QUERY | root/within_second | 80 | 3 | 0.046 | 5 | 3 | 2 | 1 |
| C1 | RANDOM_TRACK | extra/first | 4142 | 121 | 0.050 | 210 | 127 | 64 | 37 |
| C1 | RANDOM_TRACK | extra/later | 2008 | 55 | 0.047 | 77 | 45 | 26 | 11 |
| C1 | RANDOM_TRACK | extra/within_second | 323 | 15 | 0.030 | 14 | 5 | 5 | 0 |
| C1 | RANDOM_TRACK | root/first | 566 | 144 | 0.156 | 166 | 50 | 39 | 21 |
| C1 | RANDOM_TRACK | root/later | 235 | 78 | 0.134 | 79 | 18 | 13 | 5 |
| C1 | RANDOM_TRACK | root/within_second | 82 | 44 | 0.091 | 41 | 3 | 10 | 6 |
| C1 | ACTIVE | extra/first | 4400 | 120 | 0.053 | 218 | 142 | 67 | 35 |
| C1 | ACTIVE | extra/later | 2053 | 64 | 0.056 | 95 | 58 | 24 | 6 |
| C1 | ACTIVE | extra/within_second | 20 | 1 | 0.132 | 2 | 2 | 1 | 0 |
| C1 | ACTIVE | root/first | 577 | 169 | 0.192 | 200 | 69 | 19 | 0 |
| C1 | ACTIVE | root/later | 201 | 48 | 0.156 | 53 | 18 | 8 | 0 |
| C1 | ACTIVE | root/within_second | 105 | 33 | 0.139 | 31 | 7 | 8 | 0 |
| C2 | RANDOM | extra/first | 25304 | 4049 | 0.200 | 3532 | 1769 | 2050 | 739 |
| C2 | RANDOM | extra/later | 17184 | 3633 | 0.157 | 3103 | 970 | 1466 | 790 |
| C2 | RANDOM | extra/within_second | 16018 | 3141 | 0.171 | 2708 | 988 | 1328 | 656 |
| C2 | RANDOM | root/first | 3043 | 438 | 0.183 | 425 | 224 | 215 | 84 |
| C2 | RANDOM | root/later | 1037 | 235 | 0.171 | 201 | 72 | 98 | 48 |
| C2 | RANDOM | root/within_second | 1148 | 209 | 0.180 | 153 | 65 | 89 | 35 |
| C2 | RANDOM_QUERY | extra/first | 29798 | 4479 | 0.206 | 3946 | 2104 | 2307 | 803 |
| C2 | RANDOM_QUERY | extra/later | 18283 | 3859 | 0.167 | 3187 | 1067 | 1491 | 716 |
| C2 | RANDOM_QUERY | extra/within_second | 10425 | 1994 | 0.186 | 1565 | 622 | 827 | 320 |
| C2 | RANDOM_QUERY | root/first | 3267 | 447 | 0.199 | 460 | 255 | 203 | 76 |
| C2 | RANDOM_QUERY | root/later | 718 | 170 | 0.175 | 136 | 54 | 58 | 23 |
| C2 | RANDOM_QUERY | root/within_second | 1243 | 216 | 0.192 | 148 | 69 | 101 | 35 |
| C2 | RANDOM_TRACK | extra/first | 25500 | 3976 | 0.197 | 3477 | 1750 | 2019 | 749 |
| C2 | RANDOM_TRACK | extra/later | 18078 | 3743 | 0.151 | 3191 | 1002 | 1522 | 817 |
| C2 | RANDOM_TRACK | extra/within_second | 14928 | 2874 | 0.166 | 2430 | 875 | 1267 | 600 |
| C2 | RANDOM_TRACK | root/first | 3034 | 489 | 0.205 | 430 | 224 | 182 | 40 |
| C2 | RANDOM_TRACK | root/later | 1016 | 275 | 0.164 | 175 | 49 | 84 | 25 |
| C2 | RANDOM_TRACK | root/within_second | 1178 | 309 | 0.217 | 222 | 84 | 95 | 27 |
| C2 | ACTIVE | extra/first | 31886 | 4600 | 0.206 | 4114 | 2292 | 2500 | 924 |
| C2 | ACTIVE | extra/later | 26620 | 5488 | 0.162 | 4404 | 1434 | 2316 | 1112 |
| C2 | ACTIVE | root/first | 3186 | 538 | 0.221 | 459 | 255 | 134 | 0 |
| C2 | ACTIVE | root/later | 645 | 189 | 0.199 | 122 | 38 | 35 | 0 |
| C2 | ACTIVE | root/within_second | 1397 | 342 | 0.228 | 249 | 106 | 67 | 0 |
| C3 | RANDOM | extra/first | 2102 | 1074 | 0.088 | 1013 | 88 | 184 | 140 |
| C3 | RANDOM | extra/later | 344 | 156 | 0.065 | 153 | 14 | 17 | 14 |
| C3 | RANDOM | extra/within_second | 190 | 97 | 0.099 | 81 | 7 | 21 | 13 |
| C3 | RANDOM | root/first | 747 | 350 | 0.141 | 341 | 57 | 54 | 29 |
| C3 | RANDOM | root/later | 95 | 48 | 0.096 | 45 | 4 | 4 | 4 |
| C3 | RANDOM | root/within_second | 66 | 31 | 0.084 | 26 | 2 | 5 | 3 |
| C3 | RANDOM_QUERY | extra/first | 2380 | 1244 | 0.095 | 1148 | 107 | 235 | 172 |
| C3 | RANDOM_QUERY | extra/later | 231 | 127 | 0.070 | 126 | 11 | 15 | 11 |
| C3 | RANDOM_QUERY | extra/within_second | 25 | 14 | 0.086 | 13 | 1 | 3 | 2 |
| C3 | RANDOM_QUERY | root/first | 829 | 402 | 0.141 | 369 | 59 | 59 | 30 |
| C3 | RANDOM_QUERY | root/later | 44 | 22 | 0.131 | 20 | 1 | 2 | 0 |
| C3 | RANDOM_QUERY | root/within_second | 35 | 18 | 0.104 | 11 | 0 | 5 | 2 |
| C3 | RANDOM_TRACK | extra/first | 2093 | 1173 | 0.086 | 1095 | 89 | 146 | 104 |
| C3 | RANDOM_TRACK | extra/later | 356 | 188 | 0.059 | 183 | 10 | 18 | 14 |
| C3 | RANDOM_TRACK | extra/within_second | 187 | 109 | 0.068 | 94 | 4 | 23 | 16 |
| C3 | RANDOM_TRACK | root/first | 753 | 246 | 0.134 | 261 | 61 | 87 | 64 |
| C3 | RANDOM_TRACK | root/later | 93 | 28 | 0.106 | 25 | 3 | 7 | 4 |
| C3 | RANDOM_TRACK | root/within_second | 62 | 18 | 0.056 | 18 | 1 | 4 | 3 |
| C3 | ACTIVE | extra/first | 2357 | 1313 | 0.095 | 1194 | 109 | 269 | 200 |
| C3 | ACTIVE | extra/later | 276 | 167 | 0.060 | 159 | 8 | 19 | 10 |
| C3 | ACTIVE | extra/within_second | 3 | 0 | 0.025 | 0 | 0 | 0 | 0 |
| C3 | ACTIVE | root/first | 834 | 369 | 0.142 | 365 | 65 | 33 | 0 |
| C3 | ACTIVE | root/later | 42 | 17 | 0.055 | 16 | 1 | 1 | 0 |
| C3 | ACTIVE | root/within_second | 32 | 15 | 0.067 | 11 | 0 | 2 | 0 |
| C4 | RANDOM | extra/first | 2238 | 1158 | 0.098 | 1082 | 115 | 219 | 153 |
| C4 | RANDOM | extra/later | 463 | 239 | 0.067 | 229 | 18 | 29 | 26 |
| C4 | RANDOM | extra/within_second | 184 | 84 | 0.091 | 81 | 9 | 14 | 11 |
| C4 | RANDOM | root/first | 727 | 350 | 0.143 | 342 | 66 | 74 | 43 |
| C4 | RANDOM | root/later | 111 | 53 | 0.096 | 52 | 6 | 5 | 4 |
| C4 | RANDOM | root/within_second | 70 | 28 | 0.112 | 30 | 5 | 5 | 4 |
| C4 | RANDOM_QUERY | extra/first | 2617 | 1323 | 0.111 | 1244 | 158 | 246 | 177 |
| C4 | RANDOM_QUERY | extra/later | 249 | 140 | 0.070 | 138 | 9 | 18 | 13 |
| C4 | RANDOM_QUERY | extra/within_second | 19 | 14 | 0.142 | 12 | 2 | 1 | 1 |
| C4 | RANDOM_QUERY | root/first | 817 | 408 | 0.146 | 398 | 75 | 60 | 37 |
| C4 | RANDOM_QUERY | root/later | 59 | 23 | 0.136 | 25 | 4 | 2 | 1 |
| C4 | RANDOM_QUERY | root/within_second | 32 | 17 | 0.100 | 16 | 2 | 2 | 2 |
| C4 | RANDOM_TRACK | extra/first | 2252 | 1227 | 0.093 | 1151 | 117 | 223 | 163 |
| C4 | RANDOM_TRACK | extra/later | 445 | 220 | 0.063 | 212 | 19 | 25 | 19 |
| C4 | RANDOM_TRACK | extra/within_second | 188 | 106 | 0.105 | 100 | 14 | 16 | 11 |
| C4 | RANDOM_TRACK | root/first | 733 | 262 | 0.160 | 275 | 67 | 99 | 58 |
| C4 | RANDOM_TRACK | root/later | 110 | 28 | 0.081 | 31 | 6 | 11 | 9 |
| C4 | RANDOM_TRACK | root/within_second | 65 | 25 | 0.083 | 23 | 1 | 11 | 8 |
| C4 | ACTIVE | extra/first | 2584 | 1335 | 0.109 | 1248 | 160 | 327 | 250 |
| C4 | ACTIVE | extra/later | 301 | 181 | 0.065 | 172 | 9 | 31 | 25 |
| C4 | ACTIVE | root/first | 817 | 432 | 0.136 | 431 | 68 | 25 | 0 |
| C4 | ACTIVE | root/later | 55 | 27 | 0.121 | 25 | 3 | 4 | 0 |
| C4 | ACTIVE | root/within_second | 36 | 17 | 0.206 | 16 | 4 | 4 | 0 |
| C5 | RANDOM | extra/first | 25383 | 4015 | 0.197 | 3607 | 1755 | 1748 | 677 |
| C5 | RANDOM | extra/later | 15811 | 3492 | 0.158 | 2999 | 919 | 1400 | 745 |
| C5 | RANDOM | extra/within_second | 14486 | 2941 | 0.162 | 2323 | 733 | 1185 | 582 |
| C5 | RANDOM | root/first | 3102 | 508 | 0.176 | 450 | 209 | 217 | 86 |
| C5 | RANDOM | root/later | 1032 | 241 | 0.158 | 186 | 55 | 90 | 44 |
| C5 | RANDOM | root/within_second | 1094 | 249 | 0.176 | 184 | 68 | 108 | 44 |
| C5 | RANDOM_QUERY | extra/first | 30056 | 4309 | 0.211 | 4068 | 2233 | 1985 | 744 |
| C5 | RANDOM_QUERY | extra/later | 15350 | 3307 | 0.169 | 2768 | 917 | 1275 | 636 |
| C5 | RANDOM_QUERY | extra/within_second | 10274 | 1860 | 0.186 | 1456 | 615 | 702 | 254 |
| C5 | RANDOM_QUERY | root/first | 3400 | 515 | 0.191 | 487 | 256 | 198 | 76 |
| C5 | RANDOM_QUERY | root/later | 665 | 141 | 0.157 | 94 | 28 | 52 | 18 |
| C5 | RANDOM_QUERY | root/within_second | 1163 | 222 | 0.177 | 144 | 52 | 79 | 35 |
| C5 | RANDOM_TRACK | extra/first | 25678 | 4047 | 0.194 | 3564 | 1734 | 1819 | 688 |
| C5 | RANDOM_TRACK | extra/later | 16548 | 3578 | 0.157 | 3057 | 921 | 1387 | 701 |
| C5 | RANDOM_TRACK | extra/within_second | 13454 | 2676 | 0.156 | 2261 | 723 | 950 | 464 |
| C5 | RANDOM_TRACK | root/first | 3054 | 537 | 0.197 | 465 | 237 | 165 | 34 |
| C5 | RANDOM_TRACK | root/later | 1071 | 270 | 0.152 | 194 | 57 | 84 | 30 |
| C5 | RANDOM_TRACK | root/within_second | 1103 | 269 | 0.183 | 181 | 64 | 87 | 21 |
| C5 | ACTIVE | extra/first | 32346 | 4555 | 0.214 | 4252 | 2436 | 2330 | 780 |
| C5 | ACTIVE | extra/later | 23334 | 4794 | 0.167 | 4167 | 1422 | 2098 | 1074 |
| C5 | ACTIVE | root/first | 3319 | 593 | 0.216 | 513 | 277 | 141 | 0 |
| C5 | ACTIVE | root/later | 614 | 173 | 0.177 | 114 | 28 | 31 | 0 |
| C5 | ACTIVE | root/within_second | 1295 | 305 | 0.211 | 209 | 86 | 62 | 0 |
| C6 | RANDOM | extra/first | 4215 | 216 | 0.067 | 318 | 168 | 87 | 46 |
| C6 | RANDOM | extra/later | 2035 | 114 | 0.057 | 147 | 63 | 26 | 14 |
| C6 | RANDOM | extra/within_second | 389 | 19 | 0.047 | 19 | 8 | 8 | 4 |
| C6 | RANDOM | root/first | 556 | 29 | 0.053 | 44 | 18 | 11 | 11 |
| C6 | RANDOM | root/later | 248 | 13 | 0.064 | 12 | 5 | 2 | 0 |
| C6 | RANDOM | root/within_second | 79 | 7 | 0.047 | 8 | 2 | 2 | 1 |
| C6 | RANDOM_QUERY | extra/first | 4421 | 231 | 0.063 | 312 | 165 | 78 | 35 |
| C6 | RANDOM_QUERY | extra/later | 2081 | 123 | 0.056 | 154 | 64 | 26 | 14 |
| C6 | RANDOM_QUERY | extra/within_second | 137 | 4 | 0.018 | 5 | 1 | 2 | 2 |
| C6 | RANDOM_QUERY | root/first | 574 | 38 | 0.058 | 50 | 19 | 12 | 9 |
| C6 | RANDOM_QUERY | root/later | 231 | 11 | 0.056 | 17 | 8 | 4 | 3 |
| C6 | RANDOM_QUERY | root/within_second | 78 | 3 | 0.056 | 5 | 3 | 1 | 0 |
| C6 | RANDOM_TRACK | extra/first | 4191 | 110 | 0.054 | 215 | 136 | 54 | 36 |
| C6 | RANDOM_TRACK | extra/later | 2072 | 56 | 0.036 | 84 | 39 | 9 | 6 |
| C6 | RANDOM_TRACK | extra/within_second | 376 | 8 | 0.027 | 8 | 3 | 1 | 1 |
| C6 | RANDOM_TRACK | root/first | 563 | 99 | 0.123 | 113 | 39 | 23 | 11 |
| C6 | RANDOM_TRACK | root/later | 239 | 24 | 0.090 | 32 | 12 | 5 | 3 |
| C6 | RANDOM_TRACK | root/within_second | 81 | 7 | 0.108 | 11 | 6 | 2 | 1 |
| C6 | ACTIVE | extra/first | 4419 | 122 | 0.050 | 237 | 149 | 56 | 37 |
| C6 | ACTIVE | extra/later | 2195 | 58 | 0.044 | 98 | 58 | 21 | 13 |
| C6 | ACTIVE | extra/within_second | 25 | 0 | 0.025 | 0 | 0 | 0 | 0 |
| C6 | ACTIVE | root/first | 568 | 99 | 0.148 | 126 | 52 | 19 | 0 |
| C6 | ACTIVE | root/later | 215 | 25 | 0.131 | 41 | 20 | 3 | 0 |
| C6 | ACTIVE | root/within_second | 100 | 8 | 0.084 | 13 | 6 | 1 | 0 |

交集按帧、表达、轨迹以及实际付费视路一致计算，再对重复地址保留第一次答复。这项检查量化同址答复的一致性。视觉源图像和渲染时钟均由原账本的签名固定。

| 方向 | 对比主动的地址 | 主动唯一址 | 对照唯一址 | 完全同址 | 平均绝对概率差 | 差大于 .1 |
|---|---|---|---|---|---|---|
| C1 | RANDOM | 7356 | 7356 | 912 | 0.001 | 0 |
| C1 | RANDOM_QUERY | 7356 | 7356 | 5005 | 0.001 | 0 |
| C1 | RANDOM_TRACK | 7356 | 7356 | 1178 | 0.000 | 0 |
| C2 | RANDOM | 63734 | 63734 | 8512 | 0.003 | 0 |
| C2 | RANDOM_QUERY | 63734 | 63734 | 23699 | 0.003 | 0 |
| C2 | RANDOM_TRACK | 63734 | 63734 | 17305 | 0.001 | 0 |
| C3 | RANDOM | 3544 | 3544 | 319 | 0.001 | 0 |
| C3 | RANDOM_QUERY | 3544 | 3544 | 2149 | 0.001 | 0 |
| C3 | RANDOM_TRACK | 3544 | 3544 | 456 | 0.001 | 0 |
| C4 | RANDOM | 3793 | 3793 | 335 | 0.001 | 0 |
| C4 | RANDOM_QUERY | 3793 | 3793 | 2327 | 0.001 | 0 |
| C4 | RANDOM_TRACK | 3793 | 3793 | 451 | 0.000 | 0 |
| C5 | RANDOM | 60908 | 60908 | 8332 | 0.003 | 0 |
| C5 | RANDOM_QUERY | 60908 | 60908 | 20575 | 0.003 | 0 |
| C5 | RANDOM_TRACK | 60908 | 60908 | 16720 | 0.001 | 0 |
| C6 | RANDOM | 7522 | 7522 | 968 | 0.001 | 0 |
| C6 | RANDOM_QUERY | 7522 | 7522 | 5181 | 0.001 | 0 |
| C6 | RANDOM_TRACK | 7522 | 7522 | 1229 | 0.000 | 0 |

[逐单元机器表](face_wide_crossed_20261204_SUPPORT.json)
