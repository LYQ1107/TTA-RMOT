# 严格二值回放改变了哪些候选行

封存后仅做 GT 归因。用同句、同跟踪 ID、且当前时刻之前始终可达的至少一次答复概率改变，标记直接覆盖。分类包括受这次两种答复的历史差异覆盖的格与其余候选格。补入和删掉行以固定候选逐帧匹配计数。官方 ID 重匹配统计另列。

| 方向 | 视频 | 此次答复改动覆盖 | 补入匹配 | 补入误选 | 删掉匹配 | 删掉误选 |
|---|---|---|---|---|---|---|
| C2 | 0005 | paid history | 0 | 158 | 38 | 81 |
| C2 | 0005 | outside paid history | 174 | 590 | 279 | 738 |
| C5 | 0005 | paid history | 0 | 16 | 42 | 122 |
| C5 | 0005 | outside paid history | 163 | 493 | 179 | 474 |
| C2 | 0011 | paid history | 0 | 380 | 308 | 73 |
| C2 | 0011 | outside paid history | 653 | 3147 | 1026 | 2930 |
| C5 | 0011 | paid history | 0 | 310 | 42 | 112 |
| C5 | 0011 | outside paid history | 385 | 1897 | 605 | 1916 |
| C2 | 0013 | paid history | 0 | 0 | 24 | 28 |
| C2 | 0013 | outside paid history | 45 | 191 | 98 | 288 |
| C5 | 0013 | paid history | 0 | 0 | 25 | 64 |
| C5 | 0013 | outside paid history | 26 | 112 | 31 | 151 |
| C2 | 0019 | paid history | 0 | 316 | 228 | 119 |
| C2 | 0019 | outside paid history | 1081 | 4151 | 1079 | 3674 |
| C5 | 0019 | paid history | 14 | 71 | 9 | 433 |
| C5 | 0019 | outside paid history | 941 | 2520 | 1229 | 2845 |
| C2 | 合计 | paid history | 0 | 854 | 598 | 301 |
| C2 | 合计 | outside paid history | 1953 | 8079 | 2482 | 7630 |
| C5 | 合计 | paid history | 14 | 397 | 118 | 731 |
| C5 | 合计 | outside paid history | 1515 | 5022 | 2044 | 5386 |

[完整 TrackEval](face_kitti_visible_replay_20261203.md)
