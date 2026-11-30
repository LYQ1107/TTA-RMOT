# 全景扫描在后续帧的收益与代价

官方匹配仅用于事后评分。每次改动追溯到同一物理 ID 最近的一次同句扫描。下列计数按输出行汇总，六方向涉及三个物理视频。GATE 与 LOCAL 比，RSI 与 GATE 比。

| 选题 | 读出 | 分组 | 动作 | 改对 | 改错 | 净改对 |
|---|---|---|---|---|---|---|
| FEEDBACK | GATE | over_1s | added | 319 | 2077 | -1758 |
| FEEDBACK | GATE | over_1s | removed | 705 | 93 | 612 |
| FEEDBACK | GATE | same_frame | added | 13 | 35 | -22 |
| FEEDBACK | GATE | same_frame | removed | 28 | 13 | 15 |
| FEEDBACK | GATE | within_1s | added | 60 | 304 | -244 |
| FEEDBACK | GATE | within_1s | removed | 155 | 61 | 94 |
| FEEDBACK | RSI | over_1s | added | 34 | 70 | -36 |
| FEEDBACK | RSI | over_1s | removed | 866 | 17 | 849 |
| FEEDBACK | RSI | within_1s | added | 11 | 53 | -42 |
| FEEDBACK | RSI | within_1s | removed | 180 | 11 | 169 |
| UNIFORM_TRUST | GATE | over_1s | added | 1384 | 5648 | -4264 |
| UNIFORM_TRUST | GATE | over_1s | removed | 1716 | 537 | 1179 |
| UNIFORM_TRUST | GATE | same_frame | added | 13 | 38 | -25 |
| UNIFORM_TRUST | GATE | same_frame | removed | 36 | 19 | 17 |
| UNIFORM_TRUST | GATE | within_1s | added | 153 | 377 | -224 |
| UNIFORM_TRUST | GATE | within_1s | removed | 283 | 118 | 165 |
| UNIFORM_TRUST | RSI | over_1s | added | 0 | 125 | -125 |
| UNIFORM_TRUST | RSI | over_1s | removed | 106 | 0 | 106 |
| UNIFORM_TRUST | RSI | within_1s | added | 0 | 22 | -22 |
| UNIFORM_TRUST | RSI | within_1s | removed | 7 | 0 | 7 |

| 选题 | 读出 | 分组 | 动作 | 改对 | 改错 | 净改对 |
|---|---|---|---|---|---|---|
| FEEDBACK | GATE | 0→0 | added | 0 | 898 | -898 |
| FEEDBACK | GATE | 0→0 | removed | 434 | 0 | 434 |
| FEEDBACK | GATE | 0→1 | added | 18 | 182 | -164 |
| FEEDBACK | GATE | 0→1 | removed | 8 | 13 | -5 |
| FEEDBACK | GATE | 1→0 | added | 0 | 936 | -936 |
| FEEDBACK | GATE | 1→0 | removed | 169 | 0 | 169 |
| FEEDBACK | GATE | 1→1 | added | 374 | 400 | -26 |
| FEEDBACK | GATE | 1→1 | removed | 277 | 154 | 123 |
| FEEDBACK | RSI | 0→0 | added | 0 | 43 | -43 |
| FEEDBACK | RSI | 0→0 | removed | 388 | 0 | 388 |
| FEEDBACK | RSI | 0→1 | removed | 80 | 18 | 62 |
| FEEDBACK | RSI | 1→0 | added | 0 | 1 | -1 |
| FEEDBACK | RSI | 1→0 | removed | 351 | 0 | 351 |
| FEEDBACK | RSI | 1→1 | added | 45 | 79 | -34 |
| FEEDBACK | RSI | 1→1 | removed | 227 | 10 | 217 |
| UNIFORM_TRUST | GATE | 0→0 | added | 0 | 1967 | -1967 |
| UNIFORM_TRUST | GATE | 0→0 | removed | 775 | 0 | 775 |
| UNIFORM_TRUST | GATE | 0→1 | added | 13 | 946 | -933 |
| UNIFORM_TRUST | GATE | 0→1 | removed | 151 | 14 | 137 |
| UNIFORM_TRUST | GATE | 1→0 | added | 0 | 1658 | -1658 |
| UNIFORM_TRUST | GATE | 1→0 | removed | 430 | 0 | 430 |
| UNIFORM_TRUST | GATE | 1→1 | added | 1537 | 1492 | 45 |
| UNIFORM_TRUST | GATE | 1→1 | removed | 679 | 660 | 19 |
| UNIFORM_TRUST | RSI | 0→0 | added | 0 | 122 | -122 |
| UNIFORM_TRUST | RSI | 0→0 | removed | 104 | 0 | 104 |
| UNIFORM_TRUST | RSI | 0→1 | added | 0 | 25 | -25 |
| UNIFORM_TRUST | RSI | 0→1 | removed | 9 | 0 | 9 |

| 方向 | 选题 | 后续核查 | 中央答与当前 GT 相符 | 此前局部与当前 GT 相符 | 此前门控与当前 GT 相符 |
|---|---|---|---|---|---|
| C1 | UNIFORM_TRUST | 0 | 0 | 0 | 0 |
| C1 | FEEDBACK | 1 | 1 | 0 | 1 |
| C2 | UNIFORM_TRUST | 6 | 5 | 2 | 4 |
| C2 | FEEDBACK | 100 | 76 | 61 | 39 |
| C3 | UNIFORM_TRUST | 0 | 0 | 0 | 0 |
| C3 | FEEDBACK | 0 | 0 | 0 | 0 |
| C4 | UNIFORM_TRUST | 0 | 0 | 0 | 0 |
| C4 | FEEDBACK | 1 | 1 | 0 | 1 |
| C5 | UNIFORM_TRUST | 0 | 0 | 0 | 0 |
| C5 | FEEDBACK | 92 | 71 | 69 | 23 |
| C6 | UNIFORM_TRUST | 0 | 0 | 0 | 0 |
| C6 | FEEDBACK | 0 | 0 | 0 | 0 |

扫描时到当前帧的存在状态变化按官方 GT 统计。即便两帧都有目标，该物理人也可能不符合。中央复核的分布由选题机制决定。逐行净改对不能直接换算为 HOTA。[固定口径](face_scene_memory_protocol_20261201.md) · [逐方向数据](face_scene_memory_20261201.json)
