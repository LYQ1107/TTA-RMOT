# KITTI 等幅收缩的排序对照

八个 KITTI 方向–视频、1,724 条方向–表达。人数、原框、ID 与付费位置保持。零新增 GPU 与教师。在原因子试验之后登记，每套预测先封存再单独官评，复算误差 0.0。

同 pooled 人数时，SHRINK 比 NOW 增加 0.382／0.287 HOTA，比 FACTOR 增加 0.271／0.162。相对 NOW，它净增真匹配 2,575／2,085。相同人数下与 POOLED 仍差 0.889／0.806 HOTA。这一对照仅在原因子试验可用的 294/862 条表达上改变排序。证据支持原分差削弱既有名单优先级，因子重建未带来单独可确认的收益。

| 方向 | 排序与人数 | SHRINK HOTA | 较 NOW | 较 FACTOR | 较 SHAM | 较 ADAPT |
|---|---|---|---|---|---|---|
| C2 | MAIN_AT_POOL | 30.052 | 0.382 | 0.271 | 0.096 | 0.240 |
| C2 | POOL_AT_MAIN | 33.001 | 0.166 | 0.102 | 0.191 | 0.109 |
| C2 | MAIN_AT_MAIN | 32.978 | 0.556 | 0.348 | 0.091 | 0.317 |
| C5 | MAIN_AT_POOL | 32.811 | 0.287 | 0.162 | 0.159 | 0.145 |
| C5 | POOL_AT_MAIN | 33.852 | 0.152 | 0.101 | 0.272 | 0.108 |
| C5 | MAIN_AT_MAIN | 33.686 | 0.369 | 0.198 | 0.116 | 0.167 |

| 方向 | 排序与人数 | 方案 | 较同人数 NOW 增真 | 减真 | 增假 | 减假 |
|---|---|---|---|---|---|---|
| C2 | MAIN_AT_POOL | FACTOR | 2178 | 1264 | 6203 | 7117 |
| C2 | MAIN_AT_POOL | SHAM | 5487 | 3141 | 16699 | 19045 |
| C2 | MAIN_AT_POOL | ADAPT | 2767 | 1578 | 8663 | 9852 |
| C2 | MAIN_AT_POOL | SHRINK | 3111 | 536 | 5168 | 7743 |
| C2 | POOL_AT_MAIN | FACTOR | 1770 | 1263 | 5442 | 5949 |
| C2 | POOL_AT_MAIN | SHAM | 3488 | 3115 | 13409 | 13782 |
| C2 | POOL_AT_MAIN | ADAPT | 2154 | 1664 | 7541 | 8031 |
| C2 | POOL_AT_MAIN | SHRINK | 1243 | 94 | 1963 | 3112 |
| C2 | MAIN_AT_MAIN | FACTOR | 2769 | 1258 | 7091 | 8602 |
| C2 | MAIN_AT_MAIN | SHAM | 6291 | 2556 | 15964 | 19699 |
| C2 | MAIN_AT_MAIN | ADAPT | 3329 | 1586 | 9546 | 11289 |
| C2 | MAIN_AT_MAIN | SHRINK | 5171 | 1218 | 9582 | 13535 |
| C5 | MAIN_AT_POOL | FACTOR | 2251 | 1247 | 5638 | 6642 |
| C5 | MAIN_AT_POOL | SHAM | 4317 | 3261 | 14100 | 15156 |
| C5 | MAIN_AT_POOL | ADAPT | 2801 | 1630 | 7932 | 9103 |
| C5 | MAIN_AT_POOL | SHRINK | 2480 | 395 | 3320 | 5405 |
| C5 | POOL_AT_MAIN | FACTOR | 1348 | 928 | 3951 | 4371 |
| C5 | POOL_AT_MAIN | SHAM | 3124 | 3692 | 12775 | 12207 |
| C5 | POOL_AT_MAIN | ADAPT | 1501 | 1176 | 4965 | 5290 |
| C5 | POOL_AT_MAIN | SHRINK | 1094 | 49 | 1163 | 2208 |
| C5 | MAIN_AT_MAIN | FACTOR | 2607 | 1236 | 6176 | 7547 |
| C5 | MAIN_AT_MAIN | SHAM | 4172 | 2165 | 11095 | 13102 |
| C5 | MAIN_AT_MAIN | ADAPT | 3085 | 1467 | 7568 | 9186 |
| C5 | MAIN_AT_MAIN | SHRINK | 3898 | 1209 | 7694 | 10383 |

生成 2.33 秒，官评及归因 62.56 秒。生成 GT 打开为零，逐项确认因果前缀。

[诊断登记](face_kitti_factor_shrink_20261203_PROTOCOL.md) · [原因子结果](face_kitti_factor_holdout_20261203.md)
