# 改变中央凹注视以后，谁的成员决定真的改善

| 方向 | 改变环节 | 任一流问过该对的净正确行 | 两流均未问过该对的净正确行 | 净正确行 | 改动行 |
|---|---|---|---|---|---|
| C1 | acquisition | -807 | -12211 | -13018 | 195886 |
| C1 | readout | 710 | 0 | 710 | 984 |
| C1 | joint | -97 | -12211 | -12308 | 196100 |
| C2 | acquisition | 7108 | 33070 | 40178 | 489592 |
| C2 | readout | 2131 | 0 | 2131 | 5389 |
| C2 | joint | 9239 | 33070 | 42309 | 488951 |
| C3 | acquisition | 10856 | 20802 | 31658 | 391132 |
| C3 | readout | 518 | 0 | 518 | 1102 |
| C3 | joint | 11374 | 20802 | 32176 | 391692 |
| C4 | acquisition | 13339 | 16815 | 30154 | 364660 |
| C4 | readout | 53 | 0 | 53 | 819 |
| C4 | joint | 13392 | 16815 | 30207 | 365209 |
| C5 | acquisition | 1198 | 14186 | 15384 | 410032 |
| C5 | readout | 1084 | 0 | 1084 | 4848 |
| C5 | joint | 2282 | 14186 | 16468 | 410826 |
| C6 | acquisition | 4602 | -18767 | -14165 | 235633 |
| C6 | readout | 973 | 0 | 973 | 1385 |
| C6 | joint | 5575 | -18767 | -13192 | 236018 |

acquisition 保持原视觉读出，只换问答流；readout 在同一新问答流上换读出；joint 为两次结果的端点差。后者的全体净正确行逐单元等于前两者之和。跟踪 HOTA 还依赖 IoU、身份连续性、误检与目标数量。

实际发问再按帧拆开：先匹配同句同 ID，其次在同句内按 ID 升序配对，再将剩余数给换句。两臂每类名额数严格相等。该拆分是见到先导结果后的描述，不能将策略差独立归因于换句或换人。

| 方向 | 付费变化 | 名额 | 旧真目标 | 新真目标 | 旧答Yes | 新答Yes | 旧答正确 | 新答正确 |
|---|---|---|---|---|---|---|---|---|
| C1 | same_stimulus | 149 | 49 | 49 | 70 | 70 | 120 | 120 |
| C1 | same_query_other_id | 170 | 69 | 96 | 120 | 115 | 103 | 123 |
| C1 | other_query | 564 | 136 | 101 | 221 | 186 | 413 | 449 |
| C2 | same_stimulus | 202 | 54 | 54 | 105 | 105 | 129 | 129 |
| C2 | same_query_other_id | 55 | 17 | 13 | 32 | 27 | 36 | 35 |
| C2 | other_query | 4971 | 1268 | 1052 | 2656 | 2014 | 3199 | 3517 |
| C3 | same_stimulus | 131 | 84 | 84 | 94 | 94 | 111 | 111 |
| C3 | same_query_other_id | 79 | 53 | 53 | 56 | 53 | 74 | 73 |
| C3 | other_query | 698 | 471 | 438 | 482 | 485 | 611 | 609 |
| C4 | same_stimulus | 137 | 94 | 94 | 114 | 114 | 113 | 113 |
| C4 | same_query_other_id | 90 | 78 | 79 | 69 | 78 | 77 | 81 |
| C4 | other_query | 681 | 545 | 468 | 556 | 500 | 598 | 593 |
| C5 | same_stimulus | 175 | 45 | 45 | 70 | 70 | 114 | 114 |
| C5 | same_query_other_id | 34 | 10 | 6 | 18 | 13 | 22 | 25 |
| C5 | other_query | 5019 | 1128 | 999 | 2375 | 1979 | 3386 | 3583 |
| C6 | same_stimulus | 83 | 11 | 11 | 16 | 16 | 76 | 76 |
| C6 | same_query_other_id | 78 | 15 | 16 | 30 | 32 | 59 | 52 |
| C6 | other_query | 722 | 72 | 104 | 160 | 182 | 612 | 608 |

| 方向 | 环节 | 截至此帧的真实观察 | 恢复正例 | 错删正例 | 删除误选 | 新增误选 | 净正确行 |
|---|---|---|---|---|---|---|---|
| C1 | acquisition | both | 1600 | 3050 | 2330 | 3331 | -2451 |
| C1 | acquisition | new_only | 8641 | 942 | 13251 | 23604 | -2654 |
| C1 | acquisition | parent_only | 3944 | 6726 | 17318 | 10238 | 4298 |
| C1 | acquisition | track_other_query | 5571 | 3490 | 29649 | 40961 | -9231 |
| C1 | acquisition | query_other_track | 1862 | 2254 | 6841 | 9617 | -3168 |
| C1 | acquisition | neither | 4 | 4 | 423 | 235 | 188 |
| C1 | readout | both | 162 | 6 | 46 | 17 | 185 |
| C1 | readout | new_only | 173 | 30 | 466 | 84 | 525 |
| C1 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C1 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C1 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C1 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C1 | joint | both | 1629 | 2923 | 2326 | 3298 | -2266 |
| C1 | joint | new_only | 8811 | 969 | 13518 | 23489 | -2129 |
| C1 | joint | parent_only | 3944 | 6726 | 17318 | 10238 | 4298 |
| C1 | joint | track_other_query | 5571 | 3490 | 29649 | 40961 | -9231 |
| C1 | joint | query_other_track | 1862 | 2254 | 6841 | 9617 | -3168 |
| C1 | joint | neither | 4 | 4 | 423 | 235 | 188 |
| C2 | acquisition | both | 1301 | 1655 | 3444 | 4466 | -1376 |
| C2 | acquisition | new_only | 10868 | 3671 | 23948 | 19930 | 11215 |
| C2 | acquisition | parent_only | 2865 | 14191 | 25654 | 17059 | -2731 |
| C2 | acquisition | track_other_query | 27654 | 44128 | 168828 | 119467 | 32887 |
| C2 | acquisition | query_other_track | 6 | 20 | 256 | 105 | 137 |
| C2 | acquisition | neither | 0 | 2 | 61 | 13 | 46 |
| C2 | readout | both | 454 | 38 | 167 | 103 | 480 |
| C2 | readout | new_only | 357 | 844 | 2782 | 644 | 1651 |
| C2 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C2 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C2 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C2 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C2 | joint | both | 1377 | 1315 | 3383 | 4341 | -896 |
| C2 | joint | new_only | 10502 | 3792 | 25044 | 18888 | 12866 |
| C2 | joint | parent_only | 2865 | 14191 | 25654 | 17059 | -2731 |
| C2 | joint | track_other_query | 27654 | 44128 | 168828 | 119467 | 32887 |
| C2 | joint | query_other_track | 6 | 20 | 256 | 105 | 137 |
| C2 | joint | neither | 0 | 2 | 61 | 13 | 46 |
| C3 | acquisition | both | 942 | 834 | 1335 | 895 | 548 |
| C3 | acquisition | new_only | 25942 | 2754 | 10979 | 6343 | 27824 |
| C3 | acquisition | parent_only | 2230 | 20997 | 6433 | 5182 | -17516 |
| C3 | acquisition | track_other_query | 50856 | 54578 | 55346 | 38316 | 13308 |
| C3 | acquisition | query_other_track | 26735 | 27035 | 26505 | 16260 | 9945 |
| C3 | acquisition | neither | 2297 | 3853 | 1795 | 2690 | -2451 |
| C3 | readout | both | 106 | 63 | 24 | 5 | 62 |
| C3 | readout | new_only | 378 | 12 | 302 | 212 | 456 |
| C3 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C3 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C3 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C3 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C3 | joint | both | 953 | 802 | 1347 | 888 | 610 |
| C3 | joint | new_only | 26268 | 2714 | 11169 | 6443 | 28280 |
| C3 | joint | parent_only | 2230 | 20997 | 6433 | 5182 | -17516 |
| C3 | joint | track_other_query | 50856 | 54578 | 55346 | 38316 | 13308 |
| C3 | joint | query_other_track | 26735 | 27035 | 26505 | 16260 | 9945 |
| C3 | joint | neither | 2297 | 3853 | 1795 | 2690 | -2451 |
| C4 | acquisition | both | 832 | 384 | 418 | 688 | 178 |
| C4 | acquisition | new_only | 36104 | 2160 | 4822 | 9927 | 28839 |
| C4 | acquisition | parent_only | 3279 | 19343 | 3034 | 2648 | -15678 |
| C4 | acquisition | track_other_query | 73062 | 44124 | 21813 | 40783 | 9968 |
| C4 | acquisition | query_other_track | 36355 | 24462 | 9501 | 17644 | 3750 |
| C4 | acquisition | neither | 7132 | 2053 | 1055 | 3037 | 3097 |
| C4 | readout | both | 0 | 2 | 3 | 8 | -7 |
| C4 | readout | new_only | 99 | 126 | 334 | 247 | 60 |
| C4 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C4 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C4 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C4 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C4 | joint | both | 830 | 384 | 420 | 695 | 171 |
| C4 | joint | new_only | 36169 | 2252 | 5058 | 10076 | 28899 |
| C4 | joint | parent_only | 3279 | 19343 | 3034 | 2648 | -15678 |
| C4 | joint | track_other_query | 73062 | 44124 | 21813 | 40783 | 9968 |
| C4 | joint | query_other_track | 36355 | 24462 | 9501 | 17644 | 3750 |
| C4 | joint | neither | 7132 | 2053 | 1055 | 3037 | 3097 |
| C5 | acquisition | both | 2627 | 2329 | 4144 | 4343 | 99 |
| C5 | acquisition | new_only | 8661 | 3282 | 21816 | 20714 | 6481 |
| C5 | acquisition | parent_only | 2657 | 12773 | 21605 | 16871 | -5382 |
| C5 | acquisition | track_other_query | 25023 | 34775 | 125990 | 102114 | 14124 |
| C5 | acquisition | query_other_track | 7 | 20 | 158 | 86 | 59 |
| C5 | acquisition | neither | 4 | 3 | 16 | 14 | 3 |
| C5 | readout | both | 186 | 278 | 485 | 288 | 105 |
| C5 | readout | new_only | 445 | 496 | 1850 | 820 | 979 |
| C5 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C5 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C5 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C5 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C5 | joint | both | 2518 | 2312 | 4259 | 4261 | 204 |
| C5 | joint | new_only | 8676 | 3348 | 22734 | 20602 | 7460 |
| C5 | joint | parent_only | 2657 | 12773 | 21605 | 16871 | -5382 |
| C5 | joint | track_other_query | 25023 | 34775 | 125990 | 102114 | 14124 |
| C5 | joint | query_other_track | 7 | 20 | 158 | 86 | 59 |
| C5 | joint | neither | 4 | 3 | 16 | 14 | 3 |
| C6 | acquisition | both | 712 | 865 | 2969 | 3617 | -801 |
| C6 | acquisition | new_only | 11640 | 1461 | 19248 | 20329 | 9098 |
| C6 | acquisition | parent_only | 1468 | 5420 | 15195 | 14938 | -3695 |
| C6 | acquisition | track_other_query | 9476 | 9224 | 38070 | 52523 | -14201 |
| C6 | acquisition | query_other_track | 2782 | 2357 | 7815 | 13696 | -5456 |
| C6 | acquisition | neither | 0 | 3 | 1359 | 466 | 890 |
| C6 | readout | both | 6 | 2 | 165 | 43 | 126 |
| C6 | readout | new_only | 177 | 8 | 831 | 153 | 847 |
| C6 | readout | parent_only | 0 | 0 | 0 | 0 | 0 |
| C6 | readout | track_other_query | 0 | 0 | 0 | 0 | 0 |
| C6 | readout | query_other_track | 0 | 0 | 0 | 0 | 0 |
| C6 | readout | neither | 0 | 0 | 0 | 0 | 0 |
| C6 | joint | both | 710 | 859 | 3058 | 3584 | -675 |
| C6 | joint | new_only | 11801 | 1453 | 19679 | 20082 | 9945 |
| C6 | joint | parent_only | 1468 | 5420 | 15195 | 14938 | -3695 |
| C6 | joint | track_other_query | 9476 | 9224 | 38070 | 52523 | -14201 |
| C6 | joint | query_other_track | 2782 | 2357 | 7815 | 13696 | -5456 |
| C6 | joint | neither | 0 | 3 | 1359 | 466 | 890 |

both/new_only/parent_only 指同一句和同一 ID；其余三类互斥，分别为该 ID 曾为别句付费、仅该句已在别人处付费、二者皆无。每个改变行只计一次。风险集受选题本身影响，组内差值只作描述。

[计算约定](face_identity_edge_attribution_plan_20261201.md) · [逐视频数据与 SHA](face_identity_edge_attribution_20261201.json)
