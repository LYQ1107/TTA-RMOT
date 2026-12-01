# 复核与被借槽造成的候选行变化

官方结果公布后做事后归因。比较三个已封存掩码与已经独立匹配的候选标签。在有预约的单元，任何差异在第一次借槽之前都为零。标签在候选层面对齐，数量不同会改变 TrackEval 匹配及关联统计。

FIXED 相对 DROP 隔离加入复核的影响。当前复核单元、同表达同轨后续、其余单元是互斥分组。DROP 相对 KEEP 的分组跟随被屏蔽的原题。没有预测行在 GT 之后改变。

| 方向 | 比较 | 范围 | 加入真行 | 加入假行 | 失去真行 | 移除假行 | 真行净变化 | 假行净变化 |
|---|---|---|---|---|---|---|---|---|
| C1 | DROP-KEEP | at_question | 2 | 8 | 3 | 8 | -1 | 0 |
| C1 | DROP-KEEP | other_pairs | 826 | 4848 | 623 | 5884 | 203 | -1036 |
| C1 | DROP-KEEP | same_pair_later | 77 | 958 | 214 | 1557 | -137 | -599 |
| C1 | FIXED-DROP | at_question | 0 | 2 | 4 | 3 | -4 | -1 |
| C1 | FIXED-DROP | other_pairs | 412 | 2833 | 246 | 1515 | 166 | 1318 |
| C1 | FIXED-DROP | same_pair_later | 0 | 477 | 209 | 608 | -209 | -131 |
| C2 | DROP-KEEP | at_question | 10 | 75 | 32 | 88 | -22 | -13 |
| C2 | DROP-KEEP | other_pairs | 8428 | 24135 | 7347 | 25254 | 1081 | -1119 |
| C2 | DROP-KEEP | same_pair_later | 590 | 1945 | 1522 | 3255 | -932 | -1310 |
| C2 | FIXED-DROP | at_question | 16 | 36 | 18 | 69 | -2 | -33 |
| C2 | FIXED-DROP | other_pairs | 4493 | 15075 | 5552 | 17239 | -1059 | -2164 |
| C2 | FIXED-DROP | same_pair_later | 783 | 1903 | 893 | 2977 | -110 | -1074 |
| C3 | DROP-KEEP | at_question | 0 | 4 | 4 | 1 | -4 | 3 |
| C3 | DROP-KEEP | other_pairs | 1198 | 1518 | 2005 | 2967 | -807 | -1449 |
| C3 | DROP-KEEP | same_pair_later | 0 | 353 | 498 | 231 | -498 | 122 |
| C3 | FIXED-DROP | at_question | 0 | 0 | 0 | 0 | 0 | 0 |
| C3 | FIXED-DROP | other_pairs | 833 | 1171 | 937 | 915 | -104 | 256 |
| C3 | FIXED-DROP | same_pair_later | 0 | 0 | 0 | 0 | 0 | 0 |
| C4 | DROP-KEEP | at_question | 1 | 5 | 3 | 1 | -2 | 4 |
| C4 | DROP-KEEP | other_pairs | 1278 | 1920 | 2133 | 2999 | -855 | -1079 |
| C4 | DROP-KEEP | same_pair_later | 3 | 707 | 115 | 48 | -112 | 659 |
| C4 | FIXED-DROP | at_question | 0 | 1 | 0 | 0 | 0 | 1 |
| C4 | FIXED-DROP | other_pairs | 647 | 713 | 358 | 477 | 289 | 236 |
| C4 | FIXED-DROP | same_pair_later | 0 | 306 | 0 | 0 | 0 | 306 |
| C5 | DROP-KEEP | at_question | 10 | 76 | 32 | 89 | -22 | -13 |
| C5 | DROP-KEEP | other_pairs | 6395 | 20014 | 7350 | 22742 | -955 | -2728 |
| C5 | DROP-KEEP | same_pair_later | 515 | 1737 | 1251 | 3005 | -736 | -1268 |
| C5 | FIXED-DROP | at_question | 16 | 44 | 14 | 57 | 2 | -13 |
| C5 | FIXED-DROP | other_pairs | 6126 | 18382 | 6165 | 18164 | -39 | 218 |
| C5 | FIXED-DROP | same_pair_later | 947 | 2117 | 301 | 2777 | 646 | -660 |
| C6 | DROP-KEEP | at_question | 1 | 7 | 2 | 6 | -1 | 1 |
| C6 | DROP-KEEP | other_pairs | 906 | 5924 | 836 | 8530 | 70 | -2606 |
| C6 | DROP-KEEP | same_pair_later | 66 | 1243 | 94 | 1095 | -28 | 148 |
| C6 | FIXED-DROP | at_question | 0 | 1 | 2 | 3 | -2 | -2 |
| C6 | FIXED-DROP | other_pairs | 584 | 3643 | 867 | 3655 | -283 | -12 |
| C6 | FIXED-DROP | same_pair_later | 0 | 833 | 423 | 672 | -423 | 161 |
| all | DROP-KEEP | at_question | 24 | 175 | 76 | 193 | -52 | -18 |
| all | DROP-KEEP | other_pairs | 19031 | 58359 | 20294 | 68376 | -1263 | -10017 |
| all | DROP-KEEP | same_pair_later | 1251 | 6943 | 3694 | 9191 | -2443 | -2248 |
| all | FIXED-DROP | at_question | 32 | 84 | 38 | 132 | -6 | -48 |
| all | FIXED-DROP | other_pairs | 13095 | 41817 | 14125 | 41965 | -1030 | -148 |
| all | FIXED-DROP | same_pair_later | 1730 | 5636 | 1826 | 7034 | -96 | -1398 |

同表达同轨后续含可能还有普通回答的时刻；其余单元中的差异记录传播影响，不能假定来自独立新证据。

[正式比较](face_reserve_slot_causal_20261202.md) · [机器表](face_reserve_row_attribution_20261202.json)
