# 场地信号改到了哪些行

【仅离线】使用预测封存后的固定候选匹配。误报和漏检统计基于全候选一对一对应，与 TrackEval 在每个筛选名单上重新配对的净 TP50/FP50 有所区别。场内外的真行率只使用精确泛称表达。场地像素证据只按 45 个物理剪辑计一次。

| 运动 | 像素判断 | 候选观测 | 泛称真行 | 泛称总行 | 真行率 |
|---|---|---|---|---|---|
| basketball | inside | 28893 | 57676 | 57786 | 0.998 |
| basketball | outside | 11604 | 23044 | 23208 | 0.993 |
| basketball | unknown | 77361 | 154178 | 154722 | 0.996 |
| football | inside | 16571 | 47853 | 49713 | 0.963 |
| football | outside | 1904 | 5553 | 5712 | 0.972 |
| football | unknown | 100903 | 289413 | 302709 | 0.956 |
| volleyball | inside | 7714 | 15284 | 15428 | 0.991 |
| volleyball | outside | 11548 | 22834 | 23096 | 0.989 |
| volleyball | unknown | 39281 | 77852 | 78562 | 0.991 |

| 方向 | 方法 | 语言范围 | 增真 | 增错 | 删真 | 删错 |
|---|---|---|---|---|---|---|
| C3 | HISTORY | all_player | 0 | 0 | 54197 | 10528 |
| C3 | HISTORY | generic | 0 | 0 | 30071 | 211 |
| C3 | HISTORY | specified | 0 | 0 | 24126 | 10317 |
| C3 | INSTANT | all_player | 0 | 0 | 91677 | 18504 |
| C3 | INSTANT | generic | 0 | 0 | 51431 | 585 |
| C3 | INSTANT | specified | 0 | 0 | 40246 | 17919 |
| C3 | RECURSIVE | all_player | 0 | 0 | 0 | 0 |
| C3 | RECURSIVE | generic | 0 | 0 | 0 | 0 |
| C3 | RECURSIVE | specified | 0 | 0 | 0 | 0 |
| C4 | HISTORY | all_player | 0 | 0 | 52635 | 8955 |
| C4 | HISTORY | generic | 0 | 0 | 30071 | 211 |
| C4 | HISTORY | specified | 0 | 0 | 22564 | 8744 |
| C4 | INSTANT | all_player | 0 | 0 | 88923 | 15358 |
| C4 | INSTANT | generic | 0 | 0 | 51431 | 585 |
| C4 | INSTANT | specified | 0 | 0 | 37492 | 14773 |
| C4 | RECURSIVE | all_player | 0 | 0 | 0 | 0 |
| C4 | RECURSIVE | generic | 0 | 0 | 0 | 0 |
| C4 | RECURSIVE | specified | 0 | 0 | 0 | 0 |
