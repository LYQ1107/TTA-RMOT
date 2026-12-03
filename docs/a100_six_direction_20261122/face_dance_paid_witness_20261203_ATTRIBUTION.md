# 同轨状态提名的实际覆盖与下游名单

事后诊断全部 100 套封存预测。逐候选比较原 F15 双读出与从同一预算获取新地址的输出。真匹配标签来自固定候选，未参与运行。

| 方向 | 臂 | 改问 | 原已选 | 真地址 | 原已选真地址 | 真 Yes | 原已选真 Yes | 原址真行 | 原址仍选真行 |
|---|---|---|---|---|---|---|---|---|---|
| C1 | REAL_FIXED | 26 | 25 | 18 | 18 | 14 | 14 | 10 | 10 |
| C1 | REAL_RSI | 26 | 25 | 18 | 18 | 14 | 14 | 10 | 10 |
| C6 | REAL_FIXED | 35 | 34 | 26 | 26 | 24 | 24 | 9 | 8 |
| C6 | REAL_RSI | 35 | 34 | 26 | 26 | 24 | 24 | 9 | 8 |

| 方向 | 臂 | 传播范围 | 新增真匹配 | 移除真匹配 | 新增未匹配 | 移除未匹配 |
|---|---|---|---|---|---|---|
| C1 | REAL_FIXED | candidate_identity | 645 | 1487 | 43 | 1636 |
| C1 | REAL_FIXED | same_query_other_track | 1400 | 3870 | 213 | 2892 |
| C1 | REAL_FIXED | other_query_or_prior_frame | 79 | 79 | 1769 | 2040 |
| C1 | REAL_RSI | candidate_identity | 645 | 1558 | 43 | 1636 |
| C1 | REAL_RSI | same_query_other_track | 1451 | 3778 | 205 | 2892 |
| C1 | REAL_RSI | other_query_or_prior_frame | 79 | 79 | 1763 | 1981 |
| C6 | REAL_FIXED | candidate_identity | 1653 | 846 | 1566 | 350 |
| C6 | REAL_FIXED | same_query_other_track | 6609 | 1252 | 9658 | 454 |
| C6 | REAL_FIXED | other_query_or_prior_frame | 60 | 333 | 840 | 660 |
| C6 | REAL_RSI | candidate_identity | 1653 | 846 | 1566 | 350 |
| C6 | REAL_RSI | same_query_other_track | 6609 | 1252 | 9658 | 454 |
| C6 | REAL_RSI | other_query_or_prior_frame | 60 | 333 | 840 | 660 |

范围按改问首时刻之后的序列划分，candidate_identity 包含新旧址的句子与身份组合。其他两分区追踪其余身份或表达的实际变化。这是对输出变化归属的盘点。

[同预算改问官评](face_dance_paid_witness_20261203.md)
