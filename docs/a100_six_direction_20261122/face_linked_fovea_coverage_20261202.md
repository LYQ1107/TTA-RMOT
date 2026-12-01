# 全 148 单元的独立后继验证覆盖

对同一视频、候选轨迹和表达查找未来已经付费的读取。独立要求其最早输入画面在当前问之后。连续独立还要求 MOT 观测相邻帧差至多 2。时间仅用于离线统计；没有给方法增加未来证据或拟合。本轮无新增教师调用。fresh 指 263 个新实测使用过的地址。

| 方向 | 地址 | 后继约束 | 分母 | 1.2 | 2.4 | 4.8 | 9.6 | remainder |
|---|---|---|---|---|---|---|---|---|
| C1 | full | repeat | 883 | 45 | 61 | 78 | 88 | 107 |
| C1 | full | independent | 883 | 45 | 61 | 78 | 88 | 107 |
| C1 | full | continuous_independent | 883 | 40 | 51 | 61 | 68 | 70 |
| C1 | fresh | repeat | 9 | 0 | 0 | 0 | 0 | 0 |
| C1 | fresh | independent | 9 | 0 | 0 | 0 | 0 | 0 |
| C1 | fresh | continuous_independent | 9 | 0 | 0 | 0 | 0 | 0 |
| C2 | full | repeat | 5228 | 44 | 59 | 73 | 76 | 83 |
| C2 | full | independent | 5228 | 28 | 43 | 57 | 60 | 67 |
| C2 | full | continuous_independent | 5228 | 28 | 43 | 57 | 60 | 66 |
| C2 | fresh | repeat | 124 | 0 | 0 | 0 | 0 | 0 |
| C2 | fresh | independent | 124 | 0 | 0 | 0 | 0 | 0 |
| C2 | fresh | continuous_independent | 124 | 0 | 0 | 0 | 0 | 0 |
| C3 | full | repeat | 908 | 1 | 1 | 1 | 1 | 1 |
| C3 | full | independent | 908 | 1 | 1 | 1 | 1 | 1 |
| C3 | full | continuous_independent | 908 | 1 | 1 | 1 | 1 | 1 |
| C3 | fresh | repeat | 5 | 0 | 0 | 0 | 0 | 0 |
| C3 | fresh | independent | 5 | 0 | 0 | 0 | 0 | 0 |
| C3 | fresh | continuous_independent | 5 | 0 | 0 | 0 | 0 | 0 |
| C4 | full | repeat | 908 | 1 | 1 | 3 | 3 | 6 |
| C4 | full | independent | 908 | 1 | 1 | 3 | 3 | 6 |
| C4 | full | continuous_independent | 908 | 1 | 1 | 3 | 3 | 6 |
| C5 | full | repeat | 5228 | 93 | 137 | 170 | 195 | 209 |
| C5 | full | independent | 5228 | 64 | 109 | 142 | 167 | 181 |
| C5 | full | continuous_independent | 5228 | 64 | 109 | 141 | 166 | 178 |
| C5 | fresh | repeat | 125 | 1 | 3 | 3 | 3 | 3 |
| C5 | fresh | independent | 125 | 0 | 2 | 2 | 2 | 2 |
| C5 | fresh | continuous_independent | 125 | 0 | 2 | 2 | 2 | 2 |
| C6 | full | repeat | 883 | 9 | 14 | 17 | 21 | 28 |
| C6 | full | independent | 883 | 9 | 14 | 17 | 21 | 28 |
| C6 | full | continuous_independent | 883 | 8 | 13 | 15 | 17 | 18 |

## 新地址中，已封存后按历史对应拆解

matched 指经典第一名沿用原 MOT ID，missed 指历史存在该 ID 但第一名不同，absent 指历史中无该 ID。这只是预测轨迹代理，分组比较不能拿来改本轮晋级线。

| 方向/状态 | 臂 | 样本 | 正 | 负 | 平衡 Brier | 召回 | 误肯定率 |
|---|---|---|---|---|---|---|---|
| C1/absent | CURRENT | 3 | 0 | 3 | None | None | 0.333 |
| C1/absent | LINKED | 3 | 0 | 3 | None | None | 0.333 |
| C1/absent | SECOND | 3 | 0 | 3 | None | None | 0.333 |
| C1/matched | CURRENT | 3 | 1 | 2 | 0.007 | 1.000 | 0.000 |
| C1/matched | LINKED | 3 | 1 | 2 | 0.016 | 1.000 | 0.000 |
| C1/matched | SECOND | 3 | 1 | 2 | 0.014 | 1.000 | 0.000 |
| C1/missed | CURRENT | 3 | 0 | 3 | None | None | 0.000 |
| C1/missed | LINKED | 3 | 0 | 3 | None | None | 0.000 |
| C1/missed | SECOND | 3 | 0 | 3 | None | None | 0.000 |
| C2/absent | CURRENT | 71 | 12 | 59 | 0.176 | 0.750 | 0.169 |
| C2/absent | LINKED | 71 | 12 | 59 | 0.184 | 0.750 | 0.186 |
| C2/absent | SECOND | 71 | 12 | 59 | 0.215 | 0.583 | 0.203 |
| C2/matched | CURRENT | 34 | 12 | 22 | 0.185 | 0.500 | 0.091 |
| C2/matched | LINKED | 34 | 12 | 22 | 0.182 | 0.500 | 0.091 |
| C2/matched | SECOND | 34 | 12 | 22 | 0.191 | 0.417 | 0.091 |
| C2/missed | CURRENT | 19 | 8 | 11 | 0.270 | 0.500 | 0.364 |
| C2/missed | LINKED | 19 | 8 | 11 | 0.268 | 0.500 | 0.364 |
| C2/missed | SECOND | 19 | 8 | 11 | 0.235 | 0.500 | 0.364 |
| C3/absent | CURRENT | 3 | 0 | 3 | None | None | 0.333 |
| C3/absent | LINKED | 3 | 0 | 3 | None | None | 0.333 |
| C3/absent | SECOND | 3 | 0 | 3 | None | None | 0.333 |
| C3/missed | CURRENT | 2 | 0 | 2 | None | None | 0.000 |
| C3/missed | LINKED | 2 | 0 | 2 | None | None | 0.000 |
| C3/missed | SECOND | 2 | 0 | 2 | None | None | 0.000 |
| C5/absent | CURRENT | 77 | 15 | 62 | 0.161 | 0.733 | 0.161 |
| C5/absent | LINKED | 77 | 15 | 62 | 0.162 | 0.667 | 0.129 |
| C5/absent | SECOND | 77 | 15 | 62 | 0.169 | 0.733 | 0.161 |
| C5/matched | CURRENT | 37 | 7 | 30 | 0.135 | 0.857 | 0.167 |
| C5/matched | LINKED | 37 | 7 | 30 | 0.117 | 1.000 | 0.300 |
| C5/matched | SECOND | 37 | 7 | 30 | 0.152 | 0.857 | 0.200 |
| C5/missed | CURRENT | 11 | 2 | 9 | 0.043 | 1.000 | 0.111 |
| C5/missed | LINKED | 11 | 2 | 9 | 0.056 | 1.000 | 0.222 |
| C5/missed | SECOND | 11 | 2 | 9 | 0.064 | 1.000 | 0.222 |

[预登记](face_linked_fovea_coverage_protocol_20261202.md) · [机器表](face_linked_fovea_coverage_20261202.json)
