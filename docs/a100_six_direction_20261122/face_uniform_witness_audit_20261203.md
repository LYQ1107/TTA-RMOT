# 同账本写入的独立均匀答复审计

取 55,019 个原均匀全预算答复。活动生成器看不到这些新审计数据。先封存地址和代理支持，再读官方候选匹配标签。每物理 ID 每方向每层只计首个地址，区间按录像聚类，KITTI 仅报点估计。

| 方向 | 原均匀槽 | 原流未问精确地址 | 两路输出不同 | 不同且未问地址 |
|---|---|---|---|---|
| C1 | 3047 | 3003 | 8 | 8 |
| C2 | 20955 | 20858 | 47 | 47 |
| C3 | 3508 | 3438 | 1 | 1 |
| C4 | 3508 | 3436 | 10 | 10 |
| C5 | 20955 | 20860 | 51 | 51 |
| C6 | 3046 | 2993 | 4 | 4 |

| 方向 | 来源 | 操作 | 样本 | 录像 | 教师支持 | GT 正确率 | 教师−真值 | 95% 区间 |
|---|---|---|---|---|---|---|---|---|
| C1 | ON_POLICY | DROP | 11 | 6 | 0.753 | 0.909 | -0.156 | [-0.3395521375868056, -0.026689359876844777] |
| C1 | ON_POLICY | ADD | 48 | 12 | 0.695 | 0.438 | 0.258 | [-0.0013401508331298826, 0.40387438362294975] |
| C1 | UNIFORM_UNASKED_ADDRESS | DROP | 6 | 4 | 0.455 | 0.833 | -0.378 | [-0.6315104166666666, -0.125274658203125] |
| C1 | UNIFORM_UNASKED_ADDRESS | ADD | 2 | 2 | 0.994 | 0.500 | 0.494 | [-0.00390625, 0.9921875] |
| C1 | UNIFORM_UNSEEN_PAIR | DROP | 5 | 3 | 0.501 | 0.800 | -0.299 | [-0.55859375, -0.006683349609375] |
| C1 | UNIFORM_UNSEEN_PAIR | ADD | 2 | 2 | 0.994 | 0.500 | 0.494 | [-0.00390625, 0.9921875] |
| C1 | UNIFORM_UNSEEN_TRACK | DROP | 2 | 2 | 0.808 | 1.000 | -0.192 | [-0.376953125, -0.006683349609375] |
| C1 | UNIFORM_UNSEEN_TRACK | ADD | 1 | 1 | 0.996 | 1.000 | -0.004 | [-0.00390625, -0.00390625] |
| C2 | ON_POLICY | DROP | 38 | 4 | 0.488 | 0.658 | -0.170 | None |
| C2 | ON_POLICY | ADD | 65 | 4 | 0.582 | 0.308 | 0.275 | None |
| C2 | UNIFORM_UNASKED_ADDRESS | DROP | 22 | 4 | 0.475 | 0.818 | -0.343 | None |
| C2 | UNIFORM_UNASKED_ADDRESS | ADD | 22 | 4 | 0.464 | 0.000 | 0.464 | None |
| C2 | UNIFORM_UNSEEN_PAIR | DROP | 22 | 4 | 0.475 | 0.818 | -0.343 | None |
| C2 | UNIFORM_UNSEEN_PAIR | ADD | 22 | 4 | 0.464 | 0.000 | 0.464 | None |
| C2 | UNIFORM_UNSEEN_TRACK | DROP | 0 | 0 | None | None | None | None |
| C2 | UNIFORM_UNSEEN_TRACK | ADD | 0 | 0 | None | None | None | None |
| C3 | ON_POLICY | DROP | 4 | 4 | 0.733 | 0.750 | -0.017 | [-0.04566192626953125, -0.0012359619140625] |
| C3 | ON_POLICY | ADD | 12 | 3 | 0.889 | 0.917 | -0.027 | [-0.06380208333333333, 0.0] |
| C3 | UNIFORM_UNASKED_ADDRESS | DROP | 1 | 1 | 0.320 | 1.000 | -0.680 | [-0.6796875, -0.6796875] |
| C3 | UNIFORM_UNASKED_ADDRESS | ADD | 0 | 0 | None | None | None | None |
| C3 | UNIFORM_UNSEEN_PAIR | DROP | 1 | 1 | 0.320 | 1.000 | -0.680 | [-0.6796875, -0.6796875] |
| C3 | UNIFORM_UNSEEN_PAIR | ADD | 0 | 0 | None | None | None | None |
| C3 | UNIFORM_UNSEEN_TRACK | DROP | 0 | 0 | None | None | None | None |
| C3 | UNIFORM_UNSEEN_TRACK | ADD | 0 | 0 | None | None | None | None |
| C4 | ON_POLICY | DROP | 6 | 3 | 0.816 | 0.833 | -0.018 | [-0.03452301025390625, 0.0390625] |
| C4 | ON_POLICY | ADD | 27 | 6 | 0.746 | 0.593 | 0.153 | [-0.1021759033203125, 0.4440239800347222] |
| C4 | UNIFORM_UNASKED_ADDRESS | DROP | 2 | 2 | 0.620 | 0.500 | 0.120 | [-0.73046875, 0.970703125] |
| C4 | UNIFORM_UNASKED_ADDRESS | ADD | 8 | 3 | 0.510 | 0.500 | 0.010 | [-0.180694580078125, 0.9609375] |
| C4 | UNIFORM_UNSEEN_PAIR | DROP | 2 | 2 | 0.620 | 0.500 | 0.120 | [-0.73046875, 0.970703125] |
| C4 | UNIFORM_UNSEEN_PAIR | ADD | 8 | 3 | 0.510 | 0.500 | 0.010 | [-0.180694580078125, 0.9609375] |
| C4 | UNIFORM_UNSEEN_TRACK | DROP | 2 | 2 | 0.620 | 0.500 | 0.120 | [-0.73046875, 0.970703125] |
| C4 | UNIFORM_UNSEEN_TRACK | ADD | 5 | 2 | 0.611 | 0.600 | 0.011 | [-0.22586822509765625, 0.9609375] |
| C5 | ON_POLICY | DROP | 57 | 4 | 0.567 | 0.772 | -0.205 | None |
| C5 | ON_POLICY | ADD | 44 | 4 | 0.544 | 0.227 | 0.317 | None |
| C5 | UNIFORM_UNASKED_ADDRESS | DROP | 18 | 4 | 0.592 | 0.889 | -0.297 | None |
| C5 | UNIFORM_UNASKED_ADDRESS | ADD | 25 | 4 | 0.342 | 0.120 | 0.222 | None |
| C5 | UNIFORM_UNSEEN_PAIR | DROP | 18 | 4 | 0.592 | 0.889 | -0.297 | None |
| C5 | UNIFORM_UNSEEN_PAIR | ADD | 25 | 4 | 0.342 | 0.120 | 0.222 | None |
| C5 | UNIFORM_UNSEEN_TRACK | DROP | 0 | 0 | None | None | None | None |
| C5 | UNIFORM_UNSEEN_TRACK | ADD | 0 | 0 | None | None | None | None |
| C6 | ON_POLICY | DROP | 16 | 7 | 0.914 | 1.000 | -0.086 | [-0.22829105377197265, -0.017338589827219666] |
| C6 | ON_POLICY | ADD | 15 | 8 | 0.398 | 0.267 | 0.132 | [0.013153966267903645, 0.2860852742195128] |
| C6 | UNIFORM_UNASKED_ADDRESS | DROP | 1 | 1 | 0.031 | 0.000 | 0.031 | [0.03125, 0.03125] |
| C6 | UNIFORM_UNASKED_ADDRESS | ADD | 3 | 3 | 0.675 | 0.667 | 0.008 | [-0.04296875, 0.07568359375] |
| C6 | UNIFORM_UNSEEN_PAIR | DROP | 1 | 1 | 0.031 | 0.000 | 0.031 | [0.03125, 0.03125] |
| C6 | UNIFORM_UNSEEN_PAIR | ADD | 3 | 3 | 0.675 | 0.667 | 0.008 | [-0.04296875, 0.07568359375] |
| C6 | UNIFORM_UNSEEN_TRACK | DROP | 1 | 1 | 0.031 | 0.000 | 0.031 | [0.03125, 0.03125] |
| C6 | UNIFORM_UNSEEN_TRACK | ADD | 0 | 0 | None | None | None | None |

[预登记](face_uniform_witness_audit_20261203_PROTOCOL.md)

## 结果解释

- 55,019 个既有均匀槽只撞到 121 个两路会改判的精确地址。按连续到达的历史排除已经直接见过的整条物理轨迹，再按轨迹和符号去重，六向只剩 11 项。两个 KITTI 方向和 C3 均为 0。均匀历史主要核验了曾付费轨迹，未能独立验证这类证据在新轨迹上的泛化。
- 在未直接问过的精确地址上，C2 的 22 个去重新增中无一是真目标，删除则有 18/22 正确。C5 的新增正确 3/25，删除正确 16/18。即使对同一个冻结教师，在 C2/C5 的原主动前问分歧上，新增的教师软支持仍分别为 .582/.544，而真正确率为 .308/.227。每个方向的样本集合分别计数，当前偏差估计仅描述这些审计地址。
- 如果后续加入独立核查，采样目标应覆盖“模型正要改变、且无直接标签的身份”。均匀抽查对应的候选总体更宽，实际与传播决策的交集太小。已登记的受控 HOTA 主比较照原样执行，审计地址与标签只用于事后归因。
