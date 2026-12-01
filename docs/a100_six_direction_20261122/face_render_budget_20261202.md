# 双图与单图真实支出完全相同的 SportsMOT 先导

26 个方向–剪辑，全部 2,328 次真实零缓存问题。相同视频的四臂逐帧单图、双图次数和实测 token 均完全一致。机器热态测时按剪辑轮换策略顺序。

全量扩展门槛未通过。

| 方向 | 策略 | 读出 | 视频 | HOTA | DetA | AssA | IDF1 | IDSW |
|---|---|---|---|---|---|---|---|---|
| C3 | BUDGET_KEEP | HOLD | 13 | 63.124 | 63.387 | 62.877 | 65.814 | 1180 |
| C3 | BUDGET_KEEP | SCOPE | 13 | 64.720 | 64.929 | 64.527 | 66.849 | 1189 |
| C3 | BUDGET_REDIRECT | HOLD | 13 | 60.586 | 60.456 | 60.730 | 64.453 | 1216 |
| C3 | BUDGET_REDIRECT | SCOPE | 13 | 65.206 | 65.977 | 64.460 | 67.571 | 1208 |
| C3 | BUDGET_FIXED | HOLD | 13 | 61.794 | 62.122 | 61.484 | 65.170 | 1139 |
| C3 | BUDGET_FIXED | SCOPE | 13 | 65.261 | 66.018 | 64.529 | 67.488 | 1144 |
| C3 | BUDGET_RECURSIVE | HOLD | 13 | 61.768 | 62.114 | 61.439 | 65.140 | 1147 |
| C3 | BUDGET_RECURSIVE | SCOPE | 13 | 65.224 | 65.992 | 64.483 | 67.458 | 1151 |
| C4 | BUDGET_KEEP | HOLD | 13 | 59.873 | 59.889 | 59.872 | 63.371 | 1189 |
| C4 | BUDGET_KEEP | SCOPE | 13 | 63.416 | 64.012 | 62.842 | 65.917 | 1183 |
| C4 | BUDGET_REDIRECT | HOLD | 13 | 53.902 | 49.295 | 58.948 | 57.437 | 1124 |
| C4 | BUDGET_REDIRECT | SCOPE | 13 | 65.139 | 65.245 | 65.050 | 67.291 | 1189 |
| C4 | BUDGET_FIXED | HOLD | 13 | 55.623 | 52.282 | 59.189 | 59.412 | 1170 |
| C4 | BUDGET_FIXED | SCOPE | 13 | 65.033 | 65.236 | 64.845 | 67.135 | 1160 |
| C4 | BUDGET_RECURSIVE | HOLD | 13 | 55.620 | 52.246 | 59.223 | 59.342 | 1164 |
| C4 | BUDGET_RECURSIVE | SCOPE | 13 | 65.017 | 65.206 | 64.844 | 67.104 | 1157 |

| 方向 | 策略 | 参照 | HOTA 差 | 95% 原录像区间 |
|---|---|---|---|---|
| C3 | BUDGET_REDIRECT | BUDGET_KEEP | 0.486 | [-0.559, +1.671] |
| C3 | BUDGET_FIXED | BUDGET_KEEP | 0.541 | [-0.440, +1.595] |
| C3 | BUDGET_RECURSIVE | BUDGET_KEEP | 0.505 | [-0.485, +1.573] |
| C3 | BUDGET_RECURSIVE | BUDGET_REDIRECT | 0.019 | [-0.654, +0.773] |
| C3 | BUDGET_RECURSIVE | BUDGET_FIXED | -0.037 | [-0.086, +0.000] |
| C4 | BUDGET_REDIRECT | BUDGET_KEEP | 1.723 | [+0.436, +3.070] |
| C4 | BUDGET_FIXED | BUDGET_KEEP | 1.617 | [+0.541, +2.854] |
| C4 | BUDGET_RECURSIVE | BUDGET_KEEP | 1.601 | [+0.545, +2.812] |
| C4 | BUDGET_RECURSIVE | BUDGET_REDIRECT | -0.123 | [-0.787, +0.487] |
| C4 | BUDGET_RECURSIVE | BUDGET_FIXED | -0.016 | [-0.096, +0.030] |

| 方向 | 策略 | 实问 | 视觉 token | 前向秒 | 完整流秒 | 改问 | 范围代理 |
|---|---|---|---|---|---|---|---|
| C3 | BUDGET_KEEP | 291 | 40452 | 20.092 | 69.599 | 0 | 0 |
| C3 | BUDGET_REDIRECT | 291 | 40452 | 18.878 | 48.779 | 144 | 0 |
| C3 | BUDGET_FIXED | 291 | 40452 | 20.283 | 71.195 | 80 | 80 |
| C3 | BUDGET_RECURSIVE | 291 | 40452 | 18.661 | 48.439 | 80 | 80 |
| C4 | BUDGET_KEEP | 291 | 40452 | 24.574 | 54.357 | 0 | 0 |
| C4 | BUDGET_REDIRECT | 291 | 40452 | 24.950 | 76.513 | 189 | 0 |
| C4 | BUDGET_FIXED | 291 | 40452 | 24.099 | 54.197 | 125 | 125 |
| C4 | BUDGET_RECURSIVE | 291 | 40452 | 25.496 | 75.275 | 124 | 124 |

| 方向 | 增益≥0.5 | 区间下界>0 | 高于仅改问 | 高于固定 |
|---|---|---|---|---|
| C3 | True | False | True | False |
| C4 | True | True | False | False |

生成 GT 打开为 0，因果前缀预测与整段相同。官方 TrackEval 在预测先封存后运行。全部均为开发数据。

[预注册](face_render_and_type_protocol_20261202.md)
