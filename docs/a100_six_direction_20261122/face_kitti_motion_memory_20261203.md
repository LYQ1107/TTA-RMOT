# KITTI 双时距状态、关联检查与分段继承

两个方向各有 358 个候选观测可以继承同一预测 ID 的动静历史。四视频均无通过检查的跨 ID 交接。CHECKED、BRIDGE 和 ADAPT 的名单相同。固定原人数后，两个方向的 BRIDGE 均比 RELAY 低。较长的标注持续时间并未转化为充足的合法继承机会。

晋级 {'C2/BRIDGE': False, 'C2/ADAPT': False, 'C5/BRIDGE': False, 'C5/ADAPT': False}。四段 KITTI、两个方向、1,724 条方向–表达。原完整预测和已付费答案复用，生成 GT 打开、未来帧和新增 GPU 或教师调用均为 0。全部预测封存后独立官评，精确复算误差为 0.0。

| 方向 | 策略 | HOTA | 相对 RELAY | DetA | DetRe | AssA | IDF1 | 行数 | 较 RELAY 增真 | 增假 | 减真 | 减假 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C2 | BASE | 33.856 | -0.098 | 21.548 | 38.568 | 53.309 | 35.323 | 586962 | None | None | None | None |
| C2 | RELAY_STATE | 33.954 | 0.000 | 21.654 | 38.787 | 53.361 | 35.462 | 588672 | None | None | None | None |
| C2 | HOLD | 33.953 | -0.001 | 21.662 | 38.813 | 53.336 | 35.475 | 589095 | 193 | 309 | 42 | 37 |
| C2 | CHECKED | 33.953 | -0.001 | 21.662 | 38.814 | 53.336 | 35.476 | 589096 | 193 | 307 | 40 | 36 |
| C2 | BRIDGE | 33.953 | -0.001 | 21.662 | 38.814 | 53.336 | 35.476 | 589096 | 193 | 307 | 40 | 36 |
| C2 | ADAPT | 33.953 | -0.001 | 21.662 | 38.814 | 53.336 | 35.476 | 589096 | 193 | 307 | 40 | 36 |
| C2 | BRIDGE_AT_RELAY | 33.949 | -0.005 | 21.649 | 38.779 | 53.358 | 35.455 | 588672 | 34 | 89 | 72 | 51 |
| C2 | RELAY_AT_BRIDGE | 33.950 | -0.004 | 21.660 | 38.810 | 53.333 | 35.469 | 589096 | 175 | 325 | 44 | 32 |
| C5 | BASE | 34.141 | -0.089 | 22.458 | 41.517 | 52.052 | 36.406 | 631502 | None | None | None | None |
| C5 | RELAY_STATE | 34.231 | 0.000 | 22.550 | 41.692 | 52.114 | 36.519 | 632434 | None | None | None | None |
| C5 | HOLD | 34.232 | 0.001 | 22.552 | 41.704 | 52.112 | 36.520 | 632691 | 142 | 249 | 68 | 66 |
| C5 | CHECKED | 34.232 | 0.001 | 22.552 | 41.704 | 52.112 | 36.521 | 632689 | 142 | 244 | 68 | 63 |
| C5 | BRIDGE | 34.232 | 0.001 | 22.552 | 41.704 | 52.112 | 36.521 | 632689 | 142 | 244 | 68 | 63 |
| C5 | ADAPT | 34.232 | 0.001 | 22.552 | 41.704 | 52.112 | 36.521 | 632689 | 142 | 244 | 68 | 63 |
| C5 | BRIDGE_AT_RELAY | 34.230 | -0.001 | 22.549 | 41.691 | 52.114 | 36.519 | 632434 | 27 | 28 | 32 | 23 |
| C5 | RELAY_AT_BRIDGE | 34.227 | -0.003 | 22.559 | 41.714 | 52.083 | 36.514 | 632689 | 198 | 188 | 74 | 57 |

| 方向 | 诊断读出 | 范围 | HOTA |
|---|---|---|---|
| C2 | BASE | side | 35.822 |
| C2 | BASE | car | 34.975 |
| C2 | BASE | other | 34.650 |
| C2 | BASE | direction | 29.142 |
| C2 | BASE | heading | 29.824 |
| C2 | BASE | motion | 28.429 |
| C2 | BASE | still | 29.872 |
| C2 | BASE | moving | 31.333 |
| C2 | BASE | pedestrian | 33.059 |
| C2 | RELAY_STATE | side | 35.808 |
| C2 | RELAY_STATE | car | 35.219 |
| C2 | RELAY_STATE | other | 34.650 |
| C2 | RELAY_STATE | direction | 29.142 |
| C2 | RELAY_STATE | heading | 29.824 |
| C2 | RELAY_STATE | motion | 29.780 |
| C2 | RELAY_STATE | still | 31.189 |
| C2 | RELAY_STATE | moving | 31.860 |
| C2 | RELAY_STATE | pedestrian | 33.059 |
| C2 | HOLD | side | 35.811 |
| C2 | HOLD | car | 35.215 |
| C2 | HOLD | other | 34.650 |
| C2 | HOLD | direction | 29.142 |
| C2 | HOLD | heading | 29.824 |
| C2 | HOLD | motion | 29.780 |
| C2 | HOLD | still | 31.275 |
| C2 | HOLD | moving | 31.760 |
| C2 | HOLD | pedestrian | 33.059 |
| C2 | CHECKED | side | 35.811 |
| C2 | CHECKED | car | 35.215 |
| C2 | CHECKED | other | 34.650 |
| C2 | CHECKED | direction | 29.142 |
| C2 | CHECKED | heading | 29.824 |
| C2 | CHECKED | motion | 29.782 |
| C2 | CHECKED | still | 31.279 |
| C2 | CHECKED | moving | 31.760 |
| C2 | CHECKED | pedestrian | 33.059 |
| C2 | BRIDGE | side | 35.811 |
| C2 | BRIDGE | car | 35.215 |
| C2 | BRIDGE | other | 34.650 |
| C2 | BRIDGE | direction | 29.142 |
| C2 | BRIDGE | heading | 29.824 |
| C2 | BRIDGE | motion | 29.782 |
| C2 | BRIDGE | still | 31.279 |
| C2 | BRIDGE | moving | 31.760 |
| C2 | BRIDGE | pedestrian | 33.059 |
| C2 | ADAPT | side | 35.811 |
| C2 | ADAPT | car | 35.215 |
| C2 | ADAPT | other | 34.650 |
| C2 | ADAPT | direction | 29.142 |
| C2 | ADAPT | heading | 29.824 |
| C2 | ADAPT | motion | 29.782 |
| C2 | ADAPT | still | 31.279 |
| C2 | ADAPT | moving | 31.760 |
| C2 | ADAPT | pedestrian | 33.059 |
| C2 | BRIDGE_AT_RELAY | side | 35.793 |
| C2 | BRIDGE_AT_RELAY | car | 35.207 |
| C2 | BRIDGE_AT_RELAY | other | 34.650 |
| C2 | BRIDGE_AT_RELAY | direction | 29.142 |
| C2 | BRIDGE_AT_RELAY | heading | 29.824 |
| C2 | BRIDGE_AT_RELAY | motion | 29.717 |
| C2 | BRIDGE_AT_RELAY | still | 31.155 |
| C2 | BRIDGE_AT_RELAY | moving | 31.805 |
| C2 | BRIDGE_AT_RELAY | pedestrian | 33.059 |
| C2 | RELAY_AT_BRIDGE | side | 35.806 |
| C2 | RELAY_AT_BRIDGE | car | 35.208 |
| C2 | RELAY_AT_BRIDGE | other | 34.650 |
| C2 | RELAY_AT_BRIDGE | direction | 29.142 |
| C2 | RELAY_AT_BRIDGE | heading | 29.824 |
| C2 | RELAY_AT_BRIDGE | motion | 29.743 |
| C2 | RELAY_AT_BRIDGE | still | 31.234 |
| C2 | RELAY_AT_BRIDGE | moving | 31.751 |
| C2 | RELAY_AT_BRIDGE | pedestrian | 33.059 |
| C5 | BASE | side | 34.620 |
| C5 | BASE | car | 35.774 |
| C5 | BASE | other | 34.803 |
| C5 | BASE | direction | 30.251 |
| C5 | BASE | heading | 31.290 |
| C5 | BASE | motion | 29.764 |
| C5 | BASE | still | 34.396 |
| C5 | BASE | moving | 27.817 |
| C5 | BASE | pedestrian | 33.068 |
| C5 | RELAY_STATE | side | 34.633 |
| C5 | RELAY_STATE | car | 36.002 |
| C5 | RELAY_STATE | other | 34.803 |
| C5 | RELAY_STATE | direction | 30.251 |
| C5 | RELAY_STATE | heading | 31.290 |
| C5 | RELAY_STATE | motion | 30.967 |
| C5 | RELAY_STATE | still | 35.153 |
| C5 | RELAY_STATE | moving | 28.892 |
| C5 | RELAY_STATE | pedestrian | 33.068 |
| C5 | HOLD | side | 34.636 |
| C5 | HOLD | car | 36.004 |
| C5 | HOLD | other | 34.803 |
| C5 | HOLD | direction | 30.251 |
| C5 | HOLD | heading | 31.290 |
| C5 | HOLD | motion | 30.992 |
| C5 | HOLD | still | 35.118 |
| C5 | HOLD | moving | 28.973 |
| C5 | HOLD | pedestrian | 33.068 |
| C5 | CHECKED | side | 34.636 |
| C5 | CHECKED | car | 36.004 |
| C5 | CHECKED | other | 34.803 |
| C5 | CHECKED | direction | 30.251 |
| C5 | CHECKED | heading | 31.290 |
| C5 | CHECKED | motion | 30.992 |
| C5 | CHECKED | still | 35.118 |
| C5 | CHECKED | moving | 28.973 |
| C5 | CHECKED | pedestrian | 33.068 |
| C5 | BRIDGE | side | 34.636 |
| C5 | BRIDGE | car | 36.004 |
| C5 | BRIDGE | other | 34.803 |
| C5 | BRIDGE | direction | 30.251 |
| C5 | BRIDGE | heading | 31.290 |
| C5 | BRIDGE | motion | 30.992 |
| C5 | BRIDGE | still | 35.118 |
| C5 | BRIDGE | moving | 28.973 |
| C5 | BRIDGE | pedestrian | 33.068 |
| C5 | ADAPT | side | 34.636 |
| C5 | ADAPT | car | 36.004 |
| C5 | ADAPT | other | 34.803 |
| C5 | ADAPT | direction | 30.251 |
| C5 | ADAPT | heading | 31.290 |
| C5 | ADAPT | motion | 30.992 |
| C5 | ADAPT | still | 35.118 |
| C5 | ADAPT | moving | 28.973 |
| C5 | ADAPT | pedestrian | 33.068 |
| C5 | BRIDGE_AT_RELAY | side | 34.630 |
| C5 | BRIDGE_AT_RELAY | car | 36.000 |
| C5 | BRIDGE_AT_RELAY | other | 34.803 |
| C5 | BRIDGE_AT_RELAY | direction | 30.251 |
| C5 | BRIDGE_AT_RELAY | heading | 31.290 |
| C5 | BRIDGE_AT_RELAY | motion | 30.959 |
| C5 | BRIDGE_AT_RELAY | still | 35.164 |
| C5 | BRIDGE_AT_RELAY | moving | 28.863 |
| C5 | BRIDGE_AT_RELAY | pedestrian | 33.068 |
| C5 | RELAY_AT_BRIDGE | side | 34.633 |
| C5 | RELAY_AT_BRIDGE | car | 35.994 |
| C5 | RELAY_AT_BRIDGE | other | 34.803 |
| C5 | RELAY_AT_BRIDGE | direction | 30.251 |
| C5 | RELAY_AT_BRIDGE | heading | 31.290 |
| C5 | RELAY_AT_BRIDGE | motion | 30.935 |
| C5 | RELAY_AT_BRIDGE | still | 35.135 |
| C5 | RELAY_AT_BRIDGE | moving | 28.863 |
| C5 | RELAY_AT_BRIDGE | pedestrian | 33.068 |

| 单元 | 当帧几何覆盖 | 连续拒绝 | 获准交接 | HOLD 覆盖 | CHECKED 覆盖 | BRIDGE 覆盖 | ADAPT 覆盖 | 继承边覆盖 | 递归放弃 | 原调用 | 视觉 token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| native/C2/0005 | 218 | 56 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 473 | 120142 |
| native/C2/0011 | 2040 | 86 | 0 | 92 | 90 | 90 | 90 | 0 | 0 | 975 | 234098 |
| native/C2/0013 | 366 | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 796 | 160604 |
| native/C2/0019 | 4708 | 261 | 0 | 379 | 268 | 268 | 268 | 0 | 0 | 2984 | 451322 |
| native/C5/0005 | 218 | 56 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 473 | 120142 |
| native/C5/0011 | 2040 | 86 | 0 | 92 | 90 | 90 | 90 | 0 | 0 | 975 | 220700 |
| native/C5/0013 | 366 | 54 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 796 | 161990 |
| native/C5/0019 | 4708 | 261 | 0 | 379 | 268 | 268 | 268 | 0 | 0 | 2984 | 458868 |

| 单元 | 问前续持证据 | 固定 .8 Brier | 递归 Brier |
|---|---|---|---|

生成与前缀复验 2.46 s，独立官评阶段 14.04 s。判断的是固定框下的状态补记收益，四视频全部为 DEV。

[预登记](face_kitti_motion_memory_20261203_PROTOCOL.md)
