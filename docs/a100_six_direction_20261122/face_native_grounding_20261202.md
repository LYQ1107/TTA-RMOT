# 冻结教师的坐标集合能否改进同帧选人

全数 88 个预登记开发列表。BOX_DUAL 相对同图数数、同人数源排序、等视觉 token 全景副图的六向 F1 分别变化 -0.1132、+0.0355、-0.0293。共同严格为正 1/6，BOX_DUAL 解析率 95.5%，晋升门槛未通过。

| 方向 | 臂 | 列表 | 有目标 | F1 | 有目标F1 | 精度 | 召回 | 人数MAE | 空列表误选 | 有效格式 | 未映射框 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C1 | COUNT_DUAL | 6 | 2 | 0.596 | 0.788 | 0.812 | 0.722 | 1.333 | 2 | 6/6 | 0 |
| C1 | BOX_DUAL | 6 | 2 | 0.167 | 0.000 | 0.000 | 0.000 | 3.500 | 3 | 4/6 | 0 |
| C1 | BOX_OVERVIEW | 6 | 2 | 0.167 | 0.000 | 0.000 | 0.000 | 3.500 | 3 | 4/6 | 0 |
| C1 | BOX_COUNT_SOURCE | 6 | 2 | 0.167 | 0.000 | 0.000 | 0.000 | 3.500 | 3 | — | — |
| C1 | NATIVE | 6 | 2 | 0.500 | 0.000 | 0.000 | 0.000 | 3.833 | 1 | — | — |
| C2 | COUNT_DUAL | 32 | 16 | 0.484 | 0.094 | 0.143 | 0.083 | 0.562 | 2 | 32/32 | 0 |
| C2 | BOX_DUAL | 32 | 16 | 0.437 | 0.375 | 0.348 | 0.333 | 0.531 | 8 | 32/32 | 9 |
| C2 | BOX_OVERVIEW | 32 | 16 | 0.469 | 0.500 | 0.429 | 0.375 | 0.656 | 9 | 32/32 | 11 |
| C2 | BOX_COUNT_SOURCE | 32 | 16 | 0.354 | 0.208 | 0.174 | 0.167 | 0.531 | 8 | — | — |
| C2 | NATIVE | 32 | 16 | 0.448 | 0.209 | 0.200 | 0.500 | 1.750 | 5 | — | — |
| C3 | COUNT_DUAL | 6 | 6 | 0.114 | 0.114 | 0.750 | 0.070 | 6.500 | 0 | 6/6 | 0 |
| C3 | BOX_DUAL | 6 | 6 | 0.148 | 0.148 | 1.000 | 0.093 | 6.500 | 0 | 6/6 | 1 |
| C3 | BOX_OVERVIEW | 6 | 6 | 0.148 | 0.148 | 1.000 | 0.093 | 6.500 | 0 | 6/6 | 2 |
| C3 | BOX_COUNT_SOURCE | 6 | 6 | 0.114 | 0.114 | 0.750 | 0.070 | 6.500 | 0 | — | — |
| C3 | NATIVE | 6 | 6 | 0.177 | 0.177 | 0.500 | 0.186 | 4.833 | 0 | — | — |
| C4 | COUNT_DUAL | 6 | 6 | 0.247 | 0.247 | 0.714 | 0.122 | 5.667 | 0 | 6/6 | 0 |
| C4 | BOX_DUAL | 6 | 6 | 0.151 | 0.151 | 1.000 | 0.098 | 6.167 | 0 | 5/6 | 1 |
| C4 | BOX_OVERVIEW | 6 | 6 | 0.218 | 0.218 | 1.000 | 0.122 | 6.000 | 0 | 5/6 | 0 |
| C4 | BOX_COUNT_SOURCE | 6 | 6 | 0.085 | 0.085 | 0.500 | 0.049 | 6.167 | 0 | — | — |
| C4 | NATIVE | 6 | 6 | 0.083 | 0.083 | 1.000 | 0.049 | 6.500 | 0 | — | — |
| C5 | COUNT_DUAL | 32 | 15 | 0.557 | 0.254 | 0.438 | 0.219 | 0.750 | 3 | 32/32 | 0 |
| C5 | BOX_DUAL | 32 | 15 | 0.435 | 0.461 | 0.444 | 0.375 | 0.781 | 10 | 32/32 | 6 |
| C5 | BOX_OVERVIEW | 32 | 15 | 0.535 | 0.609 | 0.500 | 0.469 | 0.750 | 9 | 29/32 | 6 |
| C5 | BOX_COUNT_SOURCE | 32 | 15 | 0.405 | 0.397 | 0.370 | 0.312 | 0.781 | 10 | — | — |
| C5 | NATIVE | 32 | 15 | 0.452 | 0.364 | 0.250 | 0.406 | 1.750 | 8 | — | — |
| C6 | COUNT_DUAL | 6 | 3 | 0.313 | 0.292 | 0.625 | 0.167 | 4.667 | 2 | 6/6 | 0 |
| C6 | BOX_DUAL | 6 | 3 | 0.294 | 0.254 | 0.667 | 0.133 | 4.667 | 2 | 5/6 | 0 |
| C6 | BOX_OVERVIEW | 6 | 3 | 0.271 | 0.208 | 0.625 | 0.167 | 4.333 | 2 | 5/6 | 0 |
| C6 | BOX_COUNT_SOURCE | 6 | 3 | 0.294 | 0.254 | 0.667 | 0.133 | 4.667 | 2 | — | — |
| C6 | NATIVE | 6 | 3 | 0.293 | 0.252 | 0.545 | 0.200 | 4.833 | 2 | — | — |

| 方向 | 坐标−人数 | 坐标−等数量源排序 | 坐标−全景副图 |
|---|---|---|---|
| C1 | -0.429 | 0.000 | 0.000 |
| C2 | -0.047 | 0.083 | -0.031 |
| C3 | 0.033 | 0.033 | 0.000 |
| C4 | -0.095 | 0.067 | -0.067 |
| C5 | -0.122 | 0.030 | -0.101 |
| C6 | -0.019 | 0.000 | 0.023 |

数量与身份均按候选固定匹配计分。无目标且无输出记 F1=1。合法空列表和格式失败分开统计。失败保留冻结源选择。经典分配不会增加或改变 MOT 框或 ID。这里只有单帧开发列表，尚无全视频 HOTA 或自适应反馈。

## 表达切面
句子族沿用旧规则。类别行与句子族行有重叠，样本量见每行。

| 方向 | 分组 | 臂 | 列表 | F1 | 命中 | 匹配真行 | 输出 |
|---|---|---|---|---|---|---|---|
| C1 | clothing | BOX_COUNT_SOURCE | 6 | 0.167 | 0 | 18 | 3 |
| C1 | clothing | BOX_DUAL | 6 | 0.167 | 0 | 18 | 3 |
| C1 | clothing | BOX_OVERVIEW | 6 | 0.167 | 0 | 18 | 3 |
| C1 | clothing | COUNT_DUAL | 6 | 0.596 | 13 | 18 | 16 |
| C1 | clothing | NATIVE | 6 | 0.500 | 0 | 18 | 5 |
| C2 | category/car | BOX_COUNT_SOURCE | 20 | 0.317 | 3 | 15 | 16 |
| C2 | category/car | BOX_DUAL | 20 | 0.417 | 6 | 15 | 16 |
| C2 | category/car | BOX_OVERVIEW | 20 | 0.433 | 5 | 15 | 13 |
| C2 | category/car | COUNT_DUAL | 20 | 0.450 | 1 | 15 | 7 |
| C2 | category/car | NATIVE | 20 | 0.350 | 10 | 15 | 55 |
| C2 | category/other | BOX_COUNT_SOURCE | 2 | 0.500 | 1 | 3 | 2 |
| C2 | category/other | BOX_DUAL | 2 | 0.000 | 0 | 3 | 2 |
| C2 | category/other | BOX_OVERVIEW | 2 | 0.333 | 1 | 3 | 2 |
| C2 | category/other | COUNT_DUAL | 2 | 0.000 | 0 | 3 | 0 |
| C2 | category/other | NATIVE | 2 | 0.667 | 2 | 3 | 5 |
| C2 | category/pedestrian | BOX_COUNT_SOURCE | 10 | 0.400 | 0 | 6 | 5 |
| C2 | category/pedestrian | BOX_DUAL | 10 | 0.567 | 2 | 6 | 5 |
| C2 | category/pedestrian | BOX_OVERVIEW | 10 | 0.567 | 3 | 6 | 6 |
| C2 | category/pedestrian | COUNT_DUAL | 10 | 0.650 | 1 | 6 | 7 |
| C2 | category/pedestrian | NATIVE | 10 | 0.600 | 0 | 6 | 0 |
| C2 | direction | BOX_COUNT_SOURCE | 1 | 0.000 | 0 | 1 | 0 |
| C2 | direction | BOX_DUAL | 1 | 0.000 | 0 | 1 | 0 |
| C2 | direction | BOX_OVERVIEW | 1 | 0.000 | 0 | 1 | 0 |
| C2 | direction | COUNT_DUAL | 1 | 0.000 | 0 | 1 | 0 |
| C2 | direction | NATIVE | 1 | 0.000 | 0 | 1 | 0 |
| C2 | moving | BOX_COUNT_SOURCE | 2 | 0.000 | 0 | 0 | 2 |
| C2 | moving | BOX_DUAL | 2 | 0.000 | 0 | 0 | 2 |
| C2 | moving | BOX_OVERVIEW | 2 | 0.000 | 0 | 0 | 2 |
| C2 | moving | COUNT_DUAL | 2 | 1.000 | 0 | 0 | 0 |
| C2 | moving | NATIVE | 2 | 0.500 | 0 | 0 | 5 |
| C2 | other | BOX_COUNT_SOURCE | 29 | 0.391 | 4 | 23 | 21 |
| C2 | other | BOX_DUAL | 29 | 0.483 | 8 | 23 | 21 |
| C2 | other | BOX_OVERVIEW | 29 | 0.517 | 9 | 23 | 19 |
| C2 | other | COUNT_DUAL | 29 | 0.466 | 2 | 23 | 14 |
| C2 | other | NATIVE | 29 | 0.460 | 12 | 23 | 55 |
| C3 | other | BOX_COUNT_SOURCE | 6 | 0.114 | 3 | 43 | 4 |
| C3 | other | BOX_DUAL | 6 | 0.148 | 4 | 43 | 4 |
| C3 | other | BOX_OVERVIEW | 6 | 0.148 | 4 | 43 | 4 |
| C3 | other | COUNT_DUAL | 6 | 0.114 | 3 | 43 | 4 |
| C3 | other | NATIVE | 6 | 0.177 | 8 | 43 | 16 |
| C4 | other | BOX_COUNT_SOURCE | 6 | 0.085 | 2 | 41 | 4 |
| C4 | other | BOX_DUAL | 6 | 0.151 | 4 | 41 | 4 |
| C4 | other | BOX_OVERVIEW | 6 | 0.218 | 5 | 41 | 5 |
| C4 | other | COUNT_DUAL | 6 | 0.247 | 5 | 41 | 7 |
| C4 | other | NATIVE | 6 | 0.083 | 2 | 41 | 2 |
| C5 | category/car | BOX_COUNT_SOURCE | 17 | 0.392 | 4 | 10 | 14 |
| C5 | category/car | BOX_DUAL | 17 | 0.431 | 5 | 10 | 14 |
| C5 | category/car | BOX_OVERVIEW | 17 | 0.549 | 5 | 10 | 12 |
| C5 | category/car | COUNT_DUAL | 17 | 0.686 | 3 | 10 | 6 |
| C5 | category/car | NATIVE | 17 | 0.451 | 3 | 10 | 25 |
| C5 | category/other | BOX_COUNT_SOURCE | 5 | 0.778 | 5 | 8 | 6 |
| C5 | category/other | BOX_DUAL | 5 | 0.578 | 4 | 8 | 6 |
| C5 | category/other | BOX_OVERVIEW | 5 | 0.800 | 6 | 8 | 7 |
| C5 | category/other | COUNT_DUAL | 5 | 0.550 | 3 | 8 | 3 |
| C5 | category/other | NATIVE | 5 | 0.500 | 7 | 8 | 12 |
| C5 | category/pedestrian | BOX_COUNT_SOURCE | 10 | 0.240 | 1 | 14 | 7 |
| C5 | category/pedestrian | BOX_DUAL | 10 | 0.369 | 3 | 14 | 7 |
| C5 | category/pedestrian | BOX_OVERVIEW | 10 | 0.380 | 4 | 14 | 11 |
| C5 | category/pedestrian | COUNT_DUAL | 10 | 0.340 | 1 | 14 | 7 |
| C5 | category/pedestrian | NATIVE | 10 | 0.430 | 3 | 14 | 15 |
| C5 | direction | BOX_COUNT_SOURCE | 1 | 0.000 | 0 | 2 | 1 |
| C5 | direction | BOX_DUAL | 1 | 0.000 | 0 | 2 | 1 |
| C5 | direction | BOX_OVERVIEW | 1 | 0.000 | 0 | 2 | 1 |
| C5 | direction | COUNT_DUAL | 1 | 0.000 | 0 | 2 | 0 |
| C5 | direction | NATIVE | 1 | 0.000 | 0 | 2 | 0 |
| C5 | moving | BOX_COUNT_SOURCE | 7 | 0.429 | 0 | 1 | 4 |
| C5 | moving | BOX_DUAL | 7 | 0.429 | 0 | 1 | 4 |
| C5 | moving | BOX_OVERVIEW | 7 | 0.571 | 0 | 1 | 3 |
| C5 | moving | COUNT_DUAL | 7 | 0.714 | 0 | 1 | 2 |
| C5 | moving | NATIVE | 7 | 0.143 | 0 | 1 | 22 |
| C5 | other | BOX_COUNT_SOURCE | 21 | 0.426 | 9 | 27 | 20 |
| C5 | other | BOX_DUAL | 21 | 0.472 | 11 | 27 | 20 |
| C5 | other | BOX_OVERVIEW | 21 | 0.530 | 13 | 27 | 22 |
| C5 | other | COUNT_DUAL | 21 | 0.563 | 7 | 27 | 14 |
| C5 | other | NATIVE | 21 | 0.570 | 11 | 27 | 22 |
| C5 | still | BOX_COUNT_SOURCE | 3 | 0.333 | 1 | 2 | 2 |
| C5 | still | BOX_DUAL | 3 | 0.333 | 1 | 2 | 2 |
| C5 | still | BOX_OVERVIEW | 3 | 0.667 | 2 | 2 | 4 |
| C5 | still | COUNT_DUAL | 3 | 0.333 | 0 | 2 | 0 |
| C5 | still | NATIVE | 3 | 0.500 | 2 | 2 | 8 |
| C6 | clothing | BOX_COUNT_SOURCE | 6 | 0.294 | 4 | 30 | 6 |
| C6 | clothing | BOX_DUAL | 6 | 0.294 | 4 | 30 | 6 |
| C6 | clothing | BOX_OVERVIEW | 6 | 0.271 | 5 | 30 | 8 |
| C6 | clothing | COUNT_DUAL | 6 | 0.313 | 5 | 30 | 8 |
| C6 | clothing | NATIVE | 6 | 0.293 | 6 | 30 | 11 |

| 方向 | 臂 | 视觉 token | 输入语言 token | 输出 token | 累计 GPU 秒 | 峰值 GiB |
|---|---|---|---|---|---|---|
| C1 | BOX_DUAL | 2196 | 646 | 531 | 24.039 | 4.100 |
| C1 | BOX_OVERVIEW | 2196 | 646 | 531 | 22.954 | 4.100 |
| C1 | COUNT_DUAL | 2196 | 376 | 13 | 2.222 | 4.100 |
| C2 | BOX_DUAL | 7232 | 3354 | 1390 | 67.309 | 4.100 |
| C2 | BOX_OVERVIEW | 7232 | 3354 | 1413 | 67.953 | 4.100 |
| C2 | COUNT_DUAL | 7232 | 1914 | 64 | 6.554 | 4.100 |
| C3 | BOX_DUAL | 2112 | 628 | 225 | 11.293 | 4.100 |
| C3 | BOX_OVERVIEW | 2112 | 628 | 267 | 12.870 | 4.100 |
| C3 | COUNT_DUAL | 2112 | 358 | 12 | 1.365 | 4.100 |
| C4 | BOX_DUAL | 2112 | 624 | 414 | 20.761 | 4.100 |
| C4 | BOX_OVERVIEW | 2112 | 624 | 416 | 20.379 | 4.100 |
| C4 | COUNT_DUAL | 2112 | 354 | 12 | 1.192 | 4.100 |
| C5 | BOX_DUAL | 7232 | 3317 | 1401 | 67.131 | 4.100 |
| C5 | BOX_OVERVIEW | 7232 | 3317 | 1786 | 83.918 | 4.100 |
| C5 | COUNT_DUAL | 7232 | 1877 | 64 | 6.845 | 4.100 |
| C6 | BOX_DUAL | 2196 | 641 | 383 | 18.481 | 4.100 |
| C6 | BOX_OVERVIEW | 2196 | 641 | 381 | 19.476 | 4.100 |
| C6 | COUNT_DUAL | 2196 | 371 | 12 | 1.427 | 4.100 |

从调度清单到最后分片封存 300.0 秒。共享 A800 各方法解码开销单列。固定视觉费用不等于同端到端墙钟。生成 GT 打开为 0 次。只读取当前帧，全部输出封存后才读取目标评测标签。

[预登记和论文](face_native_grounding_protocol_20261202.md) · [机器表](face_native_grounding_20261202.json)
