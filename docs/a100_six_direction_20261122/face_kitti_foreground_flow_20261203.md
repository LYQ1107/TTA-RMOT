# KITTI 框内像素与框脚点的同人数对照

C2/C5 各四段 DEV、862 表达。引用同一正式候选、每向 5,228 个已有问答。GPU 和新问答为零。固定考察运动切面，其他候选默认逐行保留。三个评测臂共享可观测支持。

| 方向 | 臂 | HOTA | DetRe | DetA | AssA | IDF1 | rows |
|---|---|---|---|---|---|---|---|
| C2 | BASE | 33.856 | 38.568 | 21.548 | 53.309 | 35.323 | 586962 |
| C2 | FOOT | 33.649 | 38.372 | 21.415 | 52.987 | 35.141 | 586962 |
| C2 | FLOW | 33.653 | 38.363 | 21.408 | 53.016 | 35.130 | 586962 |
| C2 | FLOW_BOUNDS | 33.805 | 38.533 | 21.524 | 53.207 | 35.291 | 586962 |
| C5 | BASE | 34.141 | 41.517 | 22.458 | 52.052 | 36.406 | 631502 |
| C5 | FOOT | 33.976 | 41.422 | 22.394 | 51.691 | 36.319 | 631502 |
| C5 | FLOW | 33.974 | 41.422 | 22.393 | 51.686 | 36.307 | 631502 |
| C5 | FLOW_BOUNDS | 34.087 | 41.515 | 22.456 | 51.887 | 36.403 | 631502 |

| 方向 | 臂 | 切面 | 表达 | HOTA |
|---|---|---|---|---|
| C2 | BASE | car | 463 | 35.411 |
| C2 | BASE | still | 95 | 29.872 |
| C2 | BASE | motion | 190 | 30.605 |
| C2 | BASE | moving | 95 | 31.333 |
| C2 | BASE | pedestrian | 311 | 33.708 |
| C2 | FOOT | car | 463 | 35.005 |
| C2 | FOOT | still | 95 | 27.263 |
| C2 | FOOT | motion | 190 | 28.600 |
| C2 | FOOT | moving | 95 | 29.912 |
| C2 | FOOT | pedestrian | 311 | 33.582 |
| C2 | FLOW | car | 463 | 35.017 |
| C2 | FLOW | still | 95 | 27.272 |
| C2 | FLOW | motion | 190 | 28.647 |
| C2 | FLOW | moving | 95 | 30.000 |
| C2 | FLOW | pedestrian | 311 | 33.582 |
| C2 | FLOW_BOUNDS | car | 463 | 35.335 |
| C2 | FLOW_BOUNDS | still | 95 | 29.457 |
| C2 | FLOW_BOUNDS | motion | 190 | 30.118 |
| C2 | FLOW_BOUNDS | moving | 95 | 30.772 |
| C2 | FLOW_BOUNDS | pedestrian | 311 | 33.659 |
| C5 | BASE | car | 463 | 35.947 |
| C5 | BASE | still | 95 | 34.396 |
| C5 | BASE | motion | 190 | 31.595 |
| C5 | BASE | moving | 95 | 27.817 |
| C5 | BASE | pedestrian | 311 | 32.840 |
| C5 | FOOT | car | 463 | 35.613 |
| C5 | FOOT | still | 95 | 31.814 |
| C5 | FOOT | motion | 190 | 30.031 |
| C5 | FOOT | moving | 95 | 27.676 |
| C5 | FOOT | pedestrian | 311 | 32.742 |
| C5 | FLOW | car | 463 | 35.613 |
| C5 | FLOW | still | 95 | 31.691 |
| C5 | FLOW | motion | 190 | 30.016 |
| C5 | FLOW | moving | 95 | 27.810 |
| C5 | FLOW | pedestrian | 311 | 32.739 |
| C5 | FLOW_BOUNDS | car | 463 | 35.848 |
| C5 | FLOW_BOUNDS | still | 95 | 33.303 |
| C5 | FLOW_BOUNDS | motion | 190 | 31.084 |
| C5 | FLOW_BOUNDS | moving | 95 | 28.134 |
| C5 | FLOW_BOUNDS | pedestrian | 311 | 32.800 |

官方 GT 仅用于这张离线排序诊断。切面只保留同时含正负例的同帧列表。两方向使用同一物理几何和 GT，因此这一组 AUROC 相同。

| 方向 | 切面 | 列表 | 脚点 AUROC | 像素 AUROC | 差 |
|---|---|---|---|---|---|
| C2 | moving | 3208 | 0.659 | 0.669 | 0.010 |
| C2 | still | 5325 | 0.648 | 0.657 | 0.009 |
| C5 | moving | 3208 | 0.659 | 0.669 | 0.010 |
| C5 | still | 5325 | 0.648 | 0.657 | 0.009 |

| 方向 | 臂 | 新增真匹配 | 移除真匹配 | 新增未匹配 |
|---|---|---|---|---|
| C2 | FOOT | 1704 | 2704 | 8178 |
| C2 | FLOW | 1544 | 2582 | 8541 |
| C2 | FLOW_BOUNDS | 535 | 695 | 3735 |
| C5 | FOOT | 1988 | 2491 | 6933 |
| C5 | FLOW | 2125 | 2630 | 6986 |
| C5 | FLOW_BOUNDS | 940 | 940 | 3286 |

| 方向 | 总体 HOTA 提升 | AssA 不下降 | 动静 HOTA 提升 |
|---|---|---|---|
| C2 | 未过 | 未过 | 未过 |
| C5 | 未过 | 未过 | 未过 |

| 录像 | 原物理录像候选 | 共同支持 | 滞后 1 | 滞后 3 | CPU 秒 |
|---|---|---|---|---|---|
| 0005 | 1064 | 85 | 85 | 0 | 27.251 |
| 0011 | 2576 | 1370 | 1350 | 385 | 24.331 |
| 0013 | 1018 | 316 | 311 | 9 | 19.654 |
| 0019 | 6164 | 3983 | 3922 | 1561 | 50.653 |

首轮类别键类型错误导致全部候选跳过，原始收据保留。修复后复用四套已封存的感知结果。几何与名单均通过半片前缀。24 套预测先封存后独立官评，生成 GT 打开、未来帧、复算误差均为 0。同支持逐录像点估计及翻转归因在机器记录。初次双向测量与生成墙钟 52.78 秒，含独立半片测量。复用该测量重新生成和封存用 2.56 秒，官评另行执行。

在共享候选上，前景运动的帧内 AUROC 略高。替换名单时 C2/C5 的 HOTA 和 AssA 均下降。下一轮应优先诊断可改变人数的直接语义答复，因为同人数运动换位受到较窄的候选支撑与误保约束。

同场运动补偿借鉴视频运动理解中的几何分离思路，前景和背景的测量来自本轮的固定候选。 [Geometry-Guided Camera Motion Understanding, CVPRW 2026](https://openaccess.thecvf.com/content/CVPR2026W/PVUW/html/Feng_Geometry-Guided_Camera_Motion_Understanding_in_VideoLLMs_CVPRW_2026_paper.html)

逐组输出在 `/data3/user/FlexHook-TTA-A800/a100_runs/visual_classical_20261121/six_direction_20261122/face_kitti_foreground_flow_20261203_typed`。 [预登记](face_kitti_foreground_flow_20261203_PROTOCOL.md)
