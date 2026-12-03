# 同视觉预算的因果中央凹原色重建

四项预登记判据只通过了两对照域命中保持这一项。八段 DEV 录像，共实付 894 次。生成墙钟 48.49 秒，生成 GT 打开 0 次。

三臂固定正式人数后的真匹配在 KITTI、Dance、SportsMOT 分别均为 11、2、45。KITTI 的名单 AUROC 三臂同为 0.8642，亚像素 Brier 0.2522，介于原图 0.2536 和整数融合 0.2513 之间。SportsMOT 的亚像素 Brier 为 0.2236，原图为 0.2240。Dance 的三个匹配正例都出现在整组正例中，无法计算名单 AUROC。

298 个候选–表达地址中，36 个得到两帧以上合格历史。KITTI 支持 30/83，Dance 支持 0/40，SportsMOT 支持 6/175。以唯一候选–帧去重后，717 次历史帧配准中 124 次成功，462 次相似变换内点不足，62 次双向跟踪支持不足，65 次 RGB 残差过高，4 次缩放超界。独立 CPU 重放逐地址复现采纳的历史帧。Dance 三臂的相等来自没有有效重建支持。此类未通过的观察按预登记回退至原特写。

三臂各 298 次真实调用、64,076 个视觉 token。成功队列占用约 0.0669 GPU 小时，三臂实测纯前向累计 13.64、14.89、11.73 秒，配准和两种重建合计 4.72 秒，峰值 4.547 GiB。初始队列在首张图像读取时失败，只有权重加载开销。重试和生成收据完整保存。以上时间用于估计这一局部观察的费用，完整原图端到端速度需沿原协议测量。

合成相位位移下，双线性亚像素分配在四档频率相对整数融合均降低像素 MAE，相对原图双三次仅在两档改善。这个结果验证了两臂采样机制不同，作用范围和真正能否恢复视觉细节仍须根据输入质量判断。当前全量正式 HOTA 为 45.169858，相对历史满额单框 +11.350040。

| 范围 | 读出 | 名单 | 有正负 | 候选 | 匹配正例 | 名单 AUROC | Brier | 召回 | 误报率 | 固定人数命中 | 正式命中 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dance/ALL | BASE | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/ALL | INTEGER | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/ALL | SUBPIX | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/clothing/ALL | BASE | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/clothing/ALL | INTEGER | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/clothing/ALL | SUBPIX | 12 | 0 | 40 | 3 | None | 0.256 | 1.000 | 0.324 | 2 | 2 |
| Dance/dancetrack0004/ALL | BASE | 6 | 0 | 19 | 3 | None | 0.000 | 1.000 | 0.000 | 2 | 2 |
| Dance/dancetrack0004/ALL | INTEGER | 6 | 0 | 19 | 3 | None | 0.000 | 1.000 | 0.000 | 2 | 2 |
| Dance/dancetrack0004/ALL | SUBPIX | 6 | 0 | 19 | 3 | None | 0.000 | 1.000 | 0.000 | 2 | 2 |
| Dance/dancetrack0005/ALL | BASE | 6 | 0 | 21 | 0 | None | 0.488 | None | 0.571 | 0 | 0 |
| Dance/dancetrack0005/ALL | INTEGER | 6 | 0 | 21 | 0 | None | 0.488 | None | 0.571 | 0 | 0 |
| Dance/dancetrack0005/ALL | SUBPIX | 6 | 0 | 21 | 0 | None | 0.488 | None | 0.571 | 0 | 0 |
| KITTI-V2/0005/ALL | BASE | 6 | 3 | 20 | 4 | 1.000 | 0.162 | 1.000 | 0.250 | 4 | 4 |
| KITTI-V2/0005/ALL | INTEGER | 6 | 3 | 20 | 4 | 1.000 | 0.158 | 1.000 | 0.250 | 4 | 4 |
| KITTI-V2/0005/ALL | SUBPIX | 6 | 3 | 20 | 4 | 1.000 | 0.160 | 1.000 | 0.250 | 4 | 4 |
| KITTI-V2/0005/SUPPORTED | BASE | 6 | 3 | 12 | 3 | 1.000 | 0.107 | 1.000 | 0.111 | 3 | 3 |
| KITTI-V2/0005/SUPPORTED | INTEGER | 6 | 3 | 12 | 3 | 1.000 | 0.100 | 1.000 | 0.111 | 3 | 3 |
| KITTI-V2/0005/SUPPORTED | SUBPIX | 6 | 3 | 12 | 3 | 1.000 | 0.104 | 1.000 | 0.111 | 3 | 3 |
| KITTI-V2/0011/ALL | BASE | 6 | 3 | 44 | 6 | 0.926 | 0.348 | 1.000 | 0.553 | 5 | 4 |
| KITTI-V2/0011/ALL | INTEGER | 6 | 3 | 44 | 6 | 0.926 | 0.347 | 1.000 | 0.553 | 5 | 4 |
| KITTI-V2/0011/ALL | SUBPIX | 6 | 3 | 44 | 6 | 0.926 | 0.349 | 1.000 | 0.553 | 5 | 4 |
| KITTI-V2/0011/SUPPORTED | BASE | 6 | 0 | 11 | 0 | None | 0.399 | None | 0.545 | 0 | 0 |
| KITTI-V2/0011/SUPPORTED | INTEGER | 6 | 0 | 11 | 0 | None | 0.393 | None | 0.545 | 0 | 0 |
| KITTI-V2/0011/SUPPORTED | SUBPIX | 6 | 0 | 11 | 0 | None | 0.401 | None | 0.545 | 0 | 0 |
| KITTI-V2/0013/ALL | BASE | 5 | 0 | 13 | 0 | None | 0.055 | None | 0.077 | 0 | 0 |
| KITTI-V2/0013/ALL | INTEGER | 5 | 0 | 13 | 0 | None | 0.058 | None | 0.077 | 0 | 0 |
| KITTI-V2/0013/ALL | SUBPIX | 5 | 0 | 13 | 0 | None | 0.058 | None | 0.077 | 0 | 0 |
| KITTI-V2/0013/SUPPORTED | BASE | 2 | 0 | 5 | 0 | None | 0.100 | None | 0.200 | 0 | 0 |
| KITTI-V2/0013/SUPPORTED | INTEGER | 2 | 0 | 5 | 0 | None | 0.107 | None | 0.200 | 0 | 0 |
| KITTI-V2/0013/SUPPORTED | SUBPIX | 2 | 0 | 5 | 0 | None | 0.107 | None | 0.200 | 0 | 0 |
| KITTI-V2/0019/ALL | BASE | 3 | 3 | 6 | 3 | 0.667 | 0.292 | 1.000 | 0.667 | 2 | 0 |
| KITTI-V2/0019/ALL | INTEGER | 3 | 3 | 6 | 3 | 0.667 | 0.281 | 1.000 | 0.667 | 2 | 0 |
| KITTI-V2/0019/ALL | SUBPIX | 3 | 3 | 6 | 3 | 0.667 | 0.270 | 1.000 | 0.667 | 2 | 0 |
| KITTI-V2/0019/SUPPORTED | BASE | 1 | 1 | 2 | 1 | 1.000 | 0.350 | 1.000 | 1.000 | 1 | 0 |
| KITTI-V2/0019/SUPPORTED | INTEGER | 1 | 1 | 2 | 1 | 1.000 | 0.318 | 1.000 | 1.000 | 1 | 0 |
| KITTI-V2/0019/SUPPORTED | SUBPIX | 1 | 1 | 2 | 1 | 1.000 | 0.284 | 1.000 | 1.000 | 1 | 0 |
| KITTI-V2/ALL | BASE | 20 | 9 | 83 | 13 | 0.864 | 0.254 | 1.000 | 0.400 | 11 | 8 |
| KITTI-V2/ALL | INTEGER | 20 | 9 | 83 | 13 | 0.864 | 0.251 | 1.000 | 0.400 | 11 | 8 |
| KITTI-V2/ALL | SUBPIX | 20 | 9 | 83 | 13 | 0.864 | 0.252 | 1.000 | 0.400 | 11 | 8 |
| KITTI-V2/SUPPORTED | BASE | 15 | 4 | 30 | 4 | 1.000 | 0.229 | 1.000 | 0.346 | 4 | 3 |
| KITTI-V2/SUPPORTED | INTEGER | 15 | 4 | 30 | 4 | 1.000 | 0.223 | 1.000 | 0.346 | 4 | 3 |
| KITTI-V2/SUPPORTED | SUBPIX | 15 | 4 | 30 | 4 | 1.000 | 0.225 | 1.000 | 0.346 | 4 | 3 |
| KITTI-V2/pedestrian_appearance/ALL | BASE | 5 | 0 | 13 | 0 | None | 0.055 | None | 0.077 | 0 | 0 |
| KITTI-V2/pedestrian_appearance/ALL | INTEGER | 5 | 0 | 13 | 0 | None | 0.058 | None | 0.077 | 0 | 0 |
| KITTI-V2/pedestrian_appearance/ALL | SUBPIX | 5 | 0 | 13 | 0 | None | 0.058 | None | 0.077 | 0 | 0 |
| KITTI-V2/pedestrian_appearance/SUPPORTED | BASE | 2 | 0 | 5 | 0 | None | 0.100 | None | 0.200 | 0 | 0 |
| KITTI-V2/pedestrian_appearance/SUPPORTED | INTEGER | 2 | 0 | 5 | 0 | None | 0.107 | None | 0.200 | 0 | 0 |
| KITTI-V2/pedestrian_appearance/SUPPORTED | SUBPIX | 2 | 0 | 5 | 0 | None | 0.107 | None | 0.200 | 0 | 0 |
| KITTI-V2/vehicle_appearance/ALL | BASE | 15 | 9 | 70 | 13 | 0.864 | 0.290 | 1.000 | 0.474 | 11 | 8 |
| KITTI-V2/vehicle_appearance/ALL | INTEGER | 15 | 9 | 70 | 13 | 0.864 | 0.287 | 1.000 | 0.474 | 11 | 8 |
| KITTI-V2/vehicle_appearance/ALL | SUBPIX | 15 | 9 | 70 | 13 | 0.864 | 0.288 | 1.000 | 0.474 | 11 | 8 |
| KITTI-V2/vehicle_appearance/SUPPORTED | BASE | 13 | 4 | 25 | 4 | 1.000 | 0.255 | 1.000 | 0.381 | 4 | 3 |
| KITTI-V2/vehicle_appearance/SUPPORTED | INTEGER | 13 | 4 | 25 | 4 | 1.000 | 0.246 | 1.000 | 0.381 | 4 | 3 |
| KITTI-V2/vehicle_appearance/SUPPORTED | SUBPIX | 13 | 4 | 25 | 4 | 1.000 | 0.249 | 1.000 | 0.381 | 4 | 3 |
| SportsMOT/ALL | BASE | 18 | 18 | 175 | 59 | 0.893 | 0.224 | 1.000 | 0.440 | 45 | 49 |
| SportsMOT/ALL | INTEGER | 18 | 18 | 175 | 59 | 0.893 | 0.224 | 1.000 | 0.440 | 45 | 49 |
| SportsMOT/ALL | SUBPIX | 18 | 18 | 175 | 59 | 0.893 | 0.224 | 1.000 | 0.431 | 45 | 49 |
| SportsMOT/SUPPORTED | BASE | 6 | 0 | 6 | 2 | None | 0.198 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/SUPPORTED | INTEGER | 6 | 0 | 6 | 2 | None | 0.210 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/SUPPORTED | SUBPIX | 6 | 0 | 6 | 2 | None | 0.187 | 1.000 | 0.250 | 1 | 1 |
| SportsMOT/clothing/ALL | BASE | 12 | 12 | 116 | 53 | 0.935 | 0.179 | 1.000 | 0.413 | 42 | 47 |
| SportsMOT/clothing/ALL | INTEGER | 12 | 12 | 116 | 53 | 0.935 | 0.179 | 1.000 | 0.413 | 42 | 47 |
| SportsMOT/clothing/ALL | SUBPIX | 12 | 12 | 116 | 53 | 0.935 | 0.178 | 1.000 | 0.397 | 42 | 47 |
| SportsMOT/clothing/SUPPORTED | BASE | 3 | 0 | 3 | 1 | None | 0.098 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/clothing/SUPPORTED | INTEGER | 3 | 0 | 3 | 1 | None | 0.121 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/clothing/SUPPORTED | SUBPIX | 3 | 0 | 3 | 1 | None | 0.076 | 1.000 | 0.000 | 1 | 1 |
| SportsMOT/role/ALL | BASE | 6 | 6 | 59 | 6 | 0.808 | 0.313 | 1.000 | 0.472 | 3 | 2 |
| SportsMOT/role/ALL | INTEGER | 6 | 6 | 59 | 6 | 0.808 | 0.313 | 1.000 | 0.472 | 3 | 2 |
| SportsMOT/role/ALL | SUBPIX | 6 | 6 | 59 | 6 | 0.808 | 0.313 | 1.000 | 0.472 | 3 | 2 |
| SportsMOT/role/SUPPORTED | BASE | 3 | 0 | 3 | 1 | None | 0.299 | 1.000 | 0.500 | 0 | 0 |
| SportsMOT/role/SUPPORTED | INTEGER | 3 | 0 | 3 | 1 | None | 0.298 | 1.000 | 0.500 | 0 | 0 |
| SportsMOT/role/SUPPORTED | SUBPIX | 3 | 0 | 3 | 1 | None | 0.298 | 1.000 | 0.500 | 0 | 0 |
| SportsMOT/v_00HRwkvvjtQ_c001/ALL | BASE | 6 | 6 | 57 | 29 | 0.870 | 0.313 | 1.000 | 0.786 | 22 | 29 |
| SportsMOT/v_00HRwkvvjtQ_c001/ALL | INTEGER | 6 | 6 | 57 | 29 | 0.870 | 0.313 | 1.000 | 0.786 | 22 | 29 |
| SportsMOT/v_00HRwkvvjtQ_c001/ALL | SUBPIX | 6 | 6 | 57 | 29 | 0.870 | 0.313 | 1.000 | 0.786 | 22 | 29 |
| SportsMOT/v_0kUtTtmLaJA_c004/ALL | BASE | 12 | 12 | 118 | 30 | 0.904 | 0.181 | 1.000 | 0.330 | 23 | 20 |
| SportsMOT/v_0kUtTtmLaJA_c004/ALL | INTEGER | 12 | 12 | 118 | 30 | 0.904 | 0.181 | 1.000 | 0.330 | 23 | 20 |
| SportsMOT/v_0kUtTtmLaJA_c004/ALL | SUBPIX | 12 | 12 | 118 | 30 | 0.904 | 0.180 | 1.000 | 0.318 | 23 | 20 |
| SportsMOT/v_0kUtTtmLaJA_c004/SUPPORTED | BASE | 6 | 0 | 6 | 2 | None | 0.198 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/v_0kUtTtmLaJA_c004/SUPPORTED | INTEGER | 6 | 0 | 6 | 2 | None | 0.210 | 1.000 | 0.500 | 1 | 1 |
| SportsMOT/v_0kUtTtmLaJA_c004/SUPPORTED | SUBPIX | 6 | 0 | 6 | 2 | None | 0.187 | 1.000 | 0.250 | 1 | 1 |

| 录像 | GPU | 支持 | 候选 | 重建秒 | 总秒 | 峰值显存 GiB |
|---|---|---|---|---|---|---|
| dancetrack0004 | 0 | 0 | 19 | 0.798 | 27.050 | 4.187 |
| dancetrack0005 | 2 | 0 | 21 | 0.811 | 28.596 | 4.186 |
| 0005 | 3 | 12 | 20 | 0.388 | 30.135 | 4.437 |
| 0011 | 4 | 11 | 44 | 0.703 | 29.533 | 4.433 |
| 0013 | 5 | 5 | 13 | 0.287 | 27.476 | 4.183 |
| 0019 | 6 | 2 | 6 | 0.165 | 23.570 | 4.211 |
| v_00HRwkvvjtQ_c001 | 7 | 0 | 57 | 0.847 | 34.201 | 4.543 |
| v_0kUtTtmLaJA_c004 | 1 | 6 | 118 | 0.717 | 40.378 | 4.547 |

[预登记](face_causal_foveal_burst_20261204_PROTOCOL.md) · [完整成本及指标](face_causal_foveal_burst_20261204.json)
