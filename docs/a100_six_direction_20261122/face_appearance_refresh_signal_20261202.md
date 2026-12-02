# 当前像素能否发现外观记忆失效

| 方向 | 视频 | 有效复用候选 | 大漂移 | 信号 | AUROC | 前 10% 召回 |
|---|---|---|---|---|---|---|
| C1 | dancetrack0004 | 3819 | 382 | GEOMETRY | 0.695 | 0.209 |
| C1 | dancetrack0004 | 3819 | 382 | RGB | 0.882 | 0.490 |
| C1 | dancetrack0004 | 3819 | 382 | OVERLAP | 0.569 | 0.204 |
| C1 | dancetrack0004 | 3819 | 382 | JOINT | 0.807 | 0.335 |
| C2 | 0005 | 718 | 72 | GEOMETRY | 0.639 | 0.208 |
| C2 | 0005 | 718 | 72 | RGB | 0.866 | 0.472 |
| C2 | 0005 | 718 | 72 | OVERLAP | 0.558 | 0.194 |
| C2 | 0005 | 718 | 72 | JOINT | 0.829 | 0.417 |
| C3 | v_00HRwkvvjtQ_c001 | 10064 | 1007 | GEOMETRY | 0.716 | 0.213 |
| C3 | v_00HRwkvvjtQ_c001 | 10064 | 1007 | RGB | 0.833 | 0.356 |
| C3 | v_00HRwkvvjtQ_c001 | 10064 | 1007 | OVERLAP | 0.536 | 0.183 |
| C3 | v_00HRwkvvjtQ_c001 | 10064 | 1007 | JOINT | 0.781 | 0.271 |

三段共同筛查条件通过。各视频只分析原 EVENT 规则准备复用的候选。0 GPU、0 新教师、0 GT。 [事前口径](face_appearance_refresh_signal_20261202_PROTOCOL.md)
