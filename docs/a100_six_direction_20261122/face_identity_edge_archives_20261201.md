# 复现与 NAS 归档

A800 工作区为 `/data3/user/FlexHook-TTA-A800`。新研究的运行根目录为 `a100_runs/visual_classical_20261121/six_direction_20261122/face_identity_edge_20261201`，每个归档保留仓库相对路径。

| 内容 | 逐文件核对数 | 压缩字节 | SHA256 与 NAS 路径 |
|---|---:|---:|---|
| 预注册与 CPU 契约 | 4 | 1,070,915 | [校验收据](face_edge_protocol_NAS_20261201.json) |
| 上界、参照程序与研究记录 | 7 | 1,166,617 | [校验收据](face_edge_bounds_code_NAS_20261201.json) |
| 全部 148 单元学生 PCD 输入 | 595 | 2,654,465,691 | [校验收据](face_edge_student_features_NAS_20261201.json) |
| 完整原选题预测、教师批与引用 | 4,952 | 54,960,199 | [校验收据](face_edge_pcd148_NAS_20261201.json) |
| 先导 EDGE 原始测量、预测与官方结果 | 16,970 | 246,876,871 | [校验收据](face_edge_active40_NAS_20261201.json) |
| 完整 RSI 原始测量、预测与官方结果 | 31,164 | 494,633,086 | [校验收据](face_edge_rsi148_NAS_20261201.json) |
| 888 项等人数预测与 60 项配对回放 | 30,839 | 659,788,793 | [校验收据](face_edge_matched148_NAS_20261201.json) |
| 后继共同观察、真实见证人、GPU 日志与报告 | 1,163 | 1,660,014 | [校验收据](face_edge_auditors_NAS_20261201.json) |

8 个快照共完成 85,694 次归档内文件核对。同一代码文件在不同里程碑可能重复计入。每份快照另核对完整归档 SHA256。

早先 16 个 PCD 单元由 PARENT 收据引用之前的边界观察原始流，借用流的实际批路径记录在 `reference` 或 `borrowed`。对应历史快照为 `face_boundary_witness_paid` 和 `face_directed_final`，保留原路径可直接复用。[先前原始流归档](face_boundary_witness_paid_NAS_20261201.json)

在项目的 teacher-p1 环境中，`scripts.a800_face_identity_edge` 的 reference、panel、full 分别生成合规参照、先导及完整主动流；`scripts.a800_face_identity_edge_full` 的 project、report 进行严格回放与正式评测。生成必须先有封存数据，官方评测及独立归因在封存之后。完整研究叙述和限制见[总报告](face_identity_edge_findings_20261201.md)。
