# 全量见证种子生成恢复记录

首轮处理了 148 个方向–视频、3,506 条表达和 14,038 个原槽，1,150 个候选种子时刻全部保留原问题。审计追踪到一个字段冲突。种子分配器原本把实际语义路由写入父类用于存放当帧临时决策的 `routes`。父类执行 `choose()` 时清空了该字段，导致全部新址被排除。

首轮原始账本仍在 `a100_runs/visual_classical_20261121/six_direction_20261122/face_active_witness_full_20261203/seed_master.json`，SHA256 为 `c53190456d2ca2ab6645155bde62b589a940267058cb901088a68426fea69d4a`。首轮未进入 GT 评测。

分配器现单独保存种子的语义路由。CPU 回归覆盖父类清空临时字段后，同路由、不同路由和不同视图的三个分支。修复后的全量账本使用独立的 `face_active_witness_full_routefield_20261203` 目录。Dance C1/dancetrack0004、KITTI C2/0005、SportsMOT C3/v_00HRwkvvjtQ_c001 分别取得 6、16、3 个冻结教师的新址答复。三个预测前缀均逐项等价，生成阶段目标 GT 打开次数为 0。烟测的外层命令原以字符串读取返回路径并在写额外汇总前退出。逐单元的 SHA 收据已落盘，新答前向自身检查权重 SHA，调度器逐项验证后接受这三个已封存单元。

[全量登记](face_active_witness_full_20261203_PROTOCOL.md)
