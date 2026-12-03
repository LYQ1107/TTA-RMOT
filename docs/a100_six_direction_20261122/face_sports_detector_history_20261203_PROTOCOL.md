# SportsMOT 官方检测置信的因果排序诊断

检验官方 tracker 的第七列与同轨迹置信历史，能否修复 C3、C4 在强双视野对照人数下的排序缺口。沿用全 45 视频、466 表达、SportsMOT v4 与上一轮 F25 的封存模型分数、付费证据、人数和官方 TrackEval。只修改预先定义的 105 条泛称中的未锁定观测。两种排序器都接收相同信号，并分别交换人数。其他表达逐位保持原输出。

- MAX 复用相邻帧保留奖励，作为零新增信息参照。
- CURRENT 将官方置信度在当前帧转成中位秩，加给 MAX，权重固定 0.5。
- RECURSIVE 同时使用当前置信秩和此前沿轨迹按 0.75 衰减的置信秩。两流的凸权重以预测下一帧的置信秩为可观测目标。反馈只从已经到达的帧积累，拟合时排除被排序轨迹自己的反馈。采用 [0, 1] 的约束平方损失闭式解，并加权重为 1、中心为 0.5 的先验。轨迹间断后重置短时历史。延迟反馈监督的是观测质量。
- SHUFFLED 将同帧 RECURSIVE 信号按轨迹 ID 循环错配。使用相同的权重、保留奖励和人数。

生成阶段只读官方 MOT 和封存预测；不新增教师、模型前向或 GPU 训练。每个视频截断到中点重放，要求前缀输出逐位相等。锁定成员、每帧逐表达人数、非泛称输出逐位不变。封存全部预测再运行官评。完整结果同时报告全表达及泛称 HOTA、DetA、AssA，按 13 个原始视频来源聚类 bootstrap（2000 次，seed 0）。

RECURSIVE 进入下一轮的条件是在 C3 和 C4 的强对照人数下同时超过 MAX、CURRENT、SHUFFLED 和同证据的双视野 pooled 排序，并在反向固定人数上不落后。其余结果作为工程和研究诊断。方法灵感来自 ByteTrack 对检测置信和轨迹相似性的分用，以及在线跟踪的轨迹优先匹配。

[ByteTrack](https://arxiv.org/abs/2110.06864) · [Focusing on Tracks for Online Multi-Object Tracking](https://openaccess.thecvf.com/content/CVPR2025/html/Shim_Focusing_on_Tracks_for_Online_Multi-Object_Tracking_CVPR_2025_paper.html)
