# 跨录像学习候选证据，固定人数的全量检验

上轮实际教师的邻人像素抑制减少了误肯定，未能给身份排序带来稳定收益。此前把相对源分数在录像间校准改善了对下一次选择性教师答复的拟合，未稳定改善真实候选排序。本轮把冻结原判别对外的候选整段纳入可编辑范围，在相同实际问答历史中检验能否学习更具辨识性的新视觉证据。语言定位和候选轨迹先解耦再关联，外观与运动分别呈现并在短时读入。递归最小二乘用于可逆的解析累计。 [Long-RVOS](https://openaccess.thecvf.com/content/CVPR2026/papers/Liang_Long-RVOS_A_Comprehensive_Benchmark_for_Long-term_Referring_Video_Object_Segmentation_CVPR_2026_paper.pdf) · [Gao 等](https://openaccess.thecvf.com/content_CVPR_2020/papers/Gao_Recursive_Least-Squares_Estimator-Aided_Online_Learning_for_Visual_Tracking_CVPR_2020_paper.pdf)

完整 148 个方向–视频与 3,506 条表达，使用原 14,038 个冻结 Qwen3-VL-2B 付费软答及 43.660153 HOTA 父名单。各方向按原录像 ID 字典序，只有一个录像的全部剪辑处理完后，其问答统计才可用于下一录像。SportsMOT 中同一原录像的不同剪辑不互供学习。少于 32 条过去付费记录时保持父名单。输入为封存完整原 margin、当前物理跟踪框与前缀颜色特征，几何包括同帧相对水平位置、框比例、大小以及过去 0.5 秒内的同 ID 速度。采用此前公开的语义解析与保守部位颜色规则。每个候选及表达各 33 维，交互为同维的实体长宽、水平相对位置、短时动静与方向、亮度、框高和 3 部位 9 色乘积。固定岭系数 16。用过去真实教师概率减当前对应原生 sigmoid 分数的软残差学习增量，整段权重在录像开始时锁定。此前录像顺序、当帧分数及 RGB 特征均在不读 GT 的进程内处理。完整运行和独立截断前缀一致。

PARENT 原名单；SOURCE 只用原概率；ADDITIVE 单独拟合相同主效应；INTERACTION 加入交互；HALF 等权混合主效应模型与交互模型；SHAM 仅把已拟合的交互残差错绑到当帧循环排列的 ID。FEEDBACK 也混合两者，以同一录像严格早于当前帧、第一次问该物理 ID 和句子的真实答复，用岭 Brier 权重 (0.5+Σ(full−add)(y−add))/(1+Σ(full−add)²)，截到 [0,1]。每个本片段反馈只影响后续帧，不提高同次答复的权重。重放原问答地址；老师的答复仅用于已声明的权重和录像间学习。每帧每句至多一次名单交换，按最大分差，必须超出 0.10 概率差。保留截至该帧已核验的自身句–轨迹，且人数固定。所有概率截到 [0,1]。冻结源 margin 为负的身份也可进入名单。选择同帧并列取较小 ID。

全部名单与版本 SHA 封存后，独立运行官方 TrackEval 和 19 阈值 TP 加权复算。Dance/Sports 按真实录像聚类做配对 bootstrap 2000 次、seed 0，单方向 KITTI 只给点值。另核对名单外提名新增和丢失的真匹配，及其中冻结原分非正的真匹配。按真实付费答复的预测误差只衡量预报和校准。FEEDBACK 六方向等权相对 PARENT 平均至少 +0.30 HOTA、至少四向提高、相对 PARENT、SOURCE、ADDITIVE 和 SHAM 的配对宏区间下界均为正，且点估计超过 HALF，才把规则带到新等物理费用的实问策略。原问题成本照计，本轮无 GPU 新前向、无新增教师，与端到端冷启动秒数分开。所有数据为开发集。
