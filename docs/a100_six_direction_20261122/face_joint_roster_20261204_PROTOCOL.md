# 同一四张原图的联合名单后验

在 KITTI C2/C5 的八个完整单元、1,724 条表达上，保持 DOUBLE_CLEAN 的 642 个位置、原帧、两对象、每对象周边及中央凹真图和八条查询。先前四选一使用拼接图且存在位置偏差。本次保留两个候选共四张独立图的原分辨率及各自因果尾迹，对照同像素的两次独立 Yes/No，从而把问法和融合机制的贡献同感知变化分开。 [四态旧对照](face_pair_compact_report_20261201.md) · [同像素独立读出](face_double_clean_20261204.md)

- 联合提示只输出四类之一：两者皆不匹配、仅第一个、仅第二个、两者皆匹配。槽位按时间顺序编号，图像对象顺序逐槽交替，字母与类别每两槽循环一次。把概率恢复到物理候选顺序，同一 slot 不为换位或换码多花一次预算，分组报告残余位置与字母偏差。Qwen checkpoint 封存完全相同。四张真实图哈希必须与对应已封存图相同，验证 packed 与独立标准前向差。每槽预算为 256 视觉 token，一批八问题。联合方案用实际语言 token 报告与原独立读取的差额。
- 合并保留槽时沿用原付费视觉答复；移动槽的原遮挡分支不进入任何新预测。JOINT_NATIVE 用完整四态边际按原 .90／.10 阈值和现有因果寿命读出。JOINT_FIXED 保留公共底座每帧每句人数。JOINT_RANK 在 JOINT_FIXED 基础上仅在两对象正好入选一个，恰好一方匹配的后验总和至少 .5，且两单边概率达到 2:1 时，用条件排序尝试改本帧，保护独立根，完全保持人数。每个视频前半段独立复演。
- OLD、DOUBLE_NATIVE、DOUBLE_FIXED、DOUBLE_RANK 沿用对应冻结记录为对照；BASE 相同。只有两方向 JOINT_NATIVE 同时胜过 OLD 和 DOUBLE_NATIVE、且 JOINT_RANK 同时胜过 OLD_FIXED 和 DOUBLE_RANK 才将改法作为下一轮正证据。完整预测封存后，用官方 TrackEval 和固定匹配计算真值四态准确率、边际 Brier、真假相异排序、实际换位后真增真减。比较四态时独立对照以两 Bernoulli 的乘积构造四类。训练、额外模型、未来帧和生成 GT 打开均为零，官评精确复算。
- 背景研究表明多图顺序和答案字母本身可影响模型。这里用成组的槽位位置和字母分配消除固定映射带来的混淆，保留所有分层结果。 [多图位置偏差](https://openaccess.thecvf.com/content/CVPR2025/html/Tian_Identifying_and_Mitigating_Position_Bias_of_Multi-Image_Vision-Language_Models_CVPR_2025_paper.html) · [多选题字母偏差](https://proceedings.iclr.cc/paper_files/paper/2024/file/54dd9e0cff6d9214e20d97eb2a3bae49-Paper-Conference.pdf)
