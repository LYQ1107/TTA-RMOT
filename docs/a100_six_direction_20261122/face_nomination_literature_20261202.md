# 文献复盘与下一轮候选提名检验

2026-12-02，TTA-RMOT 路线 1。六方向最好的可部署读出为 43.6602 HOTA，相对同逻辑调用最强对照 +5.0790，低于最强满预算对照 1.2647。最新像素颜色臂为 42.8375。颜色规则的改动并集每个方向最多触及 0.69% 的可匹配漏选。该并集内按真值修正成员错误后为 44.8049，这个诊断依赖真值且只覆盖观察到的改动范围。另一次 KITTI 核验发现，原名单可匹配漏选中的 87.08% / 87.12% 来自从未被问过的句子–轨迹对。以上都是已经查看的开发结果。 [颜色官方结果](face_colour_constancy_20261202.md) · [固定范围事后诊断](face_colour_constancy_20261202_oracle.md) · [KITTI 同址核验](face_kitti_scene_roi_stream_20261202.md)

## 原文与项目对应关系

| 原文 | 原文的处理方式 | 适用于冻结少调用协议的检验 |
|---|---|---|
| [COAL，IJCAI 2026](https://ijcai.org/proceedings/2026/141) | 从外部视觉模型增加物体观测，使用大语言模型构造反事实属性难负例，训练多流对齐。报告的是 Refer-KITTI/V2 有监督实验。 | 使用现有候选中真实的同类近邻作为对照，保持原句、原场景与原物理 ID。记录可区分属性、属性不可见与两人同时符合三种条件。在离线负对照中交换两条身份的视觉证据，检验提名是否依赖正确绑定。 |
| [PropVG，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/papers/Dai_PropVG_End-to-End_Proposal-Driven_Visual_Grounding_with_Multi-Granularity_Discrimination_ICCV_2025_paper.pdf) | 先生成前景提议，再用句子和词级对比匹配重评，另处理无目标输入。使用带监督的端到端训练。 | 先在原 MOT 中独立提名未核验轨迹，再由冻结教师验证全句。提名允许负源 margin，也保留空集和多目标。新增支持范围、候选排序以及输出人数分别测量。 |
| [Dual-level Adaptation for MOT，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Guo_Dual-level_Adaptation_for_Multi-Object_Tracking_Building_Test-Time_Calibration_from_Experience_CVPR_2026_paper.pdf) | 用最近目标组成短时记忆，由较早的测试视频经验校准当前预测。研究对象是 MOT 关联，未验证语言匹配。 | 快状态只保留当前物理身份的可见性与既有证据。慢状态只根据先做预测、后来实际取得的独立核验更新提名权重。Sports 同一原录像的不同剪辑不互相提供校准信号，评测仍按原录像聚类。 |
| [DeRVOS，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Cheng_DeRVOS_Decoupling_Consistent_Trajectory_Generation_and_Multimodal_Understanding_for_Referring_CVPR_2026_paper.pdf) | 分离一致轨迹生成与多模态理解，在轨迹层用运动语义做匹配。论文采用预训练分割与融合模型，任务是视频分割。 | 沿原 MOT ID 累积短时相对几何和前景观测。遮挡时可推迟核验，累计证据不能覆盖此前已发布的帧。原 MOT 的 ID、框和帧号保持固定。 |

## 第一项可证伪的问题

在原调用时钟和真实渲染费用固定时，**没有冻结源正分门槛的独立物理提名，能否增加付费槽的真匹配机会，并覆盖父方法未选中的句子–轨迹对？** 先做 CPU 提名封存，比较旧地址、等候选池的源排序、物理提名、同帧身份错配四套。物理提名只借用已经提取的颜色、运动或场地几何，根据该句明确可观测的词选择证据。证据不足时沿用旧地址。核算每次改问捐掉的原槽价值、从未问过的真匹配、重复轨迹上的边际覆盖，并单列 KITTI 行人/车、Sports 队伍/专项角色、Dance 有目标/空句。GT 只在提名全部封存后的独立脚本审计。

这项检验先测可接触到的真漏选。通过后才有依据购买实际回答，再比较固定提名与因果递归提名，并用同人数的双向对照区分人数和排序收益。以人类视觉为启发的周边提名与中央凹核验决定取什么图，原关系核负责把局部证据和真实干扰者绑定，下一次独立核验才可反馈给提名策略。前次已证明：只在既有竞争者之间换提示、只扩大全景 Yes 人数、把像素稳定性用作删选、以及仅提高对同一教师的 Brier，都曾与官方跟踪收益脱钩。本计划目前没有新增提名或教师结果。
