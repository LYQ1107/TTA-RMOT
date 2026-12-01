# 当教师的一致性偏离 GT，回答对眼前这个物体有多敏感

固定探针。每个方向–视频按时间顺序取首次同一物理 ID 换句复核且该帧至少有第二个候选的付款。对这条新句与同一 ID 最近更早帧问过的一条句子作两项独立判断；同帧多个更早问题以 query_id 排序。另选当前源模型在新句上排名最高的不同候选，并列取小 ID。选择只读历史问答元数据、当前 MOT 与当前源 margin。

每个物理人用 320 方形、margin .2 的原始 YesTrack 单框，提示含该人真实的归一化中心；对照图用该裁剪的逐通道均值铺满同面积，保留提示、坐标、低频颜色和 token 数。每个单元最多八个真实判断（两人 × 两句 × 两图），四个一批；保留 raw logits、每张图和提示的哈希、成本。每次只处理当前帧。保留原/对照均值图的全部结果。空白替代会改变图像分布，它只能诊断回答对空间结构的依赖。设计参考[2026 CVPR 视觉证据敏感性研究](https://openaccess.thecvf.com/content/CVPR2026/html/Hou_VES-RFT_Rewarding_Visual_Evidence_Sensitivity_to_Mitigate_Hallucinations_in_Large_CVPR_2026_paper.html)。

生成封存以后，用完整帧的官方候选及独立 GT 一对一匹配。逐方向报告：原图回答准确率与 Brier、均值图的回答正确率与 Brier、固定对比分数 sigmoid(L_raw − L_mean) 的相同指标，L 为原始 Yes–No logit 差。另报同句两人确实一正一负时选人准确率（同分半分）；候选正确率按轨迹–表达单元平均。对比能否区分原教师的正确/错误以 sign(L_raw)×(L_raw−L_mean) 的 AUROC 描述，并列原信心 |L_raw|。结果只解释已观察范围。
