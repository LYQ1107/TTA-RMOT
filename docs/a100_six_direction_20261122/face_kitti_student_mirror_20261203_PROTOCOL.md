# KITTI 同帧镜像下的专用模型方位排序

完整四视频的语义成分分解在同人数下未超过等幅收缩。新的输入证据来自专用模型的等价观察。参照语言和图像同翻转的视觉定位研究，在不追加 Qwen 的条件下，检验镜像前后的专用模型能否帮助识别原名单边界。此前 Qwen 镜像对照对同人数检索未产生稳定收益，本次只检验冻结 FlexHook 的分数。实验在 C2/C5 共八个完整 KITTI DEV 单元执行，各方向仍评估 862 条表达。 [Augment the Pairs](https://openaccess.thecvf.com/content/WACV2024/html/Yi_Augment_the_Pairs_Semantics-Preserving_Image-Caption_Pair_Augmentation_for_Grounding-Based_Vision_WACV_2024_paper.html)

- 只对已知类别、存在唯一明确画面左／右、没有相对主体或运动方向歧义的表达生成额外 margin。水平翻转原图、过去四帧的 MOT 框与采样网格里的 x，再把一句中唯一的 left/right 互换。ID、帧号和官方输出框不动。模型保持原 checkpoint、原 FP32 管线及官方 tokenizer。IMAGE_ONLY 使用同一镜像图和原句，作为等像素负对照。同一候选位置和已见历史，两个词表批大小相同。固定在原图前三个 MOT 可见时刻位置（首、中、尾）复核原生重放的 margin。记录原分漂移，不把它混入变化归因。
- 各句只允许当前帧内、正确画面半区且类别一致的两个成员交换，保持原生人数。已付费位置按原锁保护。按物理 ID 解并列。GT 和未来帧不进生成。原名册内外分别找最高榜外与最低榜内；只有分数严格反超才换人。BASE 不变，RAW 用原分秩加 .5 倍原成员，MIRROR 和 IMAGE_ONLY 各用同一个原分秩与对应新分秩等权平均加 .5 原成员。MATCH_RAW 在 MIRROR 换人的帧句以相等次数换原分最优的一对。所有臂输出和因果前缀逐帧封存，再执行官方 TrackEval。
- 原正式每方向 5,228 个 Qwen 答复和视觉 token 不变。记录额外冻结源的像素帧、候选–表达数、GPU 秒、墙钟和峰值；原图核对成本单列。这是专用模型的组件干预。若晋级，再验证完整冷启动能否保持同时间或更低付费。
- 进入更广范围的条件为，两向 MIRROR 相对 BASE 各至少 +.15 HOTA，且同时胜过 RAW、IMAGE_ONLY、MATCH_RAW。报告方向、物理视频、方位及对象切面、交换真匹配变化及生成打开审计。未通过保留原六向结果。
