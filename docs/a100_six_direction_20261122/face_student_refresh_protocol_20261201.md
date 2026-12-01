# 是否值得把昂贵的学生刷新也纳入注视预算

三个固定视频的原图到冻结 FlexHook 特征耗时为 151.4、477.2、175.5 秒。普通问答预算的减半只节省其中的教师与适配时间。先做一个小型诊断，验证跳过部分学生刷新是否有实际加速空间，上游输入仍为原图和官方候选。时间规律的灵感来自利用视频时序冗余按变化执行运算的 Eventful Transformers，以及已有流式 VLM 对重复输入计算与记忆成本的区分。本文的单位为物理轨迹上的学生打分帧，两篇工作的模型及指标均未移植。[Eventful Transformers，ICCV](https://openaccess.thecvf.com/content/ICCV2023/html/Dutson_Eventful_Transformers_Leveraging_Temporal_Redundancy_in_Vision_Transformers_ICCV_2023_paper.html) · [StreamingTOM，CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Chen_StreamingTOM_Streaming_Token_Compression_for_Efficient_Video_Understanding_CVPR_2026_paper.html)

对 C1/dancetrack0004、C2/0005、C3/v_00HRwkvvjtQ_c001 重跑源 checkpoint。遇到任意新出现或缺帧后重现的物理 ID、首帧、或距最近一次刷新已达四个有候选的时刻，都刷新整个当前帧。其余时刻仅沿同一连续 ID 传递上次学生 margin。刷新时由官方 FlexHook 读取需要的因果图像历史，记录真实 backbone 调用和耗时；跳帧数与加速比分开报告。比较完整原图导出的 margin>0 与稀疏刷新后 margin>0 的官方 HOTA、DetA、AssA、IDF1、逐行差异与含加载墙钟。两次在同一物理 GPU 上测量，记录共享负载；源阶段不调用教师。先封存预测。该测试只判断昂贵学生编码器的时间冗余和精度代价。若再研究递归选点，需与此固定刷新对照在实际刷新数和教师预算上匹配。
