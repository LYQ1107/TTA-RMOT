# Dance 同场身份的成对排序记忆

在固定对照人数时，H100 主方法有 959–1,276 次额外相邻真匹配选择中断。48.7%–57.9% 的差异位于无遮挡且没有刚从短断帧返回的切面。四组比较中，短断帧后的主法独有真匹配均多于对照独有。优先处理同场连续排序，同时保留 H100 原生名单。

- 观察单元为同时可见的两个固定 MOT 身份。每帧输入是 H100 封存排序。两者逐帧共现时，成对排序方向用一秒半衰期平滑；任一身份断帧即清除该对记忆。每个候选以当前同场所有对的平均方向为新分值，并列取 H100 顺序。
- SCALAR 对照沿用逐轨分位值，同样增加一秒滤波。PAIR 使用成对记忆。PAIR_QUALITY 将新观测权再乘以两者较小的可见面积代理，下限 0.25，代理从底边更低的同帧框最大覆盖比例得到。首次同时出现时直接使用当前证据。连续身份锚和遮挡降权分别参考近期长时指代与遮挡感知跟踪。 [AR2-4FV](https://openaccess.thecvf.com/content/CVPR2026/papers/Yan_AR2-4FV_Anchored_Referring_and_Re-identification_for_Long-Term_Grounding_in_Fixed-View_CVPR_2026_paper.pdf) · [Occlusion-Aware SORT](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Occlusion-Aware_SORT_Observing_Occlusion_for_Robust_Multi-Object_Tracking_CVPR_2026_paper.html)
- 两向各 25 个 DEV 视频，三个读出用同一规则处理主方法、同提示软蒸馏及池化。各自原生名单逐行不变，排序不消费对方人数。先封存再独立官方 TrackEval，连同既有 H100 同时报。GPU 与新教师用量为零。
- 新读出需在四种固定对照人数比较中同时超过 H100 和 SCALAR，且替换后两向两种对照的双向固定人数优势全为正，方进入在线复核。报告逐格视频成对区间（2,000 次、seed 0）。本试验只检验排序。
