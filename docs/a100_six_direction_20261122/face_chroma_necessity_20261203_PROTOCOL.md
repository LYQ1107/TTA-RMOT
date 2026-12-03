# 原视野中颜色证据的必要性检验

在已有背景降色和答词实验后登记。沿用 685 个持续可见地址的图像和生产问题。仅纳入整词匹配单一彩色词（红、橙、黄、绿、蓝、紫、粉）的表达。有明确上装、下装或车身对应关系时，仅在该部分的中心区域操作，歧义表达保持原档但不计入颜色试验。候选选择、编辑和封存都不读 GT。

三臂仅修改原中央凹画面的像素。FULL 保留原图。NAMED 将目标区域内属于所需色相的部分像素变成同亮度灰色。SHAM 对同部位的其它高饱和色相作同样操作。每个亮度和饱和度分箱内，两臂编辑像素数量相等。像素按距区域中心从近到远选择，最多编辑两臂分别 20% 的区域，至少达到 2% 才纳入。高饱和固定为 HSV 饱和度≥0.20；亮度和饱和度使用 256 档中的八个等宽分箱。其它像素、两臂周边画面、时钟、原始话语和原回答词均保留。颜色干预只用于估计本模型依赖程度，真实候选标签始终指原输入。

每臂每地址实际一次冻结 Qwen 前向，A800 同一卡同一批，顺序由无 GT 视频哈希与批次轮换。每地址核对视觉 token、过往图像及提示哈希、因果前缀与参数 SHA。只有在回答封存后才读取独立的一对一候选 GT。

主读出是 SHAM−NAMED 的软肯定差。集中报告 FULL p≥0.8 下真肯定和误肯定的差异、覆盖分母、差分与纯像素所需色相占比区分真假的 AUROC，并以 FULL 软分数为参照。失去图像必要性不等于误匹配。以录像配对重抽 2,000 次（KITTI 点值）。只在 KITTI 和 SportsMOT 两者高信样本均有至少 12 真、12 假、真假均值差至少 0.05，且 SportsMOT 录像重抽下界为正时，才将颜色依赖性作为发起后续等费改进的证据。保留边界例和覆盖不足的方向。此步骤评估颜色证据，正式 HOTA 按既有整集官评。

[DiG: Differential Grounding](https://openaccess.thecvf.com/content/CVPR2026/papers/Tao_DiG_Differential_Grounding_for_Enhancing_Fine-Grained_Perception_in_Multimodal_Large_CVPR_2026_paper.pdf) · [VLM Reality Check](https://openaccess.thecvf.com/content/CVPR2026W/DataMFM/html/Sar_VLM_Reality_Check_A_Causal_Counterfactual_Benchmark_for_Diagnosing_Cognitive_CVPRW_2026_paper.html)
