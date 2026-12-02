# 原 DINO 前端按当前批形状重放

三段原图计时表明，F25 共同前端占 60.3%–88.2%，Dance 和 SportsMOT 的每帧 DINO 前向约分别 24、48 秒。50 个 Dance 单元中，按历史几何复用只能保持 6 个单元逐行一致。先保留每个原候选的当帧视觉。对固定 batch shape 原样提交冻结 CUDA 核，避免反复由 Python 派发。 [PyTorch CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda) · [NVIDIA Ampere 上的启动开销](https://developer.nvidia.com/blog/constant-time-launch-for-straight-line-cuda-graphs-and-other-performance-enhancements)

- 三段原计时视频 C1/0004、C2/0005、C3/v_00HRwkvvjtQ_c001。EAGER 和 GRAPH 一律读取原图，保留同一原 DINO 权重、裁剪、FP32、每一帧内原 32 上限的候选分批。遇到不超过 16 的真实当前批大小首次记录图，暖机使用当前输入，超过 16 照常运行 eager。不补齐、不跨帧拼批、不读未来图像。
- 三个视频用 A800 GPU 2、7、4。同视频同卡独立进程重开、正常共享已登记的八卡训练负载。C2 反向执行。报告包含独立进程墙钟、捕获和所有前向、峰值显存、同卡快照。候选和特征文件分别逐项核对上一轮封存的 SHA256。晋级为可替换前端的条件是全三视频文件逐位一致、总墙钟不回退；单次收益仅用于决定是否再做复测。
- 这一轮不运行 Qwen、不训练、不读目标 GT。仅为原图完整比较的前端部件实测。
