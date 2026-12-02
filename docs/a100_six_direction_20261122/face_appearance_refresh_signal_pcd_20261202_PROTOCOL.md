# 用正式 PCD 外观重算变化信号

冻结 DINO 和正式 PCD 均有 768 维，但实际是不同表征。已知缩略 RGB 对 DINO 漂移有区分力，正式 PCD 的逐帧回放未在三域全部通过。固定原三段、EVENT 参考、10% 漂移定义、RGB/几何/邻框指标与 24×24 裁剪。只将漂移参照换为全量 FACE 读取的 PCD 句均值，核对观测顺序和封存 SHA。结果用于区分静态信号不足与动态参考选择，不选在线阈值。没有 GPU、新教师、GT 或新 RMOT 输出。 [DINO 信号](face_appearance_thumbnail_20261202.md) · [固定配额 PCD 回放](face_appearance_pixel_replay_20261202.md)
