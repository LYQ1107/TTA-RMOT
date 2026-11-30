# 数量审计能提供多少独立于模型的信号

在看到封存特征版 C4 的双向数量匹配缺口后，固定以下 CPU 可行性诊断。仅使用 search_feasibility 已封存的无 GT 候选列表，核对 SHA；不调用教师。六个跨域源模型按原组合，CROP / CLIP / FRAMEBOX 三个已封存教师表全部报告。一个单元为一个视频帧中的一句表达。目标量为该列表全部冻结教师软认可概率之和。

用源模型 sigmoid(margin) 作为核验前的概率预报。对简单随机不放回的 m=1、2、4 个付费候选（按 N 截断），比较源模型直接求和、样本教师均值乘以 N、模型总和加 N 倍抽到的教师减模型平均残差。按有限总体的精确方差枚举其期望平方误差，跨列表等权汇总 RMSE；m=1 另完整枚举绝对误差和残差校正后落在 [0,N] 外的概率。估计量保留原值。没有真实 GT 数量或 HOTA 进入该检验，给每个帧–句子都问 m 次也超出现行视频预算。目的仅是辨别独立教师抽查的方差，以及源模型是否可充当有效的控制变量。按已记录的同批回答条件评价；未来重采样若改变同批成员需重新固定有效的核验协议。[Active Statistical Inference](https://proceedings.mlr.press/v235/zrnic24a.html) · [Robust Sampling for Active Statistical Inference](https://proceedings.nips.cc/paper_files/paper/2025/hash/6389470564214983604d1ac81631c2c5-Abstract-Conference.html)
