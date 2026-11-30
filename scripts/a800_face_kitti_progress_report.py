"""Publish the strict-prefix experiments with coverage, provenance and weak results intact."""
from pathlib import Path
from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from scripts.a800_face_kitti_prefix_confirmation import PUBLIC,OUT,VIDEOS,read
from scripts.a800_face_matched_visual_control import OUT as VISUAL
from scripts.a800_face_causal_uniform_kd import OUT as CAUSAL
from scripts.a800_face_prefix_count_controls import OUT as COUNTS
from scripts.a800_face_prefix_pooling import OUT as POOL
from scripts.a800_face_kitti_kd_controls import DEST as FIXED
from scripts.a800_face_uniform_forecast_audit import OUT as PROBE


def document():
    k=read(PUBLIC/'face_kitti_prefix_confirmation_20261130.json')
    h=read(PUBLIC/'face_kitti_prefix_historical_KD_20261130.json')
    visual=read(PUBLIC/'face_matched_visual_interface_20261130.json')
    causal=read(PUBLIC/'face_causal_uniform_kd_20261130.json')
    category=read(PUBLIC/'face_kitti_prefix_categories_20261130.json')['results']
    pooling=read(PUBLIC/'face_prefix_pooling_20261130.json')
    forecast=read(PUBLIC/'face_uniform_prequential_audit_20261130.json')['results']
    histcounts=read(PUBLIC/'face_historical_prefix_count_controls_20261130.json')['differences']
    causalcounts=read(PUBLIC/'face_causal_prefix_count_controls_20261130.json')['differences']
    lines=['# 严格前缀 RMOT：KITTI 四视频确认与两套强对照','',
           'C2 的 4 个官方验证视频、862 条表达全部完成。两种选题使用相同冻结 Qwen 和相同实际预算。主方案采用同价选题与直接绝对后验，此口径在额外三个视频上评测前已固定。单视频 DEV 0005 用于设计，其余三个视频也曾用于过去的研究。','',
           '|KITTI 视频|调用数|原生|分散选题|同价选题主结果|同价选题反馈排序|整视频 4800 步单框普通 KD|整视频 4800 步同视野普通 KD|整视频 4800 步同视野 pooled KD|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def row(label,calls,m,control):
        return '|'+label+'|'+str(calls)+'|'+ '|'.join(f'{x:.3f}' for x in
            [m['NATIVE'],m['DISTRIBUTED'],m['ABSOLUTE'],m['EVIDENCE_RANK'],
             *[control['FIXED4800_'+tag+'_ACTUAL25'] for tag in ('SOFT_KD_SINGLE','SOFT_KD_FACE','POOLED_FACE')]])+'|'
    for v in VIDEOS:
        r=k['videos'][v]
        for a in r['arms'].values():
            assert a['GT_open_attempts']==0
        n=r['arms']['COSTED']['actual_calls']
        assert n==r['arms']['DISTRIBUTED']['actual_calls']
        lines.append(row(v,n,r['metrics'],h['videos'][v]))
    lines.append(row('官方四视频合并',sum(r['arms']['COSTED']['actual_calls'] for r in k['videos'].values()),k['aggregation']['all_four'],h['pooled']))
    lines+=['','三新增视频的主结果为 29.993，分散选题为 29.162。四个视频的同价选题绝对后验均超过分散选题，全部比额外反馈排序高。四视频按官方 IoU 阈值分项和真阳性权重合并。完整预算的历史普通 KD 单框和同视野分别为 32.795、34.437，同视野 pooled 为 38.201。历史对照读取整视频特征与历史同目标辅助事件。','',
        '## 同候选同预算的视觉接口比较','','固定相同问题与时刻，只更换教师图片及随附提示。FACE 是按语义路由的联合接口，纯外观请求有可能和原始单框逐字节相同。每条请求按一次逻辑费用计价。各臂直接输出绝对后验。下面的提问数量只计该视频的一套请求。','',
        '|方向／视频|提问数|输入键相同|额外真实前向样本|FACE|原始单框|差值|','|---|---:|---:|---:|---:|---:|---:|']
    for key,r in visual['videos'].items():
        a,b=r['metrics']['FACE'],r['metrics']['CROP']
        lines.append(f"|{key}|{r['calls']}|{r['same_input']}|{r['new']}|{a:.3f}|{b:.3f}|{a-b:+.3f}|")
    lines+=['','|方向／路由|已问数／GT 正数|FACE Brier|单框 Brier|FACE 准确率|单框准确率|答案翻转|','|---|---:|---:|---:|---:|---:|---:|']
    for key,r in visual['routes'].items():
        lines.append(f"|{key}|{r['n']}／{r['pos']}|{r['brier_face']:.4f}|{r['brier_crop']:.4f}|{r['accuracy_face']:.4f}|{r['accuracy_crop']:.4f}|{r['changed_answers']}|")
    lines+=['','C2 同预算同问题时，联合视觉接口比单框高 3.729 HOTA。固定单框数量时，改用 FACE 排序多 0.814 点；固定 FACE 数量时，FACE 排序多 1.514 点。481 条车辆、381 条行人表达各提高 6.417 和 2.377 点。运动路由在 461 个 GT 正例上改善了 Brier，却在 1650 个 GT 负例上变差，说明当前运动提示需要检验错误肯定的来源。Dance 的 14 次请求全走相同的单框输入；SportsMOT 的 11 次仅有 1 次改变输入。两个样本均不足以证明两幅图在这些域的一般贡献。']
    lines+=['','## KITTI 表达类别与同帧数量匹配','',
            '|表达类别|表达数|原生|分散|主方法|同一批提问单框重放|同视野 4800 步历史 KD|同视野 4800 步历史 pooled|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group in ('car','pedestrian','FRAME_BOX','CROP','CLIP'):
        if group not in category['NATIVE']:continue
        names=['NATIVE','DISTRIBUTED','ABSOLUTE','CROP','FIXED4800_SOFT_KD_FACE_ACTUAL25','FIXED4800_POOLED_FACE_ACTUAL25']
        lines.append('|'+group+'|'+str(category['NATIVE'][group]['queries'])+'|'+'|'.join(f"{category[n][group]['HOTA']:.3f}" for n in names)+'|')
    lines+=['','car 与 pedestrian 使用封存预测后的官方类别映射，后面三行为历史请求视野分组。','',
            '|比较协议／方向|对照|原始差值|主排序按对照数量 − 对照|主方法 − 对照排序按主数量|','|---|---|---:|---:|---:|']
    for pref,records in [('整视频对照',histcounts),('逐帧对照',causalcounts)]:
        for pair,values in records.items():
            for name,r in values.items():
                lines.append(f"|{pref} {pair}|{name}|{r['HOTA']:+.3f}|{r['P_at_O']:+.3f}|{r['O_at_P']:+.3f}|")
    lines+=['','## 严格逐帧普通 KD：三个固定测速视频','',
            '该普通 MLP 的全部 9352 个输入通道由当前和历史帧构造，4800 次 AdamW 更新随预算释放。单框和 FACE 共用查询均衡、轨迹均衡的因果均匀取样。只用截至发出预测时已获得的回答。初次使用该对照，整视频原始对照另报。','',
            '|方向|主方法 25%|单框 KD 25%／100%|FACE KD 25%／100%|FACE pooled 25%／100%|','|---|---:|---:|---:|---:|']
    for p,rs in causal['videos'].items():
        a=next(r['metrics']['ABSOLUTE'] for key,r in pooling['videos'].items() if key.startswith(p+'/'))
        def both(n):return f"{rs[n+'_25']:.3f}／{rs[n+'_FULL']:.3f}"
        lines.append(f"|{p}|{a:.3f}|{both('KD_CROP')}|{both('KD_FACE')}|{both('POOLED_FACE')}|")
    lines+=['','## 时间读出与独立均匀问题检验','',
            '|方向及样本|直接后验|前缀概率均值|等权混合|回答验证的混合|','|---|---:|---:|---:|---:|']
    pool=pooling['pooled']
    for p,group in [('C1','1 视频'),('C2','4 视频'),('C3','1 视频')]:
        lines.append('|'+p+' '+group+'|'+'|'.join(f"{pool[p+'/'+n]:.3f}" for n in ('ABSOLUTE','PREFIX_MEAN','EQUAL','VALIDATED'))+'|')
    lines+=['','六个视频均使用同一批已付费问题复算；新教师调用为零。另将主动适应的模型在当帧提问之前的所有预报封存，以满预算 FACE 均匀问答作为独立检验。下表仅含截至该帧主动策略从未问过的句子–物理轨迹对。教师软目标平均对数损失与 Brier 均越低越好。','',
            '|方向|检验样本数|原生对数损失|直接后验对数损失|排序反馈混合对数损失|原生 Brier|直接后验 Brier|反馈混合 Brier|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for p,r in forecast.items():
        s=r['never_paid_pair_including_this_frame']
        lines.append('|'+p+'|'+str(s['n'])+'|'+'|'.join(f"{s[m][n]:.4f}" for m in ('soft_logloss','brier') for n in ('native','absolute','feedback'))+'|')
    lines+=['','三个固定视频中，直接绝对后验对独立问题的泛化呈现域差异。C2 上首次验证的 1794 个物理轨迹–表达对，软对数损失由原生 2.424 降至 2.125；额外配对反馈为 2.321。C3 的相应 41 个样本从 4.064 升至 4.113。教师比原模型提供额外信息的程度及其校准均需按场景检验。纯前缀均值在 Dance、SportsMOT 样本上提高约 4.7、4.9 点，但在 KITTI 全集降低 0.847 点；在线权重在 KITTI 回到直接后验附近，在两条其它样本上略低于均值。']
    lines+=['','## 计算、数据隔离与适用范围','',
            '|KITTI 视频|实际／上限|分散适配及输出秒|同价适配及输出秒|分散流墙钟秒|同价流墙钟秒|','|---|---:|---:|---:|---:|---:|']
    for v,r in k['videos'].items():
        a,b=r['arms']['DISTRIBUTED'],r['arms']['COSTED']
        lines.append(f"|{v}|{b['actual_calls']}／{b['calls_cap']}|{a['adapt_and_emit_sec']:.2f}|{b['adapt_and_emit_sec']:.2f}|{a['stream_wall_sec']:.2f}|{b['stream_wall_sec']:.2f}|")
    lines+=['','每帧最多提问四次的制度使 0013 在 807 次上限内实际用掉 796 次。原普通对照以 796 次重新取样。上述耗时含共享 GPU 的负载差异；全套同卡、同时限、零缓存对比仍须另验。0019 的同价适配和输出耗时约 150 秒，核矩阵随历史样本数增长，扩大规模前需要精确等价的提速。缓存回放与 GT 评测均未计作新的教师调用。','',
            '对照所用数据均在 A800 项目目录，训练只发生在学生普通 KD 头。冻结教师加载时核对 SHA。新推理 GT 打开次数为零，逐臂先封存再进入独立 TrackEval。三视频 9352 维特征的截断重复可逐字节复现。完整原始实验的 C4/C5/C6 整视频参照仍沿用历史收据；本轮这三个方向没有新严格前缀成绩。全量消融与 2×–5× 同预算/等时速度结论仍待验收。','',
            '运行修复：单框替换运行曾在第二个视频重复执行 CUDA 初始化，在进程启动时统一初始化后保留首个收据并续跑。逐帧普通 KD 同进程多次加载教师时触及自身显存配额，失败项通过隔离进程恢复。已有预测、阈值与种子保留。','',
            '[逐视频主结果](face_kitti_prefix_confirmation_20261130.json) · [历史强对照](face_kitti_prefix_historical_KD_20261130.json) · [同问题视觉替换](face_matched_visual_interface_20261130.json) · [逐帧 KD 与耗时](face_causal_uniform_kd_20261130.json) · [数量匹配](face_causal_prefix_count_controls_20261130.json) · [输入与收据索引](face_kitti_confirmation_receipts_20261130.json)']
    lines+=['','预算子组封存顺序：25% 的模型输出和双向数量对照全部各自封存后，独立进程于 23:19 开始该子组评测；C2 最后一份 100% 单框 KD 收据于 23:20 完成。12 次普通 KD 均达到 4800 步，100% 输出在其封存后评测，过程中没有根据 25% 评测反馈修改任何正在运行的模型。不得把首次 25% 评测写作全部 12 组共同封存之后。新实验的流墙钟包含读取封存特征，不包含从原图重新提取全套 FlexHook 和 DINO 的耗时。']
    lines+=['','预算信息边界：主方法逐帧仅看已发生的框、图像和问答，但使用了运行前按每视频完整候选数登记的费用上限。在六个单元中去掉该外部上限，只按当前已出现轨迹释放费用，五个单元的每帧支出完全一样；0011 的第 318 帧会由 3 次变为 4 次，视频总额由 974 变为 975。现有成绩适用于“已给定每视频资源上限”的在线设置。若连上限也必须从前缀计算，须单独验证其预算释放策略。']
    (PUBLIC/'face_kitti_confirmation_report_20261130.md').write_text('\n'.join(lines)+'\n')
    seals=[x/'all_sealed_before_GT.json' for x in (OUT,VISUAL,CAUSAL,COUNTS/'historical',COUNTS/'causal',POOL,FIXED)]+[PROBE/'sealed_before_uniform.json']
    atomic_json(PUBLIC/'face_kitti_confirmation_receipts_20261130.json',dict(
        seals=[dict(path=str(p),sha256=file_sha(p)) for p in seals],
        methods=[dict(path=str(p),sha256=file_sha(p)) for p in sorted(PUBLIC.glob('face_*_20261130.json')) if 'receipts' not in p.name],
        frozen_Qwen_sha='9a13380b4279bc98f4680bd083ff4995fdcfec120cfded459513be90d041a956'))


if __name__=='__main__':
    document()
