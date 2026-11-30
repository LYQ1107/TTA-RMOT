"""Write the stay/switch study report from post-seal evidence and audit the NAS copy."""
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_conditional_transfer import PUBLIC, atomic_json, file_sha, read
from scripts.a800_face_stay_switch_trial import ARMS, ROOT
from scripts.a800_face_verify_witness_backup import check

JSON = PUBLIC/'face_stay_switch_results_20261201.json'
REPORT = PUBLIC/'face_stay_switch_report_20261201.md'
LOG = Path('a100_runs/face_stay_switch_logs_20261201')
BASE_FILES = [Path('flex_uda/active/stay_switch.py'), Path('scripts/a800_face_stay_switch_trial.py'),
              PUBLIC/'face_stay_switch_randomized_protocol_20261201.md']


def report():
    data=read(JSON)
    by=data['summary']
    names=['PRIOR','SINGLE','FACE','POOLED',*ARMS]
    matrix=np.array([[v['metrics'][n]['HOTA'] for n in names] for v in by.values()])
    wins=(matrix[:,4:] > matrix[:,1:4].max(axis=1)[:,None]).sum(0)
    m=matrix.mean(0)
    out=['# 同帧随机选择下一次注视能否改善 RMOT','',
        f'六方向等权 HOTA 为原策略 {m[0]:.3f}、等概率选 {m[4]:.3f}、按价值选 {m[5]:.3f}、用后续新身份校正提问价值 {m[6]:.3f}。后者在 {wins[2]}/6 个方向超过该方向三套同预算 KD 的最高值。20 个方向–视频单元涵盖 10 个不同视频文件，Sports 的六个片段来自五个原视频。均为开发集。',
        '', '## 官方 TrackEval','',
        '|方向|原策略|单框 KD|双视野 KD|双视野 pooled|等概率|按价值|递归反馈|递归−原策略|递归−最强 KD|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    rows=[]
    for (p,d),row in zip(by.items(),matrix):
        v=[*row,row[-1]-row[0],row[-1]-max(row[1:4])]
        rows.append(v)
        out.append('|'+p+'|'+'|'.join(f'{x:.3f}' for x in v)+'|')
    out.append('|等权均值|'+'|'.join(f'{x:.3f}' for x in np.mean(rows,axis=0))+'|')
    out+=['','KD 固定为 9,352 维、4,800 步，按视频匹配实际付费次数。历史 KD 拟合可用整视频资料，在线策略在发出预测前仅看到当帧与过去。公开机器表含 DetA、AssA、IDF1、IDSW、逐视频 HOTA，以及五个 Sports 原视频聚类的成对区间（2,000 次，seed 0）。Dance 和 KITTI 每方向只有两个先导视频。','',
          '## 同一时刻，切换表达相对继续查本句的收益','',
          '每个估计只使用两种动作均可执行的时刻。下表按已知抽取概率逆概率加权，数值为切换减继续。命中与错误 Yes 为每机会的概率差；净纠错是新增正确的候选决定数减去新增错误数。因时序决策和共用随机数产生相关，不能把提问次数当作独立样本。','',
          '|方向|策略|可随机机会|切换 / 继续|问中目标差|错误 Yes 差|当帧净纠错差|到下次付款前累计差|','|---|---|---:|---:|---:|---:|---:|---:|']
    for p,d in by.items():
        for arm,e in d['effects'].items():
            def val(k):
                x=e[k]['ht_delta']
                return '无' if x is None else f'{x:+.3f}'
            out.append(f"|{p}|{arm}|{e['eligible']}/{e['batches']}|{e['n_switch']} / {e['n_stay_yes']+e['n_stay_other']}|"+
                       '|'.join(val(k) for k in ('match','false_yes','now','window'))+'|')
    out+=['','累计差随之后两次付款的间隔和视频剩余长度而变；同帧结果更接近单次决策效果。固定删除只移除最近这批的末问，保留同批其他回答，实测提问序列也保持原样。该反事实衡量一次额外观察的贡献，单独部署将改变提问历史。','',
          '## 后一次观察能检验前一次决策吗','',
          '|方向|递归臂合格新身份核验|引起入选翻转|翻转时教师和 GT 相符|教师软净纠错 / GT 净纠错|递归相对价值策略改变提问的批数|递归臂去掉末问 HOTA|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for p,d in by.items():
        f=d['effects']['FEEDBACK']['future']
        out.append(f"|{p}|{f.get('checks',0)}|{f.get('flips',0)}|{f.get('teacher_gt_flip_agree',0)}|{f.get('teacher_soft_gain',0):+.2f} / {f.get('gt_gain',0):+d}|{d['feedback_vs_value']['changed_slots']}/{d['cost']['FEEDBACK']['batches']}|{d['metrics']['FEEDBACK_OMIT']['HOTA']:.3f}|")
    out+=['','只检查随机末问之后、下一笔实际付费时尚未直接核验且物理 ID 与上次不同的候选。教师与被评估模型共享视觉场景，独立 GT 复核才能揭示两者一起出错。','',
          '## 错误能通过单次回答修复多少','',
          '逐句、逐帧对固定 MOT 观测以 IoU≥0.5 一对一匹配 GT。以下是递归策略；能由删除修复的为同一观测上 MAIN 错且 OMIT_LAST 对，两者都错的为这一个二选一的能力边界。此处按观测计数，长轨迹权重更大。','',
          '|方向|入选误检|漏选可匹配观测|去掉末问能修复|保留末问才正确|两种决定均错|','|---|---:|---:|---:|---:|---:|']
    for p,d in by.items():
        c=d['cost']['FEEDBACK']
        out.append('|'+p+'|'+'|'.join(f'{c[k]:,}' for k in ('candidate_false_positive','candidate_false_negative','candidate_offdiagonal_rescuable_vs_omit','candidate_offdiagonal_helped_vs_omit','candidate_wrong_under_both'))+'|')
    out+=['','## 成本与协议','',
          '|方向|各臂实际问题数|递归教师 forward 秒|递归适配及输出秒|递归单元墙钟之和（秒）|','|---|---:|---:|---:|---:|']
    for p,d in by.items():
        cs=d['cost']
        c=cs['FEEDBACK']
        assert len({c['calls'] for c in cs.values()})==1 and all(c['cache_hits']==c['gt']==0 for c in cs.values())
        out.append(f"|{p}|{c['calls']}|{c['forward']:.2f}|{c['fit_emit']:.2f}|{c['wall']:.2f}|")
    out+=['','共享 A800 上各臂真实调用冻结 Qwen，教师缓存命中及生成端 GT 打开次数均为 0。逐视频问题数与之前策略相等。计时包含同步删除实验，使用已封存、按帧读取的源特征；原图冷启动提速验收需要单独计时。120 套输出全部封存后统一交由官方评测。取 19 个阈值做 TP 加权，各方法再与官方 combine_sequences 对照。',
          '', '## 文献与设计','',
          'Hoogerbrugge 等的眼动实验发现，人类能随任务条件切换顺序搜索和并行搜索。这里两种动作争用当帧最后一次中央凹核验，其他名额都保留。Liu 等用顺序贝叶斯实验设计权衡高分辨率注视的收益与覆盖；我们的价值函数具体衡量一次提问反驳当前入选决定的可能性及同一关系核下的剩余方差。Liao 等把复杂定位拆成可检验的二元判断；这里进一步让下一笔不同身份的观测检验上一回答对入选决定的影响，反馈才能改变未来抽取概率。上述论文的任务与指标各异，RMOT 收益以本表为准。 [人类多目标视觉搜索](https://doi.org/10.1177/09567976261442169) · [顺序实验设计与主动视觉，2026 预印本](https://arxiv.org/abs/2605.01345) · [语义定位的二元校验，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_Can_Large_Vision-Language_Models_Correct_Semantic_Grounding_Errors_By_Themselves_CVPR_2025_paper.html)',
          '', '[预先固定的规则](face_stay_switch_randomized_protocol_20261201.md) · [机器结果及原始观察的路径与摘要](face_stay_switch_results_20261201.json)']
    soft=read(PUBLIC/'face_stay_switch_soft_probe_20261201.json')['groups']
    out+=['','## 新身份的软预报是否能衡量一次注视的收益','',
          '在等概率臂保持每个已付问题和答案完全一致。删去上一批末问后，在下一次实际看到的新身份上比较 RKHS 身份概率的 Brier 损失。正值为保留末问更好。最后一列按提问批次计算，表示事后看到的教师软收益与此前窗口全体输出净纠错之间的秩相关。','',
          '|方向|新身份核验|硬决定翻转|软概率改变|教师 Brier 收益|GT Brier 收益|软收益同号率|教师与 GT 收益秩相关|教师收益与窗口净纠错秩相关|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):
        return '无定义' if x is None else f'{x:+.4f}'
    for pair,sub in sorted(soft.items()):
        z=sub['all']
        if z['n']:
            out.append(f"|{pair}|{z['n']}|{z['hard_changes']}|{z['soft_changes']}|"+'|'.join(fmt(z[k]) for k in
                ('teacher_brier_gain','gt_brier_gain','direction_agreement','teacher_vs_GT_spearman','teacher_vs_window_spearman'))+'|')
        else:
            out.append(f'|{pair}|0|0|0|无定义|无定义|无定义|无定义|无定义|')
    out+=['','机器表另分同表达与不同表达。核查者共享同一场景和部分模型偏差，候选的软损失与整段跟踪的错误量有不同的统计单位。',
          '', '[软评分协议](face_stay_switch_soft_protocol_20261201.md) · [分组数据](face_stay_switch_soft_probe_20261201.json)']
    out+=['','## 本轮取舍','',
          'C4 的递归臂共发生 83 次下一新身份核验，其中 9 次入选决定翻转。单笔教师视觉信息有用，但在 C1、C3、C4、C6，硬反馈和只按价值排序选了完全相同的问题。连续反馈几乎每次都有变化；C4 教师与 GT 的候选级软收益秩相关 0.715，与整窗口净纠错却为 −0.159。不能据此把局部教师一致性当作整句人数的可靠更新信号。',
          '', 'C4 有 190,589 条错误候选决定，其中有 186,242 条在取消或保留最近末问时都错。下一轮优先检验教师能否在一次付费里判断同句一小组人中是否至少有一人符合。若这个粗粒度观察本身不能区分组内有无目标，就没有理由把它用于组检验或受教师反馈的再注视。原策略继续作主参照。本轮未达到六方向与整体增益门槛。']
    REPORT.write_text('\n'.join(out)+'\n')


def backup():
    result={}
    for kind in ('contract','full'):
        files={p.absolute():file_sha(p) for p in BASE_FILES}
        if kind=='full':
            for p,sha in read(ROOT/'soft_probe/sealed_before_GT.json')['files'].items():files[Path(p)]=sha
            for path in (JSON,REPORT,PUBLIC/'face_stay_switch_soft_probe_20261201.json',ROOT/'soft_probe/sealed_before_GT.json',ROOT/'all_sealed_before_GT.json',ROOT/'proximal_observations.json'):
                files[path.absolute()]=file_sha(path)
            for path,sha in read(ROOT/'all_sealed_before_GT.json')['files'].items():
                folder=Path(path)
                files[folder/'sealed.json']=sha
                data=read(folder/'sealed.json')
                files.update({folder/name:v for name,v in data['sha'].items()})
                for t in data['tasks']:
                    out=Path(t['folder'])
                    official=read(out/'official_completion.json')
                    files[out/'official_completion.json']=file_sha(out/'official_completion.json')
                    files[out/'predictions_seal.json']=official['prediction_seal_sha256']
                    files[out/'results/pedestrian_detailed.csv']=official['detailed_sha256']
                    for e in read(out/'predictions_seal.json')['episodes']:
                        files[Path(e['prediction_path'])]=e['prediction_sha256']
        result[kind]=check(LOG/(kind+'_backup.json'),files)
    atomic_json(PUBLIC/'face_stay_switch_nas_20261201.json',result)
    print(result)


if __name__=='__main__':
    {'report':report,'backup':backup}[sys.argv[1]]()

