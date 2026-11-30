"""Publish scene-scope observations and verify the NAS copy against sealed files."""
from pathlib import Path
import sys

from scripts.a800_face_group_glance_scope import BASE, OUT, PUBLIC, read, atomic_json, file_sha
from scripts.a800_face_verify_witness_backup import check

REPORT=PUBLIC/'face_group_glance_report_20261201.md'
DATA=PUBLIC/'face_group_glance_20261201.json'
SCOPE=PUBLIC/'face_group_glance_scope_20261201.json'


def publish():
    one,two=read(DATA),read(SCOPE)
    lines=['# 一次视觉核查能否替三名候选提供可靠证据','',
           '43 个三人组来自 Dance 2 个视频、KITTI 2 个视频与 Sports 6 个片段；由先前策略的真实付费位置选出。询问整组和只询问 A，在全部 43 组上给出了相同的二元决定。因此 C4 的 26/26 组级正确不能单独证明教师理解了组成员范围。为区分场景与身份，再在同一帧、同一句下轮换三个两人子集。',
           '', '## 第一笔观察的代价','',
           '|方向|三人组|真实匹配数 0 / 1 / 2 / 3|组问 TP / FN|组问 TN / FP|组问 Brier|只问 A 的 Brier|换摆放后翻转|组筛后逐问 / 全部逐问次数|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for p,d in one['summary'].items():
        z=d['GROUP'];cs=d['cascade']
        lines.append(f"|{p}|{d['groups']}|"+' / '.join(map(str,d['by_true_count']))+
                     f"|{z['TP']} / {z['FN']}|{z['TN']} / {z['FP']}|{z['Brier']:.4f}|{d['FIRST_ONLY']['Brier']:.4f}|{d['rotation_flips']}|{cs['questions']} / {cs['three_single_questions']}|")
    lines+=['','组筛成本是用已封存回答重放“每组问一次，阳性组再逐个问三次”的逻辑前向数。C4 有 22/26 组至少一人匹配，导致对大部分组都要付第二次检查的费用；只有 4 个阴性组。C2 的 5 个真阴性组中有 4 个被判阳性。三个方向原布局的阴性组中都没有 GT 匹配对象；该经验现象只覆盖当前选例。',
            '', '## 同场景只换受询人','',
            '每组各问 AB、AC、BC，保留顶端场景像素，只突出正在询问的两人并显示其特写。原组恰有一个目标时，三个子集必有两真一假。判定全对要求三题逐个正确。分差是两个含目标子集的平均软分减不含目标子集的软分。','',
            '|方向|恰一人真的组数|三种子集全对|至少改变一次决定|含目标减无目标的软分差|','|---|---:|---:|---:|---:|']
    for p,z in two['groups'].items():
        diff=z['mean_positive_minus_negative']
        lines.append(f"|{p}|{z['one_true']}|{z['exact']}|{z['any_bit_flip']}|"+('无定义' if diff is None else f'{diff:+.3f}')+'|')
    lines+=['','7 个恰有一个真实目标的组，换掉唯一真目标后，硬决定改变 0 次。C2 及 C4 的含目标子集相对不含目标子集的平均软概率差分别为 +0.074、+0.165。作为看过结果后的探索，按排除某人时的组分从低到高给三人排序；用同图三个独立单人问题作为同费用比较。C4 三个单目标组，排除分数把目标排第一的比例为 1.00，逐人问为 0.33；八个双目标组的两种列表内 AUROC 分别为 0.50 和 0.75。C2 四个单目标组的排除分数 AUROC 为 0.875，逐人问为 1.000。并列按等概率计。这个探索未产生线上策略或新增 HOTA。']
    lines+=['','在源排序最接近首问的潜在干扰者和第三人组成的小组上，这项干预直接检验教师对目标成员变动的响应。只有七个原组能形成两真一假的对比，各方向有效样本数都很小。被去掉者在真实全景中仍可见，其标记与特写被移除，场景先验仍可起作用。',
            '', '## 三项设计如何相互检验','',
            '人的个体定位和集合位置判断会随呈现时间及场景而变。借鉴这一点，把“哪群人值得看”和“其中哪位符合”分配给不同粒度的视觉观察。经典 Dorfman 组检验只在组测量足够可靠、阳性组足够稀少时才节省检查；实验直接以真实问答算这笔账。递归部分让冻结专用模型在核查之前提出某组应含目标的预报，下一次焦点核查提供反证。对某人给出 Yes 的教师可能对相邻人也错误地给 Yes，使用同一帧换成员的检验可以揭示这种共同偏差。C4 的数据目前支持局部视觉判断存在有用信息，跨人传播与整段跟踪增益仍需各自举证。 [自然场景中的个体与集合知觉，2026](https://doi.org/10.1371/journal.pone.0347430) · [Dorfman 组检验](https://doi.org/10.1214/aoms/1177731363) · [二元反馈与语义定位，CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Liao_Can_Large_Vision-Language_Models_Correct_Semantic_Grounding_Errors_By_Themselves_CVPR_2025_paper.html)',
            '', '## 实际费用与复现','',
            f"三人实验 {one['calls']} 次，两人干预 {two['calls']} 次，共 {one['calls']+two['calls']} 个冻结 Qwen 样本前向。生成端 GT 读取与教师缓存命中均为 0。视觉 token 分别为 {sum(one['visuals'].values()):,}、{sum(two['visual_tokens'].values()):,}，A800 共享卡上的批次 forward 秒数分别为 {sum(one['cost'].values()):.2f}、{sum(two['forward'].values()):.2f}。固定图片、组、三人及两人预测均有 SHA。每组的三次个体回答、旋转检查和子集干预是研究成本，均已记账。",
            '', '[三人协议](face_group_glance_protocol_20261201.md) · [三人组原始数据与误差](face_group_glance_20261201.json) · [更换成员的事前协议](face_group_glance_scope_protocol_20261201.md) · [子集结果](face_group_glance_scope_20261201.json) · [前项因果跟踪实验](face_stay_switch_report_20261201.md)']
    REPORT.write_text('\n'.join(lines)+'\n')


def verify():
    paths=[DATA,SCOPE,REPORT,BASE/'inputs.json',BASE/'answers.json',BASE/'sealed.json',OUT/'answers.json',OUT/'sealed.json']
    for name in ('group_glance','group_glance_scope','group_glance_report'):
        paths.append(Path(f'scripts/a800_face_{name}.py'))
    receipt=Path('a100_runs/face_stay_switch_logs_20261201/group_backup.json')
    files={p.absolute():file_sha(p) for p in paths}
    assert files[BASE/'answers.json']==read(BASE/'sealed.json')['files']['answers.json']
    assert files[OUT/'answers.json']==read(OUT/'sealed.json')['answers_sha']
    atomic_json(PUBLIC/'face_group_glance_nas_20261201.json',check(receipt,files))


if __name__=='__main__':{'report':publish,'backup':verify}[sys.argv[1]]()

