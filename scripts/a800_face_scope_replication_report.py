"""Summarize and preserve the matched-cost replication of the scope probe."""
from pathlib import Path
import sys

from scripts.a800_face_scope_replication import OUT, PUBLIC, read, file_sha, atomic_json
from scripts.a800_face_verify_witness_backup import check

DATA=PUBLIC/'face_scope_replication_20261201.json'
REPORT=PUBLIC/'face_scope_replication_report_20261201.md'


def run():
    d=read(DATA)
    lines=['# 换一批视频，重新检验排除一人能否恢复身份排序','',
        '原实验 C4 的三个单目标组中，移除真目标后冻结教师给相应两人组的分数最低。这里换用未用于组问先导的物理视频，并在有三个候选的当前帧选源 margin 的首、中、尾，避免仅围绕已付费的首位候选。三个视觉方案各用三次付费。开发使用过的官方验证视频均保留开发集性质。',
        '', '|方向|一组中真实人数|可比较的组 / 视频|排除一人 AUROC|同图逐人 AUROC|只突出被问者 AUROC|源排序 AUROC|排除减同图逐人|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pair,s in d['summary'].items():
        for k in ('1','2'):
            rank=s['ranking'].get(k)
            if not rank:
                lines.append(f'|{pair}|{k}|0 / 0|无定义|无定义|无定义|无定义|无定义|')
                continue
            m=rank['metrics']
            diff=m['EXCLUDE']['auc']-m['FULL']['auc']
            ci=rank.get('exclude_minus_full_CI')
            interval=f' [{ci[0]:+.3f}, {ci[1]:+.3f}]' if ci else ''
            lines.append(f"|{pair}|{k}|{rank['groups']} / {len(rank['videos'])}|"+
                '|'.join(f"{m[n]['auc']:.3f}" for n in ('EXCLUDE','FULL','SINGLE','SOURCE'))+f'|{diff:+.3f}{interval}|')
    lines+=['','AUROC 先在同组三人内比较所有真正匹配与不匹配的轨迹，再等权平均。Sports 区间按本次入选的原视频聚类，2,000 次重采样（seed 0）；少量视频的区间仅作描述。每组的三项子集预报使用不同的两人范围，允许三人中零个或多个为真。','',
        '|方向|组数|真实 0 / 1 / 2 / 3|同图单问灵敏度 / 特异度|只标一人灵敏度 / 特异度|同图 / 只标一人 Brier|',
        '|---|---:|---:|---:|---:|---:|']
    fmt=lambda v:'无定义' if v is None else f'{v:.3f}'
    for p,s in d['summary'].items():
        full,one=[s['individual'][n] for n in ('FULL','SINGLE')]
        lines.append(f"|{p}|{s['n']}|"+' / '.join(map(str,s['count']))+'|'+
            '|'.join(f"{fmt(v['sensitivity'])} / {fmt(v['specificity'])}" for v in (full,one))+
            f"|{full['Brier']:.3f} / {one['Brier']:.3f}|")
    lines+=['','三种观察在相同场景与原表达下比较。逐人问的两臂使用完全相同的文字，只变更当前图板上实际突出的身份。新样本与原先导在候选选择方式上有差异，分别上报。','',
        f"共 {d['calls']} 次真实冻结 Qwen 前向样本，视觉 token {sum(d['visual_tokens'].values()):,}，批次前向 {sum(d['cost'].values()):.2f} 秒。输入与输出先封存，再做离线身份匹配；生成端 GT 打开和缓存命中均为 0。这里只衡量身份可区分性。低预算完整跟踪还需要策略在提问前识别哪个身份值得付费。",'',
        '[预先写定的研究问题](face_scope_replication_protocol_20261201.md) · [机器表、路径与费用](face_scope_replication_20261201.json) · [原三人组实验](face_group_glance_report_20261201.md)']
    lines+=['','## 取舍','',
        '先导中 C4 三个单目标组测得的优势，在三个其他原视频的五个单目标组上没有复现。两个目标同时符合时，经典“移除一人是否还剩阳性”的观测在逻辑上对身份不敏感；C2 与 C4 的混合组实测也都更差。保持普通单人视觉核查作对照。C1 把同一句提问的视觉标记收窄给一人，Brier 从 0.118 降至 0.054；其 13 组全部为空或三人全真，无法证明改进了同组身份排序。C2 的单人标记提高召回却降低特异度。今后能用于递归校准的证据应区分“这个场景里有匹配者”和“这次唯一受到标记的人匹配”；当前数据不支持把任一组问的硬标签复制给其余人。']
    REPORT.write_text('\n'.join(lines)+'\n')


def backup():
    seal=read(OUT/'sealed.json')
    files={OUT/k:h for k,h in seal['files'].items()}
    for p in (OUT/'sealed.json',DATA,REPORT,PUBLIC/'face_scope_replication_protocol_20261201.md',
              Path('scripts/a800_face_scope_replication.py'),Path('scripts/a800_face_scope_replication_report.py')):
        files[p.absolute()]=file_sha(p)
    receipt=Path('a100_runs/face_stay_switch_logs_20261201/replication_backup.json')
    atomic_json(PUBLIC/'face_scope_replication_nas_20261201.json',check(receipt,files))


if __name__=='__main__':{'report':run,'backup':backup}[sys.argv[1]]()

