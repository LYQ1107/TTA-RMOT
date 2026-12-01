"""Post-seal attribution: separate verifier error, transfer error and lack of observation."""
from collections import Counter
from pathlib import Path

from scripts.a800_face_count_witness import OUT, PUBLIC, PAIRS, read, file_sha, atomic_json
from scripts.a800_face_measurement_tables import table


def totals(rows):
    sums = Counter()
    for row in rows:
        paid = row['witness_gain']
        actual = row['witness_GT_net']
        rest = row['unasked_net']
        informative = paid != 0 or actual != 0
        sums.update(events=1, moved=(rest!=0), informative=informative,
                    always=rest, learned=rest*(paid>0), perfect_witness=rest*(actual>0),
                    oracle_visible=max(0,rest)*informative, oracle_global=max(0,rest),
                    false_trigger=int(paid>0 and actual<=0), missed_trigger=int(paid<=0 and actual>0),
                    noisy_sign=int(paid*actual<0), teacher_GT_comparable=int(paid*actual!=0),
                    transfer_ok=int(actual*rest>0), transfer_comparable=int(actual*rest!=0))
    return sums


def main():
    seal=read(OUT/'before_eval.json')
    summary=read(PUBLIC/'face_count_witness_20261201.json')
    assert len(seal['units'])==148 and summary['gt_free_seal']==file_sha(OUT/'before_eval.json')
    by={p:Counter() for p in PAIRS}
    for path,h in seal['units'].items():
        folder=Path(path)
        assert file_sha(folder/'sealed.json')==h
        rows=read(folder/'offline_witness_outcomes.json')
        by[folder.parent.name].update(totals(rows))
    all_rows=Counter()
    for p,c in by.items():
        assert c['learned']==summary['subset'][p]['unasked_accept']
        all_rows.update(c)
    by['合计']=all_rows
    data=[]
    for p,c in by.items():
        data.append([p,c['events'],c['learned'],c['perfect_witness'],c['oracle_visible'],c['oracle_global'],
            c['noisy_sign'],c['teacher_GT_comparable'],c['transfer_ok'],c['transfer_comparable']])
    name='face_count_witness_ceiling_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(results=by,input=str(OUT),seal=summary['gt_free_seal']))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join([
        '# 为什么见证者的回答没能把其余人判对',
        '【ORACLE，仅诊断】在已经封存、已经评完的真实决策状态上，把一次真实教师的决策替换为该验证身份的官方匹配真值。只计同一帧同一句、该句从未问到的其他身份的成员净正确数。反事实保持后续的真实学习状态固定，仅解释这一次决策的作用。',
        table(['方向','批数','实际教师','见证身份真值','可辨批择优上限','全批择优上限','教师与见证真值异号','二者均非零','见证真值与他人同号','二者均非零'],data),
        '可辨批指两方案在见证者上产生非零教师损失差或非零 GT 差的批次。在同一可辨批中直接用其余人的 GT 选择传播或保留，给出可辨批择优上限。全批择优上限也允许在见证者不能区分两份名单时使用其他人的 GT。后两列衡量真实标签能否跨物理身份迁移。全部是计行的局部上限，单位不同于官方 HOTA。',
        '[实际部署读出和官方 HOTA](face_count_witness_20261201.md) · [详细计数](face_count_witness_ceiling_20261201.json)'])+'\n')
    print(dict(all_rows),flush=True)


if __name__=='__main__':
    main()
