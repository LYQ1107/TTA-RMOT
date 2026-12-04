from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    '旧双轴文本上限': ROOT,
    '三对象实付文本上限': ROOT.parent / 'face_deferred_high_resolution_strict_20261204'
}
AGES = {'00': '当帧', '01_1SEC': '后续 ≤1 秒', '02_1_TO_3SEC': '后续 1–3 秒',
        '03_OVER_3SEC': '后续 >3 秒'}
COLUMNS = ('ADD_TP', 'DROP_TP', 'ADD_FP', 'DROP_FP', 'ADD_FP_LABEL_SAME', 'ADD_FP_LABEL_FLIPPED')


def table(cols, rows):
    return ['| ' + ' | '.join(map(str, row)) + ' |'
            for row in [cols, ['---'] * len(cols), *rows]] + ['']


def seal(path):
    return str(path), sha256(path.read_bytes()).hexdigest()


def render():
    data = {key: json.loads((folder / 'provenance_summary.json').read_text()) for key, folder in FOLDERS.items()}
    comparisons = []
    duration = []
    for key, folder in FOLDERS.items():
        old = json.loads((folder / 'RESULT.json').read_text())
        for direction, arms in data[key]['totals'].items():
            net = []
            for name, rows in arms.items():
                summary = Counter()
                for label in AGES:
                    counts = Counter(rows.get(label, {}))
                    summary.update(counts)
                    duration.append((key, direction, name, AGES[label], *(counts[c] for c in COLUMNS)))
                net.append((summary['ADD_TP'] - summary['DROP_TP'], summary['ADD_FP'] - summary['DROP_FP']))
                assert summary['ADD_FP'] == summary['ADD_FP_LABEL_SAME'] + summary['ADD_FP_LABEL_FLIPPED']
                comparisons.append((key, direction, name, *net[-1], *(summary[c] for c in COLUMNS)))
            edge = [clip['edges']['TARGETED'] for k, clip in old['diagnostics'].items() if k.startswith(direction+'/')]
            total = [sum(a) for a in zip(*edge)]
            assert (net[0][0]-net[1][0], net[0][1]-net[1][1]) == (total[0]-total[1], total[2]-total[3])

    strict = data['三对象实付文本上限']['totals']['C5']
    targeted, uniform = (Counter({c: sum(v.get(c, 0) for v in strict[a].values()) for c in COLUMNS})
                         for a in ('TARGETED', 'UNIFORM'))
    lines = [
        '# 延后核验的误报来源',
        '',
        '以两次已封存实验为基准，先在独立的无 GT 进程重建最后一条付费证据对应的生效区间，'
        '逐行复现 WITHHOLD、TARGETED 和 UNIFORM 的原生名单，再封存所有改变行的证据地址。'
        '单独的评测进程读取固定候选一对一匹配，并检查选中时与后续帧标签是否相同。'
        '本附录为事后归因，没有新预测规则、新教师调用或 GPU。',
        '',
        f'严格实付文本臂 C5 的定向新增未匹配行 {targeted["ADD_FP"]} 条，其中 {targeted["ADD_FP_LABEL_SAME"]} 条'
        f'在付费当帧已经不匹配，仅 {targeted["ADD_FP_LABEL_FLIPPED"]} 条从匹配转为不匹配。'
        f'均匀臂对应为 {uniform["ADD_FP"]}、{uniform["ADD_FP_LABEL_SAME"]}、{uniform["ADD_FP_LABEL_FLIPPED"]}。'
        '错误会持续累积，源头主要是付费当下的错肯定。单独改历史失效机制至多缓解传播，'
        '不能产生正确的初始身份判断。两种原实验晋级结果保持。',
        '',
        '新增和删除均相对 WITHHOLD，单独统计当帧及后续每一行。'
        '定向与均匀的匹配和未匹配净增差，逐方向精确对齐主报告中的直接配对数。',
        '',
    ]
    lines += table(('文本上限', '方向', '臂', '净增匹配', '净增未匹配',
                    '新增匹配', '删除匹配', '新增未匹配', '删除未匹配',
                    '新增未匹配且付费当帧也未匹配', '新增未匹配但付费当帧匹配'), comparisons)
    lines += ['## 延迟分层', '']
    lines += table(('文本上限', '方向', '臂', '证据年龄', '新增匹配', '删除匹配', '新增未匹配',
                    '删除未匹配', '新增未匹配且付费当帧也未匹配', '新增未匹配但付费当帧匹配'), duration)
    lines += ['[主报告](face_deferred_high_resolution_20261204.md)', '']
    (ROOT / 'PROVENANCE.md').write_text('\n'.join(lines))
    (ROOT / 'PROVENANCE.json').write_text(json.dumps(dict(results=data, sources={
        k: seal(f / 'provenance_summary.json') for k, f in FOLDERS.items()}), ensure_ascii=False,
        separators=(',', ':')) + '\n')


if __name__ == '__main__':
    render()
