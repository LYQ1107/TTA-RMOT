"""Join completed equal-cue budget cells without recomputing predictions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts import a800_face_sports_uniform_f10_fair as fair
from scripts.a800_face_measurement_tables import table

NAME = 'face_sports_uniform_full_pareto_20261202'
REPORT = fair.REPORT.with_name(NAME)
BUDGETS = ('F10','F15','F20','F25','EARLY')
ARMS = ('P',*fair.fair.OPPONENTS)
read, write, sha = fair.read, fair.write, fair.sha


def official_inputs(budget):
    field = '' if budget=='F25' else '_'+budget.lower()
    name = f'face_sports_uniform{field}_fair_20261202'
    path = REPORT.with_name(name+'.json')
    file = read(path)
    assert not file['GT_open_attempts'] and not file['new_GPU'] and not file['new_teacher']
    count = file['official']['total_tasks']
    keys = {}
    if budget=='F25':
        for direction in ('C3','C4'):
            for arm in ARMS:
                cost = file['costs'][direction][arm.split('_')[0]]
                keys[direction,arm] = (file['scores'][f'{direction}/{arm}']['HOTA'],cost['calls'],cost['tokens'])
    else:
        for direction,arm,hota,_,_,_,calls,tokens in file['costs']:
            if arm in ARMS:
                keys[direction,arm] = (hota,calls,tokens)
    assert len(keys)==10
    return dict(path=path.name,sha256=sha(path),evaluated_units=count), keys, file['comparisons']


def plot(cells):
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':NAME})
    palette = {'P':'#007a66','FACE_SOFT_KD':'#aa3f34','FACE_POOLED':'#cc6d3c',
               'SINGLE_SOFT_KD':'#415f9e','SINGLE_POOLED':'#7467a8'}
    labels = {'P':'FACE + jersey','FACE_SOFT_KD':'Two-view KD','FACE_POOLED':'Two-view pooled',
              'SINGLE_SOFT_KD':'Single-crop KD','SINGLE_POOLED':'Single-crop pooled'}
    fig, axes = plt.subplots(1,2,sharey=True,figsize=(9.8,4),layout='constrained')
    for axis,direction in zip(axes,('C3','C4'),strict=True):
        for arm in ARMS:
            seen = []
            for b in BUDGETS:
                h,_,tok = cells[b][direction,arm]
                point = (tok/1000,h)
                if point not in seen:
                    seen.append(point)
            t,h = zip(*seen,strict=True)
            axis.plot(t,h,color=palette[arm],marker='o',ms=4.8,
                      lw=2.3 if arm=='P' else 1.3,label=labels[arm])
        axis.set_title(f'{direction} · SportsMOT (DEV)',loc='left')
        axis.set_xlabel('Actual visual tokens (thousands)')
        axis.grid(axis='y',alpha=.22)
        axis.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('HOTA')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=5,
               frameon=False,fontsize=8.5)
    path = REPORT.with_suffix('.svg')
    fig.savefig(path,metadata={'Date':None})
    path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines())+'\n',
                    encoding='utf-8')
    plt.close(fig)


def main():
    pins, cells, references, summaries, rankings = {},{},{},[],[]
    for budget in BUDGETS:
        pins[budget],cells[budget],references[budget] = official_inputs(budget)
        for d in ('C3','C4'):
            base = cells[budget][d,'P']
            name,(h,c,t) = max(((arm,cells[budget][d,arm]) for arm in ARMS[1:]),key=lambda x:x[1][0])
            assert all(cells[budget][d,arm][1]>=base[1] and cells[budget][d,arm][2]>=base[2] for arm in ARMS[1:])
            row = next(x for x in references[budget] if x[:3]==[d,'P',name])
            assert abs(row[-3]-(base[0]-h))<1e-9
            summaries.append([d,budget,*base,name,h,c,t,*row[-3:]])
            a = [x for x in references[budget] if x[0]==d and x[1].startswith('P_AT_FACE')]
            b = [x for x in references[budget] if x[0]==d and x[2].startswith('FACE') and x[2].endswith('_AT_P')]
            assert len(a)==len(b)==2
            for forward in a:
                opponent = forward[2]
                backward = next(x for x in b if x[2]==opponent+'_AT_P')
                rankings.append([d,budget,opponent,*forward[-3:],*backward[-3:]])
    assert cells['F25']==cells['EARLY']
    plot(cells)
    new = sum(pins[budget]['evaluated_units'] for budget in ('F15','F20','EARLY'))
    write(REPORT.with_suffix('.json'),dict(references=pins,cells=summaries,rankings=rankings,
          curve_sha256=sha(REPORT.with_suffix('.svg')),new_units=new))
    REPORT.with_suffix('.md').write_text('\n\n'.join((
        '# SportsMOT 五档同信息预算曲线',
        f'F15、F20、EARLY 共评测 {new} 份派生预测，并列封存的 F10 与 F25。'
        '两方向覆盖相同 45 个剪辑。所有对照用 9,352D、4,800 步和同一队服读出。'
        '逐视频按实际视觉 token 与调用数同时上配。',
        table(['方向','档','主 HOTA','调用','token','最强对照','对照 HOTA','对照调用','对照 token',
               'HOTA 差','95% 下界','95% 上界'],summaries),
        '全部 10 个同信息比较区间下界为正。图上 F25 和 EARLY 重合，两个方向都未节省教师调用。',
        f'![SportsMOT actual visual tokens and HOTA]({REPORT.with_suffix(".svg").name})',
        table(['方向','档','双视野对照','固定对照人数差','下界','上界','固定主人数差','下界','上界'],rankings),
        '主方法人数下的排序优势不等同于在对照人数下的排序优势。请结合完整双向表判断。'
        '费用使用真实问答计量，五档整体仍使用封存问答重放。独立冷启动速度只在固定 C3 单视频实测。',
        ' '.join(f'[{b}]({x["path"].removesuffix(".json")}.md)' for b,x in pins.items()) +
        f' · [事前登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
