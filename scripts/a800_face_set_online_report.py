"""Pool sealed 25% online set decisions and compare each registered control."""
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from scripts.a800_face_set_online import ARMS, READS, OUT, PAIRS, cases, read, file_sha, atomic_json
from scripts.a800_face_shared_scene_report import metrics, task, KD, KD100, CONTROLS, PUBLIC
from scripts.a800_face_stream25_report import official, hota
from scripts.a800_face_measurement_tables import table


def collect(pair, videos):
    groups = defaultdict(list)
    costs = {}
    for arm in ARMS:
        total = Counter()
        peak = 0
        for v in videos:
            d = OUT / arm / pair / v
            seal = read(d / 'sealed.json')
            assert seal['GT_open_attempts'] == 0
            peak = max(peak, seal['peak'])
            for key in ('logical_calls','newly_computed','resumed','forward','wall','visual_tokens','verified'):
                total[key] += seal[key]
            total.update(seal['events'])
            for step in read(d / 'forecasts.json'):
                total['batches'] += 1
                total['actual_switches'] += step['actual'] != step['original']
                total['recursive_vs_fixed_choices'] += step['recursive'] != step['fixed']
            for job in seal['tasks']:
                groups[arm+'/'+job['method']].append(job)
        costs[arm] = dict(total, peak_GiB=peak/2**30)
    for tag, kind in CONTROLS.items():
        for budget, root, suffix in [('25', KD, 'MATCH25'), ('100', KD100, 'FULL')]:
            method = 'FIXED4800_'+kind+'_'+suffix
            groups[budget+'/'+tag] = [task(root/'units'/pair/v, method) for v in videos]
    return groups, costs


def summarize_pair(pair, videos, historical):
    groups, costs = collect(pair, videos)
    report = {}
    cluster = [v.rsplit('_c',1)[0] if PAIRS[pair][1]=='SportsMOT' else v for v in videos]
    unique = sorted(set(cluster))
    cluster_stats = {}
    for method, tasks in groups.items():
        pooled = metrics(tasks)
        units = np.stack([official([t]) for t in tasks])
        assert abs(hota(units.sum(0)) - pooled['HOTA']) < 1e-9
        pooled['prediction_rows'] = sum(read(Path(t['folder'])/'predictions_seal.json')['prediction_rows'] for t in tasks)
        report[method] = pooled
        cluster_stats[method] = np.stack([units[np.array(cluster)==v].sum(0) for v in unique])
    original = report['ORIGINAL/VISUAL']['HOTA']
    assert abs(original - historical['results'][pair]['metrics']['VISUAL']['HOTA']) < 1e-9
    for a in ARMS[1:]:
        assert costs[a]['logical_calls'] == costs['ORIGINAL']['logical_calls']
        assert costs[a]['newly_computed']+costs[a]['resumed'] == costs[a]['logical_calls']
    primary = 'RECURSIVE/MEMORY'
    comparisons = [(primary, x) for x in report if x!=primary and '_AT_' not in x]
    for tag in CONTROLS:
        comparisons += [('RECURSIVE/P_AT_'+tag, '25/'+tag), (primary, 'RECURSIVE/'+tag+'_AT_P')]
    width=len(unique)
    draws=np.random.RandomState(0).randint(width,size=(2000,width)) if PAIRS[pair][1]!='KITTI-V2' else None
    boot = {}
    for a,b in comparisons:
        record = dict(delta=report[a]['HOTA']-report[b]['HOTA'], clusters=width)
        if draws is not None:
            ha,hb=(hota(cluster_stats[k][draws].sum(1)) for k in (a,b))
            record['CI95']=np.percentile(ha-hb,[2.5,97.5]).tolist()
        boot[a+' minus '+b]=record
    return dict(metrics=report, cost=costs, comparisons=boot, videos=videos, source_clusters=unique)


def report():
    evaluation = read(OUT/'official_eval.json')
    master = read(OUT/'before_GT.json')
    assert len(master['units'])==444 and len(master['tasks'])==2220
    assert all(file_sha(Path(p)/'sealed.json')==sha for p,sha in master['units'].items())
    historical=read(PUBLIC/'face_pair_visual_full_20261201.json')
    all_cases=cases()
    results={p:summarize_pair(p, sorted(c['evaluated_video'] for c in all_cases if c['pair']==p),historical) for p in PAIRS}
    main=[]; control=[]; cost=[]; matched=[]; effects=[]
    for p,res in results.items():
        data=res['metrics']
        h=lambda k:data[k]['HOTA']
        primary=h('RECURSIVE/MEMORY')
        controls=[h(n+'/'+k) for n in ('25','100') for k in CONTROLS]
        control.append([p,*controls])
        main.append([p,*[h(k) for k in ('ORIGINAL/VISUAL','ORIGINAL/MEMORY','FIXED/MEMORY','RECURSIVE/VISUAL','RECURSIVE/FRAME','RECURSIVE/MEMORY')],
                     primary-h('ORIGINAL/VISUAL'),primary-max(controls[:3]),primary-max(controls[3:])])
        m=data['RECURSIVE/MEMORY']
        effects.append([p,*[m[k] for k in ('DetA','AssA','IDF1','IDSW','prediction_rows')]])
        for tag in CONTROLS:
            matched.append([p,tag,h('RECURSIVE/P_AT_'+tag)-h('25/'+tag),primary-h('RECURSIVE/'+tag+'_AT_P')])
        for a,c in res['cost'].items():
            cost.append([p,a,c['logical_calls'],c['newly_computed'],c['resumed'],c.get('actual_switches',0),c['verified'],
                         c.get('added',0),c.get('removed',0), c['forward'],c['wall'],c['peak_GiB']])
    means=np.array([r[1:] for r in main]).mean(0).tolist()
    main.append(['六方向均值',*means])
    def average(rows):
        return rows+[['六方向均值',*np.array([r[1:] for r in rows]).mean(0).tolist()]]
    from scripts.a800_face_measurement_tables import ci
    intervals=[[p,*(ci(results[p]['comparisons']['RECURSIVE/MEMORY minus '+k].get('CI95')) for k in
                    ('ORIGINAL/VISUAL','FIXED/MEMORY','25/SINGLE','100/SINGLE'))] for p in PAIRS]
    stem='face_set_online_20261201'
    atomic_json(PUBLIC/(stem+'.json'),dict(results=results,evaluation=evaluation,
        root=str(OUT),seal=file_sha(OUT/'before_GT.json'),scope='25 percent; 148 direction-videos; 3506 episodes'))
    sections=['# 25% 预算下，集合决策怎样改变下一次注视',
        f'在 148 个方向–视频、3,506 个表达序列上，递归注视配合持续到下次状态改变的身份纠错，六方向平均 HOTA 为 {means[5]:.3f}，相对原视觉读出 {means[6]:+.3f}，相对逐方向最强同费、满费蒸馏分别为 {means[7]:+.3f}、{means[8]:+.3f}。两条新注视流各自支付教师调用。原注视流重放已封存的真实回答，逐单元检查原预测。',
        table(['方向','原视觉','原注视+记忆','固定注视+记忆','递归注视+视觉','递归注视+当前帧','递归注视+记忆','较原视觉','较同费最强','较满费最强'],main),
        table(['方向','DetA','AssA','IDF1','IDSW','输出行数'],effects),
        '## 固定配方蒸馏与双向数量匹配',
        table(['方向',*[n+'/'+k for n in ('25%','100%') for k in CONTROLS]],average(control)),
        '同一帧、同一句的输出人数相等。两列为本方法排序相对对照排序的 HOTA 差，正值支持排序优势。',
        table(['方向','对照','使用对照人数','使用本方法人数'],matched),
        '## 配对不确定性',
        'Dance 按视频、SportsMOT 按原视频来源聚类，各取 2,000 次、seed 0。每次重新汇合官方统计量。KITTI 的四个视频仅报告点估计。',
        table(['方向','较原视觉','较固定注视+记忆','较同费单框','较满费单框'],intervals),
        '## 实际工作量',
        table(['方向','动作','逻辑问数','新回答','恢复命中','改注视对象批数','独立校准对','新增行','删除行','教师秒','单元墙钟和/秒','峰值 GiB'],cost),
        '新问数按已封存单元的执行收据统计。原动作的零新问为历史回放。单元墙钟之和含并行和资源共享。三条流沿用预计算学生分数、冻结 DINOv2 ViT-B/14 外观描述符（86,580,480 参数），教师为同一冻结 Qwen3-VL-2B。严格从原图到输出的冷启动速度需要包含公共特征提取。全部数据已参与方法开发。生成侧 GT 打开次数为零。',
        '[预注册](face_set_online_protocol_20261201.md) · [全部指标、比较区间与收据](face_set_online_20261201.json)']
    (PUBLIC/(stem+'.md')).write_text('\n\n'.join(sections)+'\n')
    print(table(['方向','原视觉','原注视+记忆','固定注视+记忆','递归视觉','递归帧','递归记忆','较原','较同费','较满费'],main),flush=True)


if __name__=='__main__':
    report()
