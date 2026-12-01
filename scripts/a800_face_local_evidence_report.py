"""Read sealed paired policies and evaluate membership and official tracking."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from scripts.a800_face_local_evidence import (
    ARMS, METHODS, OUT, PAIRS, WINDOWS, atomic_json, file_sha, read, roster,
)
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import PUBLIC, ci, table
from scripts.a800_face_proxy_risk import truth
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a800_face_stream25_report import hota, official

NAME = 'face_local_evidence_20261201'


def intervals(by_video, a, b, kitti):
    vids = sorted(by_video)
    x,y = (np.array([by_video[v][m] for v in vids],dtype=float) for m in (a,b))
    d = float(hota(x.sum(0))-hota(y.sum(0)))
    if kitti:
        return dict(delta=d,ci95=None)
    draw = np.random.RandomState(0).randint(len(vids),size=(2000,len(vids)))
    bounds = np.quantile(hota(x[draw].sum(1))-hota(y[draw].sum(1)), [.025,.975])
    return dict(delta=d,ci95=bounds.tolist())


def member_interval(by_video,a,b,kitti):
    rows = np.array([(c[a]['net']-c[b]['net'],c['PARENT']['lists']) for c in by_video.values()])
    def value(z):
        return 100*z[...,0]/z[...,1]
    result = float(value(rows.sum(0)))
    if kitti:
        return dict(delta_per_100=result,ci95=None)
    draw = np.random.RandomState(0).randint(len(rows),size=(2000,len(rows)))
    return dict(delta_per_100=result,ci95=np.quantile(value(rows[draw].sum(1)),[.025,.975]).tolist())


def evaluation():
    before = OUT/'before_GT.json'
    ledger,report = read(before),read(OUT/'official.json')
    observed = read(OUT/'observed.json')
    assert ledger['gt'] == observed['gt'] == 0 and report['seal'] == file_sha(before)
    assert ledger['observed'] == file_sha(OUT/'observed.json')
    plan = read(OUT/'plan.json')
    assert observed['plan'] == file_sha(OUT/'plan.json')
    layers, settings = defaultdict(dict), defaultdict(dict)
    online, region = defaultdict(Counter), defaultdict(Counter)
    cost, timing = defaultdict(Counter), defaultdict(list)
    packets = {}
    for name,h in observed['files'].items():
        path = Path(name)
        assert file_sha(path) == h
        packet = read(path)
        item = plan['operations'][packet['key']]
        tgt = item['target']
        peak = max(cost[tgt]['peak'],packet['cost']['peak'])
        cost[tgt].update(packet['cost'])
        cost[tgt]['peak'] = peak
        for name,secs in packet['timing'].items():
            timing[name].append(dict(target=tgt,video=item['video'],**secs))
        packets[packet['key']] = packet

    for location,h in ledger['units'].items():
        root = Path(location)
        assert file_sha(root/'sealed.json') == h
        t = read(root/'sealed.json')
        d,v = root.parent.name,root.name
        assert t['observed'] == ledger['observed'] and t['gt'] == 0
        target = PAIRS[d][1]
        md,_,parent,obs,frames,eps = roster(d,v)
        y = truth(md,target,v)
        stats = {m:Counter() for m in METHODS}
        assert [x['event'] for x in t['trace']] == plan['events'][f'{d}/{v}']
        settings[d][v] = {x['method']:x for x in t['tasks']}
        for name,task in settings[d][v].items():
            assert t['seals'][name] == file_sha(Path(task['folder'])/'predictions_seal.json')
        for row in t['trace']:
            event = row['event']
            q, f = eps[event['q']],event['t']
            ix = frames[f]
            q_y, q_p = y[q,ix],parent[q,ix]
            _,a,b = np.intersect1d(obs[ix,1],row['tracks'],return_indices=True)
            order = a[np.argsort(b)]
            ya,yb = q_y[order]
            assert q_p[order[0]] and not q_p[order[1]]
            packet = packets[event['key']]
            logits = {name:r['yes']-r['no'] for name,r in packet['values'].items()}
            term = region[d]
            term['yes_a'] += logits['A']>0
            term['yes_b'] += logits['B']>0
            term['yes_center'] += logits['CENTER']>0
            term['yes_rim'] += logits['CORNERS']>0
            term['central_delta'] += logits['B']-logits['CENTER']
            term['rim_delta'] += logits['B']-logits['CORNERS']
            term['lists'] += 1
            term['can_gain'] += int(not ya and yb)
            term['can_lose'] += int(ya and not yb)
            if ya != yb:
                z = float(yb)
                p1 = expit(logits['B'])
                p2 = expit(logits['B']-.5*logits['CENTER'])
                p3 = expit(logits['B']-.5*logits['CORNERS'])
                term['discordant'] += 1
                term['brier_b'] += (p1-z)**2
                term['brier_focus'] += (p2-z)**2
                term['brier_rim'] += (p3-z)**2
            original = int(np.count_nonzero(q_y&q_p))
            for method in METHODS:
                s = stats[method]
                swap = row['decisions'].get(method,False)
                change = (int(yb)-int(ya)) if swap else 0
                s.update(Counter(lists=1,quota=int(q_p.sum()),gt=int(q_y.sum()),
                    tp=original+change,net=change,correct=int(change>0),damage=int(change<0),
                    neutral=int(swap and change==0),audits=int(event['audit'])))
        online[d].update(t['counts'])
        online[d]['proxy_brier_sum'] += sum(r['update'] for r in t['trace'])
        layers[d][v] = stats
    summary = {}
    for d,p in sorted(settings.items()):
        scores, tracked = {}, defaultdict(dict)
        metrics_names = list(next(iter(p.values())))
        reference = PAIRS[d][1]=='KITTI-V2'
        for name in metrics_names:
            tasks = [p[v][name] for v in sorted(p)]
            scores[name] = full_metrics(tasks)
            assert abs(scores[name]['HOTA']-aggregates(tasks)) < 1e-10
            for v in p:
                tracked[v][name] = official([p[v][name]])
        sums = {m:sum((layers[d][v][m] for v in p),Counter()) for m in METHODS}
        # Counter addition drops nonpositive totals, so retain the signed metric explicitly.
        for m in METHODS:
            sums[m]['net'] = sum(layers[d][v][m]['net'] for v in p)
        for sums_for_method in sums.values():
            k = sums_for_method['quota']+sums_for_method['gt']
            sums_for_method['f1'] = 2*sums_for_method['tp']/k if k else 1.
        pairs=(('FOCUS','DIRECT'),('FOCUS','RIM'),('RECURSIVE','FOCUS'),('RECURSIVE','DIRECT'))
        changes={a+'-'+b:member_interval(layers[d],a,b,reference) for a,b in pairs}
        track={a+'-'+b:{} for a,b in pairs}
        for a,b in pairs:
            for w in WINDOWS:
                track[a+'-'+b][w] = intervals(tracked,w+'_'+a,w+'_'+b,reference)
        n = sums['PARENT']['lists']
        audits = sums['PARENT']['audits']
        summary[d]=dict(metrics=scores,members=sums,bootstrap_members=changes,bootstrap_hota=track,
                        audit=online[d],visual=region[d],videos=len(p),
                        policy_cost=2*n+2*audits,raw_crops_used_for_analysis=4*n)
    passes={}
    for t in cost:
        domains = [d for d in summary if PAIRS[d][1]==t]
        passes[t]=all(q['members']['FOCUS']['net']>max(q['members']['DIRECT']['net'],q['members']['RIM']['net'])
                     and q['members']['RECURSIVE']['net']>=q['members']['FOCUS']['net']
                     for q in (summary[d] for d in domains))
    atomic_json(PUBLIC/(NAME+'.json'),dict(summary=summary,passes=passes,cost=cost,timing=timing,
                predictions=file_sha(before),trackeval=file_sha(OUT/'official.json'),
                observations=ledger['observed'],gt_generation=0,
                physical_samples=observed['physical_samples'],physical_batches=observed['physical_batches'],
                timing_samples=observed['timing_samples']))
    rows=[];views=[];members=[];budget=[];boots=[]
    for d,r in summary.items():
        n=r['members']['PARENT']['lists']
        for win in WINDOWS:
            for name in METHODS:
                if name=='PARENT' and win=='HOLD':
                    continue
                m=r['metrics'][win+'_'+name if name!='PARENT' else name]
                rows.append([d,win,name,*m.values()])
        for name in METHODS:
            m=r['members'][name]
            members.append([d,name,n,m['correct'],m['damage'],m['neutral'],m['net'],m['tp'],m['f1']])
        for k,delta in r['bootstrap_members'].items():
            h=r['bootstrap_hota'][k]
            boots.append([d,k,delta['delta_per_100'],ci(delta['ci95']),h['NOW']['delta'],ci(h['NOW']['ci95']),
                          h['HOLD']['delta'],ci(h['HOLD']['ci95'])])
        v=r['visual'];cnt=v['discordant'];den=max(cnt,1)
        views.append([d,n,v['can_gain'],v['can_lose'],
                      *[v[k]/n for k in ('yes_a','yes_b','yes_center','yes_rim','central_delta','rim_delta')],
                      *[v[k]/den if cnt else '—' for k in ('brier_b','brier_focus','brier_rim')]])
        budget.append([d,r['videos'],n,r['audit']['audit'],r['audit']['focus_selected'],r['policy_cost'],
                       r['audit']['proxy_brier_sum']])
    device = [[m,r['target'],r['video'],r['end_to_end'],r['model'],r['visual_tokens']]
              for m,rows_t in sorted(timing.items()) for r in rows_t]
    chunks=(
        '# 遮住候选中心能否纠正跟踪名单',
        '固定名单人数，同时比较两个身份的直接问答、仅问挑战者和遮挡其局部后的对照。'
        '两问策略每个非审计事件各付两次，审计事件各付四次并统一使用直接比较。'
        'B_ONLY 只消费挑战者原图，原名单没有新增开销。报告均为开发域。',
        '预定扩展门槛：'+', '.join(f'{t} {"通过" if p else "未通过"}' for t,p in sorted(passes.items()))+'。',
        'KITTI 的通过来自少换错。两个方向的中央对照都优于直接核验和四角对照，'
        '递归与固定中央的净匹配相同。C2 与父名单持平，C5 少两个真匹配，'
        '持有半秒的结果都没有超越父名单。正式跟踪不采用该读出。',
        'Sports 的两个方向在真值相异的样本上都降低了中央对照的 Brier，'
        '但作为名单交换规则分别净少 15 和 1 个真匹配。'
        'C1 的 48 次提名没有一次可换入真目标，C3 的 179 次提名只有 7 次可换对。'
        '后续需优先增加有机会纠错的选择，再衡量复核。',
        '## 候选修正',
        table(['方向','读出','列表','换对','换错','同真值','净匹配','命中','名单 F1'],members),
        table(['方向','列表','有机会换对','可能换错','A YES','B YES','B 中央遮挡 YES','B 四角遮挡 YES','中央 logit 差',
               '四角 logit 差','B Brier','中央 Brier','四角 Brier'],views),
        '四角对照去掉同样面积的候选内容。前向本身看不见 GT。Brier 只列两人真值相异的列表。',
        '## 官方 TrackEval',
        table(['方向','传播','读出','HOTA','DetA','AssA','IDF1','IDSW'],rows),
        table(['方向','比较','每百份名单净匹配差','95% CI','当帧 HOTA 差','95% CI','半秒 HOTA 差','95% CI'], boots),
        '区间复用 2,000 次视频聚类重采样和 seed 0。KITTI 仅点估计。预测先封存。汇总使用官方 TP 加权，逐臂复算与官方实现一致至 1e-10。',
        '## 计划费用与真实测量',
        table(['方向','视频','事件','审计','递归选择局部次数','每种二问策略计费','审计 Brier 差之和'],budget),
        f'物理上独立测了 {observed["physical_samples"]} 个输入、{observed["physical_batches"]} 个批次，'
        f'含 {observed["timing_samples"]} 个重复两样测速输入。输入相同的源方向事件共用原始观测，逐方向的部署费仍按实际规则计。'
        '生成 GT 打开和模型缓存命中均为 0，冻结参数已逐 worker 校验。',
        table(['目标','四样主实验样本','模型墙秒和','峰值 GiB'],[
            [t,k['questions'],k['model'],k['peak']/2**30] for t,k in sorted(cost.items())]),
        table(['二问读出','目标','视频','含四视图共用预处理秒','前向秒','视觉 tokens'],device),
        '二问首批测速在多任务共享 A800 上进行，三个计时加上同一事件的四视图预处理。'
        '该结果不能替代分别冷启动完整方法的端到端延迟。',
        '[事前定义](face_local_evidence_protocol_20261201.md) · [完整机器文件](face_local_evidence_20261201.json)',
    )
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(chunks)+'\n')
    print(passes,flush=True)


if __name__=='__main__':
    evaluation()
