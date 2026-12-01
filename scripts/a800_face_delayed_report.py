"""Pool sealed delayed-evidence arms and report fixed-support GT corrections separately."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.a800_face_delayed_online import OUT, READOUTS, PAIRS, cases, selection, read, atomic_json, file_sha
from scripts.a800_face_shared_scene_report import PUBLIC, task, metrics, KD, KD100, CONTROLS
from scripts.a800_face_measurement_tables import table,ci
from scripts.a800_face_stream25_report import official,hota


def report(full,oracle):
    scope='full' if full else 'pilot'
    stem='full_B0' if full else 'online'
    check=read(OUT/(stem+'_eval.json'))
    master=read(OUT/(stem+'_before_GT.json'))
    assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    arms=('B0',) if full else ('B0','B1')
    oracle_prefix='full_B0_oracle' if full else 'oracle'
    if oracle:
        o=read(OUT/(oracle_prefix+'_eval.json'));om=read(OUT/(oracle_prefix+'_seal.json'))
        assert all(file_sha(Path(d)/'sealed.json')==h for d,h in om['units'].items())
        assert o['total_tasks']==len(om['tasks'])
    results={};main=[];cost=[];bounds=[];cis=[]
    for p in PAIRS:
        cs=cases() if full else selection(p)
        vids=sorted(c['evaluated_video'] for c in cs if c['pair']==p)
        parent=[v.rsplit('_c',1)[0] if p in ('C3','C4') else v for v in vids]
        ids,idx=np.unique(parent,return_inverse=True)
        draws=np.random.RandomState(0).randint(len(ids),size=(2000,len(ids)))
        weights=np.eye(len(ids))[draws].sum(1)[:,idx]
        kd={}
        for tag,root,suffix in [('25',KD,'MATCH25'),('100',KD100,'FULL')]:
            for k,kind in CONTROLS.items():
                kd[tag+'/'+k]=metrics([task(root/'units'/p/v,'FIXED4800_'+kind+'_'+suffix) for v in vids])['HOTA']
        high=[max(z for key,z in kd.items() if key.startswith(t+'/')) for t in ('25','100')]
        pair_results={}
        for arm in arms:
            ds=[OUT/'online'/arm/p/v for v in vids]
            units=[read(d/'sealed.json') for d in ds]
            ms={};stats={}
            for key in READOUTS:
                tasks=[task(d,key) for d in ds]
                ms[key]=metrics(tasks);stats[key]=np.stack([official([t]) for t in tasks])
                ms[key]['video_HOTA']=hota(stats[key]).tolist()
            b={key:hota(np.einsum('nu,uij->nij',weights,a)) for key,a in stats.items()}
            intervals={k:np.percentile(b[k]-b['VISUAL'],[2.5,97.5]).tolist() for k in ('DIRECT','RECURSIVE') if full and len(ids)>4}
            h=[ms[k]['HOTA'] for k in READOUTS]
            main.append([arm,p,*h,*high,h[2]-h[0],h[2]-high[0],h[2]-high[1]])
            if full:cis.append([p,h[2]-h[0],ci(intervals.get('RECURSIVE'))])
            counts=Counter()
            for u in units:counts.update({k:u[k] for k in ('original_calls','actual_calls','supported','swaps','verified','wall_seconds')})
            cost.append([arm,p,len(vids),*[counts[k] for k in ('original_calls','actual_calls','swaps','supported','verified','wall_seconds')]])
            val=dict(metrics=ms,counts=dict(counts),CIs=intervals)
            if oracle:
                ods=[OUT/'oracle'/arm/p/v for v in vids];bound={}
                for key in ('ID','QUERY'):
                    ot=[task(d,'ORACLE_'+key) for d in ods]
                    per=metrics(ot);zz=Counter()
                    for d in ods:zz.update(read(d/'sealed.json')['diagnosis'][key])
                    bound[key]=dict(metrics=per,counts=dict(zz))
                    bounds.append([arm,p,key,per['HOTA'],per['HOTA']-h[0],zz['supported'],zz['recovered'],zz['false_negative']-zz['recovered'],zz['removed_false'],zz['false_positive']-zz['removed_false']])
                val['GT_corrections']=bound
            pair_results[arm]=val
        results[p]=dict(videos=vids,physical_video_clusters=len(ids),controls=kd,arms=pair_results)
    for arm in arms:
        x=[r[2:] for r in main if r[0]==arm];main.append([arm,'六方向等权',*np.mean(x,axis=0).tolist()])
    base='face_delayed_'+scope+('_oracle' if oracle else '')+'_20261201'
    out=dict(root=str(OUT),online_master_sha=file_sha(OUT/(stem+'_before_GT.json')),online_tasks=check,results=results)
    if oracle:out.update(oracle_master_sha=file_sha(OUT/(oracle_prefix+'_seal.json')),oracle_tasks=o['total_tasks'])
    atomic_json(PUBLIC/(base+'.json'),out)
    sections=['# '+('全量 148 个方向–视频' if full else '先导 12 个方向–视频')+'的延迟核查与官方 HOTA',
              '25% 预算。V 沿用原读出，D 将已问身份的教师创新量带到其后两秒，R 用此前真实复核拟合该创新量的权重。B0 精确重放原问答且 V 的预测逐行一致。B1 在同一时钟、同一表达下允许把最后一个名额换给另一人，每个候选用冻结教师重新回答。',
              table(['动作','方向','V','D','R','同费最强 KD','满费最强 KD','R 减 V','R 减同费','R 减满费'],main),
              '两组 KD 均使用逐方向最强的单框、同视野普通 KD 或 pooled 对照；各个对照的 HOTA 独立列在机器表。普通 KD 使用全部 9,352 维和 4,800 步。六方向等权；方向内依官方 TP 权重合并后计算 HOTA。所有视频为已开发的验证集。']
    if full:sections.append(table(['方向','R 减 V','按原视频聚类的 95% CI，2,000 次'],cis))
    sections.extend([table(['动作','方向','方向–视频','方法的实际问答预算','本次新调用','换人','后续同人同句观测','付费再次核查','逐单元循环累计秒'],cost),
        '生成阶段 GT 打开次数为零。B0 的回放时间仅是已付费问答复用的耗时；共享卡上 B1 的单元时间计入其真实调用。冷启动端到端速度须另据同卡同批对照衡量。'])
    if oracle:sections.extend(['## 封存后用 GT 替换局部预测的诊断',
        'ID 只修正同句同人两秒支持上的成员关系，QUERY 允许修正同句话最近问过之后两秒内的所有人。后者使用其它候选的真实标签。二者给出固定可触达范围的完整成员关系纠错和对应官方 HOTA；对 HOTA 的非线性匹配没有作数学上界保证。',
        table(['动作','方向','GT 可修正范围','诊断 HOTA','相对 V','覆盖观测','找回漏选','余下漏选','删除误选','余下误选'],bounds)])
    sections.append('[包含逐方向指标、对照、视频名称和收据哈希的机器表]('+base+'.json)')
    (PUBLIC/(base+'.md')).write_text('\n\n'.join(sections)+'\n')
    print(table(['动作','方向','V','D','R','同费 KD','满费 KD','R−V','R−同费','R−满费'],main),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--full',action='store_true');a.add_argument('--oracle',action='store_true')
    args=a.parse_args();report(args.full,args.oracle)
