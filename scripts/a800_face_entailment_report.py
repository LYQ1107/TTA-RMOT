"""Run official TrackEval after sealing, then audit query implications with separate GT."""
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

from scripts.a800_face_entailment import ROOT,MODES,PAIRS,cohort,read,file_sha,atomic_json,subset_metadata,mask_from_seal,violations
from scripts.a800_face_identity_edge_full import official_part
from scripts.a800_face_measurement_tables import PUBLIC,table,ci
from scripts.a800_face_predicate_ceiling import matrices
from scripts.a800_face_stay_switch_analysis import labels
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_raw_comparisons import full_metrics
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt


def unit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target']
    rc=read(ROOT/p/v/'sealed.json');assert rc['gt']==0
    md=subset_metadata(t,v);edges=rc['edges']
    stats=Counter(units=1,queries=len(rc['descriptions']),parsed=sum(a['predicates'] is not None for a in rc['descriptions']),
                  covered=len(set(i for pair in edges for i in pair)),edges=len(edges),strict=rc['strict_edges'],
                  calls=rc['calls'],wall=rc['wall'])
    if edges:
        _,truth=labels(md,t,v)
        stats['candidate_gt_violations']=violations(truth,edges)
        keys=[e['expression_id'] for e in md['episodes']]
        sets={i:{(frame,tr) for frame,items in load_eval_gt(gt_root(t),v,keys[i]).items() for tr,_ in items}
              for i in set(j for edge in edges for j in edge)}
        for i,j in edges:
            stats['gt_violations']+=len(sets[i]-sets[j]);stats['gt_antecedents']+=len(sets[i])
    for m,num in rc['violations'].items():stats['viol_'+m]=num
    for h in rc['history']:
        for k in ('checks','changed','base_loss','projected_loss'):stats[k]+=h[k]
    if rc['history']:stats['w_final']+=rc['history'][-1]['next'];stats['w_units']+=1
    bymode={};t0=dict(rc['parent'],method='PARENT')
    for a in [t0,*rc['tasks']]:
        data=sum(matrices(Path(a['folder'])).values())
        bymode[a['method']]=dict(task=a, stat=data)
    return p,v,stats,bymode


def main():
    official_part(ROOT/'full_seal.json',ROOT/'official.json')
    with ProcessPoolExecutor(10) as ex: all_=list(ex.map(unit,cohort('full')))
    old=read(PUBLIC/'face_spatial_factor_20261201.json');refs=old['directions']
    rows=[];uncertainty=[];coverage=[];details={}
    for p in PAIRS:
        subset=[u for u in all_ if u[0]==p]
        stats=sum([u[2] for u in subset],Counter());metrics={};byvideo={}
        for m in ('PARENT',*MODES):
            summary=full_metrics([u[3][m]['task'] for u in subset]);metrics[m]=summary
            g=defaultdict(lambda:np.zeros((2,19)))
            for _,v,_,modes in subset:g[v.rsplit('_c',1)[0]]+=modes[m]['stat']
            byvideo[m]=np.array([g[k] for k in sorted(g)])
            assert abs(hota(byvideo[m].sum(0))-summary['HOTA'])<1e-7
        h={m:r['HOTA'] for m,r in metrics.items()}
        expected=next(r[4] for r in old['rows'] if r[0]==p)
        assert abs(expected-h['PARENT'])<1e-7
        ref=refs[p]['reference']
        same=max(ref[k]['HOTA'] for k in ('25_SINGLE','25_FACE','25_POOLED'))
        rows.append([p,*[h[m] for m in ('PARENT',*MODES)],h['RECURSIVE']-h['PARENT'],
                     h['RECURSIVE']-same,h['RECURSIVE']-ref['100_SINGLE']['HOTA'],h['RECURSIVE']-ref['100_FACE']['HOTA']])
        n=len(byvideo['PARENT']);ints={}
        if p not in ('C2','C5'):
            draws=np.random.RandomState(0).randint(0,n,(2000,n))
            for m in ('PARENT','PROJECT','SHUFFLED'):
                a=np.array([hota(z) for z in byvideo['RECURSIVE'][draws].sum(1)])
                b=np.array([hota(z) for z in byvideo[m][draws].sum(1)])
                ints[m]=np.quantile(a-b,[.025,.975]).tolist()
        uncertainty.append([p,n,*[ci(ints.get(m)) for m in ('PARENT','PROJECT','SHUFFLED')]])
        coverage.append([p,*[stats[k] for k in ('queries','parsed','covered','edges','gt_antecedents','gt_violations',
                    'candidate_gt_violations','viol_PARENT','viol_PROJECT','viol_RECURSIVE','calls','checks','changed')]])
        details[p]=dict(metrics=metrics,stats=stats,ci=ints)
    rows.append(['六向等权',*np.mean([r[1:] for r in rows],axis=0).tolist()])
    name='face_entailment_20261201';m=rows[-1]
    atomic_json(PUBLIC/(name+'.json'),dict(rows=rows,directions=details,seal=file_sha(ROOT/'full_seal.json'),
            evaluation=file_sha(ROOT/'official.json')))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 同一物理候选上的跨句蕴含与跟踪结果',
        f'25% 配额，完整 148 个方向–视频，3,506 个表达。递归读出 HOTA {m[5]:.5f}，相对其固定几何父名单 {m[8]:+.5f}，'
        f'相对同费最强 {m[9]:+.3f}，相对满费单框/双视野 {m[10]:+.3f}/{m[11]:+.3f}。',
        table(['方向','父','保序','仅严格包含','置乱图','递归','递归排/父人数','父排/递归人数','递归减父','减最强同费','减满费单框','减满费双视野'],rows),
        table(['方向','查询','已解析','参与边','蕴含边','GT前件观测','GT违反数','候选匹配违反','父硬违例','保序硬违例','递归硬违例','原问数','独立软答','预报有别'],coverage),
        table(['方向','原视频数','递归减父95% CI','递归减固定','递归减错配'],uncertainty),
        '每条边从具体句指向一般句；同一观测可涉及多条边。GT违反数匹配同帧同官方身份，候选匹配违反数匹配同帧同固定 MOT 身份。集合重叠和独立一对一指派均可产生差异。开发集 GT 仅在封存后用于评价。每个方向另由19个阈值的充分统计量复核。保序解的数值单调性和严格大于 .5 的硬名单分开核验。当前读出复用 14,038 个真实软答，原有视觉成本照计，新增教师调用为 0。[完整指标、归因与收据](face_entailment_20261201.json) · [登记与算法](face_entailment_protocol_20261201.md)'])+'\n')


if __name__=='__main__':main()
