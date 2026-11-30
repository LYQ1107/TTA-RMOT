"""Post-hoc decomposition of an already sealed official HOTA gap by expression type."""
from collections import defaultdict,Counter
import csv
from itertools import permutations
from pathlib import Path
import numpy as np

from scripts.a800_face_chromatic import OUT,MeasuredQueries,cases,read,file_sha,atomic_json
from scripts.a800_face_conditional_transfer import PUBLIC,KD,CONTROLS
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_stream25_report import hota

GROUPS=('无颜色线索','含额外运动/方位条件','单区域颜色','双区域颜色','亮暗')


def read_stats(folder):
    d=folder/'results/pedestrian_detailed.csv'
    assert file_sha(d)==read(folder/'official_completion.json')['detailed_sha256']
    result={}
    with d.open() as f:
        for r in csv.DictReader(f):
            if r['seq']=='COMBINED':continue
            a,tp,fp,fn=[np.array([float(r[k+'___'+str(t)]) for t in range(5,100,5)]) for k in ['AssA','HOTA_TP','HOTA_FP','HOTA_FN']]
            result[r['seq']]=np.stack([a*tp,tp+fp+fn])
    return result


def report():
    full=read(PUBLIC/'face_chromatic_20261201.json')['results']['full']
    arms=['BASE','COLOR','KD']
    summed=defaultdict(lambda:np.zeros((3,5,2,19)))
    counts=defaultdict(Counter)
    textual=defaultdict(lambda:defaultdict(lambda:np.zeros((3,2,19))))
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        qs=read(Path(c['temporal_queries']))['queries']
        md=MeasuredQueries([q['query_text'] for q in qs])
        best=max(CONTROLS,key=lambda k:full[p]['metrics'][k]['HOTA'])
        ctr=read(KD/'units'/p/v/'sealed.json')
        kd=next(t for t in ctr['tasks'] if t['method']=='FIXED4800_'+CONTROLS[best]+'_MATCH25')
        stats=[read_stats(OUT/'replay'/p/v/k) for k in arms[:2]]+[read_stats(Path(kd['folder']))]
        for i,q in enumerate(qs):
            seq=v+'+'+q['query_id']
            g=0 if md.group[i]<0 else 1 if md.veto[i] else int(md.group[i])+2
            s=np.stack([d.pop(seq) for d in stats])
            summed[p][:,g]+=s;counts[p][g]+=1
            textual[p][q['query_text']]+=s
        assert all(not d for d in stats)
    result={};lines=['# 六方向的剩余精度差距来自哪些查询','','事后归因。每次以整个查询序列为单位替换官方充分统计量。在五种互斥的查询类别上按全部 120 种替换顺序求平均，所得贡献严格加和到六个方向各自的总 HOTA 差。负数表示前一方法在该类查询上拖低整体分数。']
    for i,j in [(1,0),(1,2)]:
        rows=[]
        for p in sorted(summed):
            totals=summed[p];start=totals[j].sum(0);end=totals[i].sum(0)
            gap=float(hota(end)-hota(start));contrib=np.zeros(5)
            for perm in permutations(range(5)):
                s=start.copy()
                for g in perm:
                    ns=s+totals[i,g]-totals[j,g]
                    contrib[g]+=float(hota(ns)-hota(s))/120
                    s=ns
            assert abs(contrib.sum()-gap)<1e-9
            lengths=counts[p]
            best=max(CONTROLS,key=lambda k:full[p]['metrics'][k]['HOTA'])
            for ai,method in enumerate(['replay/BASE','replay/COLOR',best]):
                assert abs(float(hota(totals[ai].sum(0)))-full[p]['metrics'][method]['HOTA'])<1e-9
            key=arms[i]+' minus '+arms[j]
            textdiff={q:float(hota(start+s[i]-s[j])-hota(start)) for q,s in textual[p].items()}
            result.setdefault(p,{})[key]=dict(gap=gap,shapley=dict(zip(GROUPS,contrib)),seqs={GROUPS[k]:lengths[k] for k in range(5)},
                single_query_replacement=textdiff)
            rows.append([p,*list(contrib),gap])
        lines+=['','## '+key,'',table(['方向',*GROUPS,'总差值'],rows)]
    lines+=['','## C4 与最强 KD 差距最大的查询','','每次只把该文本在所有视频上的 KD 输出换成颜色方法，表中是在这种条件下整个 C4 的 HOTA 变化。不同文本的单独替换值不可相加。','',
        table(['原始文本','单独替换影响'],sorted(result['C4']['COLOR minus KD']['single_query_replacement'].items(),key=lambda x:x[1])[:12]),
        '','单域分类依据固定词表对文本的解析。“无颜色线索”可包含角色、队名和泛称。贡献是对既有输出误差的描述，不能直接推出相应模块的因果贡献。']
    atomic_json(PUBLIC/'face_chromatic_attribution_20261201.json',result)
    (PUBLIC/'face_chromatic_attribution_report_20261201.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':report()

