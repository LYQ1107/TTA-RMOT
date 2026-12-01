"""Post-seal query slices for the 148-unit experiment using the existing route annotations."""
from collections import defaultdict
import csv
from pathlib import Path
from scripts.analyze_pf_video_uncertainty import HOTA,unpack
from scripts.a800_face_set_online import OUT,cases,read,file_sha,atomic_json
from scripts.a800_face_shared_scene_report import PUBLIC,task
from scripts.a800_face_measurement_tables import table
from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics


def main():
    assert read(OUT/'official_eval.json')['total_tasks']==2220
    category=read(Path('results/runs/multidomain_generality_20261101/source_query_categories.json'))['mapping']
    metric=HOTA({'PRINT_CONFIG':False})
    fields=defaultdict(dict)
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        tags={}
        for q in read(Path(c['temporal_queries']))['queries']:
            key=v+'+'+q['query_id']
            names=['requested_'+q['view']]
            if c['target']=='KITTI-V2':
                names.append(category[key])
                a=parse_v4_query_semantics([q['query_text']])[0]
                if a['side']:names.append('side')
                if a['mot'] or a['hdir']:names.append('motion_or_heading')
            tags[key]=names
        for arm,readout in [('ORIGINAL','VISUAL'),('RECURSIVE','VISUAL'),('RECURSIVE','MEMORY')]:
            d=Path(task(OUT/arm/p/v,readout)['folder'])
            detail=d/'results/pedestrian_detailed.csv'
            assert file_sha(detail)==read(d/'official_completion.json')['detailed_sha256']
            with detail.open() as f:
                for row in csv.DictReader(f):
                    seq=row['seq']
                    if seq=='COMBINED':continue
                    value=unpack(row,metric)
                    for group in tags[seq]:fields[p,group,arm+'/'+readout][seq]=value
    result=defaultdict(dict)
    for (p,g,m),rows in fields.items():
        agg=metric.combine_sequences(rows)
        result[p+'/'+g][m]=dict(episodes=len(rows),**{k:100*float(agg[k].mean()) for k in ('HOTA','DetPr','DetRe','DetA','AssA')})
    rows=[]
    for k,values in sorted(result.items()):
        a,b,c=[values[m] for m in ('ORIGINAL/VISUAL','RECURSIVE/VISUAL','RECURSIVE/MEMORY')]
        rows.append([k,a['episodes'],a['HOTA'],b['HOTA'],c['HOTA'],c['HOTA']-a['HOTA'],c['DetPr']-a['DetPr'],c['DetRe']-a['DetRe']])
    atomic_json(PUBLIC/'face_set_slices_20261201.json',result)
    (PUBLIC/'face_set_slices_20261201.md').write_text('# 全量实验的表达类别与精确率/召回率\n\n'+table(
        ['方向/类别','序列','原视觉','递归选题的视觉','递归选题与记忆','总 HOTA 差','DetPr 差','DetRe 差'],rows)+
        '\n\n各切面内用官方 HOTA combine_sequences 合并。KITTI 的 car/pedestrian 为已封存的官方离线映射；方位及动静按旧语义规则标识。requested_* 为历史表达路由标注，本轮实际输入均为同一双视野接口。不同类型的切面可能重叠。\n')
    print('slices', len(rows))


if __name__=='__main__':main()
