"""Attribute the live F25 KITTI gap by registered expression slices."""
import csv
from collections import defaultdict
from pathlib import Path



from flex_uda.active.foveated_closed_form_core import parse_v4_query_semantics
from scripts import a800_face_causal_pareto_counts as counts
from scripts import a800_face_causal_pareto_kd as kd
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_road_motion import query_group
from scripts.analyze_pf_video_uncertainty import HOTA, unpack

PUBLIC=counts.main.PUBLIC
NAME='face_causal_fair_kitti_slices_20261202'
read,sha,write=counts.read,counts.sha,counts.write
CATEGORY=Path('results/runs/multidomain_generality_20261101/source_query_categories.json')
DIRECTIONS=('C2','C5')


def slice_labels(registered,d):
    fixed=read(CATEGORY)['mapping']
    groups={}
    for item in registered:
        case=item['case']
        if case['pair']!=d:
            continue
        u=Path(case['temporal_queries'])
        assert sha(u)==case['temporal_queries_sha256']
        for q in read(u)['queries']:
            seq=case['evaluated_video']+'+'+q['query_id']
            text=q['query_text']
            semantic=parse_v4_query_semantics([text])[0]
            tags=['ALL',fixed[seq]]
            if semantic['side']:
                tags.append('side')
            trait=query_group(text)[0]
            if trait in ('moving','still'):
                tags.append(trait)
            assert seq not in groups
            groups[seq]=tags
    assert len(groups)==862
    return groups


def evaluate():
    h=HOTA({'PRINT_CONFIG':False})
    projected=counts.OUT.with_name('face_causal_f25_independent_counts_20261202')
    projection_seal=read(projected/'before_GT.json')
    control_seal=read(kd.OUT/'before_GT.json')
    for root in (projected,kd.OUT):
        status=read(root/'official.json')
        assert status['seal']==sha(root/'before_GT.json')
        assert status['official']['status']=='PASS_FAST_BATCH_OFFICIAL_EVALUATION'
    assert not projection_seal['GT_open_attempts'] and not control_seal['GT_open_attempts']
    assert projection_seal['control']==sha(kd.OUT/'before_GT.json')
    primary=read(PUBLIC/'face_causal_pareto_direct_20261202.json')['directions']
    projection=read(PUBLIC/(projected.name+'.json'))['directions']['F25']
    registered=read(counts.main.OUT/'plan.json')['units']
    result, rows, pins={},[],{}
    evidence={}
    for d in DIRECTIONS:
        labels=slice_labels(registered,d)
        groups=defaultdict(dict)
        for directory,pin in projection_seal['units'].items():
            path=Path(directory)
            if path.parts[-2]!=d:
                continue
            v=path.name
            p=path/'sealed.json'
            assert sha(p)==pin
            f=kd.OUT/'units'/'FULL'/d/v
            assert sha(f/'sealed.json')==control_seal['units'][str(f)]
            r=read(p)
            assert not r['GT_open_attempts']
            tasks=[dict(r['primary'],method='F25_P'),*r['controls'],*r['tasks'],*read(f/'sealed.json')['tasks']]
            for t in tasks:
                dest=Path(t['folder'])
                marker=read(dest/'official_completion.json')
                detail=dest/'results'/'pedestrian_detailed.csv'
                detail_sha=sha(detail)
                assert marker['status']=='PASS' and detail_sha==marker['detailed_sha256']
                assert sha(dest/'predictions_seal.json')==marker['prediction_seal_sha256']
                pins[str(detail)]=detail_sha
                with detail.open() as stream:
                    for row in csv.DictReader(stream):
                        seq=row['seq']
                        if seq=='COMBINED':
                            continue
                        reduced=unpack(row,h)
                        for label in labels[seq]:
                            group=groups[t['method'],label]
                            assert seq not in group
                            group[seq]=reduced
        values=defaultdict(dict)
        for (method,label),group in sorted(groups.items()):
            full=h.combine_sequences(group)
            values[label][method]=dict(queries=len(group),**{k:float(full[k].mean()*100)
                                  for k in ('HOTA','AssA','DetA','DetRe','DetPr')})
        outer=primary['F25/'+d]
        o=outer['best_same']
        u=outer['best_full']
        evidence[d]=dict(best_same=o,best_full=u)
        for label,methods in values.items():
            assert len({r['queries'] for r in methods.values()})==1 and len(methods)==17
            x=methods['F25_P']; n=x['queries']
            p,k,a,b,f=(methods[m]['HOTA'] for m in ('F25_P','F25_'+o,'F25_P_AT_'+o,'F25_'+o+'_AT_P','FULL_'+u))
            rows.append([d,label,n,p,k,f,p-k,p-f,a-k,p-b])
        for name,x in values['ALL'].items():
            if name.startswith('FULL_'):
                expected=outer['controls']['FULL'][name.removeprefix('FULL_')]['HOTA']
            else:
                expected=projection[d]['metrics'][name.removeprefix('F25_')]['HOTA']
            assert abs(x['HOTA']-expected)<1e-9
        result[d]=values
    write(PUBLIC/(NAME+'.json'),dict(projection_sha256=sha(projected/'before_GT.json'),
          control_sha256=sha(kd.OUT/'before_GT.json'),category_sha256=sha(CATEGORY),values=result,
          official_details=pins,whole_direction_strongest_controls=evidence))
    doc='# KITTI 两方向充分对照的类别与语义切面\n\n'
    doc+='对照为逐方向完整 HOTA 最高的同量和满额设置，各切面共用同一对照。四个视频给点估计。'
    doc+='切面可重叠。19 个阈值用官方统计量合并。\n\n'
    doc+=table(['方向','切面','表达','F25','同量','满额','同量差','满额差','固定对照人数改排序','固定主人数改排序'],
               [[*r[:3],*(f'{x:.3f}' for x in r[3:])] for r in rows])
    doc+='\n\n全方向逐项复算一致。全部对照和各切面的 DetA、AssA、DetRe、DetPr 见机器表。'
    doc+=' [独立四格](face_causal_f25_attribution_20261202.md) · [机器表]('+NAME+'.json)\n'
    (PUBLIC/(NAME+'.md')).write_text(doc,encoding='utf-8')


if __name__=='__main__':
    evaluate()
