"""Decompose already sealed gaze versus KD HOTA by rank, count, and fixed visual route."""
from itertools import permutations
from pathlib import Path

import numpy as np

from flex_uda.teacher.peripheral_foveal_views import classify_semantic_cortical_route
from scripts.a800_face_chromatic import cases
from scripts.a800_face_chromatic_attribution import read_stats
from scripts.a800_face_conditional_transfer import PUBLIC, KD, CONTROLS, read, atomic_json
from scripts.a800_face_parent_gaze_countmatched import OUT as MATCH
from scripts.a800_face_parent_gaze_full import OUT, PILOT, SEEN
from scripts.a800_face_stream25_report import hota
from scripts.a800_face_measurement_tables import table

ROUTES = ('FOVEAL_CLEAN','DORSAL_SPATIAL','DORSAL_EGO_KINEMATIC')


def by_route(start, end):
    """Average the exact pooled HOTA change over all three-route replacement orders."""
    credits = np.zeros(len(ROUTES))
    orders = list(permutations(range(len(ROUTES))))
    for route_order in orders:
        current = start.sum(axis=0)
        for i in route_order:
            following = current + end[i] - start[i]
            credits[i] += (hota(following)-hota(current))/len(orders)
            current = following
    assert abs(credits.sum() - (hota(end.sum(0))-hota(start.sum(0)))) < 1e-9
    return credits


def report():
    main = read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    pooled = {p:np.zeros((4,len(ROUTES),2,19)) for p in main}
    counts = {p:np.zeros(len(ROUTES),int) for p in main}
    for case in cases():
        p,v = case['pair'],case['evaluated_video']
        best = main[p]['strongest']
        kd = read(KD/'units'/p/v/'sealed.json')['tasks']
        kd_name = 'FIXED4800_'+CONTROLS[best]+'_MATCH25'
        base = next(Path(t['folder']) for t in kd if t['method']==kd_name)
        source = (PILOT if (p,v) in SEEN else OUT)/'active'/p/v/'LEARN'
        paths = [base, MATCH/p/v/('P_AT_'+best), MATCH/p/v/(best+'_AT_P'), source]
        values = [read_stats(path) for path in paths]
        for q in read(Path(case['temporal_queries']))['queries']:
            name = v+'+'+q['query_id']
            route,_ = classify_semantic_cortical_route(q['query_text'],'CROP')
            i = ROUTES.index(route)
            counts[p][i] += 1
            pooled[p][:,i] += np.stack([d.pop(name) for d in values])
        assert all(not d for d in values)
    rows, detail, output = [], [], {}
    cm = read(PUBLIC/'face_parent_gaze_countmatched_20261201.json')['results']
    for p,(kd,rank_p,count_p,both) in sorted(pooled.items()):
        rank = .5*(by_route(kd,rank_p)+by_route(count_p,both))
        count = .5*(by_route(kd,count_p)+by_route(rank_p,both))
        total = hota(both.sum(0)) - hota(kd.sum(0))
        best = main[p]['strongest']
        independent = cm[p]['contrasts']
        assert abs(rank.sum()-.5*(independent[best+' P@O−O']['delta']+independent[best+' P−O@P']['delta'])) < 1e-9
        assert abs(rank.sum()+count.sum()-total) < 1e-9
        rows.append([p,best,rank.sum(),count.sum(),total])
        for i,r in enumerate(ROUTES):
            detail.append([p,r,int(counts[p][i]),rank[i],count[i],rank[i]+count[i]])
        output[p] = dict(control=best,rank=rank.tolist(),count=count.tolist(),n=counts[p].tolist(),total=total)
    rows.append(['均值','',*np.mean(np.array([r[2:] for r in rows]),0)])
    atomic_json(PUBLIC/'face_parent_gaze_error_sources_20261201.json',dict(routes=ROUTES,results=output))
    (PUBLIC/'face_parent_gaze_error_sources_20261201.md').write_text('# 相对同费最强 KD 的缺口来自排序还是人数\n\n'+
        table(['方向','同费 KD','排序贡献','人数贡献','HOTA 总差'],rows)+
        '\n\n对两个替换顺序取平均，用等人数输出交换区分两项。随后依次替换原始 FACE_V6 路由分组的官方充分统计量，并对三组的六种顺序取平均。两级分解分别精确加和；结果描述现有误差的来源。每句用固定路由器在 CROP 入口映射一次；这仅是文本分组。全表使用已封存预测的事后 GT 评测。\n\n'+
        table(['方向','原接口查询路由','序列数','排序','人数','合计'],detail)+'\n')


if __name__=='__main__':
    report()

