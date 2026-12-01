"""Compare scene pointing and a real single-crop verification after sealing."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np
from scripts.a800_face_point_glance import ROOT,PUBLIC,PAIRS,GROUPS,inputs,read,file_sha,atomic_json
from scripts.a800_face_measurement_tables import table
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,matched_pairs,overlaps

MODES=('PARENT','POINT','DENSE_CROP','POINT_ONE','PARENT_ONE')


def summary(z):
    n=z['lists']
    return [int(n),z['F1']/n,int(z['tp']),int(z['fp']),int(z['fn']),z['presence']/n,z['mae']/n]


def main():
    seal=read(ROOT/'forecast_seal.json');assert seal['gt']==0
    _,bank=inputs()
    stats=defaultdict(Counter);physical=defaultdict(Counter);costs=defaultdict(Counter)
    for addr,h in seal['units'].items():
        path=Path(addr);assert file_sha(path)==h
        u=read(path);t,v=path.parent.name,path.stem;phys=physical[t];phys['videos']+=1
        for item in u['items']:
            r=bank[item['key']];assert r['frame']==u['frame']
            gt=load_eval_gt(gt_root(t),v,r['query']).get(r['frame'],[])
            boxes=np.array(r['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            matched=matched_pairs(overlaps(boxes,[b for _,b in gt]),list(range(len(boxes))))
            y=np.isin(np.arange(len(boxes)),list(matched));n=len(gt)
            loc=item['loc'];dense=item['dense'];phys[loc['status']]+=1
            pts=loc['points']
            phys.update(lists=1,gt_objects=n,matched_oracle=int(y.sum()),point_seconds=loc['wall'],dense_seconds=dense['wall'],
                dense_samples=len(dense['rows']),generated_tokens=len(loc['tokens']),point_visual=loc['visual_tokens'],
                dense_visual=sum(z['visual'] for z in dense['rows']),crop_checks=len(item['checks']),
                physical_check_s=sum(a['wall'] for a in item['checks'].values()))
            if pts is not None:
                phys.update(valid=1,pred_points=len(pts),unassigned=len(pts)-len(item['assignment']),missing_points=max(0,n-len(pts)),
                            extra_points=max(0,len(pts)-n),valid_empty_target=int(n==0),valid_nonempty_target=int(n>0))
            for p,a in item['directions'].items():
                check=item['checks'][str(a['j'])]
                dense_bits=np.array([z['p']>.5 for z in dense['rows']])
                modes=[a['parent'],a['point'],dense_bits,a['review'],a['control']]
                for name,bits in zip(MODES,modes,strict=True):
                    b=np.array(bits,bool)
                    tp=(b&y).sum();fp=(b&~y).sum();fn=(~b&y).sum()
                    f1=2*tp/(2*tp+fp+fn) if tp+fp+fn else 1.
                    for k in ('ALL',item['group']):
                        stats[p,k,name].update(lists=1,tp=tp,fp=fp,fn=fn,F1=f1,mae=abs(int(b.sum())-n),
                                                 presence=int(b.any()==bool(n)))
                costs[p].update(lists=1,points_s=loc['wall'],point_one_s=loc['wall']+check['wall'],dense_s=dense['wall'],
                                check_s=check['wall'],checked_dense_flip=int(dense_bits[a['j']]!=(check['rows'][0]['p']>.5)))
    assert sum(z['lists'] for z in physical.values())==seal['queries']
    bydir=[];detail=[];win={};bytarget=defaultdict(list)
    for p,(_,t) in PAIRS.items():
        for group in ('ALL',*GROUPS):
            for m in MODES:
                if (p,group,m) in stats:
                    row=[p,group,m,*summary(stats[p,group,m])]
                    detail.append(row)
                    if group=='ALL':bydir.append(row)
        z=costs[p]
        delta=(stats[p,'ALL','POINT_ONE']['F1']-stats[p,'ALL','PARENT']['F1'])/z['lists']
        win[p]=dict(F1_delta=delta,point_one_s=z['point_one_s'],dense_s=z['dense_s'])
        bytarget[t].append(delta>0 and z['point_one_s']<=z['dense_s'])
    nwin=sum(all(v) for v in bytarget.values())
    name='face_point_glance_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(rows=detail,physical=physical,costs=costs,gate=dict(directions=win,targets=nwin,passed=nwin>=2),
              seal=file_sha(ROOT/'forecast_seal.json'),frozen=seal['weight'],peak=seal['peak']))
    def physrow(t,c):
        return [t,*[c[k] for k in ('videos','lists','points','empty','truncated','invalid_json','invalid_coordinates','pred_points',
                                   'unassigned','missing_points','extra_points','generated_tokens','dense_samples','point_seconds','dense_seconds')]]
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 整景定位与单人中央凹复核的真实测量',
        f'每个目标视频最早的探针帧，各语言组取一条表达。共有 {seal["queries"]} 个真实整景问题。按原登记的双方向质量与耗时门槛，通过的目标数为 {nwin}/3。',
        '本次 59 个输出中有 19 个合法空数组，合法非空点表为 0。其余 40 个因截断或与登记的坐标格式不符而回退到父名单。Sports 的 38 个问题中有 25 个达到长度上限。Dance 取到的 5 个时刻–表达都没有目标。单帧 F1 的变动来自空集判断、回退和单人复核，点到框的身份指派没有在真实非空列表上得到验证。本轮未独立采集首次加载模型的秒数。',
        table(['方向','范围','方法','列表','平均 F1','TP','FP','FN','存在正确率','数量 MAE'],bydir),
        table(['目标','视频/片段','列表','有点输出','合法空','截断','格式错','坐标错','总点','落不到框','少报点数','多报点数','生成token','密集裁剪数','整景秒','密集裁剪秒'],[physrow(t,c) for t,c in physical.items()]),
        table(['方向','带复核减父 F1','点+真实单问秒','逐人问全体秒'],[[p,a['F1_delta'],a['point_one_s'],a['dense_s']] for p,a in win.items()]),
        'F1 对官方一对一可匹配候选集合计算，双方为空记 1；存在性和数量以官方目标总数计算。无效或截断输出按预登记回退父名单，合法空集保持为空。生成按实际解码 token 与秒数计价，单人复核单独以 batch=1 在同卡实际执行；逐框密集对照每批至多四问。表中耗时从已加载图像起算，包含模型输入准备。不同方向共享同一物理画面和整景回答。五种语义分组均见机器表。该先导每个视频只有一个时刻，不能估计跨帧跟踪 HOTA。[全部结果与真实调用开销]('+name+'.json) · [预登记](face_point_glance_protocol_20261201.md)'])+'\n')


if __name__=='__main__':
    main()
