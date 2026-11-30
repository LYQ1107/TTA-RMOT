"""Report official TP-weighted pooled HOTA, paired video uncertainty and actual VLM costs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from flex_tta.runtime.pf_receipts import atomic_json,file_sha
from flex_uda.a100.mechanism import PAIRS,metadata
from scripts.a800_face_stream25 import V6,PUBLIC,read,cases
from scripts.a800_face_stream25_counts import CONTROLS,OUT as COUNTS,KD,FRESH
from scripts.a800_face_kitti_prefix_confirmation import OUT as KCONF,REPLAY,COSTED
from scripts.a800_face_gaze_replay import journal
from scripts.a800_face_v6_verify_trackeval import pool

CACHED=V6.parent/'face_stream25_20261130'
PAPER=PUBLIC/'face_stream25_report_20261130.md'


def official(tasks):
    a=next(iter(pool(tasks).values()))
    return np.stack([a['numerator'],a['denominator']])


def hota(stat):
    return np.sqrt(stat[...,0,:]/np.maximum(stat[...,1,:],1)).mean(-1)*100


def comparisons(complete):
    pairs=[('DIRECT','NATIVE'),('PREFIX_MEAN','DIRECT'),('CACHED_DIRECT','DIRECT')]
    if complete:
        for tag,kind in CONTROLS.items():
            ref=f'FIXED4800_{kind}_MATCH25'
            pairs+= [('DIRECT',ref),('MAIN_AT_'+tag,ref),('DIRECT',tag+'_AT_MAIN')]
    return pairs


def shared_journal(pair,v):
    fresh=journal_rows(FRESH/pair/v)
    cached=journal_rows(CACHED/pair/v)
    by_key={r['key']:r for r in cached}
    common=[(r,by_key[r['key']]) for r in fresh if r['key'] in by_key]
    num=len(common)
    diff=np.array([a['probability']-b['probability'] for a,b in common])
    return dict(calls=len(fresh),common=num,same_order=sum(a['key']==b['key'] for a,b in zip(fresh,cached)),
                distinct_probability=int(np.count_nonzero(diff)),changed_yes=sum((a['probability']>=.5)!=(b['probability']>=.5) for a,b in common),
                max_delta=float(np.max(np.abs(diff))) if num else 0.)


def journal_rows(folder):
    return [json.loads(line) for line in (folder/'answers.jsonl').read_text().splitlines()]


def summary(complete):
    results={}
    ci={}
    stream={}
    video_results={}
    shared={}
    expenses={}
    for pair,(_,target) in PAIRS.items():
        vids=sorted(c['evaluated_video'] for c in cases() if c['pair']==pair)
        by_method={}
        behavior=[]
        paired=[]
        for v in vids:
            base=read(FRESH/pair/v/'sealed.json')
            assert base['fresh_same_frame'] and not base['GT_open_attempts']
            cache=read(CACHED/pair/v/'sealed.json')
            assert base['cost']['new_calls']==base['stats']['actual_calls'] and base['cost']['cache_hits']==0
            tasks=base['tasks']+[dict(t,method='CACHED_'+t['method']) for t in cache['tasks'] if t['method']!='NATIVE']
            if complete:
                trained=read(KD/'units'/pair/v/'sealed.json')
                assert trained['calls']==base['stats']['actual_calls']
                tasks+=trained['tasks']+read(COUNTS/pair/v/'sealed.json')['tasks']
            video_results[pair+'/'+v]={}
            for t in tasks:
                values=official([t])
                by_method.setdefault(t['method'],[]).append(values)
                video_results[pair+'/'+v][t['method']]=float(hota(values))
                recorded=read(Path(t['folder'])/'official_completion.json')['HOTA_unrounded']
                assert abs(recorded-hota(values))<1e-9,(pair,v,t['method'],recorded,hota(values))
            ev=journal_rows(FRESH/pair/v)
            obs=np.asarray(metadata(target)['videos'][v]['observations'])
            first,last=obs[:,0].min(),obs[:,0].max()
            times=np.array([r['frame_id'] for r in ev])
            xy=shared_journal(pair,v)
            behavior.append(dict(calls=len(ev),first_decile=int((times<=(first+.1*(last-first))).sum()),
                queried_q=len({r['query_id'] for r in ev}),available_q=base['episodes'],
                last_fraction=float((times[-1]-first)/max(1,last-first)),wall=base['stream_wall_seconds'],
                adapt=base['stats']['adapt_and_emit_sec'],forward=base['cost']['forward_seconds']))
            paired.append(xy)
        totals={m:np.array(a) for m,a in by_method.items()}
        n=len(vids)
        weights=np.array([np.bincount(a,minlength=n) for a in np.random.RandomState(0).randint(0,n,(2000,n))]) if n>4 else None
        results[pair]={m:float(hota(x.sum(0))) for m,x in totals.items()}
        ci[pair]={}
        for a,b in comparisons(complete):
            point=results[pair][a]-results[pair][b]
            limits=None
            if weights is not None:
                aa=np.einsum('ij,jkm->ikm',weights,totals[a]);bb=np.einsum('ij,jkm->ikm',weights,totals[b])
                limits=np.quantile(hota(aa)-hota(bb),[.025,.975]).tolist()
            ci[pair][a+' minus '+b]=dict(delta=point,ci95=limits,
                positive_videos=int((hota(totals[a])>hota(totals[b])).sum()),videos=n)
        def sums(key):
            return sum(b[key] for b in behavior)
        expenses[pair]=dict(new_calls=sums('calls'),cache_hits=0,stream_wall_sum=sums('wall'),
                            forward_sum=sums('forward'),adapt_sum=sums('adapt'),videos=n,episodes=sums('available_q'))
        stream[pair]=dict(first_decile_calls=sums('first_decile'),calls=sums('calls'),
            queried_queries=sums('queried_q'),candidate_queries=sums('available_q'),
            median_last_call_fraction=float(np.median([b['last_fraction'] for b in behavior])))
        shared[pair]={k:sum(x[k] for x in paired) for k in paired[0] if k!='max_delta'}
        shared[pair]['max_delta']=max(x['max_delta'] for x in paired)
    return dict(results=results,comparisons=ci,cost=expenses,gaze=stream,cache_comparison=shared,by_video=video_results)


def report(complete):
    d=summary(complete)
    filename='face_stream25_comparisons_20261130.json' if complete else 'face_stream25_primary_summary_20261130.json'
    atomic_json(PUBLIC/filename,d)
    cols=['NATIVE','DIRECT','PREFIX_MEAN','CACHED_DIRECT']
    if complete: cols += ['FIXED4800_SOFT_KD_SINGLE_MATCH25','FIXED4800_SOFT_KD_FACE_MATCH25','FIXED4800_POOLED_FACE_MATCH25']
    head=['方向','原生','主方法','因果均值','历史批缓存主方法']+(['单框 4800','双视野 4800','双视野 pooled 4800'] if complete else [])
    table=['# FACE 六方向逐帧 25% 预算官方结果','',
        'C1/C6 为 Dance，C2/C5 为 KITTI-V2，C3/C4 为 SportsMOT。六方向包含 74 个物理视频的 148 个方向–视频单元、3506 个表达序列。协议在全部新成绩产生前登记；三个数据集的官方验证集都曾用于开发。','',
        '|'+ '|'.join(head)+'|','|'+'|'.join(['---']+['---:']*len(cols))+'|']
    for pair in PAIRS:
        table.append('|'+pair+'|'+ '|'.join(f"{d['results'][pair][m]:.3f}" for m in cols)+'|')
    table+=['|六方向等权均值|'+'|'.join(f"{np.mean([r[m] for r in d['results'].values()]):.3f}" for m in cols)+'|','',
        '各方向按官方 19 个阈值 TP 加权重算。直接后验是预先固定的主结果；同轨迹过去概率均值是时间读出参照。正式运行仅在当前帧同批内重新前向，缓存命中为零。历史批缓存臂优先按完整请求键复用答案，批次构成可能不同。', '']
    if complete:
        table+=['## 主方法相对严格 4800 步历史强对照','',
            '|方向|单框原始差|双视野原始差|双视野 pooled 原始差|单框 P@O／O@P|双视野 P@O／O@P|pooled P@O／O@P|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for pair in PAIRS:
            vals=[];ordering=[]
            for tag,kind in CONTROLS.items():
                ref=f'FIXED4800_{kind}_MATCH25'
                delta=lambda a,b:d['comparisons'][pair][a+' minus '+b]['delta']
                vals.append(f"{delta('DIRECT',ref):+.3f}")
                ordering.append(f"{delta('MAIN_AT_'+tag,ref):+.3f}／{delta('DIRECT',tag+'_AT_MAIN'):+.3f}")
            table.append('|'+pair+'|'+'|'.join(vals+ordering)+'|')
        table+=['','单框普通、双视野普通和双视野 pooled 均使用原 9352 维特征、均匀问答、同目标历史辅助事件和整视频上下文。每视频实际问答费用逐格对齐，单框和双视野普通头各训练 4800 步，pooled 复用同一头。P@O 用主方法排序与对照数量，报告相对对照的差；O@P 用对照排序和主方法数量，报告主方法相对 O@P 的差。','']
    table+=['## 成本与选题行为','',
        '|方向|真实教师调用|前向秒数之和|适配及输出秒数之和|流墙钟秒数之和|开头 10% 帧内的调用|问过的表达／全部|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for pair,c in d['cost'].items():
        g=d['gaze'][pair]
        table.append(f"|{pair}|{c['new_calls']}|{c['forward_sum']:.1f}|{c['adapt_sum']:.1f}|{c['stream_wall_sum']:.1f}|{g['first_decile_calls']}|{g['queried_queries']}／{g['candidate_queries']}|")
    table+=['','墙钟为各视频运行时间求和，多个进程共享 A800，教师在同一分片内保持加载。此计时从已封存的逐观测输入开始；原图生成 FlexHook margin、PCD 和现有 DINOv2 ViT-B/14 描述子的代价另计。每个视频独立初始化证据与选题；模型未看到视频总预算。','',
        '## 不确定性与批次差异','',
        'Dance 与 SportsMOT 对视频成对重采样 2000 次，seed 0；KITTI 四个验证视频仅报点估计。以下为主方法减同帧原生的官方 HOTA。','']
    for pair in PAIRS:
        c=d['comparisons'][pair]['DIRECT minus NATIVE']
        line=f"- {pair} {c['delta']:+.3f}"
        if c['ci95']:line+=f"，95% 区间 [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]"
        table.append(line+f"，{c['positive_videos']}/{c['videos']} 个视频提高。")
    table+=['','相同请求键包含权重、提示、图像和候选框，旧键未记录同批样本。0019 有同一请求在原 4 样本批次得到 0.182617，在历史 5 样本批次得到 0.164062 的收据。两种软答案会改变后续自适应选题，原运行继续作为敏感性对照。新正式运行对每次真实前向保存有序键、logits 与当前帧号。GT 打开次数在生成阶段均为零，两个队列分别在自己的全部新输出封存后独立评测。','',
        f'[逐视频、预算、排序差及置信区间]({filename}) · [生成协议](face_stream25_protocol.md) · [尾迹与数学等价性](face_trail_solver_report_20261130.md)']
    appearance=PUBLIC/'face_frame_appearance_replay_20261130.json'
    if (PUBLIC/'face_raw_report_20261201.md').is_file():
        table+=['','本表保留已封存的混合组批外观特征口径。74 个物理视频按当前帧从原图重提外观后的主结果、同预算强对照与排序归因见[逐帧重提正式表](face_raw_report_20261201.md)。']
    elif appearance.is_file():
        table+=['','## 逐帧重提前端的边界','',
            '同一个冻结 DINOv2 ViT-B/14 含 86,580,480 参数。归档时按候选数组批，可能跨帧；从原图重新按帧组批时，三个测速视频的付费问题仍全部一致。C2/0005 有 1 个输出行改变，另两个视频均为 0。主表表示以封存的逐观测输入为起点，完整生图至输出的严格逐帧等价性尚未在 74 个物理视频上证明。[原图重提与选择重放](face_frame_appearance_replay_20261130.json)']
    PAPER.write_text('\n'.join(table)+'\n')
    print(PAPER,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--complete',action='store_true')
    report(p.parse_args().complete)
