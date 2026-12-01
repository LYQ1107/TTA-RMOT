"""Verify fresh benchmark answers and evaluate its exact outputs after timing."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from scripts.a800_face_membership_cold import OUT,ARMS,INVENTORY,read,atomic_json,file_sha,CORE
from scripts.a800_face_membership_value import cases, subset_metadata, seal_mask,verify_predictions, PAIRS
from scripts.a800_face_shared_scene_report import metrics
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_conditional_transfer import PUBLIC


def main(root=OUT, arms=ARMS, active="VALUE", stem="face_membership_cold_answers_20261201"):
    bank=read(INVENTORY)['units']
    items={};tasks=[]
    for c in cases():
        p,v,t=c['pair'],c['evaluated_video'],c['target']
        if p not in ('C1','C2','C3') or v!=CORE[t]:continue
        md=subset_metadata(t,v)
        for a in arms:
            f,=(root/p/a).glob('*/timing.json');s=read(f)
            assert not s['hits'] and not s['GT_open_attempts']
            path=f.parent/'prediction.npy';assert file_sha(path)==s['prediction']
            bits=np.unpackbits(np.load(path))[:s['observations']]
            d=f.parent/'cold_prediction'
            seal_mask(d,md,bits.astype(bool),target=t,model=PAIRS[p][0],method=a,GT_open_attempts=0)
            verify_predictions(d);unit=dict(pair=p,video=v,folder=str(d),method=a)
            tasks.append(unit)
            fields=dict(timing_sha=file_sha(f),changed_predictions=s['changed_predictions'],source_prediction=s['reference'])
            if a!=active:
                data=bank[p+'/'+v]['uniform'][a];src=Path(data['path']);assert file_sha(src)==data['sha256']
                rows=lambda path:[json.loads(l) for l in path.read_text().splitlines()]
                old=rows(src);new=rows(f.parent/'uniform_answers.jsonl')
                assert len(old)==len(new)==s['calls']
                assert all((x['uid'],x['teacher_request_id'])==(y['uid'],y['teacher_request_id']) for x,y in zip(old,new))
                changes=[abs(x['probability']-y['probability']) for x,y in zip(old,new)]
                fields.update(same_keys=len(changes),changed_probability=sum(d>0 for d in changes),max_abs=max(changes),
                    historic_cache_hits=sum(x['cache_hit'] for x in old),views=Counter(x['effective_view'] for x in new))
            items[p+'/'+a]=fields
    assert len(tasks)==9
    atomic_json(root/'fresh_before_GT.json',dict(tasks=tasks,items=items,GT_open_attempts=0))
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many
    atomic_json(root/'fresh_official_eval.json',evaluate_many(tasks,max_workers=3))
    rows=[]
    for t in tasks:
        k=t['pair']+'/'+t['method'];d=items[k]
        orig=dict(t,folder=d['source_prediction'])
        d['fresh_HOTA']=metrics([t])['HOTA'];d['fullrun_HOTA']=metrics([orig])['HOTA']
        rows.append([k,d.get('same_keys','—'),d.get('changed_probability','—'),d.get('historic_cache_hits','—'),d.get('max_abs','—'),
            d['changed_predictions'],d['fresh_HOTA'],d['fullrun_HOTA']])
    atomic_json(PUBLIC/(stem+'.json'),items)
    (PUBLIC/(stem+'.md')).write_text('# 零缓存重问的答案与精度\n\n'+table(
        ['视频方向/方法','同键坐标','软概率有别','历史缓存命中','最大绝对概率差','名单行有别','冷启动 HOTA','全量同视频 HOTA'],rows)+
        '\n\n源索引、冻结教师参数和提问输入键均可逐条核查。历史普通蒸馏读取过缓存，独立空缓存重问使用实际新批次，给定同一输入键的软答案可能变化。表中明确列出两种口径下的官方单视频精度，不能把冷启动时间与不同名单的历史精度合成一次测量。\n')


if __name__=='__main__':main()

