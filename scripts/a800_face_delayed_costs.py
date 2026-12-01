"""Sum real Qwen batch time, separately from replay and oracle computations."""
from collections import Counter
from scripts.a800_face_delayed_panel import OUT,read,atomic_json,EXPECTED_WEIGHT_SHA
from scripts.a800_face_foveal_exchange import OUT as EX
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table

def main():
    data={}
    for tag in ('panel','live','exchange'):
        stat=Counter();peak=0
        folders={'panel':OUT/'panel','live':OUT/'online'/'B1','exchange':EX/'units'}
        for f in folders[tag].glob('C*/*/sealed.json'):
            u=read(f);assert not u['GT_open_attempts']
            if tag=='panel':
                assert u['weight']==EXPECTED_WEIGHT_SHA and not u['cache_hits']
                stat.update(calls=u['calls'],tokens=u['tokens'],forward=u['forward_seconds']);peak=max(peak,u['peak_bytes'])
            elif tag=='live':
                for b in (f.parent/'batches').glob('*.json'):
                    z=read(b);assert z['weight']==EXPECTED_WEIGHT_SHA and all(not r['cache_hit'] for r in z['answers'])
                    stat.update(calls=len(z['answers']),tokens=sum(z['tokens']),forward=z['seconds']);peak=max(peak,z['peak'])
            else:
                assert u['weight']==EXPECTED_WEIGHT_SHA
                for key in u['files']:
                    b=read(f.parent/key);stat.update(calls=4,tokens=b['tokens'],forward=b['seconds']);peak=max(peak,b['peak'])
        stat['peak_bytes']=peak;data[tag]=dict(stat)
    assert [z['calls'] for z in data.values()]==[3204,2990,1712]
    atomic_json(PUBLIC/'face_delayed_costs_20261201.json',dict(cost=data,weight_sha=EXPECTED_WEIGHT_SHA))
    (PUBLIC/'face_delayed_costs_20261201.md').write_text('# 本轮新增教师计算\n\n'+table(
        ['阶段','实问样本','视觉 token','批次前向累计秒','前向 GPU 小时','峰值 allocated GiB'],
        [[k,z['calls'],z['tokens'],z['forward'],z['forward']/3600,z['peak_bytes']/2**30] for k,z in data.items()])+
        '\n\n前向 GPU 小时按每个单 GPU 批次的独立耗时相加后除以3600。它不包括模型加载和图像解码，不能充当端到端墙钟。正式回放预算仍为原 14,038 次，各组诊断使用各自已付费画面，冻结权重 SHA 见机器表。\n')

if __name__=='__main__':main()
