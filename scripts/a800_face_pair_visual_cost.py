"""Match the original single-crop token receipts to the exact same two physical observations."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.a800_face_four_state import OUT,load_plan,read,file_sha,atomic_json,PUBLIC
from scripts.a800_face_pair_codebook import OUT as CODEBOOK
from scripts.a800_face_measurement_tables import table


def main():
    manifest=read(OUT/'before_GT.json');src=OUT/'decisions.json'
    assert file_sha(src)==manifest['files'][str(src)]
    registry=read(Path('results/search_feasibility/input_inventory.json'))
    crops={};sources={}
    for row in registry['inputs']:
        f=Path(row['path'])
        if f.name!='outputs.jsonl':continue
        assert file_sha(f)==row['sha256'];sources[str(f)]=row['sha256']
        with f.open() as stream:
            for line in stream:
                r=json.loads(line)
                if r.get('method')=='CROP':
                    k=(r['target'],r['video_id'],r['frame_id'],r['query_id'],r['track_id'])
                    crops[k]=(r['visual_tokens'],r['yes_probability'])
    _,bank,_=load_plan();tallies={}
    subs={(r['pair'],r['id']) for r in read(CODEBOOK/'decisions.json')}
    for path,h in manifest['files'].items():
        path=Path(path)
        if path.parent.name!='frames':continue
        assert file_sha(path)==h
        f=read(path)
        for r in f['tasks']:
            b=bank[r['id']];old=0
            for j in r['sel']:
                key=(b['target'],b['video'],b['frame'],b['query'],b['track_ids'][j])
                tokens,probability=crops[key]
                assert np.isclose(b['probabilities']['TEACHER_CROP'][j],probability)
                old+=tokens
            i,j=r['lookup'];a,rv=[f['answers'][k]['visual'] for k in (i,j)]
            for name in (['all','crossed'] if (r['pair'],r['id']) in subs else ['all']):
                key=name+'/'+r['pair'];ct=tallies.setdefault(key,Counter())
                ct.update(lists=1,single_pair=old,one_joint=a,two_joint=a+rv)
    rows=[]
    for key,c in sorted(tallies.items()):
        rows.append([key,c['lists'],c['single_pair'],c['one_joint'],c['two_joint'],c['one_joint']/c['single_pair'],c['two_joint']/c['single_pair']])
    atomic_json(PUBLIC/'face_pair_token_cost_20261201.json',dict(rows=rows,single_sources=sources,seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_pair_token_cost_20261201.md').write_text('\n\n'.join(['# 相同物理候选对的视觉 token 账单',
        table(['样本/方向','名单','两单框','一张联合面板','正反两面板','一面板/两单框','两面板/两单框'],rows),
        '逐条匹配目标、视频、帧、句子与物理轨迹，并复核单人软概率。此表按逻辑实例计费，跨方向相同输入的实际新调用数见原始实验收据。相同问题数有不同编码成本；历史与本轮共享卡前向时长不能换算为独占端到端加速。[机器表](face_pair_token_cost_20261201.json)'])+'\n')
    print(rows,flush=True)


if __name__=='__main__':main()

