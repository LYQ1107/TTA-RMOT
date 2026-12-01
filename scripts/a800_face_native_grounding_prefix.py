"""Attribute native grounding failures to truncated formatting without fresh GPU calls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json

from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_native_grounding import OUT, attach, parse
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_native_grounding_prefix_20261202'
BOX_ARMS=('BOX_DUAL','BOX_OVERVIEW')


def complete_prefix(raw):
    value=raw.lstrip()
    if value.startswith('```'):
        value=value.partition('\n')[2].lstrip()
    if not value.startswith('['):
        return []
    value=value[1:].lstrip()
    decoder=json.JSONDecoder()
    boxes=[]
    while value:
        try:
            item,end=decoder.raw_decode(value)
            boxes.extend(parse(json.dumps([item]),'BOX_DUAL',0))
        except ValueError:
            break
        value=value[end:].lstrip()
        if not value.startswith(','):
            break
        value=value[1:].lstrip()
    return boxes


def generate():
    guard=generation_guard()
    f=OUT/'before_GT.json'
    parent=read(f)
    src=OUT/'plan.json'
    assert parent['plan']==file_sha(src) and not parent['GT_open_attempts']
    rows=[]
    for a in read(src)['rows']:
        path=OUT/'answers'/f"{a['index']:03}.json"
        assert file_sha(path)==parent['answers'][str(path)]
        b=read(path)
        assert not b['GT_open_attempts']
        result={}
        for arm in BOX_ARMS:
            r=b['results'][arm]
            cap=not r['valid'] and r['output_tokens']==r['max_new_tokens']
            boxes=complete_prefix(r['raw']) if cap else []
            attached=attach(boxes,a['boxes'],r['image_size']) if boxes else []
            s=sorted(m[1] for m in attached) if boxes else r['selected']
            result[arm]=dict(capped=cap,boxes=len(boxes),attached=len(attached),old=r['selected'],new=s)
        rows.append(dict(index=a['index'],result=result))
    assert not guard
    atomic_json(OUT/'prefix_before_GT.json',dict(parent=file_sha(f),rows=rows,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    p=OUT/'prefix_before_GT.json'
    b=read(p)
    f=OUT/'before_GT.json'
    assert b['parent']==file_sha(f) and not b['GT_open_attempts']
    src=OUT/'plan.json'
    assert read(f)['plan']==file_sha(src)
    summed=defaultdict(Counter)
    labels={}
    for a,event in zip(read(src)['rows'],b['rows'],strict=True):
        assert a['index']==event['index']
        d,v,t=a['direction'],a['video'],a['target']
        if (t,v) not in labels:
            md=subset_metadata(t,v)
            labels[t,v]={r['expression_id']:i for i,r in enumerate(md['episodes'])},truth(md,t,v)
        idx,y=labels[t,v]
        target=y[idx[a['query']],a['rows']]
        n=int(target.sum())
        for arm,z in event['result'].items():
            stats=summed[d,arm]
            original=int(target[z['old']].sum())
            recovered=int(target[z['new']].sum())
            old_n=len(z['old'])
            new_n=len(z['new'])
            stats.update(sample=1,capped=int(z['capped']),salvaged=int(z['boxes']>0),boxes=z['boxes'],
                         attachments=z['attached'],true_delta=recovered-original,
                         false_delta=new_n-recovered-old_n+original,gt=n,
                         old_f1=2*original/(old_n+n) if old_n+n else 1.,
                         new_f1=2*recovered/(new_n+n) if new_n+n else 1.)
    rows=[]
    for (d,m),s in sorted(summed.items()):
        rows.append([d,m,*[s[x] for x in ('sample','capped','salvaged','boxes','attachments','true_delta','false_delta')],
                     (s['new_f1']-s['old_f1'])/s['sample'],s['true_delta']/max(1,s['gt'])])
    cols=['方向','坐标臂','列表','截断失败','找回列表','完整框','映射框','命中差','误选差','F1差','召回差']
    atomic_json(PUBLIC/(NAME+'.json'),dict(columns=cols,rows=rows,seal=file_sha(p),GT_open_attempts=0,new_GPU_calls=0))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 坐标读出的截断归因',
        '只重放触及固定 token 上限且完整解析失败的原始答复。左至右保留连续合法的完整 JSON 对象。'
        '其它判断、模型时间、输入和参数同主实验。生成 GT 打开 0 次。',table(cols,rows),
        '这里的差均相对各自严格完整解析的读出，是独立封存后做的候选名单诊断。'
        '零额外教师调用，不影响主方案晋升。',
        '[预登记](face_native_grounding_prefix_protocol_20261202.md) · [主结果](face_native_grounding_20261202.md)',
    ])+'\n')
    print(rows,flush=True)


def contract():
    assert complete_prefix('```json\n[{"bbox_2d":[0,0,50,50]}, {"bbox_2d":')==[[0,0,50,50]]
    assert complete_prefix('[{"bbox_2d":[1,0,0,2]}, {"bbox_2d":[0,0,50,50]}')==[]
    assert complete_prefix('prose [{"bbox_2d":[0,0,50,50]}]')==[]
    print('prefix validation: closed boxes only, no skipping malformed objects',flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[p.parse_args().phase]()
