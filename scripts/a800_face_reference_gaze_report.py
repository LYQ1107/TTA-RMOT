"""Compare the registered matched rival and duplicate images at fixed calls and layout."""
from pathlib import Path
import json

from flex_tta.runtime.pf_receipts import atomic_json
from scripts.a800_face_stream25_kd import FRESH, PUBLIC, read
from scripts.a800_face_reference_gaze import ROOT, subset
from scripts.a800_face_v6_verify_trackeval import pool


def main():
    original=read(PUBLIC/'face_reference_gaze_20261201.json')['results']
    per={}
    counts={}
    for pair,v in subset():
        for method,folder in [('RIVAL',ROOT/pair/v/'RIVAL'),('DUPLICATE',ROOT/pair/v/'DUPLICATE'),
                              ('ORIGINAL',FRESH/pair/v/'DIRECT')]:
            per.setdefault(pair,[]).append(dict(method=method,folder=str(folder),pair=pair,video=v))
        entry=original[pair+'/'+v]['arms']
        c=counts.setdefault(pair,dict(logical=0,eligible=0,duplicate_new=0,rival_new=0,
                    duplicate_false_yes=0,rival_false_yes=0,duplicate_false_no=0,rival_false_no=0,neg=0,pos=0))
        d,r=entry['DUPLICATE'],entry['RIVAL']
        assert d['opportunities']==r['opportunities'] and d['logical']==r['logical']
        for label,val in [('logical',d['logical']),('eligible',d['opportunities']),('duplicate_new',d['new_calls']),
                          ('rival_new',r['new_calls']),('neg',d['groups']['False']['n']),('pos',d['groups']['True']['n'])]:
            c[label]+=val
        for method,arm in [('duplicate',d),('rival',r)]:
            c[method+'_false_yes']+=arm['groups']['False']['wrong']
            c[method+'_false_no']+=arm['groups']['True']['wrong']
    stats={}
    lines=['','## 同帧真实竞争者与重复目标的比较','',
        '在看到路由覆盖后，预先固定 Dance、SportsMOT 各首尾两个视频，两种源模型共 8 个方向–视频单元。当前帧收到教师回答前，按原核后验挑选同句概率最接近被问者的另一条轨迹。两臂共用该名单、提问、像素排版及完整周边图，只更换右格人物。','',
        '|方向|原始 FACE|重复目标|真实竞争者|真实减重复|触发数／提问数|负例错答 Yes，重复→真实|正例错答 No，重复→真实|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pair,ts in per.items():
        vals={k.split('/')[1]:row['HOTA'] for k,row in pool(ts).items()}
        c=counts[pair]
        delta=vals['RIVAL']-vals['DUPLICATE']
        stats[pair]=dict(HOTA=vals,delta=delta,counts=c)
        lines.append(f"|{pair}|{vals['ORIGINAL']:.3f}|{vals['DUPLICATE']:.3f}|{vals['RIVAL']:.3f}|{delta:+.3f}|{c['eligible']}/{c['logical']}|{c['duplicate_false_yes']}→{c['rival_false_yes']}（共 {c['neg']}）|{c['duplicate_false_no']}→{c['rival_false_no']}（共 {c['pos']}）|")
    conclusion=f"四个方向有 {sum(s['delta']>0 for s in stats.values())} 个在相同图像尺寸下高于重复目标。原始单框到双图的渲染和 token 量也会改变，两者的差需要单列。提问名单在实验中固定，自主重新选题的效果仍缺少同预算验证。"
    lines+=['',conclusion,'','第二个视频首次启动时重复初始化 CUDA，触发既有的确定性检查。恢复后每视频使用独立进程，已封存输出直接复用。最终所有预定单元都纳入。','',
            '[逐单元原始数据](face_reference_gaze_20261201.json) · [合并结果](face_reference_gaze_pooled_20261201.json) · [事前登记](face_reference_gaze_protocol.md)']
    atomic_json(PUBLIC/'face_reference_gaze_pooled_20261201.json',stats)
    path=PUBLIC/'face_visual_feedback_report_20261201.md'
    before=path.read_text().split('\n## 同帧真实竞争者与重复目标的比较')[0].rstrip()
    path.write_text(before+'\n'+'\n'.join(lines)+'\n')
    print(conclusion,flush=True)


if __name__=='__main__':
    main()
