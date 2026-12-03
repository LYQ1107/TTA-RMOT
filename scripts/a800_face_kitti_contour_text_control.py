"""Separate additional wording and static highlights from causal contour evidence."""
from argparse import ArgumentParser
from pathlib import Path

import cv2
import numpy as np

from scripts import a800_face_kitti_contour_history as prior
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_contour_text_control_20261203'
MODULE = 'scripts.a800_face_kitti_contour_text_control'
PARENT = prior.OUT
OUT = PARENT.with_name(NAME)
REPORT = prior.REPORT.with_name(NAME)
ARMS = ('ORIGINAL_REPEAT','NOTE_ONLY','STATIC')
read,write,sha,gaze,archive = prior.read,prior.write,prior.sha,prior.gaze,prior.archive


def render(arm,row,images,prompt,info,_):
    if arm=='ORIGINAL_REPEAT':
        return images,prompt
    if arm=='NOTE_ONLY':
        return images,prompt+' '+prior.NOTE
    scene = images[0]
    f = info['frame_id']
    assert row['frame']==f
    edges = prior.contours(row['image_root'],f,scene.size,row['image_shas'][str(f)])
    colors = prior.temporal_edges(edges,edges,None)
    roi = prior.region(info['input']['bbox'],np.asarray(scene.size)/row['shape'],scene.size)
    return [prior.paint(scene,colors,roi),images[1]],prompt+' '+prior.NOTE


def plan():
    guard = gaze.generation_guard()
    p, f = PARENT/'plan.json', PARENT/'before_GT.json'
    old, sealed = read(p),read(f)
    assert sealed['plan']==sha(p) and not (old['GT_open_attempts'] or sealed['GT_open_attempts'])
    for path,h in sealed['pins'].items():
        assert sha(Path(path))==h and read(Path(path))['scores_sha']==sha(Path(path).with_name('scores.json'))
    prior.contract()
    master = OUT/'plan.json'
    write(master,dict(old,original_before_GT=sha(f),original_plan=sha(p)))
    for part in (0,1):
        c = read(PARENT/f'part{part}'/'plan.json')
        assert c['plan']==sha(p) and not c['GT_open_attempts']
        write(OUT/f'part{part}'/'plan.json',dict(c,plan=sha(master)))
    assert not guard


def worker(video,part):
    cv2.setNumThreads(1)
    prior.probe.worker(video,output=OUT/f'part{part}',arms=ARMS,render=render)


def launch():
    prior.OUT,prior.MODULE = OUT,MODULE
    prior.launch()


def collected(root):
    source = root/'before_GT.json'
    reg = read(source)
    assert reg['plan']==sha(root/'plan.json') and not reg['GT_open_attempts']
    out, costs = {},[]
    for path,h in reg['pins'].items():
        p = Path(path)
        rec = read(p)
        assert sha(p)==h and not rec['GT_open_attempts'] and rec['teacher']['backend_unmodified']
        s = p.with_name('scores.json')
        assert sha(s)==rec['scores_sha'] and not rec['teacher']['cache_hits']
        v = p.parent.name
        for row in read(s):
            key = v,row['frame_id'],row['query_id'],row['track_id']
            assert key not in out
            out[key] = row
        for arm,d in rec['costs'].items():
            costs.append([v,p.parent.parent.name,rec['physical_gpu'],arm,d['samples'],d['tokens'],
                          d['forward'],rec['wall_seconds']])
    return out,costs,reg['seconds']


def report():
    from scripts.a800_face_proxy_risk import truth

    master = read(OUT/'plan.json')
    assert sha(PARENT/'before_GT.json')==master['original_before_GT']
    a,_,_ = collected(PARENT)
    b,cost,timing = collected(OUT)
    assert a.keys()==b.keys() and len(a)==122
    pairs = []
    for key in a:
        old,new = a[key],b[key]
        assert all(old[k]==new[k] for k in ('key','causal_frames','local_sha256'))
        x,y = old['arms']['ORIGINAL'],new['arms']['ORIGINAL_REPEAT']
        assert all(x[k]==y[k] for k in ('visual','tokens','prompt_sha256'))
        assert all(new['arms'][t]['tokens']==x['tokens'] for t in ARMS)
        assert new['arms']['NOTE_ONLY']['visual']==x['visual']
        pairs.append(y['prob']-x['prob'])
    all_arms = (*prior.ARMS,*ARMS)
    lists = []
    for v,c in master['cases'].items():
        donors = {}
        for f,h in c['refs']:
            assert sha(Path(f))==h
            d,_,_,_,md,obs,base,_ = archive.bank(read(Path(f))['unit'])
            donors[d] = base
        y = truth(md,prior.TARGET,v)
        keys = {(int(t),int(k)):i for i,(t,k) in enumerate(obs)}
        qs = {q['expression_id']:i for i,q in enumerate(md['episodes'])}
        for r in c['lists']:
            f,q,track = r['frame'],r['query']['query_id'],r['tracks']
            ix = [keys[f,t] for t in track]
            probs = {t:np.array([(a if t in prior.ARMS else b)[v,f,q,k]['arms'][t]['prob'] for k in track])
                     for t in all_arms}
            lists.append(dict(video=v,scope=r['side'],prob=probs,truth=np.asarray(y[qs[q],ix],bool),track_ids=track,
                              counts={d:int(donors[d][qs[q],ix].sum()) for d in prior.DIRECTIONS}))
    groups = {'全部':lists}
    groups.update({v:[r for r in lists if r['video']==v] for v in master['cases']})
    groups.update({s:[r for r in lists if r['scope']==s] for s in ('moving','still')})
    metrics = {g:prior.probe.metrics(rows,all_arms) for g,rows in groups.items() if rows}
    total = metrics['全部']
    pass_gate = all(total['REGISTERED']['Brier']<total[arm]['Brier'] and
                    all(total['REGISTERED']['matches'][d]>total[arm]['matches'][d] for d in prior.DIRECTIONS)
                    for arm in ('NOTE_ONLY','STATIC'))
    reproduction = dict(exact=sum(x==0. for x in pairs),max_abs=float(np.abs(pairs).max()))
    rows = [[g,t,x['Brier'],x['macro_AUC'],x['TP'],x['FP'],x['FN'],*x['matches'].values()]
            for g,r in metrics.items() for t,x in r.items()]
    write(REPORT.with_suffix('.json'),dict(gate=pass_gate,metrics=metrics,cost=cost,reproduction=reproduction,
         sealed=sha(OUT/'before_GT.json'),parent_sealed=master['original_before_GT'],seconds=timing,
         teacher_new_calls=len(a)*len(ARMS),new_GT_open_attempts=0))
    text = ['# KITTI 轮廓、静态强调和提示文本',
            f'在同一批 35 个名单、122 个候选地址上分离轮廓和说明。重复原版逐地址相同 '
            f'{reproduction["exact"]}/122，最大绝对概率差 {reproduction["max_abs"]:.6f}。'
            f'配准臂相对两个新对照的联合门槛 {pass_gate}。',
            table(['分组','臂','Brier','AUROC','TP','FP','FN','固定 C2 命中','固定 C5 命中'],rows),
            table(['视频','分段','物理 GPU','臂','调用','视觉 token','前向秒','分段墙钟秒'],cost),
            f'新增实测 {len(a)*len(ARMS)} 次教师前向，并发墙钟 {timing:.2f} 秒。生成打开 GT 为 0，'
            '真实候选标签在两批答复封存后独立读取。此处为 DEV 局部诊断。',
            f'[首轮报告]({prior.NAME}.md) · [事前登记]({NAME}_PROTOCOL.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(pass_gate,reproduction,total,flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('phase',choices=('plan','worker','launch','report'))
    p.add_argument('video',nargs='?')
    p.add_argument('part',type=int,nargs='?')
    args = p.parse_args()
    worker(args.video,args.part) if args.phase=='worker' else globals()[args.phase]()
