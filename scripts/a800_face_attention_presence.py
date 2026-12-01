"""Check if already logged scene attention gives independent presence evidence."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from scripts.diag_pf_query_information import average_precision, auroc

from scripts.a800_face_measurement_tables import table
from scripts.a800_face_token_attention import OUT as INPUT, PUBLIC
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read
from scripts.a800_face_transfer_dense_probe import runtime

NAME = 'face_attention_presence_20261202'
OUT = INPUT.parent / NAME
METHODS = ('WHOLE', 'WHOLE_NEUTRAL', 'SALIENCE', 'REL', 'WRONG', 'PRIMARY', 'SHAM', 'CROP')
REPORT_REG = 'face_attention_presence_protocol_20261202.md'
TARGETS = ('Dance', 'KITTI-V2', 'SportsMOT')


def log_signal(value, ref):
    return np.log(np.maximum(value, 1e-12)) - np.log(np.maximum(ref, 1e-12))


def score(response, neutral, wrong, local_probs):
    base = response['scores']['selected']
    ref = neutral['scores']['selected']
    contradict = wrong['scores']['selected']
    assert len(base) == len(ref) == len(contradict) == len(local_probs) > 0
    relative = float(log_signal(base,ref).max())
    absent_control = float(log_signal(contradict,ref).max())
    whole = response['yes'] - response['no']
    centered = whole - (neutral['yes'] - neutral['no'])
    return [whole,centered,max(base),relative,absent_control,
            whole+relative,whole+absent_control,max(local_probs)]


def contract():
    def response(values,y,n):
        return dict(scores={'selected':values}, yes=y, no=n)
    n = response([.5,.5],0,0)
    a = response([.9,.1],2,1)
    b = response([.2,.8],3,1)
    s = score(a,n,b,[.3,.2])
    np.testing.assert_allclose(s, [1,1,.9,np.log(1.8),np.log(1.6),1+np.log(1.8),1+np.log(1.6),.3])
    assert np.all(np.isfinite(log_signal(np.zeros(2),np.zeros(2))))


def generate():
    guard = generation_guard()
    contract()
    manifest = INPUT/'before_GT.json'
    pin = read(manifest)
    assert not pin['GT_open_attempts']
    assert all(file_sha(Path(p))==h for p,h in pin['files'].items())
    dense = {r['list_id']:r for r in runtime()}
    assert len(dense)==3706
    rows = []
    frames = read(INPUT/'inputs.json')
    assert len(frames)==198
    for i,f in enumerate(frames):
        neutral,*responses = read(INPUT/'frames'/f'{i}.json')['rows']
        qs = f['queries']
        assert len(qs)==len(responses)>0
        order = sorted(range(len(qs)),key=lambda j:qs[j]['id'])
        rotations = {x:order[(j+1)%len(order)] for j,x in enumerate(order)}
        for j,(query,answer) in enumerate(zip(qs,responses,strict=True)):
            item = dense[query['id']]
            assert item['track_ids']==f['track_ids'] and answer['text']==query['text']
            assert all(item[k]==f[k] for k in ('target','video','frame'))
            assert item['query']==query['query']
            values = score(answer,neutral,responses[rotations[j]],item['probabilities']['TEACHER_CROP'])
            assert np.all(np.isfinite(values))
            rows.append(dict(id=query['id'],target=f['target'],video=f['video'],frame=f['frame'],
                             expression=query['query'], scores=values,boxes=item['boxes'],
                             sham_same=(rotations[j]==j)))
    assert len({r['id'] for r in rows})==len(rows)==3706 and not guard
    OUT.mkdir(exist_ok=True)
    p = OUT/'scores.json'
    atomic_json(p,rows)
    atomic_json(OUT/'before_GT.json',dict(scores=file_sha(p),parent=file_sha(manifest),
                 methods=METHODS,GT_open_attempts=len(guard),frames=len(frames),lists=len(rows)))
    print('Score seals',len(rows),file_sha(p),flush=True)


def measure(grouped,scope):
    summary, levels = [], {}
    for name, slices in sorted(grouped.items()):
        data = []
        slices_with_both = []
        for video,rows in sorted(slices.items()):
            y = np.array([y for y,_ in rows],bool)
            x = np.array([z for _,z in rows])
            pos = int(y.sum())
            report = dict(video=video,n=len(y),present=pos)
            if 0 < pos < len(y):
                res = np.array([[auroc(p,y),average_precision(p,y)] for p in x.T])
                report['scores'] = dict(zip(METHODS,res.tolist(),strict=True))
                slices_with_both.append(res)
            data.append(report)
        levels[name] = dict(videos=data)
        if not slices_with_both:
            continue
        means = np.mean(slices_with_both,axis=0)
        levels[name]['means'] = dict(zip(METHODS,means.tolist(),strict=True))
        for m,(auc,ap) in zip(METHODS,means,strict=True):
            summary.append([scope,name,len(data),len(slices_with_both),sum(x['n'] for x in data),
                            sum(x['present'] for x in data),m,auc,ap])
    return summary,levels


def evaluate():
    from scripts.a100_mechanism_offline import gt_root
    from scripts.analyze_pf_full_offline import load_eval_gt, matched_pairs, overlaps

    p = OUT/'scores.json'
    seal = read(OUT/'before_GT.json')
    assert seal['scores']==file_sha(p) and seal['parent']==file_sha(INPUT/'before_GT.json')
    assert seal['GT_open_attempts']==0 and seal['methods']==list(METHODS)
    rows = read(p)
    assert seal['lists']==len(rows)==3706
    gts = {}
    scene, mot, dance = defaultdict(lambda:defaultdict(list)), defaultdict(lambda:defaultdict(list)), defaultdict(list)
    sham_identity = defaultdict(int)
    for row in rows:
        target = row['target']
        video = row['video']
        expression = row['expression']
        vid_group = video.rsplit('_c',1)[0] if target=='SportsMOT' else video
        k = (target,video,expression)
        if k not in gts:
            gts[k] = load_eval_gt(gt_root(target),video,expression)
        gt = gts[k]
        boxes = np.asarray(row['boxes'],float)
        boxes[:,2:] += boxes[:,:2]
        objects = [b for _,b in gt.get(row['frame'],[])]
        pairs = matched_pairs(overlaps(boxes,objects),list(range(len(boxes))))
        scene[target][vid_group].append((bool(objects),row['scores']))
        mot[target][vid_group].append((bool(pairs),row['scores']))
        sham_identity[target] += row['sham_same']
        if target=='Dance':
            dance[k].append(row['scores'])
    clip = defaultdict(list)
    for k,z in dance.items():
        clip[k[1]].append((bool(gts[k]),np.max(z,axis=0).tolist()))
    a, real = measure(scene,'官方当帧有目标')
    b, reachable = measure(mot,'固定候选可匹配')
    c, dance_query = measure({'Dance':clip},'Dance 全视频有目标')
    passing = {}
    for tgt in TARGETS:
        q = real.get(tgt,{}).get('means')
        passing[tgt] = bool(q and all(q['PRIMARY'][0]>q[m][0] for m in ('WHOLE','SHAM','WHOLE_NEUTRAL')))
    advance = passing['Dance'] and any(passing[t] for t in TARGETS if t!='Dance')
    references = ['[固定协议]('+REPORT_REG+')','[原全图注意力报告](face_token_attention_report_20261201.md)']
    dance_n = len(real['Dance']['videos'])
    msg = [
        '# 区域注意力能否校验有目标的查询',
        '复用 198 个已封存时刻的 3,706 个列表。所有分数先核验并封存，再在独立进程读取官方 GT。各物理视频的指标等权。三个目标均为 DEV。'
        f'Dance 共 {dance_n} 个视频。没有新教师调用、GPU 或生成期 GT 打开。',
        table(['真值','数据','原视频','有双类原视频','列表','有目标','分数','AUROC','AP'],a+b+c),
        '按固定同帧官方存在性门槛'+('满足源码证据下一阶段试验前置条件。' if advance else '未通过。')+
        '单类视频不出 AUROC 或 AP。仅一条表达导致乱序仍是原表达的列表数分别为 '+', '.join(f'{t} {sham_identity[t]}' for t in TARGETS)+'。',
        '组合常数固定为 1，未在目标域拟合。注意力分数和局部稠密问答使用的视觉输入不同，后者仅作探针参照。短时存在性分析尚未改变任何正式预测或 HOTA。',
        ' · '.join(references),
    ]
    atomic_json(PUBLIC/(NAME+'.json'),dict(frame=real,fixed_candidate=reachable,dance_video=dance_query,
       passing=passing,advance=advance,source=file_sha(OUT/'before_GT.json'),GT_open_attempts=0,sham_identity=sham_identity))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(msg)+'\n')
    print({t:real[t].get('means') for t in TARGETS},passing,advance,flush=True)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('phase',choices=('contract','generate','evaluate'))
    globals()[a.parse_args().phase]()
