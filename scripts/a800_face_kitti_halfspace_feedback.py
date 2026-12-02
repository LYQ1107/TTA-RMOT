"""Update trust only against previous-frame forecasts on never-queried identities."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts import a800_face_kitti_typed_halfspace as half
from scripts import a800_face_pcd_refresh_kitti_full as full
from scripts.a800_face_measurement_tables import table
from scripts.a800_face_pcd_refresh_kitti_scope import data,hota

NAME = 'face_kitti_halfspace_feedback_20261203'
OUT = half.OUT.with_name(NAME)
gaze,read,sha,write = full.gaze,full.read,full.sha,full.write


def delayed(obs, side, scope, parent, geom, events):
    output = np.empty_like(parent)
    stats = np.ones((3,2,2),float)
    groups = tuple((int(k),int(s>0)) for k,s in scope)
    previous = {}
    last = None
    activated = 0
    scored = []
    seen = set()
    delta = geom!=parent
    for f,ix in gaze.by_frame(obs).items():
        enabled = np.array([stats[k,b,0]>stats[k,b,1] for k,b in groups])
        output[:,ix] = np.where(enabled[:,None],geom[:,ix],parent[:,ix])
        activated += int((enabled[:,None] & delta[:,ix]).sum())
        for q,j,a in events.get(f,[]):
            track = int(obs[j,1])
            identity = q,track
            if identity in seen:
                continue
            seen.add(identity)
            old = previous.get(track)
            if last!=f-1 or old is None or not side[j] or side[j]!=side[old] or not delta[q,old]:
                continue
            k,s = groups[q]
            weight = a if geom[q,old] else 1-a
            stats[k,s] += (weight,1-weight)
            scored.append((int(f),q,track,float(weight)))
        previous = {int(obs[i,1]):int(i) for i in ix}
        last = f
    return output,scored,activated,stats.tolist()


def contract():
    obs = np.array([(t,k) for t in range(3) for k in (1,2)])
    parent = np.zeros((1,len(obs)),bool)
    geom = np.ones_like(parent)
    geom[:,2]=False
    scope = np.array([[1,-1]])
    a,score,count,_ = delayed(obs,np.ones(len(obs)),scope,parent,geom,{1:[(0,2,1.)],2:[(0,4,1.)]})
    assert score==[(1,0,1,1.)] and count==2 and a.tolist()==[[False,False,False,False,True,True]]
    x,score,count,_ = delayed(obs,np.array([-1,1,1,1,1,1]),scope,parent,geom,{1:[(0,2,1.)]})
    assert not x.any() and not score and count==0
    print('PASS first paid query, unchanged half-space, prior-frame forecast and delayed use',flush=True)


def one(unit):
    guard = gaze.generation_guard()
    base = unit['parent']
    d,v = base['pair'],base['video']
    geo = next(x for x in unit['new'] if x['method']=='GEOMETRY')
    root = OUT/d/v
    if (root/'sealed.json').exists():
        return read(root/'sealed.json')
    md = gaze.subset_metadata('KITTI-V2',v)
    bank = md['videos'][v]
    obs = np.asarray(bank['observations'])
    qids = {e['expression_id']:i for i,e in enumerate(md['episodes'])}
    indices = {(int(f),int(tr)):i for i,(f,tr) in enumerate(obs)}
    rules = half.scope([e['query_text'] for e in md['episodes']])
    assert [e['expression_id'] for e,r in zip(md['episodes'],rules) if r[0]]==unit['scope']
    src = full.independent.OUT/'units'/d/v/'sealed.json'
    assert sha(src)==read(full.independent.OUT/'before_GT.json')['units'][str(src.parent)]
    z = read(src)
    book = Path(z['book'])
    assert sha(book)==z['answers_sha']==unit['ledger_sha256']
    events = defaultdict(list)
    for row in read(book):
        f,q,tid = row['frame_id'],qids[row['query_id']],row['track_id']
        assert max(row['causal_frames'])<=f
        events[f].append((q,indices[f,tid],row['probability']))
    with Image.open(Path(bank['image_root'])/f'{obs[0,0]:06d}.png') as im:
        center = im.width/2
    boxes = np.asarray([l.split(',')[2:6] for l in bank['lines']],float)
    side = np.where(boxes[:,0]+boxes[:,2]<=center,-1,np.where(boxes[:,0]>=center,1,0))
    p,g = [gaze.mask_from_seal(Path(y['folder']),md) for y in (base,geo)]
    pred,records,edits,stats = delayed(obs,side,rules,p,g,events)
    middle = (int(obs[0,0])+int(obs[-1,0]))//2
    prefix = obs[:,0]<=middle
    saved,a,_,_ = delayed(obs[prefix],side[prefix],rules,p[:,prefix],g[:,prefix],events)
    np.testing.assert_array_equal(pred[:,prefix],saved)
    assert a==[r for r in records if r[0]<=middle] and not guard
    task = full.publish_prediction(root/'PRE_ANSWER',md,pred,d,'PRE_ANSWER')
    result = dict(task=task,scope=unit['scope'],old=base,geo=geo,sample_count=len(records),actual_changes=edits,
                  witness_support=sum(a for _,_,_,a in records),statistics=stats,GT_open_attempts=0)
    write(root/'sealed.json',result)
    print(d,v,len(records),edits,flush=True)
    return result


def generate():
    guard = gaze.generation_guard()
    contract()
    src = half.OUT/'before_GT.json'
    z = read(src)
    for f,h in z['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    assert not z['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        units = list(pool.map(one,z['units']))
    tasks = [u['task'] for u in units]
    assert len(tasks)==8 and not guard
    pins = {}
    for t in tasks:
        root = Path(t['folder'])
        gaze.verify_predictions(root)
        pins[str(root)]=sha(root/'predictions_seal.json')
    write(OUT/'before_GT.json',dict(pins=pins,units=units,tasks=tasks,source=sha(src),GT_open_attempts=0))


def report():
    from flex_uda.a100.fast_evaluation_reuse import evaluate_many

    p = OUT/'before_GT.json'
    z = read(p)
    assert z['source']==sha(half.OUT/'before_GT.json') and not z['GT_open_attempts']
    for f,h in z['pins'].items():
        assert sha(Path(f)/'predictions_seal.json')==h
    official = evaluate_many(z['tasks'],max_workers=14,use_cache=False)
    assert official['evaluated_tasks']==8 and not official['cache_hits']
    scores,rows,rec = {},[],[]
    for d in ('C2','C5'):
        units = [u for u in z['units'] if u['task']['pair']==d]
        scores[d] = {}
        scope = {u['task']['video']:set(u['scope']) for u in units}
        for name in ('old','geo','task'):
            tasks = [u[name] for u in units]
            m,_,error = full.run.cold.result(tasks)
            assert error==0
            stats = np.stack([r for t in tasks for key,_,_,r in data(t) if key.split('+',1)[1] in scope[t['video']]])
            assert len(stats)==58
            stats[:,3]*=stats[:,0]
            m['scope_hota']=hota(stats.sum(0))
            scores[d][name]=m
            rows.append([d,{'old':'PARENT','geo':'GEOMETRY','task':'PRE_ANSWER'}[name],
                         *[m[k] for k in ('HOTA','scope_hota','DetA','AssA','IDF1')]])
        rec.extend([[d,u['task']['video'],u['sample_count'],u['witness_support'],u['actual_changes']] for u in units])
    gain = {d:b['task']['HOTA']-b['geo']['HOTA'] for d,b in scores.items()}
    passed = min(gain.values())>0
    q = full.run.PUBLIC/NAME
    write(q.with_suffix('.json'),dict(official=official,before_GT=sha(p),scores=scores,relative_to_geometry=gain,
                                      passed=passed,feedback=rec,units=z['units']))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 用付费前的旧名单校准几何分歧',
        '两源共八个 DEV 单元。用首次答复核验前一连续帧的真实分歧，要求完整框未换侧。'
        '对两种模式均按当时可用的答复输出。全部前缀复现且 GT 打开为 0。封存后无缓存官评八份，HOTA 复算误差 0.0。',
        table(['方向','策略','HOTA','58 条适用查询 HOTA','DetA','AssA','IDF1'],rows),
        table(['方向','视频','合格过去分歧','冻结教师支持的软计数','启用后实际改动'],rec),
        f'相对固定几何 HOTA 增量 {gain}，两向独立正贡献判据 {passed}。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(gain,passed,rec,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('phase',choices=('contract','generate','report'))
    globals()[cli.parse_args().phase]()
