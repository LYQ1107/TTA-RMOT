"""Test joint phrase and object evidence without a second teacher forward per slot."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import softmax

from scripts import a800_face_kitti_object_evidence as base
from scripts.a800_face_measurement_tables import table
from scripts.diag_pf_query_information import average_precision

NAME = 'face_kitti_joint_slot_20261204'
MODULE = 'scripts.a800_face_kitti_joint_slot'
OUT = Path('/dev/shm') / NAME
PUBLIC = base.PUBLIC
PROTOCOL = PUBLIC/(NAME+'_PROTOCOL.md')
ARMS = ('ORIGINAL','ATTRIBUTE','JOINT')


def order(frame,track,query):
    return base.permute(frame,track,query+'-joint',6)


def joint_probabilities(logits,perm):
    probs = softmax(np.asarray(logits)[:6])[np.argsort(perm)].reshape(2,3)
    return probs[0].sum(),probs[:,0].sum(),probs[:,1].sum(),probs[0,1]


def contract():
    p = np.array([.3,.05,.05,.1,.3,.2])
    perm = order(3,4,'query')
    assert len(set(perm))==6
    np.testing.assert_allclose(joint_probabilities(np.log(p[perm]),perm),[.4,.4,.35,.05])
    print('PASS independent joint marginals, option permutation and inconsistency mass',flush=True)


def render(arm,row,images,original,info,teacher):
    field = row['field']
    scope = base.rules(info['query_text'])
    palette,instruction = base.palette(field,info)
    claim = ' or '.join(palette[i] for i in scope['atoms'][field])
    values = ('marked object clearly meets the stated property',
              'marked object clearly contradicts the stated property',
              'stated property is unclear or not visible')
    statements = ('YES, the whole expression matches', 'NO, the whole expression does not match')
    options = [f'{b}. The {a}' for b in statements for a in values]
    perm = order(info['frame_id'],info['track_id'],info['query_id'])
    display = ' '.join(f'{code}. {options[j]}.' for code,j in zip(base.ORDINAL,perm))
    return images,(f'{base.TITLE}{instruction} Whole expression: {info["query_text"]}. '
                   f'Separately check the stated property: {claim}. '
                   f'Select one letter describing both judgments. {display} Answer with one letter only.')


def observe(backend):
    base.capture(backend)
    evaluate = backend.forward

    def captured(images,prompts):
        rows = evaluate(images,prompts)
        for row in rows:
            row['extra_evidence']['raw_top_option'] = row['top_token'].strip() in tuple(base.ORDINAL[:6])
        return rows

    backend.forward = captured


def plan():
    guard = base.gaze.generation_guard()
    contract()
    frozen = base.OUT/'observations.json'
    receipt = base.read(frozen)
    assert not receipt['GT_open_attempts'] and len(receipt['units'])==8
    count = 0
    for d in base.DIRECTIONS:
        p = base.OUT/d/'plan.json'
        assert receipt['sources'][str(p)]==base.sha(p)
        old = base.read(p)
        assert not old['GT_open_attempts']
        count += sum(len(v['selected']) for v in old['cases'].values())
        base.write(OUT/d/'plan.json',dict(old,parent=base.sha(frozen),protocol=base.sha(PROTOCOL)))
    assert not guard and count==924
    print('PLAN',count,flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    registered = OUT/'observations.json'
    sealed = base.read(registered)
    assert not sealed['GT_open_attempts'] and len(sealed['units'])==8
    assert all(base.sha(Path(f))==h for f,h in sealed['sources'].items())
    sets = defaultdict(list)
    costs = {}
    for path,proof in sealed['units'].items():
        f = Path(path)
        new = base.read(f)
        assert base.sha(f)==proof and not new['GT_open_attempts']
        d,v = f.parent.parent.name,f.parent.name
        ref = OUT/d/'plan.json'
        record = base.read(ref)
        assert base.sha(ref)==new['plan'] and record['protocol']==base.sha(PROTOCOL)
        assert record['parent']==base.sha(base.OUT/'observations.json')
        worker = f.with_name('scores.json')
        assert base.sha(worker)==new['scores_sha']
        origin = base.OUT/d/v/'scores.json'
        r = base.read(origin.with_name('sealed.json'))
        assert base.sha(origin)==r['scores_sha'] and not r['GT_open_attempts']
        slots = {row['key']:row for row in base.read(origin)}
        meta = base.gaze.subset_metadata(base.TARGET,v)
        labels = truth(meta,base.TARGET,v)
        p,_,attributes,_ = base.ledger(d,v)
        source,digest = p['statement']
        assert base.sha(Path(source))==digest
        _,_,_,_,_,obs,_,raw = base.archive.bank(base.read(Path(source))['unit'])
        book = base.read(Path(p['book'][0]))
        q = {e['expression_id']:i for i,e in enumerate(meta['episodes'])}
        coords = {tuple(a):i for i,a in enumerate(obs)}
        projected,_,sides,scopes = base.project_slots(meta,obs,raw,book,attributes,v)
        projections = {book[j]['key']:p for j,p in projected.items()}
        fields = {a['key']:a['field'] for a in p['selected']}
        for row in base.read(worker):
            key = row['key']
            peer = slots[key]
            arm = row['arms']['JOINT']
            assert arm['visual']==peer['arms']['ORIGINAL']['visual'] and arm['tokens']==peer['arms']['ORIGINAL']['tokens']
            assert row['causal_frames']==peer['causal_frames']
            t,track,query = (row[k] for k in ('frame_id','track_id','query_id'))
            assert max(row['causal_frames'])<=t
            attr = fields[key]
            yes,known,wrong,conflict = joint_probabilities(arm['logits'],order(t,track,query))
            i,j = q[query],coords[t,track]
            side = scopes[i]['side']
            simple = bool(scopes[i]['complete'] and len(scopes[i]['atoms'])==1 and (not side or side==sides[j]))
            a = [float(labels[i,j]),peer['arms']['ORIGINAL']['prob'],projections[key],yes,known,wrong,conflict,
                 float(arm['raw_top_option']),float(simple)]
            sets[d,attr].append(a)
            sets[d,'ALL'].append(a)
        costs[f'{d}/{v}'] = dict(model=new['teacher'],GPU=new['physical_gpu'],joint=new['costs']['JOINT'],
                                direct=r['costs']['ORIGINAL'],wall=new['wall_seconds'])
    rows,metrics,detail = [],{},{}
    for (d,field),examples in sorted(sets.items()):
        values = np.asarray(examples)
        y = values[:,0].astype(bool)
        report = {}
        for arm,p in zip(ARMS,values[:,1:4].T,strict=True):
            report[arm] = dict(n=len(p),brier=float(np.mean((p-y)**2)),ap=average_precision(p,y),
                               recall=float((p[y]>.5).mean()) if y.any() else None,
                               fpr=float((p[~y]>.5).mean()) if (~y).any() else None)
            rows.append([d,field,arm,*report[arm].values()])
        metrics[f'{d}/{field}'] = report
        attr = values[:,8].astype(bool)
        detail[f'{d}/{field}'] = dict(raw_top_option_rate=float(values[:,7].mean()),
                                     conflicting_mean=float(values[:,6].mean()), exact_proxies=int(attr.sum()),
                                     field_brier=float(((values[attr,4]+.5*(1-values[attr,4]-values[attr,5])-y[attr])**2).mean())
                                     if attr.any() else None)
    tests = {}
    for d in base.DIRECTIONS:
        original,joint = (metrics[f'{d}/ALL'][a] for a in ('ORIGINAL','JOINT'))
        tests[d] = dict(brier=joint['brier']-original['brier']<=.01,recall=joint['recall']-original['recall']>=-.02)
    eligible = all(all(row.values()) for row in tests.values())
    count = sum(len(sets[d,'ALL']) for d in base.DIRECTIONS)
    assert count==924
    base.write(PUBLIC/(NAME+'.json'),dict(metrics=metrics,slots=detail,tests=tests,eligible=eligible,
               receipt=base.sha(registered),runs=costs,source=sealed,root=str(OUT),GT_open_attempts=0,new_calls=count))
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# KITTI 单次前向的整句与属性联合读出',
        f'四视频两向原 924 个地址均获得额外一份六类联合前向。每地址复验原请求键、原像素、视觉 token 和因果帧。进入完整跟踪复验的判据结果为 {eligible}。',
        table(['方向','属性','读出','地址','Brier','AP','召回','误报率'],rows),
        table(['方向／属性','首 token 为选项','语义冲突概率均值','简式属性参照数','属性边缘 Brier'],[
            [k,*row.values()] for k,row in detail.items()]),
        table(['单元','GPU','每臂视觉 token','整句前向秒','联合前向秒'],[
            [k,c['GPU'],c['joint']['tokens'],c['direct']['forward'],c['joint']['forward']] for k,c in costs.items()]),
        f"新增教师调用 {count} 次，采集墙钟 {sealed['seconds']:.3f} 秒。生成 GT 打开 0，冻结权重，全部为 DEV。",
        f'[预登记]({PROTOCOL.name}) · [机器报告及封存]({NAME}.json)',
    ])+'\n',encoding='utf-8')
    print('JOINT', {d:metrics[f'{d}/ALL'] for d in base.DIRECTIONS},tests,flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('stage',choices=('contract','plan','launch','worker','evaluate'))
    p.add_argument('direction',nargs='?')
    p.add_argument('video',nargs='?')
    args = p.parse_args()
    if args.stage=='launch':
        with patch.object(base,'OUT',OUT),patch.object(base,'MODULE',MODULE):
            base.launch('worker')
    elif args.stage=='worker':
        base.probe.worker(args.video,output=OUT/args.direction,arms=('JOINT',),render=render,observe=observe,native_routes=True)
    else:
        globals()[args.stage]()
