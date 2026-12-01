"""Matched no-pixel and identity-rotation controls for the parallel foveal answers."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image
from scipy.special import expit

from scripts.a800_face_parallel_ballot import (
    OUT, REPO, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, LETTERS, admit, atomic_json,
    configure_worker, file_sha, generation_guard, panel, parallel, read, slot_prompt,
)
from scripts.a800_face_parallel_ballot_report import audited_truth, outcome, f1, PUBLIC, table
from hashlib import sha256

MODES=('GRAY','ROTATE')


def control(teacher, packet, ordinal):
    item = packet['item']
    raw = Path(item['image'])
    assert file_sha(raw)==item['image_sha']
    with Image.open(raw) as im:
        image = im.convert('RGB')
    b = teacher.backend
    crops = [b.upstream['crop_with_margin'](image,box,.2,None,8).resize((320,320)) for box in item['boxes']]
    letters = LETTERS[:len(crops)]
    data = {}
    for mode in MODES[ordinal%2:]+MODES[:ordinal%2]:
        start = perf_counter()
        if mode == 'GRAY':
            source = Image.new('RGB',image.size,'#808080')
            cuts = [Image.new('RGB',(320,320),'#808080')]*len(crops)
        else:
            source,cuts = image,crops[1:]+crops[:1]
        board,times = panel(source,item,cuts,letters)
        render_time = perf_counter()-start
        assert times==packet['frames']
        torch_prompt = slot_prompt(item['text'],letters)
        rows, cost = parallel(b,board,torch_prompt,letters)
        b.check_versions()
        raw_rows = packet['arms']['JOINT']['rows']
        assert [r['position'] for r in rows]==[r['position'] for r in raw_rows]
        assert [r['tokens_sha'] for r in rows]==[r['tokens_sha'] for r in raw_rows]
        assert board.size==(392,588)
        cost.update(render=render_time,total=cost['wall']+render_time)
        data[mode] = dict(values=rows,cost=cost,pixel_addr=sha256(board.tobytes()).hexdigest())
    return data


def worker(i):
    configure_worker()
    g = generation_guard()
    tasks = read(OUT/'evidence_plan.json')
    master = read(OUT/'physical_seal.json')
    assert tasks['source']==file_sha(OUT/'physical_seal.json')
    assert master['gt']==0
    t = PeripheralFovealTeacher(REPO,[],OUT/f'evidence_{i}.sqlite',pf_mode='FACE_V6')
    assert t.backend.weight_sha==EXPECTED_WEIGHT_SHA
    files={}
    for j,path in enumerate(tasks['shards'][str(i)]):
        src = Path(path)
        assert file_sha(src)==master['files'][path]
        packet=read(src)
        item = packet['item']
        dest = OUT/'evidence'/item['target']/item['video']/src.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(dest,dict(factual=path,sha=file_sha(src),controls=control(t,packet,j)))
        files[str(dest)] = file_sha(dest)
    frozen=t.backend.seal_frozen()
    t.close()
    assert not g
    atomic_json(OUT/f'evidence_{i}.json',dict(gt=len(g),files=files,frozen=frozen))


def launch():
    g = generation_guard()
    p = OUT/'physical_seal.json'
    original = read(p)
    assert not original['gt'] and len(original['files'])==192
    cards,snapshot=admit()
    cards=cards[:6]
    assert cards
    files=sorted(original['files'])
    shards={str(i):files[i::len(cards)] for i in range(len(cards))}
    atomic_json(OUT/'evidence_plan.json',dict(shards=shards,cards=cards,admit=snapshot,source=file_sha(p)))
    def job(i):
        with (OUT/f'evidence_{i}.log').open('a') as out:
            subprocess.run([sys.executable,'-m','scripts.a800_face_parallel_ballot_evidence','worker',str(i)],env=dict(
                os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=out,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:
        list(pool.map(job,range(len(cards))))
    ledger={}
    for i in range(len(cards)):
        x=read(OUT/f'evidence_{i}.json')
        assert x['gt']==0 and x['frozen']['frozen_parameters_unchanged']
        ledger.update(x['files'])
    assert not g and len(ledger)==192 and all(file_sha(Path(p))==h for p,h in ledger.items())
    atomic_json(OUT/'evidence_seal.json',dict(gt=len(g),files=ledger,source=file_sha(p),cards=cards))


def data_margin(rows):
    return np.array([x['yes']-x['no'] for x in rows])


def evaluate():
    s = read(OUT/'evidence_seal.json')
    assert s['gt']==0 and s['source']==file_sha(OUT/'physical_seal.json')
    physical=read(OUT/'physical_seal.json')
    before=read(OUT/'before_GT.json')
    assert not before['gt'] and before['physical']==s['source']
    index={}
    for name,h in before['output'].items():
        loc = Path(name)
        assert file_sha(loc)==h
        index.update(read(loc))
    expected={'CROP','CANVAS','JOINT','GRAY','ROTATE','CONTRAST'}
    totals, rankings, slot, temporal, expenses = (defaultdict(Counter) for _ in range(5))
    for path,digest in s['files'].items():
        p = Path(path)
        assert file_sha(p)==digest
        data=read(p)
        q=Path(data['factual'])
        assert data['sha']==file_sha(q)==physical['files'][str(q)]
        packet=read(q)
        item=packet['item']
        t,v,ids=item['target'],item['video'],item['tracks']
        gt=audited_truth(t,v,item['query'],item['t'],ids)
        ind = index[item['key']]
        fact = packet['arms']
        counterfactual = data['controls']
        raw = data_margin(fact['JOINT']['rows'])
        null = data_margin(counterfactual['GRAY']['values'])
        swapped = data_margin(counterfactual['ROTATE']['values'])
        p_arms={a:np.array([r['p'] for r in fact[a]['rows']]) for a in ('CROP','CANVAS','JOINT')}
        p_arms.update({a:np.array([r['p'] for r in counterfactual[a]['values']]) for a in MODES})
        p_arms['CONTRAST'] = expit(raw-null)
        assert set(p_arms)==expected
        temporal[t].update(total=len(ids),label_reversed=int(((raw>0)!=(swapped>0)).sum()),
                          visual_abs=float(np.abs(raw-null).sum()),tile_abs=float(np.abs(raw-swapped).sum()),
                          positives=int(gt.sum()),mean_positive=float((raw-null)[gt].sum()),mean_negative=float((raw-null)[~gt].sum()))
        for name,probs in p_arms.items():
            outcome(totals[t,name],gt,probs)
            totals[t,name]['predicted_yes']+=int((probs>.5).sum())
        for j in range(len(raw)):
            slot[t,j+1].update(n=1,blank_yes=int(null[j]>0),real_yes=int(raw[j]>0),
                               contrast_yes=int(raw[j]>null[j]),gt_yes=int(gt[j]))
        for d,z in ind['methods'].items():
            fixed=np.array(z['masks']['PARENT'])[ind['inputs']]
            k=int(fixed.sum())
            for name,probs in p_arms.items():
                top=np.lexsort((ids,-probs))[:k]
                rankings[d,name].update(tokens=k,tp=int(gt[top].sum()))
        for name in MODES:
            c=counterfactual[name]['cost']
            expenses[t,name].update({k:c[k] for k in ('wall','total','visual_tokens','questions')})
    summary=lambda obj:{'/'.join(map(str,k)):dict(v) for k,v in sorted(obj.items())}
    outcome_rows=[[t,a,z['samples'],z['predicted_yes'],z['tp'],z['fp'],z['fn'],f1(z),z['brier']/z['samples']] for (t,a),z in sorted(totals.items())]
    slot_rows=[[t,j,*[x[k] for k in ('n','blank_yes','real_yes','contrast_yes','gt_yes')]] for (t,j),x in sorted(slot.items())]
    rank_rows=[[d,rankings[d,'JOINT']['tokens'],*[rankings[d,a]['tp'] for a in ('CROP','CANVAS','JOINT','GRAY','ROTATE','CONTRAST')]]
               for d in sorted({r[0] for r in rankings})]
    time_rows=[[t,a,z['questions'],z['total'],z['visual_tokens']] for (t,a),z in sorted(expenses.items())]
    info=PUBLIC/'face_parallel_ballot_evidence_20261201'
    atomic_json(info.with_suffix('.json'),dict(main=summary(totals),rank=summary(rankings),slots=summary(slot),
        cost=summary(expenses),temporal=temporal,GT_open_attempts=0,seal=file_sha(OUT/'evidence_seal.json')))
    info.with_suffix('.md').write_text('\n\n'.join([
        '# 事后对照，肯定偏好是否在去掉物体后依然存在',
        '192 个原列表，每个新臂重新进行一次冻结模型计算。无像素对照仍保留真实框、字母和因果轨迹。错配保留真实全景，只轮换底部候选图。'
        '两者都沿用原 JOINT 的文字、图像尺寸和答位。源数据、替代图和不变 token 已封存。',
        table(['域','方式','候选','判 Yes','TP','FP','FN','F1','Brier'],outcome_rows),
        table(['域','答位','数量','无像素 Yes','原 Yes','去偏 Yes','GT 阳性'],slot_rows),
        table(['方向','固定父人数','CROP TP','CANVAS TP','JOINT TP','无像素 TP','错配 TP','去偏 TP'],rank_rows),
        table(['域','无像素/错配','新增样本','墙钟秒','视觉 token'],time_rows),
        '去偏仅在事后用真实减无像素的 Yes/No log-odds 后取 sigmoid，阈值固定为 0.5。单独收集新前向的开销已列出。'
        '该诊断共新增 384 个样本，不参与选择主实验结果，生成期 GT 打开为零。'
        '[主报告](face_parallel_ballot_20261201.md) · [登记的 A2](face_parallel_ballot_protocol_20261201.md)',
    ])+'\n')
    print(outcome_rows,flush=True)


if __name__=='__main__':
    action=sys.argv[1]
    if action=='worker':
        worker(int(sys.argv[2]))
    elif action=='launch':
        launch()
    elif action=='evaluate':
        evaluate()
