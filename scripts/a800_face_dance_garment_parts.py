"""Measure whether a frozen teacher can verify garment parts at matched visual cost."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageOps
from scipy.special import softmax
from scipy.stats import rankdata

from scripts import a800_face_dance_wardrobe_count as wardrobe
from scripts.a800_face_identity_edge import admit, configure_worker
from scripts.a800_face_measurement_tables import ci, table

NAME = 'face_dance_garment_parts_20261203'
OUT = wardrobe.OUT.with_name(NAME)
PUBLIC = wardrobe.PUBLIC
gaze, read, sha, write = wardrobe.gaze, wardrobe.read, wardrobe.sha, wardrobe.write
ARMS = ('WHOLE', 'PART_TEXT', 'PART_FOVEA')
CHOICES = 'ABCD'
INITIAL_OUT = OUT
CONFIRMATION = False


def description(text):
    upper, lower = wardrobe.TOP.search(text), wardrobe.BOTTOM.search(text)
    if upper and lower and upper[1].lower() != lower[1].lower():
        return upper[0].lower(), lower[0].lower()
    return None


def addresses(rows, total_frames):
    """Traverse the already scheduled requests once, retaining a bounded early sample."""
    pairs, retained = set(), []
    buckets = [0, 0, 0]
    for t, q, track in sorted(rows):
        bucket = min(2, 3*(t-1)//total_frames)
        assert 0 <= bucket <= 2
        if (q, track) in pairs or buckets[bucket] == 4:
            continue
        pairs.add((q, track))
        buckets[bucket] += 1
        retained.append((t, q, track))
    return retained


def plan():
    guard = gaze.generation_guard()
    parent = wardrobe.OUT/'before_GT.json'
    seal = read(parent)
    assert not seal['GT_open_attempts'] and len(seal['units']) == 50
    source, eligible = defaultdict(dict), defaultdict(set)
    for path, digest in seal['units'].items():
        assert sha(Path(path)) == digest
        unit = read(Path(path))
        v = unit['video']
        source[v] = unit['prior']
        path, digest = next(iter(unit['inputs'].items()))
        assert sha(Path(path)) == digest
        eligible[v].update(tuple(row[:3]) for row in read(Path(path))['paid'])
    cases, excluded = {}, {}
    previous_sha = None
    if CONFIRMATION:
        previous = INITIAL_OUT/'plan.json'
        previous_sha = sha(previous)
        assert previous_sha == read(INITIAL_OUT/'before_GT.json')['plan']
        excluded = {v:{(r['t'],r['q'],r['track']) for r in rows}
                    for v,rows in read(previous)['cases'].items()}
    for v in sorted(source):
        _, _, _, _, md, obs, _, _ = wardrobe.archive.bank(source[v])
        queries = md['episodes']
        parts = {i: description(q['query_text']) for i,q in enumerate(queries)}
        candidates = [item for item in eligible[v] if parts[item[1]] is not None]
        if CONFIRMATION:
            assert excluded[v] <= set(candidates)
            chosen = sorted(set(candidates) - excluded[v])
        else:
            chosen = addresses(candidates, int(queries[0]['frame_count']))
        metadata = md['videos'][v]
        boxes = {tuple(x): list(map(float, line.split(',')[2:6]))
                 for x,line in zip(obs, metadata['lines'], strict=True)}
        rows, image_sha = [], {}
        for t,q,track in chosen:
            image = Path(metadata['image_root'])/f'{t:06d}.png'
            if t not in image_sha:
                image_sha[t] = sha(image)
            digest = sha256(f'{v}:{t}:{q}:{track}:0'.encode()).digest()
            permutation = np.random.RandomState(int.from_bytes(digest[:4], 'big')).permutation(4)
            rows.append(dict(t=t, q=q, track=track, image=str(image), image_sha=image_sha[t],
                             box=boxes[t,track], parts=list(parts[q]), text=queries[q]['query_text'],
                             permutation=permutation.tolist()))
        cases[v] = rows
    assert len(cases) == 25 and any(cases.values()) and not guard
    output = OUT/'plan.json'
    data = dict(input=sha(parent), cases=cases, GT_open_attempts=0, total=sum(map(len,cases.values())))
    if CONFIRMATION:
        data['excluded_plan_sha'] = previous_sha
    if output.exists():
        assert read(output) == data
    else:
        write(output, data)
    print('SCHEDULE', len(cases), 'videos,', data['total'], 'addresses per arm', flush=True)


def view(frame, box):
    x, y, w, h = box
    result = Image.new('RGB',(320,320),(114,114,114))
    for row, (start,end) in enumerate(((.18,.51),(.52,.85))):
        crop_box = (max(0,round(x+.15*w)),max(0,round(y+start*h)),
                    min(frame.width,round(x+.85*w)),min(frame.height,round(y+end*h)))
        if crop_box[2] > crop_box[0] and crop_box[3] > crop_box[1]:
            region = frame.crop(crop_box)
            picture = ImageOps.contain(region,(320,156),method=Image.Resampling.LANCZOS)
            result.paste(picture,((320-picture.width)//2, (160-picture.height)//2+160*row))
    return result


def prompts(row, width, height, template, *, center=None):
    if center is None:
        x,y,w,h = row['box']
        center = f'{(x+w*.5)/width:.3f} {(y+h*.5)/height:.3f}'
    whole = template.format(coord=center, sentence=row['text'])
    top, bottom = row['parts']
    states = ('neither matches', 'only the upper garment matches', 'only the lower garment matches',
              'both garments match')
    answers = ' '.join(f'{CHOICES[i]}: {states[state]}.' for i,state in enumerate(row['permutation']))
    separate = (f'Inspect the clothing of the indicated person, originally centered at {center}. '
                f'The requested upper garment is {top}. The requested lower garment is {bottom}. '
                f'Which condition holds? {answers} Answer with one letter only.')
    return whole, separate


def contract():
    assert description('white T-shirt and blue pants') == ('white t-shirt','blue pants')
    assert description('white T-shirt and white pants') is None
    assert description('person all in blue') is None
    assert addresses([(1,0,1),(2,0,1),(6,0,1),(11,1,1)],15) == [(1,0,1),(11,1,1)]
    frame = Image.new('RGB',(120,160), 'red')
    frame.paste('blue', (0,80,120,160))
    im = view(frame,(10,0,100,160))
    assert im.size == (320,320)
    assert im.getpixel((160,80)) == (255,0,0) and im.getpixel((160,240)) == (0,0,255)
    row = dict(box=(0,0,20,20), parts=('white shirt','blue pants'), permutation=[2,3,0,1], text='full')
    whole, parts = prompts(row,100,100,'{coord} {sentence}')
    assert whole == '0.100 0.100 full' and 'B: both garments match.' in parts
    print('PASS causal choice, upper/lower crop alignment, and permuted four-state labels', flush=True)


def worker(slot):
    from flex_uda.teacher.peripheral_foveal_views import EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher
    from flex_uda.teacher.decompose_inputs import images_sha
    import torch

    guard = gaze.generation_guard()
    configure_worker()
    schedule = OUT/'plan.json'
    admission = read(OUT/'admission.json')
    assert admission['plan'] == sha(schedule)
    cases = read(schedule)['cases']
    teacher = PeripheralFovealTeacher(wardrobe.archive.ROOT, [], OUT/f'unused{slot}.sqlite',
                                      pf_mode='FACE_V6')
    backend = teacher.backend
    tokens = [backend.processor.tokenizer.encode(c,add_special_tokens=False) for c in CHOICES]
    assert all(len(z) == 1 for z in tokens)
    ids = [z[0] for z in tokens]
    captured = []

    def capture(module, args, kwargs, output):
        logits = output.logits[:,-1].float()
        local = logits[:, ids]
        allowed = (local.logsumexp(-1)-logits.logsumexp(-1)).exp()
        captured.extend(zip(local.cpu().tolist(),allowed.cpu().tolist(),strict=True))

    hook = backend.model.register_forward_hook(capture,with_kwargs=True)
    pinned = {}
    for i,v in enumerate(admission['shards'][slot]):
        answer_file = OUT/'answers'/(v+'.json')
        if answer_file.exists():
            prior = read(answer_file)
            assert prior['plan'] == admission['plan'] and prior['weight'] == EXPECTED_WEIGHT_SHA
            assert prior['GT_open_attempts'] == 0 and len(prior['answers']) == len(cases[v])
            pinned[str(answer_file)] = sha(answer_file)
            continue
        result = []
        rows = cases[v]
        for begin in range(0,len(rows),4):
            batch = rows[begin:begin+4]
            primary, foveal, full, part, rendered = [], [], [], [], []
            for row in batch:
                source = Path(row['image'])
                assert sha(source) == row['image_sha']
                with Image.open(source) as image:
                    image = image.convert('RGB')
                crop = backend.upstream['crop_with_margin'](image,row['box'],.20,None,8)
                assert crop is not None
                primary.append([crop.resize((320,320))])
                foveal.append([view(image,row['box'])])
                original, factored = prompts(row,image.width,image.height,
                                             teacher.prompts['official_single'])
                full.append(original)
                part.append(factored)
                rendered.append([images_sha(primary[-1]), images_sha(foveal[-1])])
            mode = dict(WHOLE=(primary,full), PART_TEXT=(primary,part), PART_FOVEA=(foveal,part))
            outputs = {}
            order = np.roll(ARMS,(i+begin//4)%len(ARMS))
            for arm in order:
                captured.clear()
                raw = backend.forward(*mode[arm])
                answers = []
                for row, response, (logits, mass) in zip(batch,raw,captured,strict=True):
                    assert response['visual_tokens'] == 100 and response['frozen_weight_sha256'] == EXPECTED_WEIGHT_SHA
                    if arm == 'WHOLE':
                        response['p_both'] = response['yes_probability']
                    else:
                        state_logits = np.array(logits)[np.argsort(row['permutation'])]
                        probability = softmax(state_logits)
                        response.update(p_both=probability[3], state_logits=state_logits.tolist(),
                                        state_p=probability.tolist(), choice_probability=mass)
                    answers.append(response)
                outputs[arm] = answers
            for ix,(row, pixels) in enumerate(zip(batch,rendered,strict=True)):
                result.append(dict(t=row['t'],q=row['q'],track=row['track'], pixels_sha=pixels,
                                   scores={m:outputs[m][ix] for m in ARMS}))
        assert not guard
        write(answer_file,dict(plan=admission['plan'], weight=EXPECTED_WEIGHT_SHA,
                              answers=result, GT_open_attempts=0))
        pinned[str(answer_file)] = sha(answer_file)
        print(v,len(result),'sealed',flush=True)
    hook.remove()
    proof = backend.seal_frozen()
    assert proof['frozen_parameters_unchanged'] and not guard
    write(OUT/f'worker_{slot}.json',dict(pins=pinned, proof=proof, GT_open_attempts=0))


def launch():
    guard = gaze.generation_guard()
    p = OUT/'plan.json'
    schedule = read(p)
    devices, audit = admit()
    assert devices and not schedule['GT_open_attempts']
    admission = OUT/'admission.json'
    if not admission.exists():
        shards = [[] for _ in devices]
        load = np.zeros(len(devices),dtype=int)
        for v in sorted(schedule['cases'],key=lambda v:-len(schedule['cases'][v])):
            i = np.argmin(load)
            shards[i].append(v)
            load[i] += len(schedule['cases'][v])
        write(admission,dict(gpus=devices, audit=audit, shards=shards, plan=sha(p), GT_open_attempts=0))
    assigned = read(admission)
    assert assigned['plan'] == sha(p)
    jobs = [(n,gpu) for n,gpu in enumerate(assigned['gpus']) if not (OUT/f'worker_{n}.json').exists()]
    assert all(gpu in devices for _,gpu in jobs)
    started = perf_counter()

    def invoke(job):
        slot,gpu = job
        with (OUT/f'worker_{slot}.log').open('a') as log:
            cmd = [sys.executable,'-m','scripts.a800_face_dance_garment_parts','worker','--slot',str(slot)]
            if CONFIRMATION:
                cmd.append('--confirmation')
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu)))

    if jobs:
        with ThreadPoolExecutor(len(jobs)) as pool:
            list(pool.map(invoke, jobs))
    receipts = {str(OUT/f'worker_{i}.json'):sha(OUT/f'worker_{i}.json') for i in range(len(assigned['gpus']))}
    outputs = {}
    for r in receipts:
        worker_receipt = read(Path(r))
        assert not worker_receipt['GT_open_attempts'] and worker_receipt['proof']['frozen_parameters_unchanged']
        outputs.update(worker_receipt['pins'])
    assert len(outputs) == len(schedule['cases']) == 25 and not guard
    write(OUT/'before_GT.json',dict(plan=sha(p), admission=sha(admission), receipts=receipts,
                                  outputs=outputs, seconds=perf_counter()-started, GT_open_attempts=0))
    print('SEALED', len(outputs), 'videos on', assigned['gpus'], flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth

    master = OUT/'before_GT.json'
    seal = read(master)
    assert not seal['GT_open_attempts'] and sha(OUT/'plan.json') == seal['plan']
    assert sha(OUT/'admission.json') == seal['admission']
    assert all(sha(Path(p)) == h for p,h in (seal['outputs'] | seal['receipts']).items())
    data, collect = {}, {m:defaultdict(list) for m in ARMS}

    for path in sorted(seal['outputs']):
        results = read(Path(path))
        assert not results['GT_open_attempts']
        v = Path(path).stem
        md = gaze.subset_metadata('Dance',v)
        labels = truth(md,'Dance',v)
        index = {tuple(z):i for i,z in enumerate(md['videos'][v]['observations'])}
        yt = [int(labels[row['q'],index[row['t'],row['track']]]) for row in results['answers']]
        predicted = {}
        for m in ARMS:
            raw = [row['scores'][m] for row in results['answers']]
            predicted[m] = [r['p_both'] for r in raw]
            collect[m]['raw'].extend(raw)
            collect[m]['p'].extend(predicted[m])
        data[v] = dict(y=yt,p=predicted)
    all_y = np.concatenate([row['y'] for row in data.values()]).astype(bool)
    assert len(data) == 25 and len(all_y) and 0 < all_y.sum() < len(all_y)
    summary = {}
    for m in ARMS:
        raw = collect[m]['raw']
        p = np.asarray(collect[m]['p'])
        selected = p >= .5
        positives = int(all_y.sum())
        auc = (rankdata(p)[all_y].sum()-positives*(positives+1)/2)/(positives*(len(p)-positives))
        summary[m] = dict(addresses=len(p), positives=positives,
                          brier=float(np.mean((all_y-p)**2)), auc=float(auc),
                          recall=float(selected[all_y].mean()), tp=int((selected & all_y).sum()),
                          fp=int((selected & ~all_y).sum()),
                          visual_tokens=sum(r['visual_tokens'] for r in raw),
                          language_tokens=sum(r['language_tokens'] for r in raw),
                          forward_seconds=sum(r['batch_forward_seconds']/r['batch_size'] for r in raw),
                          peak_GiB=max(r['allocated_peak_bytes'] for r in raw)/1024**3)
    draw = np.random.RandomState(0).randint(25,size=(2000,25))
    differences = {}
    for a,b in [('PART_TEXT','WHOLE'),('PART_FOVEA','WHOLE'),('PART_FOVEA','PART_TEXT')]:
        stats = np.asarray([((np.square(np.asarray(z['p'][a])-z['y']) -
                             np.square(np.asarray(z['p'][b])-z['y'])).sum(),len(z['y']))
                            for z in data.values()])
        sample = stats[draw].sum(axis=1)
        differences[f'{a}-{b}'] = dict(delta=summary[a]['brier']-summary[b]['brier'],
                                       ci95=np.quantile(sample[:,0]/sample[:,1],[.025,.975]).tolist())
    gate = all(differences['PART_FOVEA-'+m]['ci95'][1] < 0 for m in ('WHOLE','PART_TEXT'))
    gate = bool(gate and summary['PART_FOVEA']['recall'] >= summary['WHOLE']['recall']-.05)
    before = read(OUT/'admission.json')
    final = dict(scores=summary, comparisons=differences, per_video=data, gate=gate, master=sha(master),
                 gpus=before['gpus'], wall=seal['seconds'], confirmation=CONFIRMATION,
                 excluded_plan_sha=read(OUT/'plan.json').get('excluded_plan_sha'),
                 load_seconds=[read(Path(a))['proof']['model_load_and_initial_hash_seconds']
                               for a in seal['receipts']], GT_open_attempts=0, sample_videos=25)
    write(PUBLIC/(NAME+'.json'),final)
    text = [
        '# Dance 冻结教师的分部件余集确认' if CONFIRMATION else '# Dance 冻结教师的分部件小试',
        '以同一张图的同一物理候选为单位，比较整句、分部件文本，以及分部件文本配局部双视野。'
        + ('达到预注册的观察层晋级条件。' if gate else '未达到预注册的观察层晋级条件。'),
        table(['方案','地址','真阳性候选数','Brier','AUROC','召回','TP','FP','视觉 token','文字 token',
               '前向秒','峰值 GiB'],[[m,*z.values()] for m,z in summary.items()]),
        table(['比较','Brier 差','95% 视频聚类区间'],
              [[name,z['delta'],ci(z['ci95'])] for name,z in differences.items()]),
        '以全部 25 个 DEV 录像做成对 bootstrap 2,000 次，seed 0。两个分部件条件每个输入的标签顺序相同。'
        '候选与原图来自原账本，同一地址三臂各一次真实观测。原身份模型及冻结教师无更新，生成 GT 打开次数 0。',
        f'A800 卡 {before["gpus"]}。壁钟 {seal["seconds"]:.2f} 秒。'
        f'各 GPU 首次载入并核哈希用时 {[round(x,2) for x in final["load_seconds"]]} 秒。'
        '本小试只评估教师答复，正式 RMOT 全量预测不受影响。',
        f'封存和日志在 `{OUT}`。',
    ]
    if CONFIRMATION:
        text.append('与初始小试的物理地址完全不重叠，视频及部分物理轨迹重叠。')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join(text)+'\n')
    print('RESULT',summary,differences,'GATE',gate,flush=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('stage', choices=('contract','plan','launch','worker','evaluate'))
    parser.add_argument('--slot', type=int)
    parser.add_argument('--confirmation', action='store_true')
    args = parser.parse_args()
    if args.confirmation:
        CONFIRMATION = True
        NAME += '_CONFIRM'
        OUT = INITIAL_OUT.with_name(NAME)
    if args.stage == 'worker':
        worker(args.slot)
    else:
        globals()[args.stage]()
