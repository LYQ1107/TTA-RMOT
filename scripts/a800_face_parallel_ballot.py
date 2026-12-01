"""Read candidate-aligned binary logits in one causal teacher sequence."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from flex_uda.teacher.structure_prompts import chat_inputs
from flex_uda.teacher.visual_prefix import readout, synchronized, token_sha
from scripts.a800_face_shared_candidate_prefix import (
    OUT as PREVIOUS, REPO, EXPECTED_WEIGHT_SHA, PeripheralFovealTeacher, FONT, LETTERS,
    admit, atomic_json, choose, configure_worker, crop, digest, file_sha, generation_guard,
    history, read, render,
)

OUT = PREVIOUS.parent/'face_parallel_ballot_20261201'
ARMS = ('CROP', 'CANVAS', 'JOINT', 'REVERSE', 'ONE', 'TWO')


def slots(order):
    return [' Unknown.\n'.join(f'{x}:' for x in order[:n]) for n in range(1,len(order)+1)]


def slot_prompt(text, order):
    return (f'The top is a scene overview and the lower tiles show individual tracked candidates {", ".join(order)}. '
            'For each labeled candidate, decide independently whether it matches the description '
            f'"{text}". Zero, one, or multiple candidates may match. '
            'Use Yes for a match and No for a non-match. Treat the word Unknown in other lines as a placeholder, '
            f'not a verdict. Report in this order: {", ".join(order)}.')


def one_prompt(text, person):
    return ('The top is a scene overview. Each labeled tile below shows one tracked candidate. '
            f'Does candidate {person} match the description "{text}"? Judge candidate {person} only. Answer Yes or No.')


def panel(image, item, crops, letters):
    points, times = history(item)
    assert all(t and max(t)<=item['t'] for t in times)
    scene = ImageOps.contain(render(image,item['boxes'],points,letters),(392,196))
    board = Image.new('RGB',(392,588),(35,35,35))
    board.paste(scene,((392-scene.width)//2,(196-scene.height)//2))
    fmt = ImageDraw.Draw(board)
    for j,(label,cut) in enumerate(zip(letters,crops,strict=True)):
        x,y = (j%2)*196, (1+j//2)*196
        board.paste(cut.resize((196,196),Image.Resampling.LANCZOS),(x,y))
        fmt.rectangle((x,y,x+28,y+29),fill='#212121')
        fmt.text((x+5,y+2),label,font=FONT,fill='white')
    return board,times


@torch.inference_mode()
def parallel(backend, image, prompt, order):
    start = synchronized()
    data = chat_inputs(backend,[image],[prompt])
    heads = slots(order)
    segs = backend.processor.tokenizer(heads,add_special_tokens=False)['input_ids']
    full = segs[-1]
    assert all(full[:len(s)]==s for s in segs)
    at = [data['input_ids'].shape[1]+len(row)-1 for row in segs]
    original = data['input_ids'][0].tolist()
    suffix = torch.as_tensor([full],device=backend.device,dtype=data['input_ids'].dtype)
    data['input_ids'] = torch.cat((data['input_ids'],suffix),dim=1)
    data['attention_mask'] = torch.cat((data['attention_mask'],torch.ones_like(suffix)),dim=1)
    begin = synchronized()
    hidden = backend.model.model(**data,use_cache=False).last_hidden_state[0,at,:]
    result = readout(backend,hidden)
    end = synchronized()
    for j,(r,label) in enumerate(zip(result,order,strict=True)):
        r.update(label=label, tokens_sha=token_sha(original+segs[j]), position=at[j])
    assert all(np.isfinite(float(r['p'])) for r in result)
    vtok = original.count(backend.model.config.image_token_id)
    return result,dict(wall=end-start,model=end-begin,prep=begin-start,encoded_images=1,
                       visual_tokens=vtok,language_tokens=len(original)+len(full)-vtok,
                       questions=1,forwards=1,readouts=len(order))


def measure_crop(b, images, prompts):
    rows,cost = crop(b,images,prompts)
    cost.update(forwards=1,readouts=len(rows),language_tokens=sum(r['total_tokens'] for r in rows)-cost['visual_tokens'])
    return rows,cost


def measure(teacher, item, ordinal):
    start = perf_counter()
    b = teacher.backend
    source = Path(item['image'])
    assert file_sha(source)==item['image_sha']
    with Image.open(source) as im:
        image = im.convert('RGB')
    before = perf_counter()
    boxes = item['boxes']
    cuts = [b.upstream['crop_with_margin'](image,box,.2,None,8).resize((320,320)) for box in boxes]
    coords=[f'{(x+w/2)/image.width:.3f} {(y+h/2)/image.height:.3f}' for x,y,w,h in boxes]
    base_questions = [teacher.prompts['official_single'].format(coord=z,sentence=item['text']) for z in coords]
    crop_seconds = perf_counter()-before
    begin = perf_counter()
    letters = LETTERS[:len(cuts)]
    board,times = panel(image,item,cuts,letters)
    panel_cost = perf_counter()-begin
    scene = sha256(board.tobytes()).hexdigest()
    picks = np.random.RandomState(int(digest(f'zero/{item["video"]}/{item["key"]}')[:8],16)).permutation(len(cuts))
    arms = {}
    offset = ordinal%len(ARMS)
    diag = None
    for name in ARMS[offset:]+ARMS[:offset]:
        torch.cuda.reset_peak_memory_stats()
        idx = list(range(len(cuts)))
        if name in ('ONE','TWO'):
            idx = picks[:1 if name=='ONE' else 2].tolist()
        if name in ('CROP','ONE','TWO'):
            ps = [base_questions[j] for j in idx]
            scores, cost = measure_crop(b,[cuts[j] for j in idx],ps)
            physical = None
        elif name=='CANVAS':
            ps = [one_prompt(item['text'],k) for k in letters]
            scores,cost = measure_crop(b,[board]*len(letters),ps)
            physical = scene
        else:
            order = letters if name=='JOINT' else letters[::-1]
            ps = [slot_prompt(item['text'],order)]
            joined,cost = parallel(b,board,ps[0],order)
            scores = sorted(joined,key=lambda row:row['label'])
            if ordinal==0 and name=='JOINT':
                one,_ = parallel(b,board,ps[0],letters[:1])
                first = scores[0]
                assert one[0]['tokens_sha']==first['tokens_sha']
                diag=dict(p_full=first['p'],p_prefix=one[0]['p'],
                    yes_full=first['yes'],yes_prefix=one[0]['yes'],
                    no_full=first['no'],no_prefix=one[0]['no'])
                assert abs(diag['p_full']-diag['p_prefix']) <= .04,diag
            physical = scene
        b.check_versions()
        fixed_cost = before-start + crop_seconds
        cost.update(total=cost['wall']+fixed_cost+(panel_cost if physical else 0),
                    peak=torch.cuda.max_memory_allocated())
        arms[name]=dict(rows=scores,cost=cost,prompt_sha=[digest(p) for p in ps],indices=idx,canvas=physical)
    return dict(item=item,arms=arms,frames=times,image_hashes=[sha256(c.tobytes()).hexdigest() for c in cuts],
                prefix_control=diag)


def plan():
    distinct = Counter()
    work = []
    for item in choose():
        key = item['target'],item['video'],item['t']
        distinct[key]+=1
        if distinct[key]<=2:
            work.append(item)
    assert len(distinct)==96 and len(work)==192
    return work


def contract():
    assert slots('ABCD')[-1]=='A: Unknown.\nB: Unknown.\nC: Unknown.\nD:'
    assert slots('CBA')==['C:','C: Unknown.\nB:','C: Unknown.\nB: Unknown.\nA:']
    assert slots('A')==['A:']


def synthetic(teacher):
    board=Image.new('RGB',(392,588),'black')
    dr=ImageDraw.Draw(board)
    for j,color in enumerate(('red','blue','red','blue')):
        x,y=196*(j%2),196*(1+j//2)
        dr.rectangle((x+32,y+32,x+165,y+165), fill=color)
        dr.text((x+2,y+2),LETTERS[j],font=FONT,fill='white')
    results={}
    for cmd in ('ABCD','DCBA'):
        probs,cost = parallel(teacher.backend,board,slot_prompt('a red square',cmd),cmd)
        results[cmd] = dict(rows=probs,cost=cost)
    return results


def worker(i, phase):
    configure_worker()
    g = generation_guard()
    tasks = read(OUT/'plan.json')['shards'][str(i)]
    teacher = PeripheralFovealTeacher(REPO,[],OUT/f'{phase}_{i}.sqlite',pf_mode='FACE_V6')
    assert teacher.backend.weight_sha==EXPECTED_WEIGHT_SHA
    if phase=='pilot':
        toy = synthetic(teacher)
        atomic_json(OUT/f'synthetic_{i}.json',toy)
    work = tasks[:1] if phase=='pilot' else tasks[1:]
    files={}
    for j,item in enumerate(work,start=int(phase!='pilot')):
        p = OUT/'raw'/item['target']/item['video']/(digest(item['key'])+'.json')
        p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():
            atomic_json(p,measure(teacher,item,j))
        else:
            assert read(p)['item']==item
        files[str(p)]=file_sha(p)
    frozen=teacher.backend.seal_frozen()
    teacher.close()
    assert not g
    atomic_json(OUT/f'{phase}_{i}.json',dict(files=files,gt=len(g),frozen=frozen))


def launch():
    contract()
    guard = generation_guard()
    work=plan()
    OUT.mkdir(parents=True,exist_ok=True)
    cards,snapshot=admit()
    cards=cards[:6]
    assert cards
    groups = {str(i):[] for i in range(len(cards))}
    for i,x in enumerate(work):
        groups[str(i%len(cards))].append(x)
    atomic_json(OUT/'plan.json',dict(shards=groups,cards=cards,gpu_snapshot=snapshot,frames=96,total=len(work)))
    hashes={}
    for phase in ('pilot','remaining'):
        def job(i):
            with (OUT/f'log_{phase}_{i}.txt').open('a') as log:
                subprocess.run([sys.executable,'-m','scripts.a800_face_parallel_ballot','worker',str(i),phase],
                               env=dict(os.environ,CUDA_VISIBLE_DEVICES=cards[i]),stdout=log,stderr=subprocess.STDOUT,check=True)
        with ThreadPoolExecutor(len(cards)) as pool:
            list(pool.map(job,range(len(cards))))
        for i in range(len(cards)):
            r=read(OUT/f'{phase}_{i}.json')
            assert not r['gt'] and r['frozen']['frozen_parameters_unchanged']
            hashes.update(r['files'])
        if phase=='pilot':
            for p,h in hashes.items():
                r=read(Path(p))
                assert file_sha(Path(p))==h and r['prefix_control'] is not None
                assert len(r['arms']['JOINT']['rows'])==len(r['item']['tracks'])
    assert len(hashes)==len(work) and not guard and all(file_sha(Path(p))==h for p,h in hashes.items())
    atomic_json(OUT/'physical_seal.json',dict(files=hashes,plan=file_sha(OUT/'plan.json'),gt=len(guard),
                       synthetic={str(j):file_sha(OUT/f'synthetic_{j}.json') for j in range(len(cards))}))


if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='worker':
        worker(int(sys.argv[2]),sys.argv[3])
    elif cmd=='launch':
        launch()
    elif cmd=='contract':
        contract()
        assert len(plan())==192
