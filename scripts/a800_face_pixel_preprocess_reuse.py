"""Reuse CPU preprocessing for identical renders, preserving the full GPU input."""
from argparse import ArgumentParser
from statistics import median
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from transformers.image_utils import make_flat_list_of_images

from scripts import a800_face_batch_visual_reuse as prior
from scripts.a800_face_measurement_tables import table

NAME='face_pixel_preprocess_reuse_20261203'
OUT=prior.OUT.with_name(NAME)
read,sha,write=prior.read,prior.sha,prior.write


def expansion(batch,inverse):
    pixels=batch['pixel_values']
    grid=batch['image_grid_thw']
    assert torch.is_tensor(pixels) and torch.is_tensor(grid)
    pieces=pixels.split(grid.prod(-1).tolist())
    batch['pixel_values']=torch.cat([pieces[i] for i in inverse])
    batch['image_grid_thw']=grid[inverse]
    return batch


def contract():
    images=[Image.new('RGB',(56,28),k) for k in ('red','green','red','blue','green')]
    keys=[prior.images_sha([x]) for x in images]
    unique,inverse=prior.duplicate_groups(keys)
    assert unique==[0,1,3] and inverse==[0,1,0,2,1]
    grids=torch.tensor([[1,2,2],[1,4,2],[1,2,4]])
    pixels=torch.cat([torch.full((n,2),i) for i,n in enumerate([4,8,8])])
    bat=expansion(dict(pixel_values=pixels,image_grid_thw=grids),inverse)
    assert torch.equal(bat['image_grid_thw'],grids[inverse])
    assert bat['pixel_values'][:,0].tolist()==[0]*4+[1]*8+[0]*4+[2]*8+[1]*8
    print('PASS full GPU batch, image and processed pixel order',flush=True)


def benchmark(client,rows,frame,expected):
    req=[{k:r[k] for k in prior.measured.KEYS} for r in rows]
    result=[client.prepare(r) for r in req]
    assert all(a[0]==r['key'] for a,r in zip(result,rows,strict=True))
    assert all(max(a[3]['clip']['causal_frames'])<=frame for a in result)
    images=[x[1] for x in result]
    texts=[x[2] for x in result]
    sums=[prior.images_sha([im]) for group in images for im in group]
    assert sums==expected['render_hashes']
    backend=client.backend
    processor=backend.processor.image_processor
    original=processor.preprocess
    state={'verified':False}
    def reduced(images,**kwargs):
        flat=make_flat_list_of_images(images)
        unique,inverse=prior.duplicate_groups([prior.images_sha([im]) for im in flat])
        assert len(unique)==expected['unique'] and len(flat)==expected['images']
        small=original(images=[flat[i] for i in unique],**kwargs)
        assert set(small)=={'pixel_values','image_grid_thw'}
        current=expansion(small,inverse)
        if not state['verified']:
            full=original(images=images,**kwargs)
            assert set(full)==set(current)
            state['verified']=all(torch.equal(full[k],current[k]) for k in current)
            assert state['verified'], 'Image preprocessing must restore each original tensor'
        return current
    def sample(reuse):
        if reuse:
            with patch.object(processor,'preprocess',reduced):
                a=backend.forward(images,texts)
        else:
            a=backend.forward(images,texts)
        return dict(values=[[r[k] for k in ('yes_logit','no_logit','yes_probability')] for r in a],
                    seconds=a[0]['batch_forward_seconds'],tokens=sum(r['visual_tokens'] for r in a))
    a,b=sample(False),sample(True)
    times={'baseline':[],'reuse':[]}
    exact=a['values']==b['values']
    largest=float(np.max(np.abs(np.asarray(a['values'])-np.asarray(b['values']))))
    assert a['tokens']==b['tokens']==expected['vision_tokens']
    for rep in range(3):
        for branch in (('baseline','reuse') if rep%2==0 else ('reuse','baseline')):
            c=sample(branch=='reuse')
            assert c['tokens']==a['tokens']
            exact=exact and c['values']==a['values']
            largest=max(largest,float(np.max(np.abs(np.asarray(a['values'])-np.asarray(c['values'])))))
            times[branch].append(c['seconds'])
    assert state['verified']
    return dict(frame=frame,queries=len(rows),images=len(sums),preprocessed_images=expected['unique'],
                exact=exact,max_error=largest,visual_tokens=a['tokens'],GPU_images=len(sums),
                tensors_exact=True,times=times)


def run():
    guard=prior.gaze.generation_guard()
    source=prior.OUT/'sealed.json'
    locked=read(source)
    assert not locked['GT_open_attempts'] and locked['input']==sha(prior.OUT/'plan.json')
    groups={(key,r['frame']):r for key,values in locked['units'].items() for r in values if r['unique']<r['images']}
    assert len(groups)==35
    # Reuse the existing registered sequential reader. It still handles exact image bytes and frame order.
    pending=[(key,r['frame']) for key,seqs in locked['units'].items() for r in seqs]
    def measured(client,rows,frame):
        value=pending.pop(0)
        assert value[1]==frame and value[0].endswith('/'+rows[0]['video_id'])
        proof=groups.get(value)
        return benchmark(client,rows,frame,proof) if proof else None
    OUT.mkdir(parents=True,exist_ok=True)
    prior.run(output=OUT,measure=measured)
    assert not pending and not guard
    p=OUT/'sealed.json'
    payload=read(p)
    payload['prior_seal']=sha(source)
    write(p,payload)


def report():
    p=OUT/'sealed.json'
    data=read(p)
    assert data['prior_seal']==sha(prior.OUT/'sealed.json') and not data['GT_open_attempts']
    rows=[]
    for unit,values in data['units'].items():
        seq=[x for x in values if x is not None]
        if not seq:
            continue
        old=sum(median(x['times']['baseline']) for x in seq)
        new=sum(median(x['times']['reuse']) for x in seq)
        rows.append([unit,len(seq),sum(r['exact'] for r in seq),sum(r['images'] for r in seq),
                     sum(r['preprocessed_images'] for r in seq),sum(r['GPU_images'] for r in seq),
                     sum(r['visual_tokens'] for r in seq),old,new,old/new])
    count=sum(r[1] for r in rows)
    count_exact=sum(r[2] for r in rows)
    assert count==35
    times=[sum(r[p] for r in rows) for p in (7,8)]
    path=prior.PUBLIC/NAME
    write(path.with_suffix('.json'),dict(seal=sha(p),source=data['prior_seal'],rows=rows,exact=count_exact,
          batches=count,wall=times,ratio=times[0]/times[1],frozen=data['checkpoint'],GT_open_attempts=0))
    content=table(['方向视频','批次','完全一致','原图像','预处理图像','GPU 图像','逻辑视觉 token','原始秒','复用秒','倍数'],rows)
    path.with_suffix('.md').write_text(f'# 保持 GPU 批大小的 CPU 图像复用\n\n'
        f'固定 35 个真实重复批次，{count_exact}/35 批输出逐元素一致。每批像素张量与网格均逐项核对。'
        f'保留全部 GPU 图像。热前向批中位数相加为 {times[0]:.3f}→{times[1]:.3f} 秒，{times[0]/times[1]:.3f}×。'
        '冻结权重 SHA、原始请求和因果尾迹均通过，生成目标 GT 打开次数为 0。'
        '该测量覆盖抽样重复批次，不含整段视频原图流速。\n\n'+content+
        f'\n\n[预登记]({NAME}_PROTOCOL.md) · [上轮编码规模调整]({prior.NAME}.md)\n',encoding='utf-8')
    print(count_exact,count,times,times[0]/times[1],flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('contract','run','report'))
    globals()[parser.parse_args().phase]()
