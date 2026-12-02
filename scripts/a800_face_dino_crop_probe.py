"""Check exact CPU crop acceleration on the three fixed front-end sequences."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from flex_uda.active.frozen_appearance import crop_tensor
from scripts import a800_face_causal_raw_frontend as raw
from scripts.a800_face_measurement_tables import table

NAME = 'face_dino_crop_lut_20261202'
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)
RGB = np.arange(256, dtype=np.float32)/255.
LUT = (RGB[None]-MEAN[:,None])/STD[:,None]
CHANNELS = np.arange(3)[:,None,None]


def crop_lut(image, box):
    x,y,w,h = map(float,box)
    left,top = max(0,int(np.floor(x))),max(0,int(np.floor(y)))
    right,bottom = min(image.width,int(np.ceil(x+w))),min(image.height,int(np.ceil(y+h)))
    if right<=left or bottom<=top:
        return None
    with image.crop((left,top,right,bottom)).resize((224,224),Image.Resampling.BICUBIC) as crop:
        pixels = np.asarray(crop)
    return torch.from_numpy(LUT[CHANNELS,pixels.transpose(2,0,1)])


def unit(job):
    direction,video=job
    guard=raw.gaze.generation_guard()
    target=raw.gaze.PAIRS[direction][1]
    md,obs,boxes=raw.input_arrays(target,video)
    rounds=Counter()
    history={}
    durations=Counter()
    label=('EAGER','LUT')
    functions=dict(EAGER=crop_tensor,LUT=crop_lut)
    for frame,ids in raw.gaze.by_frame(obs).items():
        ext='.jpg' if target=='SportsMOT' else '.png'
        with Image.open(Path(md['image_root'])/f'{frame:06d}{ext}') as handle:
            image=handle.convert('RGB')
        with image:
            for i in ids:
                results={}
                for name in label if i%2==0 else label[::-1]:
                    start=perf_counter()
                    results[name]=functions[name](image,boxes[i])
                    durations[name]+=perf_counter()-start
                a,b=(results[k] for k in label)
                assert (a is None)==(b is None)
                rounds['observations']+=1
                if a is None:
                    continue
                rounds['valid']+=1
                x,y=a.numpy(),b.numpy()
                rounds['exact']+=int(x.tobytes()==y.tobytes())
                key=sha256(x.tobytes()).digest()
                last=history.get(key)
                if last is not None:
                    rounds['same_pixels']+=1
                    rounds['same_pixels_earlier_frame']+=int(last<frame)
                history[key]=frame
    assert not guard and not torch.cuda.is_initialized()
    return dict(direction=direction,video=video,counts=rounds,seconds=durations,GT_open_attempts=0,teacher_calls=0)


def main():
    expected=((np.arange(256,dtype=np.float32)[None]/255.-MEAN[:,None])/STD[:,None]).copy()
    assert LUT.tobytes()==expected.tobytes()
    with ProcessPoolExecutor(3) as pool:
        results=list(pool.map(unit,raw.cold.WATCH))
    rows=[[r['direction'], r['video'],r['counts']['valid'],r['counts']['exact'],
           r['seconds']['EAGER'],r['seconds']['LUT'],r['seconds']['EAGER']/r['seconds']['LUT'],
           r['counts']['same_pixels'],r['counts']['same_pixels_earlier_frame']] for r in results]
    p=raw.cold.primary.PUBLIC
    raw.write(p/(NAME+'.json'),dict(results=results))
    (p/(NAME+'.md')).write_text('\n\n'.join((
        '# 当前帧 DINO 裁剪归一化与重复像素',
        '三个计时视频的所有合法候选。两臂使用同一已打开的当前图像，在每个裁剪交替执行顺序。'
        '墙钟只量裁剪、原 Bicubic、归一化和创建 CPU 张量，比较与 SHA 在计时外。',
        table(['方向','视频','合法裁剪','逐位一样','原处理秒','查表秒','处理倍率',
               '已有完全相同输入','相同且来自前帧'],rows),
        'GPU、追加教师、目标 GT 打开均为 0。输入频次不表示缓存后的净延迟，候选重复的实际发生时间不变。',
    ))+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
