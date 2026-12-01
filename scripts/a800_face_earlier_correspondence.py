"""Measure existing-track visual correspondence without reading referring labels."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.a800_face_earlier_witness import BOX_OUT, OUT
from scripts.a800_face_measurement_tables import PUBLIC, table
from scripts.a800_face_track_allocation import atomic_json, file_sha, generation_guard, read, subset_metadata

NAME='face_earlier_correspondence_20261202'
METHODS=('teacher','geometry','appearance','combined')


def crop_hist(image, box):
    x0,y0,w,h=box
    x1,y1=round(x0+.1*w),round(y0+.1*h)
    x2,y2=round(x0+.9*w),round(y0+.9*h)
    x1,x2=np.clip([x1,x2],0,image.shape[1])
    y1,y2=np.clip([y1,y2],0,image.shape[0])
    crop=image[y1:y2,x1:x2]
    if not crop.size:
        return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    hs=cv2.calcHist([hsv],[0,1],None,[12,8],[0,180,0,256]).ravel()
    mono=cv2.calcHist([gray],[0],None,[16],[0,256]).ravel()
    return np.sqrt(np.r_[.5*hs/hs.sum(),.5*mono/mono.sum()])


def joint_geometry(current, previous):
    a,b=np.asarray(current),np.asarray(previous)
    delta=(a[:2]+.5*a[2:])-(b[:2]+.5*b[2:])
    center=np.linalg.norm(delta)/(.5*(np.linalg.norm(a[2:])+np.linalg.norm(b[2:])))
    scale=np.abs(np.log((a[2]*a[3])/(b[2]*b[3])))
    return float(np.exp(-.5*(center+scale)))


def pair(current, earlier, item, teacher):
    q=item['now_box']
    p=item['history_boxes']
    similarity=crop_hist(current,q)
    past=[crop_hist(earlier,b) for b in p]
    geometry=[joint_geometry(q,b) for b in p]
    appearance=[float(np.clip(similarity @ v,0.,1.)) if similarity is not None and v is not None else None for v in past]
    usable=all(v is not None for v in appearance)
    if not usable:
        appearance=[None,None]
    same='AB'.index(item['true'])
    correct,wrong=(same,1-same)
    values=[
        [teacher[m]['yes_probability'] for m in ('ID_TRUE','ID_WRONG')],
        [geometry[correct],geometry[wrong]],
        [appearance[correct],appearance[wrong]],
        [float((geometry[i]+appearance[i])*.5) if usable else None for i in (correct,wrong)],
    ]
    h,w=earlier.shape[:2]
    x,y,bw,bh=p[same]
    visible_height=max(0.,min(h,y+bh)-max(0.,y))
    reduced=visible_height*min(662/w,134/h)
    return dict(height=float(reduced),usable=usable,family=item['family'],frame=item['frame'],query=item['q'],
                track=item['track'],scores=dict(zip(METHODS,values,strict=True)))


def unit(unit_seal):
    guard=generation_guard()
    path,h=unit_seal
    path=Path(path)
    d,v=path.parts[-2:]
    assert file_sha(path/'sealed.json')==h
    rec=read(path/'sealed.json')
    assert not rec['GT_open_attempts'] and not rec['cache_hits']
    schedule=BOX_OUT/'schedule'/d/(v+'.json')
    src=OUT/'schedule'/d/schedule.name
    assert file_sha(schedule)==rec['plan']==file_sha(src)
    assert file_sha(path/'answers.json')==rec['answers']
    z=read(schedule)
    t=z['target']
    bank=subset_metadata(t,v)['videos'][v]
    ext='.jpg' if t=='SportsMOT' else '.png'
    root=Path(bank['image_root'])
    points=[]
    for a,b in zip(z['schedule'], read(path/'answers.json'),strict=True):
        assert a['frame']==b['frame'] and a['earlier']==b['earlier']<a['frame']
        with Image.open(root/f'{a["frame"]:06d}{ext}') as img, Image.open(root/f'{a["earlier"]:06d}{ext}') as prior:
            points.append(pair(np.asarray(img.convert('RGB')),np.asarray(prior.convert('RGB')),a,b['responses']))
    assert not guard
    return d,v,points


def scoring(rows):
    count=len(rows)
    if not count:
        return dict(n=0)
    usable=[r for r in rows if r['usable']]
    result={}
    if usable:
        for key in METHODS:
            pairs=np.array([r['scores'][key] for r in usable])
            delta=pairs[:,0]-pairs[:,1]
            result[key]=dict(pair_accuracy=float(((delta>1e-8)+.5*(np.abs(delta)<=1e-8)).mean()),
                             mean_difference=float(delta.mean()))
    return dict(n=count,usable=len(usable),median_height=float(np.median([r['height'] for r in rows])),
                methods=result)


def main():
    guard=generation_guard()
    source=BOX_OUT/'before_GT.json'
    receipt=read(source)
    assert file_sha(BOX_OUT/'registry.json')==receipt['registry'] and not receipt['GT_open_attempts']
    with ProcessPoolExecutor(8) as pool:
        data=list(pool.map(unit,receipt['units'].items()))
    groups=defaultdict(list)
    for d,v,rows in data:
        groups[d].extend(rows)
        groups[d+'/'+v].extend(rows)
        for z in rows:
            height=z['height']
            band='<14' if height<14 else '14–28' if height<28 else '≥28'
            groups[d+'/height '+band].append(z)
    details={k:scoring(v) for k,v in groups.items()}
    assert not guard and sum(details[d]['n'] for d in ('C1','C2','C3','C5'))==225
    dest=BOX_OUT.parent/NAME
    atomic_json(dest/'per_pair.json',dict(units={d+'/'+v:z for d,v,z in data},
                teacher_manifest=file_sha(source),GT_open_attempts=0))
    receipt=dict(summaries=details, paired_results=str(dest/'per_pair.json'), paired_sha=file_sha(dest/'per_pair.json'),
                 GT_open_attempts=0,new_teacher_calls=0)
    atomic_json(PUBLIC/(NAME+'.json'),receipt)
    def render(labels):
        result=[]
        for key in labels:
            r=details[key]
            scores=r.get('methods',{})
            result.append([key,r['n'],r.get('usable',0),r.get('median_height','—'),
                           *[scores.get(m,{}).get('pair_accuracy','—') for m in METHODS]])
        return table(['方向或子集','实际对数','共同可用','历史框高度中位数 px',*METHODS],result)
    overall=('C1','C2','C3','C5')
    (PUBLIC/(NAME+'.md')).write_text('\n\n'.join([
        '# 局部像素与框几何能否恢复历史对应',
        '固定先前教师已看过的 225 对及真实过去图像。此次从候选框和裁剪读取经典证据，新增教师、GPU、GT 打开均为 0。'
        '以固定 MOT 的同一 ID 为诊断参照；轨迹切换时该参照可能错。三路语义选择的完整 HOTA 仍需独立测量。',
        render(overall),
        '## 按实际历史框高度分组',
        render(sorted(k for k in details if '/height ' in k)),
        '## 按录像',
        render(sorted(k for k in details if '/' in k and '/height ' not in k)),
        '配对准确率的并列按半计。所有方法使用相同可用地址。几何为中心距离和尺度对数差的固定指数映射，'
        '外观为中央 80% ROI 的色度和灰度直方图平方根内积，两者等权平均。此处不使用指代 GT。',
        '[预登记](face_earlier_correspondence_protocol_20261202.md) · [机器表](face_earlier_correspondence_20261202.json)',
    ])+'\n')
    print({d:details[d] for d in overall},flush=True)


if __name__=='__main__':
    main()
