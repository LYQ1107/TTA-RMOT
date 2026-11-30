"""Three matched presentations test whether teacher confidence depends on the designated person's pixels."""
import argparse
from collections import Counter,defaultdict,deque
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image,ImageDraw,ImageOps,ImageStat

from scripts.a800_face_chromatic import cases,subset_metadata
from scripts.a800_face_parent_gaze_full import OUT as LIVE,PILOT,SEEN
from scripts.a800_face_group_glance_scope import (PUBLIC,REPO,configure_worker,generation_guard,atomic_json,
    read,file_sha,PeripheralFovealTeacher,EXPECTED_WEIGHT_SHA)
from scripts.a800_face_measurement_tables import table

OUT=LIVE.parent/'face_target_mask_20261201'
MODES=('FULL','TARGET','SHAM')
PROMPT='The red rectangle in both views marks the same candidate. Does the marked candidate match the description "{}"? Answer Yes or No.'


def rectangles(image_size,boxes,k):
    W,H=image_size
    x,y,w,h=boxes[k]
    l,t,r,b=max(0,int(np.floor(x))),max(0,int(np.floor(y))),min(W,int(np.ceil(x+w))),min(H,int(np.ceil(y+h)))
    w,h=(r-l)//2,(b-t)//2
    if min(w,h)<1:return None
    x,y=(l+r-w)//2,(t+b-h)//2
    centre=(x,y,x+w,y+h)
    choices=[]
    for a,z in ((l-w,y),(r,y),(x,t-h),(x,b)):
        if a<0 or z<0 or a+w>W or z+h>H:continue
        overlap=0.
        for bx,by,bw,bh in boxes:
            overlap+=max(0,min(a+w,bx+bw)-max(a,bx))*max(0,min(z+h,by+bh)-max(z,by))
        choices.append((overlap,(a,z,a+w,z+h)))
    if not choices:return None
    sham=min(choices,key=lambda c:c[0])[1]
    return (l,t,r,b),centre,sham


def select():
    g=generation_guard();OUT.mkdir(parents=True,exist_ok=True)
    streams=defaultdict(dict);by_case={}
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];by_case[p,v]=c
        d=(PILOT if (p,v) in SEEN else LIVE)/'active'/p/v
        info=read(d/'sealed.json');assert file_sha(d/'forecasts.jsonl')==info['files']['forecasts.jsonl']
        rows=[]
        for line in (d/'forecasts.jsonl').read_text().splitlines():
            rec=json.loads(line)
            if rec['fresh'] and rec['proposed']:
                t,q,tr=(rec[key] for key in ('frame','q','track'))
                key=f'{p}/{v}/{q}/{t}/{tr}'
                rows.append((hashlib.sha256(key.encode()).hexdigest(),t,q,tr))
        streams[p][v]=deque(sorted(rows))
    selected=[];skips=Counter()
    for p,video_lists in sorted(streams.items()):
        prepared={};n=0
        while n<48 and any(video_lists.values()):
            for v,queue in sorted(video_lists.items()):
                if not queue or n==48:continue
                c=by_case[p,v];target=c['target']
                if v not in prepared:
                    bank=subset_metadata(target,v)['videos'][v]
                    obs=np.asarray(bank['observations'])
                    boxes=np.array([x.split(',')[2:6] for x in bank['lines']],dtype=float)
                    qs=read(Path(c['temporal_queries']))['queries']
                    prepared[v]=(bank['image_root'],obs,boxes,qs)
                root,obs,boxes,qs=prepared[v]
                while queue:
                    sha,t,q,tr=queue.popleft()
                    ix=np.flatnonzero(obs[:,0]==t)
                    k,=np.flatnonzero(obs[ix,1]==tr)
                    im=Path(root)/(f'{t:06d}.jpg' if target=='SportsMOT' else f'{t:06d}.png')
                    with Image.open(im) as f:geo=rectangles(f.size,boxes[ix],k)
                    if geo is None:
                        skips[p]+=1
                        continue
                    selected.append(dict(pair=p,video=v,target=target,q=q,track=tr,frame=t,key=sha,
                        image=str(im),image_sha=file_sha(im),query=qs[q]['query_text'],rects=geo))
                    n+=1
                    break
    assert not g and len({a['key'] for a in selected})==len(selected)
    atomic_json(OUT/'input.json',dict(items=selected,geometry_skipped=skips,gt_opens=len(g)))
    atomic_json(OUT/'input_seal.json',dict(sha=file_sha(OUT/'input.json'),eligible={p:sum(a['pair']==p for a in selected) for p in streams}))


def render(im,rects,mode):
    box,target,sham=rects
    image=im.copy()
    if mode!='FULL':
        color=tuple(int(x) for x in ImageStat.Stat(im).median)
        image.paste(color,tuple(target if mode=='TARGET' else sham))
    ImageDraw.Draw(image).rectangle((box[0],box[1],box[2]-1,box[3]-1),outline='#ff0000',width=max(2,im.width//420))
    l,t,r,b=min(box[0],sham[0]),min(box[1],sham[1]),max(box[2],sham[2]),max(box[3],sham[3])
    pad=max(2,int(.125*max(r-l,b-t)))
    detail=image.crop((max(0,l-pad),max(0,t-pad),min(im.width,r+pad),min(im.height,b+pad)))
    board=Image.new('RGB',(640,320),'#202020')
    for i,view in enumerate((image,detail)):
        view=ImageOps.contain(view,(320,320))
        board.paste(view,(320*i+(320-view.width)//2,(320-view.height)//2))
    return board


def generate():
    configure_worker();g=generation_guard()
    seal=read(OUT/'input_seal.json')
    assert file_sha(OUT/'input.json')==seal['sha']
    items=read(OUT/'input.json')['items']
    client=PeripheralFovealTeacher(REPO,[],OUT/'teacher.sqlite',pf_mode='FACE_V6')
    assert client.backend.weight_sha==EXPECTED_WEIGHT_SHA
    start=time.perf_counter();files={'input.json':seal['sha'],'input_seal.json':file_sha(OUT/'input_seal.json')}
    for mode in MODES:
        path=OUT/(mode+'.json')
        if not path.is_file():
            answers=[]
            for index in range(0,len(items),4):
                batch=items[index:index+4];boards=[];texts=[]
                for a in batch:
                    assert file_sha(Path(a['image']))==a['image_sha']
                    with Image.open(a['image']) as source:boards.append(render(source.convert('RGB'),a['rects'],mode))
                    texts.append(PROMPT.format(a['query']))
                logits=client.backend.forward([[im] for im in boards],texts)
                assert len(logits)==len(batch)
                for j,(a,im,r) in enumerate(zip(batch,boards,logits)):
                    assert r['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA
                    answers.append(dict(key=a['key'],y=r['yes_probability'],yes=r['yes_logit'],no=r['no_logit'],
                        render_sha=hashlib.sha256(im.tobytes()).hexdigest(),seconds=r['batch_forward_seconds'] if j==0 else 0.))
            atomic_json(path,answers)
        assert [r['key'] for r in read(path)]==[a['key'] for a in items]
        files[path.name]=file_sha(path)
    client.close()
    assert not g
    atomic_json(OUT/'before_GT.json',dict(files=files,calls=3*len(items),cache_hits=0,gt_opens=len(g),
        wall=time.perf_counter()-start,seconds={m:sum(a['seconds'] for a in read(OUT/(m+'.json'))) for m in MODES},weight=EXPECTED_WEIGHT_SHA))


def evaluate():
    from scipy.stats import rankdata
    from scripts.a800_face_stay_switch_analysis import labels
    receipt=read(OUT/'before_GT.json')
    assert not receipt['gt_opens'] and all(file_sha(OUT/f)==h for f,h in receipt['files'].items())
    items=read(OUT/'input.json')['items'];by=defaultdict(list);bank={};prior={}
    outputs=[read(OUT/(m+'.json')) for m in MODES]
    for group in zip(items,*outputs,strict=True):
        a,*rs=group;assert all(x['key']==a['key'] for x in rs)
        target,v=a['target'],a['video']
        if (target,v) not in bank:
            obs,gt=labels(subset_metadata(target,v),target,v)
            bank[target,v]=({tuple(r):i for i,r in enumerate(obs)},gt)
        index,gt=bank[target,v]
        pair=a['pair']
        if (pair,v) not in prior:
            d=(PILOT if (pair,v) in SEEN else LIVE)/'active'/pair/v
            file=d/'forecasts.jsonl'
            assert file_sha(file)==read(d/'sealed.json')['files'][file.name]
            prior[pair,v]={(r['q'],r['frame'],r['track']):r['y'] for r in map(json.loads,file.read_text().splitlines())}
        old=prior[pair,v][a['q'],a['frame'],a['track']]
        by[pair].append([gt[a['q'],index[a['frame'],a['track']]],*[r['y'] for r in rs],old])
    rows=[];results={};readouts=[]
    for p,values in sorted(by.items()):
        truth,raw,masked,sham,old=np.asarray(values).T;ok=truth.astype(bool);d=sham-masked
        def score(pred):
            n_pos=int(ok.sum());n_neg=int((~ok).sum())
            if not n_pos or not n_neg:return None
            return float((rankdata(pred,method="average")[ok].sum()-n_pos*(n_pos+1)/2)/(n_pos*n_neg))
        def avg(x,ix):return float(x[ix].mean()) if ix.any() else None
        res=dict(n=len(truth),pos=int(ok.sum()),neg=int((~ok).sum()),base_auc=score(raw),difference_auc=score(d),
            pos_difference=avg(d,ok),neg_difference=avg(d,~ok),full=raw.mean(),masked=masked.mean(),sham=sham.mean())
        results[p]=res;rows.append([p,*[v if v is not None else '—' for v in res.values()]])
        brier=lambda v:float(np.mean((v-truth)**2))
        post=dict(previous_auc=score(old),board_auc=score(raw),previous_brier=brier(old),board_brier=brier(raw),previous_mean=old.mean(),board_mean=raw.mean())
        results[p]['posthoc_same_candidates']=post
        readouts.append([p,*[v if v is not None else '—' for v in post.values()]])
    atomic_json(PUBLIC/'face_target_mask_20261201.json',dict(results=results,receipt=receipt,root=str(OUT)))
    (PUBLIC/'face_target_mask_report_20261201.md').write_text('# 教师有多依赖被指认对象的中心像素\n\n'+
        table(['方向','数','GT 正','GT 负','原概率 AUROC','遮挡差 AUROC','正例平均差','负例平均差','原图均值','遮目标','假遮挡'],rows)+
        f"\n\n每个事件同一当前图像、同一红框与问法、相同批次成员；真实独立调用 {receipt['calls']} 次，缓存命中和生成期 GT 打开均为零。三臂实际 forward 合计 {sum(receipt['seconds'].values()):.1f} 秒。遮挡差为假遮挡减去目标遮挡的软 Yes。单类样本的 AUROC 无定义。名单源于既有主动策略，对未被提名的人无法外推。此次测量的选择单位是候选；未改变任何已封存 RMOT 预测。\n\n"+
        '## 相同候选上的旧提问与本次未遮挡提问（事后描述）\n\n'+table(['方向','原已支付 AUROC','本次原图 AUROC','原 Brier','本次原图 Brier','原概率均值','本次原图均值'],readouts)+
        '\n\n逐项连接同一视频、句子、帧和轨迹的真实旧教师回答。组合图、问法及批成员都发生变化，此表衡量总体变化。Brier 越小越好。\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['select','generate','evaluate'])
    args=parser.parse_args()
    {'select':select,'generate':generate,'evaluate':evaluate}[args.phase]()

