"""Single-target historical appearance cut and same-area placebo with a frozen binary observer."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys,time
import numpy as np
from PIL import Image,ImageFilter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
import yaml
from scripts.a800_face_four_state import teacher,configure_worker
from scripts.a800_face_causal_ownership import OUT as SOURCE,read,atomic_json,file_sha,generation_guard,subset_metadata
OUT=SOURCE.parent/'face_ownership_pilot_20261201'


def bins(rgb):
    x=np.asarray(rgb,dtype=np.int32)//32
    return (x[...,0]*8+x[...,1])*8+x[...,2]


def hist(im,box):
    x,y,z,w=box;bw=z-x;bh=w-y
    bounds=tuple(round(a) for a in (x+.2*bw,y+.2*bh,z-.2*bw,w-.2*bh))
    x,y,z,w=bounds
    patch=im.crop((x,y,max(x+1,z),max(y+1,w)))
    counts=np.bincount(bins(patch).ravel(),minlength=512)+.5
    return counts/counts.sum()


def split(rgb,first,other):
    height,width=rgb.shape[:2];n=height*width;ids=np.arange(n).reshape(height,width)
    color=bins(rgb).ravel();a=[np.full(n,n),ids.ravel()];b=[ids.ravel(),np.full(n,n+1)]
    values=[-np.log(other[color]),-np.log(first[color])]
    for u,v in ((ids[:,:-1],ids[:,1:]),(ids[:-1],ids[1:])):
        diff=rgb.reshape(-1,3)[u].astype(float)-rgb.reshape(-1,3)[v]
        weights=.5*np.exp(-(diff*diff).sum(-1)/(2*30**2))
        a.extend([u.ravel(),v.ravel()]);b.extend([v.ravel(),u.ravel()]);values.extend([weights.ravel()]*2)
    graph=coo_matrix((np.rint(1000*np.concatenate(values)).astype(np.int64),(np.concatenate(a),np.concatenate(b))),shape=(n+2,n+2)).tocsr()
    residual=graph-maximum_flow(graph,n,n+1).flow
    residual.eliminate_zeros()
    reachable=breadth_first_order(residual,n,directed=True,return_predecessors=False)
    peer=np.ones(n+2,bool);peer[reachable]=False
    return peer[:n].reshape(height,width)


def contract():
    im=np.zeros((16,16,3),np.uint8);im[:,:8,0]=255;im[:,8:,2]=255
    a=hist(Image.fromarray(im),(0,0,8,16));b=hist(Image.fromarray(im),(8,0,16,16))
    y=split(im,a,b);assert y[:,8:].all() and not y[:,:8].any()
    np.testing.assert_array_equal(split(im,b,a),~y)


def generate():
    contract();configure_worker();guard=generation_guard();manifest=SOURCE/'next_images.json'
    assert read(SOURCE/'before_GT.json')['files'][str(manifest)]==file_sha(manifest)
    items=read(manifest);assert len(items)==64
    model=teacher('worker',OUT)
    form=yaml.safe_load(Path('configs/teacher/prompts_v1.yaml').read_text())['official_single']
    records=[];files={};start=time.perf_counter()
    for r in items:
        target,v=r['target'],r['video'];md=subset_metadata(target,v);bank=md['videos'][v]
        root=Path(bank['image_root']);ext='.jpg' if target=='SportsMOT' else '.png'
        imagepaths=[root/(f'{i:06d}'+ext) for i in (r['frame'],r['last_target']['frame'],r['last_peer']['frame'])]
        ims=[]
        for f in imagepaths:
            with Image.open(f) as image:ims.append(image.convert('RGB'))
        current=ims[0];box=np.array(r['box']);peer=np.array(r['peer_box']);xywh=box.copy();xywh[2:]-=box[:2]
        crop=model.backend.upstream['crop_with_margin'](current,xywh,.2,None,8)
        bounds=model.backend.upstream['xywh_to_xyxy_with_margin'](xywh,current.size,.2,None,8)
        assert crop.size==current.crop(bounds).size
        raw=crop.resize((320,320))
        rgb=np.asarray(crop.resize((64,64),Image.Resampling.BILINEAR))
        who=split(rgb,hist(ims[1],r['last_target']['box']),hist(ims[2],r['last_peer']['box']))
        X=bounds[0]+(np.arange(64)+.5)*(bounds[2]-bounds[0])/64
        Y=bounds[1]+(np.arange(64)+.5)*(bounds[3]-bounds[1])/64
        lo=np.maximum(box[:2],peer[:2]);hi=np.minimum(box[2:],peer[2:])
        who &= ((X>=lo[0])&(X<hi[0]))[None,:] & ((Y>=lo[1])&(Y<hi[1]))[:,None]
        mask=Image.fromarray(255*who.astype(np.uint8)).resize((320,320),Image.Resampling.NEAREST)
        placebo=mask.transpose(Image.Transpose.ROTATE_180);blur=raw.filter(ImageFilter.GaussianBlur(8))
        inputs=[raw,Image.composite(blur,raw,mask),Image.composite(blur,raw,placebo)]
        original=np.asarray(raw);area=int(np.sum(np.asarray(mask)>0));assert area==int((np.asarray(placebo)>0).sum())
        # The original chronological action journal carries the untouched runtime expression.
        marker=read(SOURCE/r['pair']/(v+'.json'));old=read(SOURCE.parent/'face_focal_crowding_20261201'/r['pair']/(v+'.json'))
        actions=Path(old['source']);assert file_sha(actions)==old['source_sha'] and marker['first']==[r]
        import json
        event=next(a for a in map(json.loads,actions.read_text().splitlines()) if a['frame_id']==r['frame'] and a['track_id']==r['track'] and a['query_id']==r['query'])
        coord=f'{(box[0]+box[2])/2/current.width:.3f} {(box[1]+box[3])/2/current.height:.3f}'
        prompt=form.format(coord=coord,sentence=event['query_text'])
        image_hashes=[sha256(im.tobytes()).hexdigest() for im in inputs]
        path=OUT/'batches'/r['pair']/(v+'.json');path.parent.mkdir(exist_ok=True,parents=True)
        if not path.exists():
            ans=model.backend.forward([[im] for im in inputs],[prompt]*3)
            atomic_json(path,dict(inputs=image_hashes,prompt=prompt,values=[a['yes_probability'] for a in ans],
                logits=[[a['yes_logit'],a['no_logit']] for a in ans],tokens=[a['visual_tokens'] for a in ans],
                seconds=ans[0]['batch_forward_seconds'],weight=model.backend.weight_sha))
        data=read(path);assert data['inputs']==image_hashes and data['prompt']==prompt and data['weight']==model.backend.weight_sha and data['tokens']==[100]*3
        files[str(path)]=file_sha(path)
        records.append(dict(**r,inputs=image_hashes,source_images=[file_sha(f) for f in imagepaths],p=data['values'],tokens=data['tokens'],
            seconds=data['seconds'],area=area,changed=[int((np.asarray(im)!=original).any(-1).sum()) for im in inputs],
            intersect=int(((np.asarray(mask)>0)&(np.asarray(placebo)>0)).sum())))
    model.close();assert not guard
    f=OUT/'decisions.json';atomic_json(f,records);files[str(f)]=file_sha(f)
    atomic_json(OUT/'before_GT.json',dict(files=files,manifest=file_sha(manifest),seconds=time.perf_counter()-start,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_stay_switch_analysis import gt_root,load_eval_gt,overlaps,matched_pairs
    from scripts.a800_face_focal_crowding import boxes,PUBLIC,table
    master=read(OUT/'before_GT.json');assert not master['GT_open_attempts'] and all(file_sha(Path(k))==v for k,v in master['files'].items())
    group=defaultdict(list);quality=[]
    for r in read(OUT/'decisions.json'):
        md=subset_metadata(r['target'],r['video']);xy,ts=boxes(md,r['video']);ids,ix=zip(*ts[r['frame']])
        actual=[box for _,box in load_eval_gt(gt_root(r['target']),r['video'],r['query']).get(r['frame'],[])]
        pos={ids[j] for j in matched_pairs(overlaps(xy[list(ix)],actual),list(range(len(ids))))} if actual else set()
        label=int(r['track'] in pos)
        for name in (r['pair'],'ALL'):group[name].append((label,r['p']))
        quality.append([r['pair'],r['video'],r['area'],r['changed'],r['intersect']])
    rows=[]
    for p,x in sorted(group.items()):
        y=np.array([z[0] for z in x]);probs=np.array([z[1] for z in x]);orig=probs[:,0]>.5
        for j,name in enumerate(('RAW','CUT','CONTROL')):
            pred=probs[:,j]>.5;good=pred==y;diff=pred!=orig
            rows.append([p,name,len(y),int(y.sum()),float(good.mean()),int((pred&(y==1)).sum()),int((pred&(y==0)).sum()),
                         float(np.mean((probs[:,j]-y)**2)),int((diff&good).sum()),int((diff&~good).sum())])
    atomic_json(PUBLIC/'face_ownership_pilot_20261201.json',dict(results=rows,mask_area_changed_overlap=quality,root=str(OUT),seal=file_sha(OUT/'before_GT.json'),
        actual_calls=3*len(quality),visual_tokens=300*len(quality),forward_seconds=sum(r['seconds'] for r in read(OUT/'decisions.json'))))
    (PUBLIC/'face_ownership_pilot_report_20261201.md').write_text('\n\n'.join(['# 单目标归属图割与等面积对照',
        table(['方向','视图','样本','GT 正','正确率','正命中','负误报','Brier','相对原图改对','改错'],rows),
        f'64 个方向–视频单元，其中 {sum(i[2]>0 for i in quality)} 个产生非空归属掩码。每种视图实问 64 次，视觉成本相同。数据没有像素级真值，候选级结果不能证明遮挡归属分割准确。图像面积与真实像素变化见逐单元机器表。[预注册](face_ownership_pilot_protocol_20261201.md) · [完整计量](face_ownership_pilot_20261201.json)'])+'\n')
    print(rows[:3],flush=True)


if __name__=='__main__':
    {'contract':contract,'generate':generate,'eval':evaluate}[sys.argv[1]]()

