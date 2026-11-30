"""Time two independent language answers sharing the same physical visual token computation."""
from collections import Counter
from contextlib import contextmanager,nullcontext
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

from flex_uda.teacher.structure_prompts import chat_inputs,LETTERS
from flex_uda.active.attribute_fixation import canonical,query_rules,prompt
from scripts.a800_face_token_attention import PUBLIC,EXPECTED_WEIGHT_SHA,configure_worker,generation_guard,read,file_sha,atomic_json
from scripts.a800_face_attribute_probe import inputs,create_teacher,digest,OUT as PROBE
from scripts.a800_face_measurement_tables import table

OUT=PROBE.parent/'face_independent_heads_20261201'
ARMS=('ONE','SEPARATE','PACKED','SHARED')


@contextmanager
def share(vision,verify):
    original=vision.forward
    def one_copy(pixels,grid_thw,**kwargs):
        mid=len(grid_thw)//2;cut=len(pixels)//2
        assert mid and len(grid_thw)==mid*2 and not kwargs
        if verify:
            assert torch.equal(grid_thw[:mid],grid_thw[mid:]) and torch.equal(pixels[:cut],pixels[cut:])
        emb,deep=original(pixels[:cut],grid_thw[:mid])
        return torch.cat((emb,emb)),[torch.cat((x,x)) for x in deep]
    with patch.object(vision,'forward',one_copy):yield


def evaluate(backend,imgs,sentences,attributes,ids,arm,verify):
    n=len(imgs)
    def forward(images,prompts,shared=False):
        ins=chat_inputs(backend,images,prompts)
        with share(backend.model.model.visual,verify) if shared else nullcontext():
            out=backend.model(**ins,logits_to_keep=1)
        logits=out.logits[:,-1,ids].float().cpu().numpy()
        return logits
    backend.capture=[]
    torch.cuda.synchronize();start=time.perf_counter()
    with torch.inference_mode():
        if arm in ('ONE','SEPARATE'):
            local=forward(imgs,sentences)
            attr=None if arm=='ONE' else forward(imgs,attributes)
        else:
            both=forward(imgs*2,sentences+attributes,arm=='SHARED')
            local,attr=both[:n],both[n:]
    torch.cuda.synchronize();seconds=time.perf_counter()-start
    result={'binary':local[:,:2].tolist(),'attribute':None if attr is None else attr[:,2:].tolist()}
    return result,seconds


def main():
    configure_worker();guard=generation_guard()
    OUT.mkdir(exist_ok=True,parents=True)
    from scripts.a800_face_token_attention import PeripheralFovealTeacher,REPO
    teacher=PeripheralFovealTeacher(REPO,[],OUT/'teacher.sqlite',pf_mode='FACE_V6');b=teacher.backend
    assert b.weight_sha==EXPECTED_WEIGHT_SHA
    ids=[b.yes_id,b.no_id]
    for l in LETTERS:
        token,=b.processor.tokenizer.encode(l,add_special_tokens=False);ids.append(token)
    frames,bank=inputs();counts=Counter();rng=np.random.RandomState(0);cases=[];calls=0
    for frame in frames:
        t=frame['target']
        if counts[t]>=3:continue
        texts=[q['text'] for q in frame['queries']];rules=query_rules(texts)
        chosen=next((i for i,x in enumerate(rules) if x),None)
        if chosen is None:continue
        field=rules[chosen][0][0];query=frame['queries'][chosen]
        r=bank[query['id']];ix=np.argsort(frame['track_ids'])[:4]
        path=Path(frame['image']);assert file_sha(path)==frame['image_sha']
        with Image.open(path) as image:full=image.convert('RGB')
        imgs=[];sentences=[]
        for j in ix:
            box=r['boxes'][j]
            imgs.append(b.upstream['crop_with_margin'](full,box,.2,None,8).resize((320,320)))
            x,y,w,h=box
            coord=f'{(x+w/2)/full.width:.3f} {(y+h/2)/full.height:.3f}'
            sentences.append(teacher.prompts['official_single'].format(coord=coord,sentence=query['text']))
        qs=[prompt(field)[0]]*len(imgs)
        original=b.forward([[im] for im in imgs],sentences);calls+=len(imgs)
        def run(arm,check):
            nonlocal calls
            raw,sec=evaluate(b,imgs,sentences,qs,ids,arm,check)
            calls+=len(imgs)*(1 if arm=='ONE' else 2)
            return raw,sec
        warm={arm:run(arm,True)[0] for arm in ARMS}
        ref=warm['SEPARATE'];timing={a:[] for a in ARMS};deltas={};runs=[]
        for rep in range(3):
            for arm in rng.permutation(ARMS):
                raw,sec=run(arm,False)
                timing[arm].append(sec)
                runs.append(dict(arm=str(arm),round=rep,seconds=sec,**raw))
                loc=np.array(raw['binary']);s0=np.array(ref['binary'])
                dl=float(abs(softmax(loc,axis=1)-softmax(s0,axis=1)).max())
                current=[float(abs(loc-s0).max()),dl,int((loc.argmax(1)!=s0.argmax(1)).sum()),0.,0.,0]
                if arm!='ONE':
                    ca,cb=[np.stack([canonical(v,field,False) for v in obj['attribute']]) for obj in (raw,ref)]
                    current[3:]=[float(abs(np.asarray(raw['attribute'])-ref['attribute']).max()),float(abs(ca-cb).max()),int((ca.argmax(1)!=cb.argmax(1)).sum())]
                deltas[arm]=np.maximum(deltas.get(arm,[0]*6),current).tolist()
        expected=np.array([[v['yes_logit'],v['no_logit']] for v in original])
        cases.append(dict(target=t,video=frame['video'],frame=frame['frame'],image=frame['image_sha'],query=query,field=field,
                ids=[frame['track_ids'][j] for j in ix],crop_shas=[digest(im.tobytes()) for im in imgs],times=timing,raw=runs,
                expected=expected.tolist(),official_max_logit_difference=float(abs(np.array(ref['binary'])-expected).max()),deltas=deltas))
        counts[t]+=1
    assert sorted(counts.values())==[3,3,3] and not guard
    teacher.close()
    raw=OUT/'results.json';atomic_json(raw,dict(cases=cases,weight=EXPECTED_WEIGHT_SHA,semantic_questions=calls,GT_open_attempts=len(guard),
                                     peak=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),load_seconds=b.load_seconds))
    rows=[];effects=[];details={}
    for t in (*sorted(counts),'ALL'):
        chosen=[c for c in cases if t=='ALL' or c['target']==t]
        ts={a:sum(np.median(c['times'][a]) for c in chosen) for a in ARMS}
        changes=np.max([c['deltas']['SHARED'] for c in chosen],axis=0).tolist()
        summaries={a:np.max([c['deltas'][a] for c in chosen],axis=0).tolist() for a in ARMS}
        maxref=max(c['official_max_logit_difference'] for c in chosen)
        total=sum(len(c['ids']) for c in chosen)
        rows.append([t,total,*[float(ts[a]) for a in ARMS],float(ts['SHARED']/ts['ONE']),float(ts['SEPARATE']/ts['SHARED']),
                     float(ts['PACKED']/ts['SHARED']),maxref,*changes])
        for a in ARMS:effects.append([t,a,*summaries[a]])
        details[t]=dict(times=ts,changes=summaries,original_max_logit_diff=maxref,n=total)
    atomic_json(PUBLIC/'face_independent_heads_20261201.json',dict(groups=details,source=str(raw),source_sha256=file_sha(raw),questions=calls,
                GT_open_attempts=0,device=torch.cuda.get_device_name(),weight=EXPECTED_WEIGHT_SHA))
    (PUBLIC/'face_independent_heads_report_20261201.md').write_text('\n\n'.join([
       '# 同一中央裁剪的双问题独立读出实测',
       '每个目标预定三个帧；每帧选至多四个候选。每条记录的两份语言序列独立，SHARED 只在当前批复用视觉塔输出（包括深层视觉特征）。每个目标表中的秒数是逐帧三次中位数之和。已计入图文处理与同步，模型已加载，裁剪已经构建。测量只覆盖教师子路径。',
       table(['目标','候选','单问秒','分开两问秒','正常合批秒','共享视觉秒','共享/单问时间','分开/共享时间','正常合批/共享时间','原接口最大logit差','二值logit差','二值概率差','最大单批翻转','分类logit差','分类概率差','最大单批翻转'],rows),
       table(['目标','方法','整句logit最大差','概率最大差','最多整句翻转/批','分类logit最大差','概率最大差','最多类别翻转/批'],effects),
       f'含预热、功能对照与重复共 {calls} 个实际语义问题。每 n 个裁剪，ONE 有 n 个语义问题，另三臂均有 2n。SEPARATE/PACKED 编码 2n 份图，SHARED 编码 n 份图。该实验没有评估 RMOT HOTA，也没有将两个问题折作一次预算。[注册方案](face_independent_heads_protocol_20261201.md) · [逐组结果](face_independent_heads_20261201.json)'])+'\n')
    print(rows[-1],flush=True)


if __name__=='__main__':main()

