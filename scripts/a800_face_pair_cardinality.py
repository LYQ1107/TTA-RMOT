"""Use two binary relational questions to measure pair occupancy on fixed present-frame images."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy.special import expit,softmax
from flex_uda.active.four_state import panel,MEMBERS
from scripts.a800_face_four_state import OUT as ORIGINAL,load_plan,teacher,configure_worker,generation_guard,read,file_sha,atomic_json,digest
from scripts.a800_face_pair_codebook import selected,OUT as CODEBOOK
from scripts.a800_face_pair_bias import prior,MODELS
OUT=ORIGINAL.parent/'face_pair_cardinality_20261201'
EVENTS=np.array([[0,0,0,1],MEMBERS[:,0],MEMBERS[:,1]],bool)


def prompt(q,kind):
    subject=('Does at least one of the two marked candidates satisfy this entire description','Do BOTH marked candidates each satisfy this entire description')[kind]
    return 'The upper image shows the original scene. Two tracked candidates are marked and enlarged below. Left/right in the description refer to the original scene. '+subject+': "'+q+'"? Answer Yes or No.'


def isotonic(a,b):
    return ((a+b)/2,(a+b)/2) if b>a else (a,b)


def by_count(a,b,share):
    a,b=isotonic(a,b)
    return b+(a-b)*np.array([share,1-share])


def by_person(a,y,who,p):
    a,y=isotonic(a,y)
    ans=np.zeros(2);ans[who]=y;ans[1-who]=a-y+y*p[1-who]
    return ans


def gains(prob_any,margins):
    x=prior(margins);x[0]=0
    rest=x.sum()
    if rest==0:
        x[1:3]=softmax(margins)
    else:x/=rest
    x*=prob_any;x[0]=1-prob_any
    r=[]
    for event in EVENTS:
        z=x[event].sum();u=x[~event].sum()
        if z==0 or u==0:r.append(0.);continue
        gain=(x[event]@MEMBERS[event])/z-(x[~event]@MEMBERS[~event])/u
        r.append(float(z*u*(gain@gain)))
    return np.array(r)


def choose(g,trust):
    who=int(np.argmax(g[1:]));return (0 if g[0]*trust[0]>=g[1+who]*trust[1] else 1+who)


def contract():
    np.testing.assert_allclose(by_count(.9,.1,.25),[.3,.7])
    np.testing.assert_allclose(by_count(.2,.8,.3),[.5,.5])
    assert np.array_equal(by_person(.5,.9,0,[0,0]),[.7,0])
    assert np.all(gains(.2,[.3,1.])>=0)


def frame(i,fr,bank,items,model):
    from PIL import Image
    path=OUT/'frames'/f'{i}.json';path.parent.mkdir(parents=True,exist_ok=True)
    assert file_sha(Path(fr['image']))==fr['image_sha']
    with Image.open(fr['image']) as image:im=image.convert('RGB')
    keys=[];seen=set();refs={}
    for r in items:
        key=(r['id'],*r['selected'][0]);refs[r['pair'],r['id']]=key
        if key not in seen:seen.add(key);keys.append(key)
    jobs=[(key,kind) for key in keys for kind in (0,1)]
    pics={};rows={};batches={};seconds=0.;ntok=0
    for a in range(0,len(jobs),4):
        chunk=jobs[a:a+4];ims=[];ps=[];sign=[]
        for (name,j,k),kind in chunk:
            b=bank[name]
            if (j,k) not in pics:
                boxes=[b['boxes'][v] for v in (j,k)]
                crops=[model.backend.upstream['crop_with_margin'](im,box,.2,None,8).resize((320,320)) for box in boxes]
                pics[j,k]=panel(im,boxes,crops)
            picture=pics[j,k];q=prompt(next(x['text'] for x in fr['queries'] if x['id']==name),kind)
            ims.append([picture]);ps.append(q);sign.append([name,j,k,kind,digest(picture.tobytes()),digest(q.encode())])
        f=OUT/'batches'/str(i)/f'{a}.json'
        if not f.exists():
            vs=model.backend.forward(ims,ps)
            vals=[dict(p=r['yes_probability'],logits=[r['yes_logit'],r['no_logit']],tokens=r['visual_tokens']) for r in vs]
            f.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(f,dict(signature=sign,rows=vals,seconds=vs[0]['batch_forward_seconds'],weight=model.backend.weight_sha))
        rec=read(f);assert rec['signature']==sign and rec['weight']==model.backend.weight_sha
        for job,val in zip(chunk,rec['rows']):rows[job]=val['p'];ntok+=val['tokens']
        batches[str(f)]=file_sha(f);seconds+=rec['seconds']
    data=[dict(pair=p,id=id_,answers=[rows[key,0],rows[key,1]],sel=list(key[1:])) for (p,id_),key in refs.items()]
    atomic_json(path,dict(data=data,files=batches,calls=len(jobs),seconds=seconds,tokens=ntok,image_sha=fr['image_sha']))


def worker(shard,workers):
    configure_worker();guard=generation_guard();contract()
    frames,bank,groups=load_plan();plan=sorted(selected(frames),key=lambda i:-len(groups[i]))
    model=teacher('worker_'+str(shard),OUT)
    for i in plan[shard::workers]:frame(i,frames[i],bank,groups[i],model)
    model.close();assert not guard


def seal():
    guard=generation_guard();frames,bank,groups=load_plan()
    f=CODEBOOK/'decisions.json';code=read(CODEBOOK/'before_GT.json')
    assert file_sha(f)==code['files'][str(f)]
    previous={(x['id'],x['pair']):x for x in read(f)}
    by=defaultdict(lambda:defaultdict(list));files={};cost=defaultdict(Counter)
    for i in selected(frames):
        f=OUT/'frames'/f'{i}.json';raw=read(f);files[str(f)]=file_sha(f)
        for name,h in raw['files'].items():assert file_sha(Path(name))==h;files[name]=h
        fr=frames[i];assert fr['image_sha']==raw['image_sha']
        cost[fr['target']].update({k:raw[k] for k in ('calls','tokens','seconds')})
        for r in raw['data']:by[r['pair'],fr['video']][fr['frame']].append(r)
    decisions=[];checks=[]
    for (p,v),group in by.items():
        trusts=np.ones(2);n=np.ones(2)
        for t,items in sorted(group.items()):
            receipts=[]
            for r in items:
                b=bank[r['id']];old=previous[r['id'],p];idx=r['sel'];assert idx==old['sel']
                m=np.array(b['margins'][MODELS[p]])[idx];prob=expit(m);a,both=r['answers'];local=np.array(b['probabilities']['TEACHER_CROP'])[idx]
                g=gains(a,m);raw=choose(g,[1,1]);adaptive=choose(g,trusts/n);j=int(np.argmax(g[1:]))
                def infer(rule):
                    return by_count(a,both,softmax(m)[0]) if rule==0 else by_person(a,local[rule-1],rule-1,prob)
                base4=np.array(old['p'][0]);share=base4[1]/max(base4[1]+base4[2],1e-300)
                scores={'TWO_SINGLE':local,'ANY_BOTH':infer(0),'ANY_LOCAL':infer(1+j),'FIXED':infer(raw),'FEEDBACK':infer(adaptive),
                        'THREE_QUERY':by_count(a,both,share)}
                y=both if adaptive==0 else local[adaptive-1];category=int(adaptive!=0)
                receipts.append((category,1-max(y-a,0)**2))
                decisions.append(dict(id=r['id'],pair=p,old=old['old'],sel=idx,any=a,both=both,fixed=raw,feedback=adaptive,
                                      scores={k:x.tolist() for k,x in scores.items()}))
            for k,y in receipts:trusts[k]+=y;n[k]+=1
            checks.append(dict(pair=p,video=v,t=t,final_trust=(trusts/n).tolist()))
    f=OUT/'decisions.json';atomic_json(f,decisions);files[str(f)]=file_sha(f)
    f=OUT/'trust.json';atomic_json(f,checks);files[str(f)]=file_sha(f);assert not guard and len(decisions)==1907
    atomic_json(OUT/'before_GT.json',dict(files=files,cost=cost,source=file_sha(CODEBOOK/'before_GT.json'),GT_open_attempts=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase');ap.add_argument('--shard',type=int);ap.add_argument('--workers',type=int);a=ap.parse_args()
    if a.phase=='launch':
        from scripts.a800_face_dual_question_launch import main
        OUT.mkdir(exist_ok=True);main(OUT,'scripts.a800_face_pair_cardinality',max_cards=2)
    elif a.phase=='worker':worker(a.shard,a.workers)
    elif a.phase=='seal':seal()
    elif a.phase=='eval':
        from scripts.a800_face_pair_cardinality_report import report
        report()
    elif a.phase=='contract':contract()
    else:ap.error('unknown phase')

