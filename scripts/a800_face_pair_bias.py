"""Causal replay of measured complementary visual questions at exactly one call per source list."""
from collections import defaultdict,Counter
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit,softmax
from flex_uda.active.four_state import marginals
from scripts.a800_face_pair_codebook import OUT as SOURCE,load_plan,generation_guard,read,atomic_json,file_sha
from scripts.a800_face_two_question import MODELS
OUT=SOURCE.parent/'face_pair_bias_20261201'


def centered(p):
    log=np.log(np.maximum(p,1e-300));return log-log.mean()


def prior(m):
    a,b=expit(m)
    return np.array([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b])


class History:
    def __init__(self):
        self.bias_sum=np.zeros(4)
        self.past=[]
        self.variation=[]

    def predict(self,x):
        if not self.past:return 0.
        similarity=(np.sqrt(np.asarray(self.past))@np.sqrt(x))**2
        return float(similarity@self.variation/(1+similarity.sum()))

    def choose(self,name,items,priors):
        keys=[b['id'] for b in items];n=len(keys);audit=n//8
        if name=='UNIFORM':
            order=sorted(range(n),key=lambda i:sha256(('0|'+items[i]['pair']+'|'+keys[i]).encode()).digest())
            return set(order[:audit]),set(order[audit:2*audit])
        value=np.array([(1-x.max())*(1+self.predict(x) if name=='FEEDBACK' else 1) for x in priors])
        order=sorted(range(n),key=lambda i:(-value[i],keys[i]));both=set(order[:audit])
        skip=sorted((i for i in range(n) if i not in both),key=lambda i:(1-priors[i][0],keys[i]))[:audit]
        return both,set(skip)

    def batch(self,policy,items,priors):
        both,skip=self.choose(policy,items,priors)
        correction=self.bias_sum/(1+len(self.past));receipts=[];results=[]
        for i,(item,x) in enumerate(zip(items,priors)):
            if i in skip:
                n=0;first=local=online=np.zeros(2)
            else:
                a=np.asarray(item['p'][0]);log_a=centered(a);first=marginals(a)
                if i in both:
                    b=np.asarray(item['p'][3]);log_b=centered(b)
                    n=2;local=online=marginals(softmax((log_a+log_b)/2))
                    receipts.append((x,(log_a-log_b)/2,float(abs(a-b).sum()/2),self.predict(x)))
                else:
                    n=1;local=first;online=marginals(softmax(log_a-correction))
            results.append(dict(id=item['id'],pair=item['pair'],policy=policy,paid=n,
                decisions=[(m>.5).tolist() for m in (first,local,online)]))
        for x,bias,tv,pred in receipts:
            self.past.append(x);self.bias_sum+=bias;self.variation.append(tv)
        assert sum(r['paid'] for r in results)==len(items)
        return results,[dict(tv=tv,forecast=pred) for x,bias,tv,pred in receipts]


def generate():
    guard=generation_guard();s=read(SOURCE/'before_GT.json');f=SOURCE/'decisions.json';assert file_sha(f)==s['files'][str(f)]
    _,bank,_=load_plan();streams=defaultdict(lambda:defaultdict(list))
    for row in read(f):
        b=bank[row['id']];streams[row['pair'],b['video']][b['frame']].append(row)
    out=[];audit=[]
    for (p,v),frames in sorted(streams.items()):
        for name in ('UNIFORM','FIXED','FEEDBACK'):
            model=History()
            for t,items in sorted(frames.items()):
                xs=[prior(np.array(bank[b['id']]['margins'][MODELS[p]])[b['sel']]) for b in items]
                rs,obs=model.batch(name,items,xs);out.extend(rs)
                audit.extend(dict(pair=p,video=v,frame=t,policy=name,**r) for r in obs)
    OUT.mkdir(exist_ok=True)
    files={}
    for name,obj in [('decisions.json',out),('audits.json',audit)]:
        path=OUT/name;atomic_json(path,obj);files[str(path)]=file_sha(path)
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(files=files,source=file_sha(SOURCE/'before_GT.json'),GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_four_state_report import load_eval_gt,gt_root,matched_pairs,overlaps,PUBLIC,table
    s=read(OUT/'before_GT.json');assert not s['GT_open_attempts'] and all(file_sha(Path(f))==h for f,h in s['files'].items())
    assert file_sha(SOURCE/'before_GT.json')==s['source']
    _,bank,_=load_plan()
    records={(x['pair'],x['id']):x for x in read(SOURCE/'decisions.json')}
    gt={};truth={};scores=defaultdict(Counter);byvideo=defaultdict(lambda:defaultdict(list))
    def score(r,method,mask,n):
        b=bank[r['id']];key=(b['target'],b['video'],b['query'])
        if r['id'] not in truth:
            if key not in gt:gt[key]=load_eval_gt(gt_root(key[0]),key[1],key[2])
            boxes=[box for _,box in gt[key].get(b['frame'],[])]
            pred=np.asarray(b['boxes'],float).copy();pred[:,2:]+=pred[:,:2]
            truth[r['id']]=(len(boxes),set(matched_pairs(overlaps(pred,boxes),list(range(len(pred))))))
        g,pos=truth[r['id']];old=set(r['old']);sel=r['sel'];add={i for i,z in zip(sel,mask) if z}
        def f1(x):return 2*len(x&pos)/(g+len(x)) if g+len(x) else 1.
        gain=f1(old|add)-f1(old)
        p=r['pair']
        scores[p,method].update(n=1,calls=n,exact=int(all(bool(z)==(i in pos) for i,z in zip(sel,mask))),tp=len(add&pos),fp=len(add-pos),gain=gain)
        v=b['video'].split('_c')[0] if b['target']=='SportsMOT' else b['video'];byvideo[p,method][v].append(gain)
    for r in records.values():
        b=bank[r['id']]
        score(r,'ONE',marginals(r['p'][0])>.5,1)
        score(r,'TWO_SINGLE',np.asarray(b['probabilities']['TEACHER_CROP'])[r['sel']]>.5,2)
        pool=softmax((centered(r['p'][0])+centered(r['p'][3]))/2)
        score(r,'TWO_JOINT',marginals(pool)>.5,2)
    allocations=defaultdict(dict)
    for item in read(OUT/'decisions.json'):
        allocations[item['pair'],item['id']][item['policy']]=item['paid']
        r=records[item['pair'],item['id']]
        for name,mask in zip(('IGNORE','LOCAL','TRANSFER'),item['decisions']):
            score(r,item['policy']+'_'+name,mask,item['paid'])
    rows=[];out={}
    for (p,m),a in sorted(scores.items()):
        ref=byvideo[p,'ONE'];vals=byvideo[p,m];videos=sorted(vals);ns=np.array([len(vals[v]) for v in videos])
        difference=np.array([sum(vals[v])-sum(ref[v]) for v in videos]);diff=difference.sum()/ns.sum();ci=None
        if p not in ('C2','C5'):
            ix=np.random.RandomState(0).randint(len(ns),size=(2000,len(ns)))
            ci=np.quantile(difference[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist()
        n=a['n'];out[p+'/'+m]=dict(n=n,calls=a['calls'],accuracy=a['exact']/n,tp=a['tp'],fp=a['fp'],gain=a['gain']/n,vs_one=diff,ci=ci)
        rows.append([p,m,n,a['calls'],a['exact']/n,a['tp'],a['fp'],a['gain']/n,diff,'点估计' if ci is None else ' / '.join(f'{x:+.3f}' for x in ci)])
    audit=defaultdict(list)
    for r in read(OUT/'audits.json'):audit[r['pair'],r['policy']].append(r)
    reliability=[[p,m,len(v),np.mean([i['forecast'] for i in v]),np.mean([i['tv'] for i in v])] for (p,m),v in sorted(audit.items())]
    changes=Counter({p:0 for p,_ in allocations})
    for (p,_),a in allocations.items():changes[p]+=int(a['FIXED']!=a['FEEDBACK'])
    atomic_json(PUBLIC/'face_pair_bias_20261201.json',dict(results=out,forecasts=reliability,changed_feedback_allocations=changes,seal=file_sha(OUT/'before_GT.json'),source=s['source'],root=str(OUT)))
    (PUBLIC/'face_pair_bias_report_20261201.md').write_text('\n\n'.join(['# 一问预算下的双视图校正与递归分配',
        table(['方向','方法','列表','逻辑问数','两人均判对','加对','加错','名单F1增量','减单次原序','配对95% CI'],rows),
        table(['方向','选题','双问数','支付前预计总变差','实测总变差'],reliability),
        '同一名单时刻中，反馈排程相对固定排程实际改变问数的列表数为 '+str(dict(sorted(changes.items())))+'。',
        'IGNORE、LOCAL、TRANSFER 共用同一排程。随机和固定与反馈策略的逻辑问题数精确匹配，读取原来实测的不同图片。GT 只在结果封存后打开。两个视图合并使用中心对数概率的均值。转移到以后单问的偏差估计只用当前视频已经结束的帧。[预注册](face_pair_bias_protocol_20261201.md) · [机器表](face_pair_bias_20261201.json)'])+'\n')
    print({p:out[p+'/FEEDBACK_TRANSFER']['vs_one'] for p in sorted({k[0] for k in scores})})


if __name__=='__main__':
    {'generate':generate,'eval':evaluate}[sys.argv[1]]()

