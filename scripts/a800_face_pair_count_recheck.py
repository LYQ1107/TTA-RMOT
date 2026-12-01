"""Prequential count-level feedback using two independently verified physical identities."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scripts.a800_face_foveal_equal_two import OUT as TWO, EX,PREVIOUS,cases,read,file_sha,atomic_json,generation_guard,PUBLIC,table

OUT=EX.parent/'face_pair_count_recheck_20261201'
NAMES=('STRONG','K0_TEACHER','COUNT_ONLY','COUNT_RANK','RECURSIVE_COUNT_ONLY','RECURSIVE_COUNT_RANK')


def export_inputs():
    guard=generation_guard()
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];dst=OUT/'stream'/p/v
        ex=read(TWO/'inputs'/'NATURAL'/p/(v+'.json'))
        panel=PREVIOUS/'panel'/p/v
        assert file_sha(panel/'panel.json')==read(panel/'sealed.json')['files']['panel.json']
        events=read(panel/'panel.json')['events']
        info=defaultdict(dict);checks=defaultdict(dict)
        for z in events:
            if z['h']==-1:info[z['frame']][z['role']]=z
            elif z['h']==1:checks[z['anchor']][z['role']]=z
        files={}
        for z in ex:
            f=z['frame'];a,b=[info[f][r] for r in ('original','alternative')]
            assert [a['track'],b['track']]==z['tracks'] and a['q']==b['q']==z['q'] and a['anchor']==b['anchor']
            f1=dst/f'{f}_anchor.json';atomic_json(f1,dict(**z,base=[a['base'],b['base']]));files[f1.name]=file_sha(f1)
            future=checks[a['anchor']]
            if len(future)==2:
                aa,bb=[future[r] for r in ('original','alternative')];f2=dst/f"{aa['frame']}_verify.json"
                assert aa['frame']==bb['frame'] and aa['frame']>f and [aa['track'],bb['track']]==z['tracks']
                atomic_json(f2,dict(anchor=f,replies=[aa['answer'],bb['answer']]));files[f2.name]=file_sha(f2)
        atomic_json(dst/'manifest.json',dict(files=files,GT_open_attempts=len(guard)))
    assert not guard


def run():
    guard=generation_guard();master={}
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];root=OUT/'stream'/p/v;d=OUT/'predictions'/p/v;s=read(root/'manifest.json')
        files={};states={};num=.5;den=1.;count=0
        frames=sorted(set(int(key.split('_')[0]) for key in s['files']))
        for f in frames:
            path=root/f'{f}_anchor.json'
            if path.name in s['files']:
                assert s['files'][path.name]==file_sha(path);z=read(path);base=np.asarray(z['strong'])
                prob=np.array([z['first'],z['second']]);k=int(base.sum());m=float(prob.sum());g=float(np.clip(num/den,0,1))
                orig=np.lexsort((z['tracks'],-np.array(z['base']),-base))
                rank=np.lexsort((np.argsort(orig),-prob))
                alt={};sizes=[k,k,int(np.floor(m+.5)),int(np.floor(m+.5)),int(np.floor(k+g*(m-k)+.5)),int(np.floor(k+g*(m-k)+.5))]
                for name,n,order in zip(NAMES,sizes,(orig,rank,orig,rank,orig,rank),strict=True):
                    bits=np.zeros(2,int);bits[order[:n]]=1;alt[name]=bits.tolist()
                assert alt['STRONG']==z['strong']
                lock=d/f'{f}.json';atomic_json(lock,dict(frame=f,q=z['q'],tracks=z['tracks'],mu=m,k=k,g=g,decisions=alt))
                files[lock.name]=file_sha(lock);states[f]=(k,m)
            key=f'{f}_verify.json'
            if key in s['files']:
                path=root/key;assert file_sha(path)==s['files'][key]
                z=read(path);k,m=states[z['anchor']];num+=(m-k)*(sum(z['replies'])-k);den+=(m-k)**2;count+=1
        receipt=d/'sealed.json';atomic_json(receipt,dict(files=files,checks=count,GT_open_attempts=len(guard)))
        master[str(receipt)]=file_sha(receipt)
    assert not guard
    atomic_json(OUT/'before_GT.json',dict(units=master,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_delayed_diagnose import Truth
    master=read(OUT/'before_GT.json');assert all(file_sha(k)==v for k,v in master['units'].items())
    totals=defaultdict(Counter);checks=0;anchors=0
    for c in cases():
        p,v,t=c['pair'],c['evaluated_video'],c['target'];truth=Truth(t,v);d=OUT/'predictions'/p/v;s=read(d/'sealed.json');checks+=s['checks']
        for f,h in s['files'].items():
            assert file_sha(d/f)==h;z=read(d/f);matches=truth.matches(z['q'],z['frame']);y=[int(tr in matches) for tr in z['tracks']]
            orig=z['decisions']['STRONG'];was=orig==y;anchors+=1
            for key,out in z['decisions'].items():
                for group in (p,'ALL'):
                    b=totals[group+'/'+key];dx=sum(out)-sum(y);b['n']+=1;b['error']+=abs(dx)
                    b['over']+=dx>0;b['under']+=dx<0;b['both_correct']+=out==y
                    b['fixed']+=int(out==y and not was);b['damaged']+=int(out!=y and was)
    assert anchors==428;rows=[]
    for group in ('C1','C2','C3','C4','C5','C6','ALL'):
        for key in NAMES:
            x=totals[group+'/'+key];rows.append([group,key,x['n'],x['error']/x['n'],x['over'],x['under'],x['both_correct']/x['n'],x['fixed'],x['damaged'],x['fixed']-x['damaged']])
    atomic_json(PUBLIC/'face_pair_count_recheck_20261201.json',dict(groups=dict(totals),checks=checks,anchors=anchors,seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_pair_count_recheck_20261201.md').write_text('# 在两个候选中，改变人数与更换人选各纠正了几次\n\n'+
        table(['方向','策略','锚点','数量 MAE','选多','选少','名单全对率','改对','改错','净恢复'],rows)+
        f'\n\n固定 428 个锚点，起点购买 {2*anchors} 次真实自然问答，{checks} 次两人仍可见的延迟复核另外购买 {2*checks} 个回答。递归方法总逻辑成本 {2*(anchors+checks)}，不复核的固定权重方案独立运行只需 {2*anchors} 次。原答来自已封存真实试验，本次新增教师推理为零。主输出按时间读取并逐锚封存，真值由另一进程读取。所有结论限于实际抽中的二人名单。[机器表](face_pair_count_recheck_20261201.json)\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=('export','run','eval'));cmd=a.parse_args().cmd
    {'export':export_inputs,'run':run,'eval':evaluate}[cmd]()
