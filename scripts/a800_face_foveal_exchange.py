"""Four real frozen-model responses crossing scene context and foveal identity."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from flex_uda.teacher.peripheral_foveal_views import PeripheralFovealTeacher,EXPECTED_WEIGHT_SHA
from flex_uda.teacher.decompose_inputs import images_sha
from scripts.a800_face_delayed_panel import OUT as PANEL,metadata,generation_guard,cases,configure_worker,admit,atomic_json,file_sha,read
from scripts.a800_face_prefix_pilot import ROOT
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci

OUT=PANEL.parent/'face_foveal_exchange_20261201'
CELLS=((0,0),(0,1),(1,0),(1,1))


def cells(a,b):
    assert len(a)==len(b) and 1<=len(a)<=2
    views=(a,b)
    return [list(views[i][:-1])+[views[j][-1]] for i,j in CELLS]


def contracts():
    assert cells([11,12],[21,22])==[[11,12],[11,22],[21,12],[21,22]]
    assert cells([1],[2])==[[1],[2],[1],[2]]
    x=np.random.RandomState(0).rand(11,4);aa,ab,ba,bb=x.T
    np.testing.assert_allclose((aa-ab+ba-bb)/2+(aa+ab-ba-bb)/2,aa-bb,atol=1.e-12)


def work(shard,n):
    configure_worker();guard=generation_guard();client=None
    for c in sorted(cases(),key=lambda x:(x['evaluated_video'],x['pair']))[shard::n]:
        p,v,t=c['pair'],c['evaluated_video'],c['target'];dst=OUT/'units'/p/v
        if (dst/'sealed.json').exists():
            s=read(dst/'sealed.json');assert all(file_sha(dst/f)==h for f,h in s['files'].items());continue
        src=PANEL/'panel'/p/v;s=read(src/'sealed.json');assert file_sha(src/'panel.json')==s['files']['panel.json']
        records=[r for r in read(src/'panel.json')['events'] if r['h']==-1]
        anchor=defaultdict(dict)
        for r in records:anchor[r['frame']][r['role']]=r
        assert file_sha(Path(c['temporal_queries']))==c['temporal_queries_sha256']
        queries=read(Path(c['temporal_queries']))['queries'];bank=metadata(t)['videos'][v];hist=[]
        spec=dict(target=t,video_id=v,image_root=bank['image_root'],observations=hist,image_offset=0,
                  extension='.jpg' if t=='SportsMOT' else '.png',delta={'Dance':2,'SportsMOT':3,'KITTI-V2':1}[t])
        by=defaultdict(list)
        for (f,tr),line in zip(bank['observations'],bank['lines'],strict=True):
            by[int(f)].append(dict(frame_id=int(f),track_id=int(tr),bbox_xywh=list(map(float,line.split(',')[2:6]))))
        files={};n_calls=0
        for f,obs in sorted(by.items()):
            if not anchor or f>max(anchor):break
            hist.extend(obs)
            if f not in anchor:continue
            rows=[anchor[f][k] for k in ('original','alternative')]
            assert len({r['q'] for r in rows})==1 and rows[0]['track']!=rows[1]['track']
            if client is None:client=PeripheralFovealTeacher(ROOT,[spec],OUT/f'worker{shard}.sqlite',pf_mode='FACE_V6')
            else:client.set_videos([spec])
            q=queries[rows[0]['q']]
            inputs=[client.prepare(dict(target=t,video_id=v,frame_id=f,track_id=r['track'],query_id=q['query_id'],
                query_text=q['query_text'],view=q['view'])) for r in rows]
            assert [z[0] for z in inputs]==[r['key'] for r in rows],(p,v,f,'source input mismatch')
            assert all(max(z[3]['clip']['causal_frames'])<=f for z in inputs)
            imgs=cells(inputs[0][1],inputs[1][1]);prompts=[inputs[i][2] for i,j in CELLS];signatures=[images_sha(z) for z in imgs]
            assert signatures[0]==inputs[0][3]['input']['visual'] and signatures[3]==inputs[1][3]['input']['visual']
            path=dst/f'{f}.json'
            if path.exists():
                old=read(path);assert old['visual_sha']==signatures and old['orig_keys']==[r['key'] for r in rows]
            else:
                raw=client.backend.forward(imgs,prompts);assert len(raw)==4
                assert all(x['batch_size']==4 and x['frozen_weight_sha256']==EXPECTED_WEIGHT_SHA for x in raw)
                atomic_json(path,dict(frame=f,q=rows[0]['q'],tracks=[r['track'] for r in rows],orig_keys=[r['key'] for r in rows],
                    original_panel=[r['answer'] for r in rows],p=[r['yes_probability'] for r in raw],
                    logits=[[r['yes_logit'],r['no_logit']] for r in raw],visual_sha=signatures,
                    prompts=prompts,images_per_question=len(imgs[0]),route=inputs[0][3]['clip']['route'],
                    tokens=sum(r['visual_tokens'] for r in raw),seconds=raw[0]['batch_forward_seconds'],peak=raw[0]['allocated_peak_bytes']))
            files[path.name]=file_sha(path);n_calls+=4
        assert not guard and n_calls==len(anchor)*4
        atomic_json(dst/'sealed.json',dict(files=files,calls=n_calls,GT_open_attempts=0,weight=EXPECTED_WEIGHT_SHA))
    if client:client.close()


def launch():
    contracts();cards,snap=admit();assert cards
    atomic_json(OUT/'logs/admission.json',dict(cards=cards,resource_snapshot=snap,per_process_fraction=.16))
    def job(item):
        i,gpu=item
        with (OUT/'logs'/f'worker{i}.log').open('w') as log:
            subprocess.run([sys.executable,'-m','scripts.a800_face_foveal_exchange','worker','--shard',str(i),'--n',str(len(cards))],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdout=log,stderr=log,check=True)
    with ThreadPoolExecutor(len(cards)) as pool:list(pool.map(job,enumerate(cards)))
    master={};paid=0
    for c in cases():
        d=OUT/'units'/c['pair']/c['evaluated_video'];s=read(d/'sealed.json')
        assert not s['GT_open_attempts'] and all(file_sha(d/k)==h for k,h in s['files'].items())
        master[str(d)]=file_sha(d/'sealed.json');paid+=s['calls']
    assert len(master)==148 and paid==1712
    atomic_json(OUT/'before_GT.json',dict(units=master,calls=paid,GT_open_attempts=0))


def evaluate():
    from scripts.a800_face_delayed_diagnose import Truth
    s=read(OUT/'before_GT.json');assert all(file_sha(Path(k)/'sealed.json')==h for k,h in s['units'].items())
    records=[];totals=defaultdict(float)
    for c in cases():
        p,v,t=c['pair'],c['evaluated_video'],c['target'];folder=OUT/'units'/p/v;truth=Truth(t,v)
        for fname in read(folder/'sealed.json')['files']:
            z=read(folder/fname);aa,ab,ba,bb=z['p'];matched=truth.matches(z['q'],z['frame'])
            u,w=[int(tr in matched) for tr in z['tracks']]
            F=(aa-ab+ba-bb)/2;C=(aa+ab-ba-bb)/2;I=aa-ab-ba+bb
            assert abs(aa-bb-F-C)<1.e-12
            orient=u-w
            records.append(dict(pair=p,video=v,frame=z['frame'],q=z['q'],truth=str(u)+str(w),route=z['route'],F=F,C=C,I=I,
                signed_F=orient*F,signed_C=orient*C,orig_shift=max(abs(aa-z['original_panel'][0]),abs(bb-z['original_panel'][1]))))
            totals['calls']+=4;totals['tokens']+=z['tokens'];totals['forward_seconds']+=z['seconds']
            totals['peak_bytes']=max(totals['peak_bytes'],z['peak'])
    assert len(records)==428
    summary={};lines=[]
    for p in sorted({r['pair'] for r in records}):
        pair=[z for z in records if z['pair']==p];vs=sorted(c['evaluated_video'] for c in cases() if c['pair']==p)
        pid=lambda v:v.rsplit('_c',1)[0] if p in ('C3','C4') else v
        clusters=sorted(set(map(pid,vs)))
        for route in ['ALL']+sorted({z['route'] for z in pair}):
            for gt in ('ALL','00','11','10','01','mixed'):
                rows=[z for z in pair if route in ('ALL',z['route']) and (gt in ('ALL',z['truth']) or (gt=='mixed' and z['truth'] in ('01','10')))]
                d=dict(n=len(rows))
                if rows:
                    for k in ('F','C','I'):d['abs_'+k]=float(np.mean([abs(z[k]) for z in rows]))
                    if gt in ('mixed','10','01'):
                        for k in ('F','C'):
                            x=np.array([z['signed_'+k] for z in rows]);d['mean_'+k]=float(x.mean())
                            d['correct_'+k]=float((x>0).mean());d['ties_'+k]=int((x==0).sum())
                            if len(clusters)>4:
                                a=np.zeros((len(clusters),2))
                                for z in rows:a[clusters.index(pid(z['video']))]+=[z['signed_'+k],1]
                                ix=np.random.RandomState(0).randint(len(a),size=(2000,len(a)));samp=a[ix].sum(1);valid=samp[:,1]>0
                                d['CI_'+k]=np.percentile(samp[valid,0]/samp[valid,1],[2.5,97.5]).tolist()
                summary[p+'/'+route+'/'+gt]=d
                if route=='ALL' and gt=='mixed':
                    lines.append([p,len(pair),len(rows),*[d.get(k,'—') for k in ('mean_F','mean_C','correct_F','correct_C','ties_F','ties_C')],ci(d.get('CI_F')),ci(d.get('CI_C'))])
    atomic_json(OUT/'offline_events.json',records)
    atomic_json(PUBLIC/'face_foveal_exchange_20261201.json',dict(summary=summary,cost=dict(totals),raw=str(OUT/'offline_events.json'),
        sha=file_sha(OUT/'offline_events.json'),master=file_sha(OUT/'before_GT.json'),max_in_batch_shift=max(r['orig_shift'] for r in records)))
    (PUBLIC/'face_foveal_exchange_20261201.md').write_text('# 改变中央凹特写或位置语境，教师更愿意改变哪一项回答\n\n'+
        table(['方向','双人对','恰有一人匹配','正向外观效应 F','正向语境效应 C','外观判对率','语境判对率','F 同分','C 同分','F 95% CI','C 95% CI'],lines)+
        f'\n\n428 对同帧候选，冻结教师新调用 1,712 次，累计 forward {totals["forward_seconds"]:.1f} 秒，{int(totals["tokens"]):,} 个视觉 token。对调两张高清特写，其余输入逐字保留。原图对照全部复现原请求键；换成四项同批后原软概率的最大绝对变化 {max(r["orig_shift"] for r in records):.5f}。单图路由的语境只含提示文字的位置，双图路由还保留完整周边画面及原标记。此诊断经人为交叉构图，不能作为线上预测。\n\n[按路由、真值组合与交互项的机器表](face_foveal_exchange_20261201.json)\n')


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=('launch','worker','evaluate'));a.add_argument('--shard',type=int);a.add_argument('--n',type=int)
    args=a.parse_args()
    if args.cmd=='worker':work(args.shard,args.n)
    elif args.cmd=='launch':launch()
    else:evaluate()
