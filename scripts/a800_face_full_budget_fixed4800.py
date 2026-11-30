"""Complete the existing full-feature, full-budget comparator at exactly 4,800 steps."""
import argparse,fcntl,os,subprocess,time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from scripts.a800_face_conditional_transfer import V6,PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_chromatic import cases,generation_guard,verify_predictions
from scripts.a800_face_v6_fixed_kd import fit_case
from scripts.a800_face_measurement_tables import table

OUT=V6.parent/'face_full_budget_fixed4800_20261201'
INVENTORY=PUBLIC/'face_full_budget_inventory_20261201.json'


def validate(c,d,inv):
    p,v=c['pair'],c['evaluated_video']
    unit=read(d/'sealed.json')
    for view,head in unit['heads'].items():
        path=Path(head['path']);s=read(path)
        assert head['sha256']==file_sha(path) and s['steps']==s['fit']['fit']['steps']==4800 and s['input_dims']==9352
        assert not s['GT_open_attempts'] and s['logical_budget']==s['fit']['events']==inv['budget']
        assert s['teacher_log_sha256']==inv['uniform'][view]['sha256']
    assert len(unit['tasks'])==4
    for t in unit['tasks']:
        verify_predictions(Path(t['folder']))
    return unit


def work(shard):
    import torch
    from flex_uda.active.deterministic_observation_runtime import configure_before_cuda
    configure_before_cuda()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.14)
    gpu=os.environ['CUDA_VISIBLE_DEVICES']
    index=int(gpu)
    def free():
        return int(subprocess.check_output(['nvidia-smi','-i',str(index),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
    guard=generation_guard();bank=read(INVENTORY)['units']
    hp=read(V6/'registration.json')['hyperparams']
    assert hp['ordinary_max_steps']==4800
    start=time.time();count=0
    ordered=sorted(cases(),key=lambda c:-c['logical_budget'])
    for c in ordered:
        p,v=c['pair'],c['evaluated_video'];dest=OUT/'units'/p/v;dest.mkdir(parents=True,exist_ok=True)
        inv=bank[p+'/'+v]
        if (dest/'sealed.json').is_file():continue
        with (dest/'fit.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            if (dest/'sealed.json').is_file():continue
            while free()<15*1024:time.sleep(10)
            for data in inv['uniform'].values():assert file_sha(Path(data['path']))==data['sha256']
            heads=inv['exact_receipts_in_registered_roots'].copy();reuse=len(heads)==2
            if not reuse:
                assert not heads
                fit_case(c,hp,['FULL'],guard,destination=OUT)
                for view in ('SINGLE','FACE'):
                    f=dest/view/'FULL/receipt.json';heads[view]=dict(path=str(f),sha256=file_sha(f))
            tasks=[t for h in heads.values() for t in read(Path(h['path']))['tasks']]
            assert len(tasks)==4 and not guard
            for h in heads.values():
                s=read(Path(h['path']));assert s['steps']==s['fit']['fit']['steps']==4800 and s['input_dims']==9352 and s['logical_budget']==inv['budget']
            for t in tasks:verify_predictions(Path(t['folder']))
            atomic_json(dest/'sealed.json',dict(heads=heads,tasks=tasks,new_teacher_calls=0,gt_opens=0,reused=reuse,budget=inv['budget']))
            count+=int(not reuse)
            print('complete',p,v,'reused' if reuse else 'two full-budget fits',flush=True)
    atomic_json(OUT/f'worker{shard}.json',dict(start=start,end=time.time(),new_units=count,gpu=index,shard=shard))


def seal():
    bank=read(INVENTORY)['units'];units={};ts=[];reused=0
    for c in cases():
        p,v=c['pair'],c['evaluated_video'];d=OUT/'units'/p/v
        s=validate(c,d,bank[p+'/'+v]);ts+=s['tasks'];reused+=int(s['reused'])
        units[str(d)]=file_sha(d/'sealed.json')
    assert len(units)==148 and len(ts)==592 and reused==6
    atomic_json(OUT/'before_GT.json',dict(units=units,tasks=ts,inventory=file_sha(INVENTORY),reused=reused))


def report():
    from statistics import mean
    from scripts.a800_face_raw_comparisons import full_metrics
    from scripts.a800_face_identity_witness_report import aggregates
    result={};rows=[]
    primary=read(PUBLIC/'face_parent_gaze_full_20261201.json')['results']
    manifest=read(OUT/'before_GT.json')
    for p,ref in primary.items():
        ts=[t for t in manifest['tasks'] if t['pair']==p]
        keys=sorted({t['method'] for t in ts});metrics={}
        for k in keys:
            sel=[t for t in ts if t['method']==k]
            m=full_metrics(sel);assert abs(m['HOTA']-aggregates(sel))<1e-10
            metrics[k]=m
        g=ref['metrics']['active/LEARN']['HOTA'];old=ref['metrics'][ref['strongest']]['HOTA']
        nums=[metrics['FIXED4800_'+k+'_FULL']['HOTA'] for k in ('SOFT_KD_SINGLE','SOFT_KD_FACE','POOLED_FACE')]
        amt=sum(read(Path(d)/'sealed.json')['budget'] for d in manifest['units'] if Path(d).parent.name==p)
        rows.append([p,ref['cost']['active']['calls'],amt,g,old,*nums,g-max(nums)])
        result[p]=dict(metrics=metrics,new_HOTA=g,budget=amt,quarter=ref['cost']['active']['calls'])
    avgs=[mean(x) for x in zip(*(r[3:] for r in rows))]
    rows.append(['六方向等权',sum(r[1] for r in rows),sum(r[2] for r in rows),*avgs])
    workers=[read(f) for f in OUT.glob('worker*.json')];assert len(workers)==8
    hours=sum(x['end']-x['start'] for x in workers)/3600
    atomic_json(PUBLIC/'face_full_budget_fixed4800_20261201.json',dict(root=str(OUT),results=result,master=file_sha(OUT/'before_GT.json'),new_worker_gpu_hours=hours))
    (PUBLIC/'face_full_budget_fixed4800_report_20261201.md').write_text('# 全部 148 单元的满预算、固定 4,800 步普通蒸馏参照\n\n'+
        table(['方向','主方法调用','满预算每视野调用','主方法校准','同费最强','满预算单框普通','满预算双视野普通','满预算双视野 pooled','主减满预算最强'],rows)+
        f'\n\n各方向分别使用同一批候选。两种满预算视觉输入分别有 55,019 次既有问答，UID 顺序相同；本次追加教师调用为零。6 个单元复用带 SHA 的完整收据，其余 142 个分别使用原有单框和双视野软答案训练 9,352 维普通 KD 头，固定 4,800 步；pooled 使用同一训练完成的头。补齐对照占用 worker 合计 {hours:.3f} GPU 小时。保留原先整视频特征及历史辅助样本，其时序可见性与在线策略不同。全部新增预测先封存才进入官方评测。\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['worker','seal','evaluate','report']);ap.add_argument('--shard',type=int);a=ap.parse_args()
    if a.phase=='worker':work(a.shard)
    elif a.phase=='seal':seal()
    elif a.phase=='evaluate':
        from flex_uda.a100.fast_evaluation_reuse import evaluate_many
        master=read(OUT/'before_GT.json');assert all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
        atomic_json(OUT/'official_eval.json',evaluate_many(master['tasks'],max_workers=12))
    else:report()

