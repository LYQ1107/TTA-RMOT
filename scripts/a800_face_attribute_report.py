"""Evaluate sealed categorical observations against RMOT referring labels in a separate process."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from scripts.a800_face_attribute_probe import OUT,PUBLIC,ORDERS,inputs,atomic_json,file_sha,read
from scripts.a800_face_measurement_tables import table
from scripts.analyze_pf_full_offline import matched_pairs,overlaps,load_eval_gt
from scripts.a100_mechanism_offline import gt_root


def report():
    seal=read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts'] and all(file_sha(Path(p))==h for p,h in seal['files'].items())
    frames,bank=inputs();gt={};truth={};acc=defaultdict(Counter);physical=defaultdict(Counter)
    for r in read(OUT/'decisions.json'):
        b=bank[r['id']];t,v,q=b['target'],b['video'],b['query']
        if r['id'] not in truth:
            key=t,v,q
            if key not in gt:gt[key]=load_eval_gt(gt_root(t),v,q)
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            true_rows=[g for _,g in gt[key].get(b['frame'],[])]
            y=np.zeros(len(boxes),bool)
            y[list(matched_pairs(overlaps(boxes,true_rows),list(range(len(boxes)))))]=True
            truth[r['id']]=(y,len(true_rows))
        y,g=truth[r['id']];p=r['pair'];o=r['order'];n=len(y)
        old=np.isin(np.arange(n),r['old']);native=np.isin(np.arange(n),r['native']);equal=np.isin(np.arange(n),r['equal'])
        veto=np.array(r['upper'])<.5
        crop=np.asarray(b['probabilities']['TEACHER_CROP'])
        for scope in (('all','parsed') if r['parsed'] else ('all','unparsed')):
            a=acc[p,o,scope];a.update(dict(lists=1,items=n))
            for k,z in [('raw',r['raw']),('cap',r['cap']),('relative',r['relative']),('crop',crop)]:
                z=np.asarray(z,float);pos=y.sum()
                a[k+'_sse']+=float(np.sum((z-y)**2))
                a[k+'_mae']+=abs(int((z>.5).sum())-g)
                if 0<pos<n:
                    a[k+'_auc']+=float((rankdata(z)[y].sum()-pos*(pos+1)/2)/(pos*(n-pos)))
                    a[k+'_defined']+=1
            for k,mask in [('visual',old),('native',native)]:
                a[k+'_fp_removed']+=int(np.sum(mask&veto&~y));a[k+'_tp_lost']+=int(np.sum(mask&veto&y))
            assert int(equal.sum())==int(old.sum())
            a['swapped_in_tp']+=int(np.sum(equal&~old&y));a['swapped_out_tp']+=int(np.sum(old&~equal&y))
        if o=='forward':
            for j,track in enumerate(b['track_ids']):
                h=physical[p,v,b['frame'],track]
                h['queries']+=1;h['changed']+=int(old[j] and veto[j]);h['benefit']+=int(old[j] and veto[j])*(1-2*int(y[j]))
    results={};main=[];quality=[];costrows=[];personrows=[]
    for (p,o,scope),a in sorted(acc.items()):
        metrics={}
        for k in ('raw','cap','relative','crop'):
            metrics[k]=dict(brier=a[k+'_sse']/a['items'],mae=a[k+'_mae']/a['lists'],
                auc=a[k+'_auc']/a[k+'_defined'] if a[k+'_defined'] else None,defined=a[k+'_defined'])
            m=metrics[k];quality.append([p,o,scope,k,a['lists'],a['items'],m['brier'],m['auc'],m['defined'],m['mae']])
        changes={k:a[k] for k in ['visual_fp_removed','visual_tp_lost','native_fp_removed','native_tp_lost','swapped_in_tp','swapped_out_tp']}
        results['/'.join([p,o,scope])]=dict(metrics=metrics,changes=changes,items=a['items'],lists=a['lists'])
        if scope=='all':main.append([p,o,*changes.values(),changes['swapped_in_tp']-changes['swapped_out_tp']])
    for t,a in seal['cost'].items():
        costrows.append([t,a['frames'],a['lists'],a['dense'],a['served'],a['calls']//2,a['calls'],
                         a['uses_one_order']/(a['calls']/2),a['agree']/(a['calls']/2),a['unknown']/a['calls'],a['outside']/a['calls'],
                         a['visual'],a['language'],a['seconds']])
    for p in sorted({k[0] for k in physical}):
        persons=[a for k,a in physical.items() if k[0]==p]
        personrows.append([p,len(persons),sum(a['changed']>0 for a in persons),sum(a['changed']>=2 for a in persons),
                           sum(a['benefit']>0 for a in persons),sum(a['benefit']<0 for a in persons)])
    peak=max(read(f)['peak'] for f in OUT.glob('worker_*.json'))/2**30
    total=sum(a['calls'] for a in seal['cost'].values())
    data=dict(results=results,cost=seal['cost'],physical=personrows,peak_GiB=peak,real_calls=total,swatch_calls=8,
              root=str(OUT),seal=file_sha(OUT/'before_GT.json'),GT_open_attempts=0)
    atomic_json(PUBLIC/'face_attribute_probe_20261201.json',data)
    (PUBLIC/'face_attribute_probe_report_20261201.md').write_text('\n\n'.join([
      '# 同人同帧的属性回答能否复用',
      f'198 个真实帧、3,706 个完整表达列表。冻结 2B 教师实际做了 {total:,} 个属性判断（两种选项排列各一半），另有 8 次合成色块检查；四种颜色在两种顺序下均正确。最高分配显存 {peak:.2f} GiB。原始 logits、输入框、图像与提示摘要及全部预测先封存。生成进程 GT 打开 0 次。此处的提前固定探针在每帧查全所需属性，实际部署仍需同预算因果检验。',
      table(['方向','选项顺序','VISUAL删FP','VISUAL误删TP','原生删FP','原生误删TP','等人数换入TP','等人数换出TP','等人数净得TP'],main),
      table(['目标','帧','列表','全问整句次数','属性适用的句人对','单顺序问','两顺序问','每次问的谓词使用数','顺序一致','未知首选率','首选词在选项外比例','视觉token','语言token','累计前向秒'],costrows),
      table(['方向','同帧物理候选','至少影响一句','影响至少两句','净修对更多','净修错更多'],personrows),
      table(['方向','顺序','范围','方法','列表','候选句对','Brier','列表AUROC','定义列表','人数MAE'],quality),
      '正序、反序各自单独付费；mean 使用两次的概率均值。CROP 为历史封存的整句局部核验。分数质量在完全相同的候选上离线测量；人数 MAE 相对官方帧内 GT 总数，AUROC 仅纳入同时有匹配正负候选的列表。等人数读出比较原 VISUAL 名单与新相对分数的前 k 人，因此也包含原身份排序与源排序的差别。各模型共享相同物理观察，成本计一次。[预注册](face_attribute_fixation_protocol_20261201.md) · [机器表](face_attribute_probe_20261201.json)'])+'\n')
    print('calls',total,'real',main[::3],flush=True)


if __name__=='__main__':report()

