"""Compare interchanged physical identities and evaluate only after sealing."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from flex_uda.active.four_state import MEMBERS,marginals
from scripts.a800_face_four_state import OUT,PUBLIC,load_plan,file_sha,atomic_json,read
from scripts.a800_face_measurement_tables import table,ci
from scripts.a800_face_stay_switch_analysis import load_eval_gt,matched_pairs,overlaps,gt_root

METHODS=('TWO_SINGLE','JOINT_MAP','JOINT_MARGINAL','REVERSED','TWO_VIEWS')


def report():
    s=read(OUT/'before_GT.json');assert not s['GT_open_attempts'] and all(file_sha(Path(f))==h for f,h in s['files'].items())
    _,bank,_=load_plan();gt={};truth={};acc=defaultdict(Counter);gains=defaultdict(lambda:defaultdict(list))
    diag=defaultdict(Counter);dist=defaultdict(lambda:np.zeros((4,4),int))
    for r in read(OUT/'decisions.json'):
        p=r['pair'];b=bank[r['id']];t,v,q=b['target'],b['video'],b['query']
        if r['id'] not in truth:
            if (t,v,q) not in gt:gt[t,v,q]=load_eval_gt(gt_root(t),v,q)
            objs=[x for _,x in gt[t,v,q].get(b['frame'],[])]
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            truth[r['id']]=(len(objs),set(matched_pairs(overlaps(boxes,objs),list(range(len(boxes))))))
        g,pos=truth[r['id']];old=set(r['old']);ids=r['sel']
        y=np.array([tr in pos for tr in ids]);k=int(y[0])+2*int(y[1])
        a=np.array(r['forward']);c=np.array(r['restored']);u,w=marginals(a),marginals(c);single=np.array(r['crop'])
        diag[p].update(n=1,swap_agree=int(a.argmax()==c.argmax()),changed_bits=int(((u>.5)!=(w>.5)).sum()),tv=float(abs(a-c).sum()/2))
        dist[p][k,a.argmax()]+=1
        methods=[(single>.5,single),(MEMBERS[a.argmax()],u),(u>.5,u),(w>.5,w),((u+w)/2>.5,(u+w)/2)]
        def f1(mask):return 2*len(mask&pos)/(g+len(mask)) if len(mask)+g else 1.
        for name,(mask,probs) in zip(METHODS,methods):
            predicted={tr for tr,selected in zip(ids,mask) if selected}
            gain=f1(old|predicted)-f1(old)
            score=float(np.mean((probs-y)**2))
            for sub in ('ALL','HAS_TARGET' if y.any() else 'NEITHER'):
                acc[p,name,sub].update(n=1,sse=score,exact=int(np.array_equal(mask,y)),tp=len(predicted&pos),fp=len(predicted-pos),
                                      fn=int(y.sum())-len(predicted&pos),f1_gain=gain)
            gains[p,name][v.split('_c')[0] if t=='SportsMOT' else v].append(gain)
    rows=[];swap=[];cost=[];out={}
    for (p,name,sub),a in sorted(acc.items()):
        n=a['n'];result=dict(n=n,brier=a['sse']/n,joint_accuracy=a['exact']/n,correct=a['tp'],wrong=a['fp'],missed=a['fn'],frame_F1_gain=a['f1_gain']/n)
        d=None;bound=None
        if sub=='ALL':
            ref=gains[p,'TWO_SINGLE'];groups=sorted(ref);counts=np.array([len(ref[g]) for g in groups])
            delta=np.array([sum(gains[p,name][g])-sum(ref[g]) for g in groups]);d=delta.sum()/counts.sum()
            if p not in ('C2','C5'):
                ix=np.random.RandomState(0).randint(len(groups),size=(2000,len(groups)))
                bound=np.percentile(delta[ix].sum(1)/counts[ix].sum(1),[2.5,97.5]).tolist()
            result.update(diff=float(d),ci=bound)
        out['/'.join((p,name,sub))]=result
        rows.append([p,name,sub,n,result['joint_accuracy'],result['brier'],a['tp'],a['fp'],a['fn'],result['frame_F1_gain'],
                     float(d) if d is not None else '—',ci(bound) if sub=='ALL' else '—'])
    for p,a in sorted(diag.items()):swap.append([p,a['n'],a['swap_agree']/a['n'],a['changed_bits']/(2*a['n']),a['tv']/a['n'],*dist[p].sum(1).tolist()])
    for t,a in s['cost'].items():cost.append([t,a['calls'],a['visual'],a['language'],a['seconds']])
    smoke=read(OUT/'smoke.json');n=sum(a['calls'] for a in s['cost'].values())
    atomic_json(PUBLIC/'face_four_state_20261201.json',dict(results=out,swap=swap,cost=s['cost'],confusion={p:a.tolist() for p,a in dist.items()},
            real_new_calls=n,synthetic=smoke['pred'],root=str(OUT),seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_four_state_report_20261201.md').write_text('\n\n'.join([
        '# 让冻结教师同时判断两个候选',
        f'6,547 个源–查询列表，所有方法判断完全相同的两个人。原先两个 320 单人裁剪各自作答；四态原序、反序分别一次。跨方向完全相同的图片和问题复用后，新增 {n:,} 次真实四态判断。4 种合成组合的返回为 {smoke["pred"]}，期望 [0,1,2,3]。正反平均使用两张合成面板和两次问答。',
        table(['方向','方法','真实状态','列表','双人状态正确率','边际Brier','加对','加错','漏选','相对原名单帧F1差','减两单人F1差','配对95% CI'],rows),
        table(['方向','列表','物理换位后MAP一致','边际翻转/候选','平均总变差','实际都否','仅首','仅次','实际皆是'],swap),
        table(['目标','新增问题','视觉token','语言token','累计前向秒'],cost),
        '方向内按照完整列表加权。双人状态准确率要求两位同时正确。原/反序概率对齐物理 ID 后再计算换位翻转。地图、裁剪的面积与人数不同，单次提问不表示成本相等。当前结论是开发集探针，只有完整因果视频的官方评测才能检验实际跟踪。[预注册](face_four_state_protocol_20261201.md) · [机器表](face_four_state_20261201.json)'])+'\n')
    print('physical calls',n,'swap',swap,flush=True)


if __name__=='__main__':report()

