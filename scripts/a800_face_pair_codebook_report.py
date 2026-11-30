"""Evaluate two physical orders crossed with two independently scored option codes after sealing."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from flex_uda.active.four_state import marginals,MEMBERS
from scripts.a800_face_pair_codebook import OUT,read,file_sha,atomic_json,load_plan
from scripts.a800_face_four_state_report import load_eval_gt,gt_root,matched_pairs,overlaps,PUBLIC,table


def report():
    seal=read(OUT/'before_GT.json')
    assert not seal['GT_open_attempts'] and all(file_sha(Path(f))==h for f,h in seal['files'].items())
    _,bank,_=load_plan();truth={};gt={};metrics=defaultdict(Counter);agreement=defaultdict(Counter)
    for row in read(OUT/'decisions.json'):
        b=bank[row['id']];p=row['pair'];sel=row['sel'];old=set(row['old'])
        if row['id'] not in truth:
            key=(b['target'],b['video'],b['query'])
            if key not in gt:gt[key]=load_eval_gt(gt_root(key[0]),key[1],key[2])
            obs=[box for _,box in gt[key].get(b['frame'],[])]
            boxes=np.array(b['boxes'],float);boxes[:,2:]+=boxes[:,:2]
            truth[row['id']]=(len(obs),set(matched_pairs(overlaps(boxes,obs),list(range(len(boxes))))))
        g,pos=truth[row['id']];y=np.array([i in pos for i in sel]);state=int(y[0])+2*int(y[1])
        a,r,c,d=np.asarray(row['p']);maps=np.argmax(row['p'],axis=1)
        same=lambda i,j:int(maps[i]==maps[j])
        agreement[p].update(n=1,code_orig=same(0,2),code_swapped=same(1,3),pos_orig=same(0,1),pos_new=same(2,3))
        counts=lambda ps:np.array([ps[0],ps[1]+ps[2],ps[3]])
        candidates={'ORIGINAL':a,'ORIGINAL_SWAPPED':r,'NEW':c,'NEW_SWAPPED':d,
                'TWO_POS':(a+r)/2,'TWO_CODES':(a+c)/2,'FOUR':(a+r+c+d)/4}
        def f1(found):return 2*len(found&pos)/(g+len(found)) if g+len(found) else 1.
        def add(name,mask,k,brier,rank,probs=None):
            added={sel[j] for j in np.flatnonzero(mask)};correct=len(added&pos);wrong=len(added-pos)
            for group in ('ALL',str(state)):
                z=metrics[p,name,group];z.update(n=1,exact=int(np.array_equal(y,mask)),correct=correct,wrong=wrong,
                    f1=f1(old|added)-f1(old),count_acc=int(k==y.sum()),n_one=int(y.sum()==1),
                    right_one=int(y.sum()==1 and y[rank]),count_mae=abs(int(k)-int(y.sum())))
                if brier is not None:z.update(brier=brier,brier_n=1)
        for name,ps in candidates.items():
            m=marginals(ps);k=int(counts(ps).argmax());rk=int(m.argmax())
            add(name,m>.5,k,float(np.mean((m-y)**2)),rk)
            if name in ('ORIGINAL','FOUR'):
                add(name+'_COUNT_STUDENT',np.arange(2)<k,k,None,0)
                best=np.zeros(2,bool);best[np.argsort(-y.astype(int),kind='stable')[:k]]=True
                add('ORACLE_'+name+'_COUNT_TRUE_RANK',best,k,None,int(y.argmax()))
        k=int(y.sum());add('ORACLE_TRUE_COUNT_STUDENT_RANK',np.arange(2)<k,k,None,0)
        m=np.array([b['probabilities']['TEACHER_CROP'][idx] for idx in sel])
        add('TWO_SINGLE',m>.5,int((m>.5).sum()),float(np.mean((m-y)**2)),int(m.argmax()))
    all_results={};rows=[];factor=[]
    for p,z in sorted(agreement.items()):factor.append([p,z['n'],*[z[k]/z['n'] for k in ('code_orig','code_swapped','pos_orig','pos_new')]])
    for (p,method,group),z in sorted(metrics.items()):
        n=z['n']
        record=dict(n=n,exact=z['exact']/n,brier=(z['brier']/z['brier_n'] if z['brier_n'] else None),count_accuracy=z['count_acc']/n,count_mae=z['count_mae']/n,
                    identity_on_one=z['right_one']/z['n_one'] if z['n_one'] else None,correct=z['correct'],wrong=z['wrong'],delta_list_F1=z['f1']/n)
        all_results['/'.join((p,method,group))]=record
        if group=='ALL':rows.append([p,method,n,*[record[k] if record[k] is not None else '—' for k in ('exact','brier','count_accuracy','count_mae','identity_on_one','correct','wrong','delta_list_F1')]])
    atomic_json(PUBLIC/'face_pair_codebook_20261201.json',dict(results=all_results,factors=factor,cost=seal['cost'],root=str(OUT),seal=file_sha(OUT/'before_GT.json')))
    (PUBLIC/'face_pair_codebook_report_20261201.md').write_text('\n\n'.join([
        '# 交换答案编码与面板顺序的配对结果',
        table(['方向','实际列表','改码一致·原面板','改码一致·交换面板','换位一致·原码','换位一致·新码'],factor),
        table(['方向','决策','列表','两人同时判对','边际 Brier','数量正确','数量 MAE','仅一人时身份排名正确','加对','加错','相对原名单 F1 差'],rows),
        '每次换位都按物理身份还原。数量列对四态概率先合并两个单人结果再取最可能数量；身份排名对两人的边际概率比较。边际输出人数有时不同于数量列。TWO_POS、TWO_CODES 各支付两个问题，FOUR 使用四个。COUNT_STUDENT 把数量配给源 margin 排序，两个 ORACLE 在封存后读取 GT，只说明修好数量或身份有多少空间。分状态机器表以 0、1、2、3 表示都否、仅主、仅次、都符合。[真实额外开销与分层机器表](face_pair_codebook_20261201.json) · [预注册](face_pair_codebook_protocol_20261201.md)'])+'\n')
    print(factor,flush=True)


if __name__=='__main__':report()

