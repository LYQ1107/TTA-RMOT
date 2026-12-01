"""Separate a weak count sensor, the cost of one bit, and errors left by the ranker."""
from collections import defaultdict
from pathlib import Path
import numpy as np

from flex_uda.active.count_comparison import prior, survival, condition, decide
from scripts.a800_face_count_threshold_report import ROOT,PUBLIC,NAME,PAIRS,read,file_sha,atomic_json,inputs,labels,measure,table


def main():
    sealed=read(ROOT/'forecast_seal.json')
    assert not sealed['gt']
    _,bank=inputs()
    scores=defaultdict(list)
    for name,sha in sealed['files'].items():
        assert file_sha(Path(name))==sha
        for fr in read(Path(name))['frames']:
            for d in fr['decisions']:
                if d['kind']!='DIFFUSE':continue
                y,g=labels(bank,d['key']);truth=y[d['order']]
                n=len(y);m=int(y.sum());i=d['i'];h=d['h']
                base=np.arange(n)<d['k']
                p,_,crop,_=[fr['answers'][j]['p'] for j in d['links']]
                mass=prior(n,d['k'],'DIFFUSE')
                masks={}
                for z,a in [('real',p),('perfect',float(m>=h))]:
                    t=survival(condition(mass,h,a))
                    for c,f in [('real',crop),('perfect',float(truth[i]))]:
                        mask=decide(t,base);mask[i]=f>.5;masks[z+'/'+c]=mask
                assert np.array_equal(np.flatnonzero(masks['real/real']),d['masks']['GE_FIXED'])
                masks['exact_count']=np.arange(n)<m
                masks['perfect_members']=truth
                for tag,mask in masks.items():
                    scores[d['direction'],tag].append(measure(mask,truth,g))
    rows=[];results={}
    for direction in PAIRS:
        arms=('real/real','perfect/real','real/perfect','perfect/perfect','exact_count','perfect_members')
        vals={a:np.mean(scores[direction,a],axis=0).tolist() for a in arms}
        rows.append([direction,len(scores[direction,arms[0]]),*[vals[a][0] for a in arms]])
        results[direction]=vals
    fn=PUBLIC/(NAME+'_oracle.json')
    atomic_json(fn,dict(arms=results,seal=file_sha(ROOT/'forecast_seal.json'),uses_GT=True))
    (PUBLIC/(NAME+'_oracle.md')).write_text('\n\n'.join(['# 人数证据、核查对象与同帧排序各占多少',
        '【GT 仅作事后诊断】每个列表的排序、阈值和复核对象都在看到该列表的 GT 之前固定。表中数值为列表平均 F1，分母包括未被 tracker 覆盖的 GT。两次理想测量仍只提供两个二元答案。精确人数给出全部可匹配候选的真实数量。最后一列允许替换所有成员。',
        table(['方向','列表','两问真实','人数位理想','复核位理想','两位理想','精确人数 / 父排序','全部可匹配成员'],rows),
        '[真实观测与预登记结果](face_count_threshold_20261201.md) · [机器表](face_count_threshold_20261201_oracle.json)'])+'\n')


if __name__=='__main__':main()
