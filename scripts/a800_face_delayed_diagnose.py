"""Independent GT scoring of already sealed paired future-frame predictions."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scripts.a800_face_delayed_panel import OUT,HORIZONS,read,atomic_json,file_sha,cases
from scripts.a800_face_chromatic import FPS
from scripts.a800_face_conditional_transfer import PUBLIC
from scripts.a800_face_measurement_tables import table,ci
from scripts.a100_factor_rsi_primary_quality import subset_metadata
from scripts.a100_mechanism_offline import gt_root
from scripts.analyze_pf_full_offline import load_eval_gt,overlaps,matched_pairs

PRED=('hold','full','online')
TRUTHS=('teacher','GT')


class Truth:
    def __init__(self,t,v):
        self.t=t;self.v=v;self.md=subset_metadata(t,v)
        bank=self.md['videos'][v];self.obs=np.asarray(bank['observations'])
        mot=np.array([line.split(',')[:6] for line in bank['lines']],float)
        np.testing.assert_array_equal(mot[:,1],self.obs[:,1])
        self.offset,=np.unique(mot[:,0]-self.obs[:,0]);self.xy=mot[:,2:].copy();self.xy[:,2:]+=self.xy[:,:2]
        self.ix={f:np.flatnonzero(self.obs[:,0]==f) for f in np.unique(self.obs[:,0])}
        self.labels={}

    def seq(self,q):
        if q not in self.labels:
            self.labels[q]=load_eval_gt(gt_root(self.t),self.v,self.md['episodes'][q]['expression_id'])
        return self.labels[q]

    def matches(self,q,frame):
        ix=self.ix[frame];truth=self.seq(q).get(int(frame+self.offset),())
        assigned=matched_pairs(overlaps(self.xy[ix],[b for _,b in truth]),list(range(len(ix))))
        return {int(self.obs[ix[i],1]):int(truth[j][0]) for i,j in assigned.items()}


def panel_unit(c):
    p,v,t=c['pair'],c['evaluated_video'],c['target'];d=OUT/'panel'/p/v
    s=read(d/'sealed.json');data=read(d/'panel.json');truth=Truth(t,v)
    traces={};start={};totals=defaultdict(Counter)
    records=data['events'];locked={}
    for frame in sorted({z['frame'] for z in records}):
        before=read(d/f'forecast_{frame}.json');after=[r for r in records if r['frame']==frame]
        assert before==[{k:w for k,w in r.items() if k not in ('key','answer')} for r in after]
        for batch in read(d/f'answers_{frame}.json'):
            for r in batch:locked[r['key']]=set(r['clip']['causal_frames'])
    cache={}
    for r in records:
        f,q,track,h=r['frame'],r['q'],r['track'],r['h']
        if (q,f) not in cache:cache[q,f]=truth.matches(q,f)
        ident=cache[q,f].get(track);gt=int(ident is not None)
        r=dict(r,gt=gt,gt_id=ident)
        role=r['role'];key=r['anchor'],role
        if h==-1:
            start[key]=r
            for i,dt in enumerate(HORIZONS):
                b=totals[str(i)+'/'+role];b['scheduled']+=1
                b['beyond_last_tracker_frame']+=int(f+int(np.floor(FPS[t]*dt+.5))>max(truth.ix))
            continue
        assert f>start[key]['frame'] and r['key']!=start[key]['key']
        b=totals[str(h)+'/'+role];b['alive']+=1
        b['overlap_input_frames']+=int(bool(locked[r['key']]&locked[start[key]['key']]))
        b['future_positive']+=gt;b['anchor_positive_among_alive']+=start[key]['gt']
        if start[key]['gt']:
            b['positive_to_positive']+=gt;b['same_GT_ID']+=int(gt and ident==start[key]['gt_id'])
        else:b['negative_to_positive']+=gt
        entry=dict(anchor=key[0],role=role,h=h,gt=gt,anchor_gt=start[key]['gt'],gt_id=ident)
        for label,y in [('teacher',r['answer']),('GT',gt)]:
            for model in PRED:
                diff=(r['base']-y)**2-(r[model]-y)**2
                k=label+'_'+model
                b[k]+=diff;b[k+('_start_pos' if start[key]['gt'] else '_start_neg')]+=diff
                b[k+'_changed_correct']+=int((r[model]>.5)==(y>.5))-int((r['base']>.5)==(y>.5))
                entry[k]=diff
        traces[(key[0],h,role)]=entry
    for j in range(len(data['anchors'])):
        for h in range(3):
            k=str(h)+'/paired';a=traces.get((j,h,'alternative'));o=traces.get((j,h,'original'))
            cnt=totals[k];cnt['scheduled']+=1
            if a and o:cnt['both_alive']+=1
            for label in TRUTHS:
                for model in PRED:
                    key=label+'_'+model
                    cnt[key+'_all']+=(a or {}).get(key,0)-(o or {}).get(key,0)
                    if a and o:cnt[key+'_complete']+=a[key]-o[key]
    return p,v,dict(totals),dict(calls=s['calls'],tokens=s['tokens'],peak=s['peak_bytes'],forward=s['forward_seconds'],wall=s['seconds'],anchors=s['anchors'])


def ratio(x,k,n):
    return x.get(k,0)/x[n] if x.get(n) else None


def cluster_ci(rows,k,n):
    a=np.array([[r.get(k,0),r.get(n,0)] for r in rows])
    s=a[np.random.RandomState(0).randint(len(a),size=(2000,len(a)))].sum(1)
    valid=s[:,1]>0
    return np.quantile(s[valid,0]/s[valid,1],[.025,.975]).tolist() if valid.any() else None


def main():
    master=read(OUT/'panel_before_GT.json')
    assert len(master['units'])==148 and all(file_sha(Path(d)/'sealed.json')==h for d,h in master['units'].items())
    details={};cost={};summary={};rows=[];comparisons=[];survival=[];within=[];per_target=[]
    with ProcessPoolExecutor(8) as pool:
        for p,v,stats,sec in pool.map(panel_unit,cases()):
            details.setdefault(p,{})[v]=stats;cost.setdefault(p,{})[v]=sec
    for p,units in sorted(details.items()):
        totals=defaultdict(Counter)
        for unit in units.values():
            for k,r in unit.items():totals[k].update(r)
        summary[p]={}
        for h in range(3):
            dt=HORIZONS[h]
            for role in ('original','alternative'):
                key=str(h)+'/'+role;r=totals[key]
                rows.append([p,dt,role,r['scheduled'],r['alive'],*[ratio(r,t+'_'+m,'alive') for t in TRUTHS for m in PRED]])
                survival.append([p,dt,role,r['alive'],r['anchor_positive_among_alive'],r['positive_to_positive'],r['same_GT_ID'],
                                r['negative_to_positive'],r['overlap_input_frames'],r['beyond_last_tracker_frame']])
                if h==1:
                    for label in TRUTHS:
                        within.append([p,role,label,ratio(r,label+'_full_start_pos','anchor_positive_among_alive'),
                            r[label+'_full_start_neg']/(r['alive']-r['anchor_positive_among_alive']) if r['alive']>r['anchor_positive_among_alive'] else None,
                            r[label+'_full_changed_correct']])
            key=str(h)+'/paired';r=totals[key];u=[z.get(key,{}) for z in units.values()]
            for m in PRED:
                for label in TRUTHS:
                    name=label+'_'+m
                    allvalue=ratio(r,name+'_all','scheduled')
                    interval=cluster_ci(u,name+'_all','scheduled') if len(u)>4 else None
                    if m=='full':comparisons.append([p,dt,label,r['scheduled'],r['both_alive'],allvalue,ci(interval),ratio(r,name+'_complete','both_alive')])
                    summary[p][str(h)+'/'+name]=dict(diff_all=allvalue,CI=interval,
                        diff_both=ratio(r,name+'_complete','both_alive'),scheduled=r['scheduled'],both_alive=r['both_alive'])
            if h==1:
                a,o=totals['1/alternative'],totals['1/original']
                per_target.append([p,o['scheduled'],o['alive'],a['alive'],ratio(o,'teacher_full','scheduled'),ratio(a,'teacher_full','scheduled'),
                    ratio(o,'GT_full','scheduled'),ratio(a,'GT_full','scheduled'),summary[p]['1/GT_full']['diff_all']])
    grand=Counter()
    for group in cost.values():
        for z in group.values():grand.update({k:v for k,v in z.items() if k!='peak'})
    full_path=OUT/'panel_offline_video.json'
    atomic_json(full_path,dict(units=details,offline_oracle_uses_GT=True))
    atomic_json(PUBLIC/'face_delayed_panel_20261201.json',dict(summary=summary,per_video_path=str(full_path),
        per_video_sha=file_sha(full_path),cost=cost,total=grand,seal=file_sha(OUT/'panel_before_GT.json')))
    parts=[
        '# 同一身份的真实后续画面：148 个方向–视频',
        f"可用表达 3,506 条，按原时钟取到 {grand['anchors']} 个同句双人锚点，并非所有表达都获得复核。冻结教师实际重问 {grand['calls']} 次，缓存命中零。所有基础预测、核查坐标与增益系数逐帧先写盘，再询问该批画面。GT 在全批封存后单独读取。",
        '## 预先指定的一秒结果',
        table(['方向','双人锚点','原人可见','替换人可见','原人对教师改善','替换人对教师改善','原人对GT改善','替换人对GT改善','替换减原人'],per_target),
        '改善以 Brier 平方损失减少计。上表用本帧源预测加上首答创新量，按全部锚点平均，消失者贡献零。这些值测量在单个已提供的机会中购买谁更有用，不是可部署系统的 HOTA。',
        '## 完整时距与各读出（仅在当时可见者上计算）',
        table(['方向','秒','身份','机会','可见','教师/保持','教师/创新','教师/在线','GT/保持','GT/创新','GT/在线'],rows),
        '## 替换减原人的成对差值',
        table(['方向','秒','验证来源','机会','两者均可见','每机会差','视频聚类区间','仅两者均可见差'],comparisons),
        '## 一秒测量按锚点 GT 状态分层',
        table(['方向','身份','验证来源','锚点正的改善','锚点负的改善','阈值0.5改对净数'],within),
        '## 后续图像和身份的有效性',
        table(['方向','秒','身份','可见','锚点正且可见','正→正','仍是同一GT身份','负→正','教师输入有交叠帧','超出tracker末帧'],survival),
        f"累计真实 VLM 前向 {grand['forward']:.2f} 秒，逐单元墙钟总和 {grand['wall']:.2f} 秒。不同方向可来自同一物理视频；每方向分别按视频聚类。即使输入画面不同，同一教师的系统误差仍可能相关。两种策略无法从该配对探针获得额外免费标签。[预先登记的设计](face_delayed_gaze_protocol_20261201.md)"
    ]
    (PUBLIC/'face_delayed_panel_20261201.md').write_text('\n\n'.join(parts)+'\n')
    print(per_target,grand,flush=True)


if __name__=='__main__':main()

