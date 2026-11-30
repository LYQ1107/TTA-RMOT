"""Compare the registered controls and measure the effect of a scene prefix on identical focal questions."""
from collections import defaultdict
from pathlib import Path
import json

import numpy as np

from scripts.a800_face_shared_kd import OUT, PUBLIC, CORE, load_schedule, registry, read, file_sha, atomic_json, subset_metadata
from scripts.a800_face_shared_scene import OUT as JOINT
from scripts.a800_face_shared_scene_report import metrics, task
from scripts.a800_face_measurement_tables import table


def focal_data(key, case, plan, source, folder):
    from scripts.a100_mechanism_offline import gt_root
    from scripts.a800_face_stay_switch_analysis import labels
    from scripts.analyze_pf_full_offline import load_eval_gt

    target, video = case['target'], case['evaluated_video']
    md = subset_metadata(target, video)
    assert [r['query_id'] for r in read(Path(case['temporal_queries']))['queries']]==[e['expression_id'] for e in md['episodes']]
    obs, truth = labels(md, target, video)
    official_frames = np.asarray([int(float(l.split(',')[0])) for l in md['videos'][video]['lines']])
    present = [set(k for k,v in load_eval_gt(gt_root(target), video, ep['expression_id']).items() if v) for ep in md['episodes']]
    assert file_sha(Path(source['path'])) == plan['source_uid_sha'] == source['sha256']
    old = {int(r['uid']): r['probability'] for r in map(json.loads, Path(source['path']).read_text().splitlines())}
    assert list(old) == plan['full']
    rows = defaultdict(list)
    seen = set()
    for frame, uids in plan['frames'].items():
        path = folder / 'frames' / (frame + '.json')
        records = read(path)['rows']
        assert [r['uid'] for r in records] == uids
        for r in records:
            uid = r['uid']
            assert uid not in seen
            seen.add(uid)
            q,i = divmod(uid, len(obs))
            assert obs[i,0] == int(frame)
            label = bool(truth[q,i])
            nonempty = official_frames[i] in present[q]
            assert not label or nonempty
            group = 'matched_person' if label else 'wrong_person_in_present_frame' if nonempty else 'empty_frame'
            rows[group].append([old[uid], r['probability'], int(label)])
    assert seen == set(old)
    return rows


def stats(rows):
    x = np.asarray(rows)
    a,b,y = x.T
    ok0 = (a>=.5)==y
    ok1 = (b>=.5)==y
    return dict(n=len(x),old_brier=np.mean((a-y)**2).item(),new_brier=np.mean((b-y)**2).item(),
                old_yes=np.mean(a>=.5).item(),new_yes=np.mean(b>=.5).item(),
                corrected=int((~ok0 & ok1).sum()),broken=int((ok0 & ~ok1).sum()))


def report():
    plan=load_schedule()
    inv=read(PUBLIC/'face_full_budget_inventory_20261201.json')['units']
    master=read(OUT/'before_GT.json')
    for root in (OUT,JOINT):
        receipts=read(root/'before_GT.json')['units']
        assert all(file_sha(Path(d)/'sealed.json')==h for d,h in receipts.items())
        assert read(root/'official_eval.json')['total_tasks']==len(read(root/'before_GT.json')['tasks'])
    joint=read(PUBLIC/'face_shared_scene_20261201.json')
    old=joint['controls']
    scopes={}
    all_rows=defaultdict(list)
    slices=[]
    coverage={}
    cost_rows=[]
    for (p,v),c in sorted(registry().items()):
        key=p+'/'+v
        d=OUT/'units'/p/v
        s=read(d/'sealed.json')
        assert master['units'][str(d)]==file_sha(d/'sealed.json')
        assert all(file_sha(d/f)==h for f,h in s['files'].items()) and not s['GT_open_attempts']
        groups=focal_data(key,c,plan[key],inv[key]['uniform']['FACE'],d)
        groups['all']=sum((r for r in groups.values()), [])
        coverage[key]={}
        for g,rs in groups.items():
            st=stats(rs)
            all_rows[g].extend(rs)
            coverage[key][g]=st
            slices.append([key,g,*st.values()])
        cost_rows.append([key,s['fits']['match']['calls'],s['fits']['full']['calls'],s['fits']['full']['tokens'],
                          s['full_teacher_seconds'],s['peak']/2**30,s['fits']['match']['fit']['fit']['steps'],s['fits']['full']['fit']['fit']['steps'],s['fits']['match']['fit']['wall_seconds'],s['fits']['full']['fit']['wall_seconds']])
    for g,rs in all_rows.items():
        st=stats(rs)
        coverage.setdefault('pooled_questions',{})[g]=st
        slices.append(['pooled_questions',g,*st.values()])
    rows=[]
    for scope in old:
        kind,p=scope.split('/')
        vids=[v for (i,v),c in registry().items() if i==p and (kind=='four' or v==CORE[c['target']])]
        data={name:metrics([task(OUT/'units'/p/v,name) for v in vids]) for name in ['match/SOFT','match/POOLED','full/SOFT','full/POOLED']}
        hist=old[scope]['kd']
        matched=max(v for n,v in hist.items() if n.startswith('25'))
        full=max(v for n,v in hist.items() if n.startswith('100'))
        res=joint['results'][scope]
        parent=res['PARENT']['metrics']['RSI']['HOTA']
        active=res['FEEDBACK']['metrics']['RSI']['HOTA']
        hs=[v['HOTA'] for v in data.values()]
        rows.append([scope,old[scope]['original'],parent,active,matched,*hs[:2],full,*hs[2:],active-max(matched,*hs[:2]),active-max(full,*hs[2:])])
        scopes[scope]=dict(new_KD=data,old=old[scope],active_RSI=active,parent_RSI=parent,video_ids=vids)
    six=[r[1:] for r in rows if r[0].startswith('core/')]
    rows.append(['六向先导均值',*np.mean(six,0).tolist()])
    atomic_json(PUBLIC/'face_shared_matched_20261201.json',dict(scopes=scopes,interface=coverage,costs=cost_rows,
        fit_audit={k:read(OUT/'units'/k/'sealed.json')['fits'] for k in plan},seal=file_sha(OUT/'before_GT.json'),root=str(OUT)))
    (PUBLIC/'face_shared_matched_report_20261201.md').write_text('\n\n'.join([
        '# 同输入普通蒸馏与逐人答案配对审计',
        '六方向先导覆盖三个预定物理视频，每个方向各一个；four/C2 独立按四个 KITTI 视频的官方结果聚合。每个输入先用同一种联合图文序列给均匀问题打分，普通与 pooled 对照共享软标签。25% 对照使用 100% 序列的预定嵌套子集。两种预算各自完成原 9,352 维、4,800 步拟合。HOTA 均由官方结果双路径复算。',
        table(['范围','旧 VISUAL','原动作+RSI','反馈动作+RSI','旧同费最强','联合同费 KD','联合同费 pooled','旧满费最强','联合满费 KD','联合满费 pooled','反馈减全部同费最强','反馈减全部满费最强'],rows),
        table(['方向/视频','同费样本','满费样本','满费视觉 tokens','满费 forward 秒','收集峰值 GiB','同费优化步','满费优化步','同费拟合/预测秒','满费拟合/预测秒'],cost_rows),
        '以下为同一视频、帧、表达、轨迹与局部输入的逐条配对。wrong_person_in_present_frame 的帧是否存在目标由官方过滤后真实框决定，包含没有候选成功匹配 GT 的帧。corrected 与 broken 均按 0.5 的回答阈值计数；两套 Brier 均是越低越好。每个问题只计一次，合并行按问题数加权。',
        table(['范围','类别','N','原 Brier','联合 Brier','原 Yes 比例','联合 Yes 比例','改对','改错'],slices),
        '推理时打开 GT 记录为零；成员身份和帧存在真值仅在两组封存后读入。输入同时增加了全景和先行问题，无法把差值独立归因于其中之一。共享 GPU 的累计前向时间不用于同机独占加速声明。[预注册](face_shared_kd_protocol_20261201.md) · [接口审计预注册](face_shared_interface_protocol_20261201.md) · [完整指标与拟合收据](face_shared_matched_20261201.json)'])+'\n')


if __name__=='__main__':
    report()

