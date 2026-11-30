"""Use the three already verified fixed-4800 full-budget baselines on predesignated speed videos."""
from pathlib import Path
from scripts.a800_face_parent_gaze import OUT
from scripts.a800_face_v6_fixed_kd import DEST,PILOT
from scripts.a800_face_conditional_transfer import PUBLIC,read,file_sha,atomic_json
from scripts.a800_face_identity_witness_report import aggregates
from scripts.a800_face_measurement_tables import table


def run():
    rows=[];out={}
    for p,v in sorted(PILOT):
        prior=read(OUT/'active'/p/v/'sealed.json')
        assert prior['fresh']==prior['calls'] and not prior['cache_hits'] and not prior['GT_open_attempts']
        reference={};digest={};budget=set()
        for view in ('SINGLE','FACE'):
            rp=DEST/'units'/p/v/view/'FULL/receipt.json'
            s=read(rp);digest[view]=file_sha(rp)
            assert s['steps']==s['fit']['fit']['steps']==4800 and s['input_dims']==9352 and not s['GT_open_attempts']
            budget.add(s['logical_budget'])
            for t in s['tasks']:
                tag=('POOLED_' if 'POOLED' in t['method'] else 'SOFT_')+view
                reference[tag]=aggregates([t])
        assert len(budget)==1
        n,=budget
        active={k:aggregates([next(t for t in prior['tasks'] if t['method']==k)]) for k in ('COLOR','ALL','HALF','LEARN')}
        out[p]=dict(video=v,active=active,KD=reference,budgets=[prior['calls'],n],active_stream_wall=prior['seconds'],active_forward=prior['forward'],
            active_adapt_and_emit=prior['stats']['adapt_and_emit_sec'],references=digest)
        rows.append([p+'/'+v,f"{prior['calls']}/{n}",active['ALL'],active['LEARN'],reference['SOFT_SINGLE'],reference['SOFT_FACE'],reference['POOLED_FACE'],
            prior['stats']['adapt_and_emit_sec'],prior['seconds']])
    atomic_json(PUBLIC/'face_parent_gaze_full_budget_pilot_20261201.json',out)
    (PUBLIC/'face_parent_gaze_full_budget_pilot_report_20261201.md').write_text('# 在预先指定的三段视频上对照满费用 4,800 步 KD\n\n'+
        table(['方向/视频','新/满预算问答','新动作全收','新动作校准','满预算单框普通','满预算双视野普通','满预算双视野 pooled','新适配与输出秒','新流墙钟秒'],rows)+
        '\n\n各方法在同一物理视频使用官方精度。普通 KD 为 9,352 维、固定 4,800 步。新方法的适配和在线流时间使用当次真实前向日志；上游源分数、外观和像素测量已准备，GPU 为共享，不能从本表推出同机完整冷启动倍速。三个视频各自报告，不能代表 148 个方向–视频单元的满预算对照。\n')


if __name__=='__main__':run()

