"""Allow independent leg-motion evidence to propose an addition without a source veto."""
from argparse import ArgumentParser
from statistics import mean

import numpy as np

from scripts import a800_face_kitti_articulated_motion_replay as replay
from scripts.a800_face_measurement_tables import table

NAME = 'face_kitti_articulated_additions_20261203'
OUT = replay.OUT.with_name(NAME)
REPORT = replay.REPORT.with_name(NAME)
ARMS = ('ADD','RAW_MATCHED','SHAM_MATCHED')


def decode(obs,base,raw,protection,sides,values,labels):
    output = {a:base.copy() for a in ARMS}
    valid = np.isfinite(values)
    confidence = replay.sustained(obs,values)
    eligible = 0
    for ix in replay.gaze.by_frame(obs).values():
        ix = ix[valid[ix]]
        ix = ix[np.argsort(obs[ix,1],kind='stable')]
        if len(ix)<2 or not confidence[ix].any():
            continue
        sham = np.roll(confidence[ix],-1)
        for q,(sign,side) in labels.items():
            if sign<0:
                continue
            free = ~protection[q,ix]&((side==0)|(sides[ix]==side))
            if free.sum()<2:
                continue
            candidate = free&~base[q,ix]
            good = candidate&confidence[ix]
            n = int(good.sum())
            if not n:
                continue
            eligible += n
            raw_rank = np.argsort(np.argsort(-raw[q,ix],kind='stable'),kind='stable')
            fake_score = 2.*sham+(len(ix)-raw_rank)/len(ix)
            output['ADD'][q,ix[good]] = True
            for key,s in (('RAW_MATCHED',raw[q,ix]),('SHAM_MATCHED',fake_score)):
                chosen = np.argsort(-np.where(candidate,s,-np.inf),kind='stable')[:n]
                output[key][q,ix[chosen]] = True
                assert (output[key][q,ix]&~base[q,ix]).sum()==n
    assert all(not (base&~x).any() for x in output.values())
    return output,dict(eligible_additions=eligible)


def contract():
    obs = np.array([(f,t) for f in range(4) for t in (1,2,3)])
    scores = np.tile([3.,.2,5.],4)
    old = np.zeros((1,len(obs)),bool)
    lock = np.tile([False,False,True],4)[None]
    raw = np.tile([-.5,.4,-.7],4)[None]
    out,_ = decode(obs,old,raw,lock,np.zeros(len(obs),int),scores,{0:(1,0)})
    assert out['ADD'][0,6] and not out['ADD'][0,7] and out['RAW_MATCHED'][0,7]
    assert all(x.sum()==2 and not x[lock].any() for x in out.values())
    print('PASS source-veto removal, unchanged protection, unchanged roster and exact matched additions',flush=True)


def unit(item):
    return replay.unit(item,output=OUT,decoder=decode)


def generate():
    replay.generate(out=OUT,produce=unit,validate=contract,protocol=REPORT.with_name(NAME+'_PROTOCOL.md'))


def evaluate():
    r = replay.common.evaluate(OUT,methods=ARMS,expected_units=8)
    m = r['metrics']['native']
    gate = all(s['ADD']['HOTA']>=s['BASE']['HOTA']+.25 and
               s['ADD']['HOTA']>max(s[n]['HOTA'] for n in ('RAW_MATCHED','SHAM_MATCHED')) for s in m.values())
    rows = []
    for d,s in m.items():
        for n,z in s.items():
            edits = [x[n] for k,x in r['fixed_match_edits'].items() if k.startswith(f'native/{d}/') and n in x]
            add,remove,fp,rfp = np.sum(edits,axis=0).tolist() if edits else [0]*4
            assert not remove and not rfp
            rows.append([d,n,z['HOTA'],z['HOTA']-s['BASE']['HOTA'],z['DetA'],z['AssA'],z['IDF1'],
                         z['rows'],add,fp,add/(add+fp) if add+fp else None])
    formal = 45.16985835044164
    change = {n:mean([s[n]['HOTA']-s['BASE']['HOTA'] for s in m.values()])/3 for n in ARMS}
    replay.write(REPORT.with_suffix('.json'),dict(r,gate=gate,conditional_six_delta=change))
    text = ['# KITTI 不依赖源分数正值的光流补入',
            f'完整八个方向–视频、1,724 条方向–表达。门槛 {gate}。原始名单逐行保留。'
            '三个补入配置新增人数逐帧逐句相同，保持原候选框、ID 和原问答。',
            table(['方向','配置','HOTA','变化','DetA','AssA','IDF1','行数','添真','添假','添真比例'],rows),
            table(['配置','条件六向若换入','与正式六向差'],[[a,formal+x,x] for a,x in change.items()]),
            f'生成及前缀复核 {r["generated_seconds"]:.2f} 秒。官方评测 {r["eval_seconds"]:.2f} 秒。'
            '官评复算误差 0.0，无新增 GPU、教师、训练、生成 GT 打开。表中条件数字只替换 KITTI 两方向，'
            '四视频只报点估计，所有结果均为 DEV。',
            f'[预登记]({NAME}_PROTOCOL.md) · [前一轮传感器读出]({replay.NAME}.md)']
    REPORT.with_suffix('.md').write_text('\n\n'.join(text)+'\n',encoding='utf-8')
    print(gate,rows,change,flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('phase',choices=('generate','evaluate'))
    globals()[parser.parse_args().phase]()
