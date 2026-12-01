"""Count same-frame, same-person visual reuse opportunities in the unaltered paid stream."""
from collections import Counter
from itertools import groupby
from scripts.a800_face_identity_edge import OUT as EDGE,cases,verify,read,file_sha,atomic_json,generation_guard
from scripts.a800_face_measurement_tables import PUBLIC,table


def run():
    guard=generation_guard()
    units,rows={},[]
    for c in cases():
        p,v=c['pair'],c['evaluated_video']
        d=EDGE/'RSI'/p/v
        s=verify(d)
        a=read(d/'actions.json')
        assert file_sha(d/'actions.json')==s['files']['actions.json'] and len(a)==s['calls']
        together=Counter()
        n_groups=0
        for frame,steps in groupby(a,key=lambda r:r['frame_id']):
            batch=list(steps)
            ids=Counter(r['track_id'] for r in batch)
            together.update(ids.values())
            n_groups+=1
            assert len({(r['query_id'],r['track_id']) for r in batch})==len(batch)
        units[p+'/'+v]=dict(multiplicity=dict(together),frames=n_groups,queries=len(a))
    for p in sorted({key.split('/')[0] for key in units}):
        hs=Counter()
        frames=0
        for k,u in units.items():
            if k.startswith(p+'/'):
                hs.update(u['multiplicity'])
                frames+=u['frames']
        calls=sum(k*n for k,n in hs.items())
        groups=sum(hs.values())
        rows.append([p,calls,frames,groups,calls-groups,100*(calls-groups)/calls,calls/groups])
    assert sum(r[1] for r in rows)==14038 and len(units)==148 and not guard
    name='face_gaze_reuse_20261201'
    atomic_json(PUBLIC/(name+'.json'),dict(units=units,rows=rows,gt=len(guard)))
    (PUBLIC/(name+'.md')).write_text('\n\n'.join(['# 完整主动提问流里，多少观察能共享同一个人的同帧画面',
        '固定已封存的主动身份学生的 14,038 个真实问题。只按当前帧号和同一个物理 ID 化组。若提示中的背景标记或其它图像内容又因表达不同，此处只给可复用上界。计数未假设能分享文本回答。',
        table(['方向','原语义问','付款帧','帧–人','额外同人问','可省视觉编码 %','视觉编码计数比'],rows),
        '此比值针对每次观察同等代价的编码计数，模型语言解码、预处理、缓存读写均另行发生。仅以这个上界说明是否值得对原时钟做重复视觉编码消除。'])+'\n')


if __name__=='__main__':
    run()
