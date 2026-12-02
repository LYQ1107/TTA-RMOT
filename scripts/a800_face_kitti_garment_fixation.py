"""Compare garment-directed foveation with pixel- and text-matched controls."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image,ImageOps

from scripts import a800_face_kitti_clause_witness as witness

NAME = 'face_kitti_garment_fixation_20261203'
MODULE = 'scripts.a800_face_kitti_garment_fixation'
OUT = witness.OUT.with_name(NAME)
acq = witness.acq
probe = acq.probe.probe
gaze,read,sha,write = witness.gaze,witness.read,witness.sha,witness.write
TARGET = witness.TARGET
ARMS = ('ORIGINAL','WHOLE','PART','SHAM')
UPPER = {'tshirt','shirt','coat','jacket'}
LOWER = {'pants','jeans','shorts','skirt'}
CONTEXT = ' Both panels in Image 2 show views of the same marked person. Assess the entire description.'


def requested_part(text):
    tags = witness.predicate(text)
    if not tags or 'person' not in tags:
        return None
    upper,lower = bool(tags&UPPER),bool(tags&LOWER)
    if upper==lower:
        return None
    return 'upper' if upper else 'lower'


def native_box(image, box, part):
    a,b,c,d = box
    if part!='whole':
        lo,hi = (.12,.58) if part=='upper' else (.45,.95)
        a,b,c,d = a+.10*(c-a),b+lo*(d-b),c-.10*(c-a),b+hi*(d-b)
    w,h=image.size
    x,y,X,Y = max(0,round(a)),max(0,round(b)),min(w,round(c)),min(h,round(d))
    return image.crop((x,y,X,Y)) if x<X and y<Y else None


def canvas(original, details):
    w,h=original.size
    middle=w//2
    base=Image.new('RGB',(w,h),(119,119,119))
    for start,stop,part in ((0,middle,original),(middle,w,details)):
        tile=ImageOps.contain(part,(stop-start-4,h-4),Image.Resampling.BICUBIC)
        base.paste(tile,(start+(stop-start-tile.width)//2,(h-tile.height)//2))
    return base


def render(arm,row,images,prompt,info,teacher):
    if arm=='ORIGINAL':
        return images,prompt
    p = row['part']
    view = {'WHOLE':'whole','PART':p,'SHAM':'lower' if p=='upper' else 'upper'}[arm]
    raw = teacher.views.frame((info['target'],info['video_id']),info['frame_id'])[0]
    pix = native_box(raw,info['input']['bbox'],view)
    return [images[0],canvas(images[1],images[1] if pix is None else pix)],prompt+CONTEXT


def contract():
    assert requested_part('people with pants on the left')=='lower'
    assert requested_part('females wearing a t-shirt on the right')=='upper'
    assert requested_part('a person in jeans and a shirt') is None
    toy = Image.new('RGB',(20,40),'red')
    toy.paste('blue',(0,21,20,40))
    top=native_box(toy,(0,0,20,40),'upper')
    lower=native_box(toy,(0,0,20,40),'lower')
    assert top.getpixel((0,0))==(255,0,0) and lower.getpixel((0,5))==(0,0,255)
    px=canvas(Image.new('RGB',(320,320),'white'),top)
    py=canvas(Image.new('RGB',(320,320),'white'),lower)
    assert px.size==py.size==(320,320)
    assert px.crop((0,0,160,320)).tobytes()==py.crop((0,0,160,320)).tobytes()
    print('PASS conservative anatomy scope, retained complete left view, fixed foveal resolution',flush=True)


def plan():
    guard=gaze.generation_guard()
    contract()
    parent=witness.OUT/'before_GT.json'
    sealed=read(parent)
    assert not sealed['GT_open_attempts']
    cases,counts={},{}
    for v,h in sealed['pins'].items():
        s=witness.OUT/v/'sealed.json'
        p=s.with_name('events.json')
        assert sha(s)==h and sha(p)==read(s)['events']
        rows=read(p)
        groups={}
        counts[v]={d:0 for d in rows}
        for d,events in rows.items():
            for a in events:
                if not a['scoped'] or not (part:=requested_part(a['query_text'])):
                    continue
                t,q,k=a['frame_id'],a['query_id'],a['track_id']
                spec=groups.setdefault((t,q),dict(frame=t,query={key:a[key] for key in ('query_id','query_text','view')},
                                                part=part,side=0,tracks=set()))
                assert spec['query']['query_text']==a['query_text'] and spec['query']['view']==a['view']
                spec['tracks'].add(k)
                counts[v][d]+=1
        if groups:
            cases[v]=dict(lists=[dict(x,tracks=sorted(x['tracks'])) for _,x in sorted(groups.items())],events=sha(p))
    assert cases and not guard
    write(OUT/'plan.json',dict(cases=cases,counts=counts,upstream=sha(parent),GT_open_attempts=0))
    print(counts,flush=True)


def evaluate():
    from scripts.a800_face_proxy_risk import truth
    p=OUT/'before_GT.json'
    z=read(p)
    plan=read(OUT/'plan.json')
    match=read(witness.OUT/'before_GT.json')
    source=read(acq.full.run.PUBLIC/(acq.NAME+'.json'))['summary']
    assert not z['GT_open_attempts'] and z['plan']==sha(OUT/'plan.json') and plan['upstream']==sha(witness.OUT/'before_GT.json')
    groups=defaultdict(lambda:defaultdict(Counter))
    scopes=defaultdict(lambda:defaultdict(Counter))
    costs=[]
    for v,h in match['pins'].items():
        past=witness.OUT/v/'sealed.json'
        assert sha(past)==h and sha(past.with_name('events.json'))==read(past)['events']
        measured={}
        if v in z['pins']:
            f=OUT/v/'sealed.json'
            assert sha(f)==z['pins'][v]
            stamp=read(f)
            path=f.with_name('scores.json')
            assert not stamp['GT_open_attempts'] and sha(path)==stamp['scores_sha']
            measured={(a['frame_id'],a['query_id'],a['track_id']):a for a in read(path)}
            for arm,s in stamp['costs'].items():
                costs.append([v,stamp['physical_gpu'],arm,s['samples'],s['tokens'],s['forward'],s['wall']])
        md=gaze.subset_metadata(TARGET,v)
        labels=truth(md,TARGET,v)
        columns={tuple(o):i for i,o in enumerate(md['videos'][v]['observations'])}
        qids={e['expression_id']:i for i,e in enumerate(md['episodes'])}
        for d,events in read(past.with_name('events.json')).items():
            key=(d,v)
            for a in events:
                if not a['scoped']:
                    continue
                t,q,k=a['frame_id'],a['query_id'],a['track_id']
                label=bool(labels[qids[q],columns[t,k]])
                experiment=measured.get((t,q,k))
                if experiment:
                    assert a['key']==experiment['key'] and a['causal_frames']==experiment['causal_frames']
                    assert len({b['tokens'] for b in experiment['arms'].values()})==1
                p0=a['probability']
                scores={arm:experiment['arms'][arm]['prob'] if experiment else p0 for arm in ARMS}
                scores['RANK']=p0
                for arm,x in scores.items():
                    pred=x>=.5
                    groups[key][arm].update(AP=int(pred),TP=int(pred and label),FP=int(pred and not label),N=1,GT=int(label))
                    if experiment:
                        scopes[key][arm].update(N=1,GT=int(label),TP=int(pred and label),FP=int(pred and not label),
                                               loss=(x-label)**2)
            assert all(n['N']==plan['counts'][v][d] for n in scopes[key].values())
    total=defaultdict(lambda:defaultdict(Counter))
    local=defaultdict(lambda:defaultdict(Counter))
    for data,out in ((groups,total),(scopes,local)):
        for (d,v),rec in data.items():
            for arm,x in rec.items():
                out[d][arm].update(x)
    gates={}
    for d,rs in total.items():
        rank=source[d]['RANK_JOINT']
        assert all(rs['RANK'][k]==rank[k] for k in ('TP','FP','GT'))
        orig=source[d]['old_JOINT']
        a=local[d]['PART']
        advantage=all(a['loss']/a['N']<local[d][b]['loss']/local[d][b]['N'] for b in ARMS if b!='PART')
        keep=rs['PART']['TP']-orig['TP']>=(rank['TP']-orig['TP'])/2
        gates[d]=dict(brier=advantage,retention=keep,false_confirmations=rs['PART']['FP']<=orig['FP'])
    t=acq.replay.fair.table
    q=acq.full.run.PUBLIC/NAME
    passed=all(all(a.values()) for a in gates.values())
    write(q.with_suffix('.json'),dict(seal=sha(p),gates=gates,passed=passed,scopes=local,total=total,costs=costs,
                                      by_video={d+'/'+v:rs for (d,v),rs in groups.items()}))
    q.with_suffix('.md').write_text('\n\n'.join((
        '# 同预算局部注视的冻结教师比较',
        '只在具有一个明确衣着部位的真实付费地址改变当前帧中央凹图。周边图、查询、候选、因果帧与视觉 token 匹配。'
        '原始和反事实教师前向分开，图像和答复先于 GT 封存。',
        t(['方向','读出','部位问答','GT','真肯定','误肯定','Brier'],
          [[d,a,x['N'],x['GT'],x['TP'],x['FP'],x['loss']/x['N']] for d,r in local.items() for a,x in r.items()]),
        t(['方向','读出','保留整个 RANK 问答库','GT','真肯定','误肯定'],
          [[d,a,x['N'],x['GT'],x['TP'],x['FP']] for d,r in total.items() for a,x in r.items()]),
        t(['视频','A800','读出','实际调用','视觉 token','GPU 秒','前向及变换墙钟秒'],costs),
        f'实际部位询问分组为 {plan["counts"]}。晋级各项为 {gates}，总通过 {passed}。全量 HOTA 独立验收。全部为 DEV。',
        f'[登记]({NAME}_PROTOCOL.md)'
    ))+'\n',encoding='utf-8')
    print(dict(local),dict(total),gates,passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('phase',choices=('plan','worker','launch','evaluate'))
    p.add_argument('video',nargs='?')
    a=p.parse_args()
    if a.phase=='worker':
        probe.worker(a.video,output=OUT,arms=ARMS,render=render)
    elif a.phase=='launch':
        probe.launch(output=OUT,module=MODULE,expected=len(read(OUT/'plan.json')['cases']))
    else:
        globals()[a.phase]()
