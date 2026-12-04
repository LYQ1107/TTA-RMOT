"""Move local visual detail away from the marked subject without spending extra video tokens."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

import a800_face_causal_reference_frames as paired

OUT=Path('/dev/shm/face_nonoccluding_fovea_20261204')
REFERENCE=paired.OUT
render_fixed=paired.frame_views
read,write,pin,verify,sha=paired.read,paired.write,paired.pin,paired.verify,paired.sha
ARMS=('CLEAR_ORDER','CLEAR_REPEAT','HELD_ORDER','CLEAR_REVERSE')
CORNERS=(('SE',(160,160)),('SW',(0,160)),('NE',(160,0)),('NW',(0,0)))


def overlap(boxes,corner):
    origin=np.array(corner)
    valid=np.minimum(boxes[:,2:],origin+64)-np.maximum(boxes[:,:2],origin)
    return np.maximum(valid,0).prod(1)


def render(frames,boxes,crop):
    view,side,bounds=render_fixed(frames,boxes,crop)
    window,_=paired.windows(boxes)
    corners=np.c_[boxes[:,:2],boxes[:,:2]+boxes[:,2:]]
    marked=224*(corners-np.tile(window[:2],2))/side
    use=next(((side,xy) for side,xy in CORNERS if not overlap(marked,xy).any()),None)
    detail=[v.crop(paired.CUT) for v in view['DUAL']]
    if use is None:
        clean=[]
        for frame in view['FIX']:
            panel=Image.new('RGB',(224,224))
            panel.paste(frame.resize((160,160),Image.Resampling.LANCZOS),(0,0))
            clean.append(panel)
        xy=(160,160)
        name='separate'
        present=marked*160/224
    else:
        name,xy=use
        clean=[f.copy() for f in view['FIX']]
        present=marked
    uncovered=overlap(present,xy)
    assert not uncovered.any()
    held=[f.copy() for f in clean]
    for t,(a,b) in enumerate(zip(clean,held,strict=True)):
        a.paste(detail[t],xy)
        b.paste(detail[-1],xy)
        bounds[t].update(inset_layout=name,old_inset_intersection=bounds[t]['inset_intersection'],
                         inset_intersection=0.)
    assert clean[-1].tobytes()==held[-1].tobytes()
    return dict(CLEAR=clean,HELD=held),side,bounds


def contract():
    frames=[Image.new('RGB',(200,200),(84,82,80)) for _ in range(4)]
    for i,f in enumerate(frames):
        ImageDraw.Draw(f).rectangle((70,70,130,130),fill=(40,30*i,0))
    def crop(im,b,*unused):
        x,y,w,h=b
        return im.crop((x,y,x+w,y+h))
    b=np.tile(np.array([70.,70.,60.,60.]),(4,1))
    views,w,covered=render(frames,b,crop)
    assert all(x['inset_layout']=='separate' and not x['inset_intersection'] for x in covered)
    assert views['CLEAR'][1].tobytes()!=views['HELD'][1].tobytes()
    assert views['CLEAR'][-1].tobytes()==views['HELD'][-1].tobytes()
    assert overlap(np.array([[200.,200.,224.,224.]]),(0,0))[0]==0
    print('PASS all-frame nonoverlap, identical current frames, and isolated detail-time perturbation',flush=True)


def assess():
    start=perf_counter()
    f=OUT/'before_GT.json'
    freeze=read(f)
    assert not freeze['GT_open_attempts'] and all(sha(Path(x))==h for x,h in freeze['sources'].items())
    source=paired.old.previous.OUT/'tracking'/'before_GT.json'
    refs={k:stamp for stamp in read(source)['units'].items()
          if (k:=str(Path(stamp[0]).parent.relative_to(source.parent/'masks'))) in freeze['units']}
    prev=read(paired.old.OUT/'before_GT.json')['units']
    with ProcessPoolExecutor(8) as pool:
        units=list(pool.map(paired.evaluated,[(s,refs[k],prev[k]) for k,s in freeze['units'].items()]))
    direction=defaultdict(lambda:defaultdict(Counter))
    scopes=Counter()
    for k,group,support,_ in units:
        for a,r in group.items():
            direction[k[:2]][a].update(r)
        scopes.update(support)
    assert scopes['any_overlap']==0
    layouts=Counter()
    for x in freeze['units'].values():
        for row in verify(verify(x)['scores']):
            for c in row['candidates']:
                modes={b['inset_layout'] for b in c['bounds']}
                assert len(modes)==1
                layouts.update(modes)
    assert sum(layouts.values())==349
    def metric(g):
        return {a:dict(v,AUROC=v['auc']/v['mixed'] if v['mixed'] else None,Brier=v['error']/v['n'])
                for a,v in g.items()}
    result={d:metric(x) for d,x in direction.items()}
    ref=REFERENCE/'RESULT.json'
    pre=read(ref)['direction']
    gates={}
    for d,group in result.items():
        a=group['CLEAR_ORDER']
        controls=(pre[d]['FIX_ORDER'],pre[d]['TRACK_ORDER'],group['CLEAR_REPEAT'])
        gates[d]=(a['mixed']>=20 and a['AUROC']-max(s['AUROC'] for s in controls)>=.02
                 and min(s['Brier'] for s in controls)-a['Brier']>=.01 and a['hits']>=a['anchor_hits'])
    write(OUT/'RESULT.json',dict(direction=result,by_video={k:metric(g) for k,g,_,_ in units},
           controls=pre,lists={k:r for k,_,_,r in units},layouts=layouts,scopes=scopes,
           gates=gates,passed=all(gates.values()),cost=freeze['cost'],workers=len(freeze['workers']),
           peak=max(verify(s)['peak'] for s in freeze['units'].values()),wall=freeze['wall'],
           eval_wall=perf_counter()-start,
           sources=dict(map(pin,(f,source,ref,OUT/'PROTOCOL.md'))),GT_open_attempts=0))
    print('NONOCCLUDING FOVEA DIAGNOSIS',gates,layouts,
          {k:{a:(r['AUROC'],r['Brier'],r['hits']) for a,r in q.items()} for k,q in result.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','launch','evaluate','worker','test'))
    parser.add_argument('gpu',nargs='?')
    args=parser.parse_args()
    paired.OUT=OUT
    paired.ARMS=ARMS
    paired.ORDER=dict(CLEAR_ORDER='VIDEO_ORDER',CLEAR_REPEAT='VIDEO_REPEAT',
                       HELD_ORDER='VIDEO_ORDER',CLEAR_REVERSE='VIDEO_REVERSE')
    paired.frame_views=render
    paired.contract=contract
    if args.stage=='worker':
        paired.worker(args.gpu)
    else:
        dict(prepare=paired.prepare,launch=lambda:paired.launch(__file__),evaluate=assess,test=contract)[args.stage]()
